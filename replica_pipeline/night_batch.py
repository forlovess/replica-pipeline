"""Multi-film overnight autorun queue with optional Stage 1–4 / 5 / 6 overlap."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

try:
    from . import artifact_io
    from . import automation
    from . import h3_submit
    from . import pipeline as film_pipeline
except ImportError:
    import artifact_io  # type: ignore
    import automation
    import h3_submit
    import pipeline as film_pipeline  # type: ignore


SOURCE_CANDIDATES = ("source-excerpt.mp4", "source.mp4", "qa/source.mp4")
BATCH_MANIFEST = "BATCH_MANIFEST.json"
BATCH_REPORT_JSON = "BATCH_REPORT.json"
BATCH_REPORT_MD = "BATCH_REPORT.md"
SKIPPED_CACHED_PASS = "SKIPPED (cached PASS)"
SKIPPED_PRIOR_FAIL = "SKIPPED (prior FAIL)"


def discover_films(paths: Iterable[Path]) -> list[Path]:
    """Expand film dirs and parent dirs that contain runnable child films."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            continue
        candidates: list[Path] = []
        if path.is_file():
            continue
        if _looks_like_film(path):
            candidates.append(path)
        else:
            children = sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith("."))
            candidates.extend(child for child in children if _looks_like_film(child))
            if not candidates:
                # Parent of blank dirs that only contain a source clip.
                candidates.extend(
                    child for child in children
                    if any((child / name).is_file() for name in SOURCE_CANDIDATES)
                )
        for film in candidates:
            if film in seen:
                continue
            seen.add(film)
            found.append(film)
    return found


def _looks_like_film(path: Path) -> bool:
    if any((path / name).is_file() for name in SOURCE_CANDIDATES):
        return True
    if (path / "qa").is_dir() and (
        (path / "qa" / "PIPELINE.json").is_file()
        or (path / "qa" / "source.json").is_file()
        or (path / "qa" / "AUTORUN.json").is_file()
    ):
        return True
    return False


def _default_source(film: Path) -> Path | None:
    for name in SOURCE_CANDIDATES:
        candidate = film / name
        if candidate.is_file():
            return candidate
    return None


def _rollup_h3_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-film H3 usage into a batch-level rollup (no API key material)."""
    rollup = h3_submit.H3UsageStats(h3_mode=str((rows[0] or {}).get("h3_mode") or "local") if rows else "local")
    for row in rows:
        usage = row.get("h3_usage")
        if isinstance(usage, dict):
            rollup.merge(usage)
            continue
        film = row.get("film")
        if film:
            try:
                rollup.merge(h3_submit.collect_film_usage(Path(film)))
            except Exception:
                pass
    data = rollup.as_dict()
    return json.loads(h3_submit.redact_secrets(json.dumps(data, ensure_ascii=False)))


def _rollup_still_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-film still image usage into a batch-level rollup (no secrets)."""
    try:
        from . import still_usage
    except ImportError:
        import still_usage  # type: ignore
    rollup = still_usage.StillUsageStats()
    for row in rows:
        usage = row.get("still_usage")
        if isinstance(usage, dict):
            rollup.merge(usage)
            continue
        film = row.get("film")
        if film:
            try:
                rollup.merge(still_usage.load_film_usage(Path(film)))
            except Exception:
                pass
    return rollup.as_dict()


def _stamp_row(row: dict[str, Any]) -> None:
    try:
        from . import observability
    except ImportError:
        import observability  # type: ignore
    if str(row.get("status") or "") == "pending":
        return
    row.setdefault("recorded_at", observability.iso_now())
    row.setdefault("git_commit", observability.git_head_short())
    row.setdefault("result_generation", "latest")
    film = row.get("film")
    if film:
        try:
            observed = observability.film_observation(Path(film))
        except Exception:
            observed = {}
        for key, value in observed.items():
            if row.get(key) in (None, "", {}, []):
                row[key] = value
            else:
                row.setdefault(key, value)
    usage = row.get("still_usage") if isinstance(row.get("still_usage"), dict) else {}
    if int(usage.get("calls") or 0) and not int(row.get("still_calls") or 0):
        row["still_calls"] = int(usage["calls"])
        row["still_failed_calls"] = int(usage.get("failed_calls") or 0)
        row["still_retry_calls"] = int(usage.get("retry_calls") or 0)
        row["still_estimated_cost_yuan"] = usage.get("estimated_cost_yuan", row.get("still_estimated_cost_yuan"))
    h3 = row.get("h3_usage") if isinstance(row.get("h3_usage"), dict) else {}
    if h3 and not int(row.get("h3_calls") or 0):
        row["h3_calls"] = int(h3.get("api_submit_count") or 0)
        row["h3_retry_calls"] = int(h3.get("transport_retry_count") or 0) + int(h3.get("business_qc_retry_count") or 0)
        row["h3_estimated_cost_yuan"] = h3.get("estimated_cost_yuan", row.get("h3_estimated_cost_yuan", "N/A"))
    if str(row.get("status") or "") == "FAIL" and not row.get("root_cause"):

        row["root_cause"] = row.get("reason") or row.get("stop_reason") or ""
    if row.get("failure_stage") and not row.get("failed_stage"):
        row["failed_stage"] = row.get("failure_stage")


def _write_fail_diagnostics(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        from . import observability
    except ImportError:
        import observability  # type: ignore
    for row in rows:
        if str(row.get("status") or "") != "FAIL" or not row.get("film"):
            continue
        try:
            path = observability.write_diagnostics(Path(row["film"]), row, batch_dir=out_dir,
                                                   stderr_tail=str(row.get("stderr_tail") or ""))
            row["diagnostics_path"] = str(path)
        except Exception:
            pass


def _write_reports(out_dir: Path, rows: list[dict[str, Any]], *, started: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from . import observability
    except ImportError:
        import observability  # type: ignore
    for row in rows:
        _stamp_row(row)
    _write_fail_diagnostics(out_dir, rows)
    h3_usage = _rollup_h3_usage(rows)
    still_usage = _rollup_still_usage(rows)
    skipped = sum(1 for row in rows if str(row.get("status", "")).startswith("SKIPPED"))
    cached_pass = sum(
        1 for row in rows
        if str(row.get("status", "")).startswith("SKIPPED") and "PASS" in str(row.get("status", ""))
    )
    fresh_pass = sum(1 for row in rows if row.get("status") == "PASS")
    # Headline "passed" is batch-green count: fresh PASS + cached PASS (resume skip).
    passed = fresh_pass + cached_pass
    failed = sum(1 for row in rows if row.get("status") == "FAIL")
    summary = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - started, 3),
        "total": len(rows),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "fresh_pass": fresh_pass,
        "cached_pass": cached_pass,
        "h3_mode": h3_usage.get("h3_mode"),
        "h3_usage": h3_usage,
        "still_usage": still_usage,
        "git_commit": observability.git_head_short(),
        "recorded_at": observability.iso_now(),
        "films": rows,
    }
    json_text = h3_submit.redact_secrets(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    artifact_io.atomic_write_text(out_dir / BATCH_REPORT_JSON, json_text)
    cost = h3_usage.get("estimated_cost_yuan", "N/A")
    still_cost = still_usage.get("estimated_cost_yuan", "N/A")
    lines = [
        f"# Batch report",
        "",
        f"- total: {summary['total']}",
        f"- passed: {summary['passed']} ({summary['fresh_pass']} fresh + {summary['cached_pass']} cached)",
        f"- failed: {summary['failed']}",
        f"- skipped: {summary['skipped']}",
        f"- elapsed_sec: {summary['elapsed_sec']}",
        f"- h3_mode: {h3_usage.get('h3_mode')}",
        f"- api_submit_count: {h3_usage.get('api_submit_count', 0)}",
        f"- transport_retry_count (429/5xx): {h3_usage.get('transport_retry_count', 0)}",
        f"- business_qc_retry_count: {h3_usage.get('business_qc_retry_count', 0)}",
        f"- total_generated_video_sec: {h3_usage.get('total_generated_video_sec', 0)}",
        f"- estimated_cost_yuan: {cost}",
        f"- still_calls: {still_usage.get('calls', 0)}",
        f"- still_failed_calls: {still_usage.get('failed_calls', 0)}",
        f"- still_estimated_cost_yuan: {still_cost}",
        f"- git_commit: {summary['git_commit']}",
        f"- recorded_at: {summary['recorded_at']}",
        "",
        "| film | status | generation | recorded_at | git | elapsed_sec | stage | root_cause | export | h3_best_effort |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for row in rows:
        best = row.get("h3_best_effort_shots") or []
        cause = row.get("root_cause") or row.get("reason") or ""
        lines.append(
            "| {film} | {status} | {generation} | {recorded_at} | {git} | {elapsed_sec} | {stage} | {reason} | {export} | {best} |".format(
                film=row.get("film", ""),
                status=row.get("status", ""),
                generation=row.get("result_generation") or "",
                recorded_at=row.get("recorded_at") or "",
                git=row.get("git_commit") or "",
                elapsed_sec=row.get("elapsed_sec", ""),
                stage=row.get("failure_stage") or row.get("failed_stage") or row.get("stage") or "",
                reason=str(cause).replace("|", "/").replace("\n", " ")[:240],
                export=row.get("export") or "",
                best=",".join(best) if best else "",
            )
        )
    lines.extend(["", "## Observations", "",
                   "| film | stage_timings | still_calls | first_pass | still_cost | h3_calls | h3_retries | h3_cost | vlm_calls | speech_tail |",
                   "| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | --- |"])
    for row in rows:
        if str(row.get("status") or "") == "pending":
            continue
        tail = row.get("speech_tail") if isinstance(row.get("speech_tail"), dict) else {}
        timings = row.get("stage_timings") if isinstance(row.get("stage_timings"), dict) else {}
        timing_text = ", ".join(f"{name}:{value}" for name, value in timings.items())
        tail_text = "trimmed={trimmed} min_pad={pad}".format(
            trimmed=tail.get("has_trimmed_tail"),
            pad=tail.get("min_tail_pad_sec"),
        )
        lines.append(
            "| {film} | {timings} | {still_calls} | {first_pass} | {still_cost} | {h3_calls} | {h3_retries} | {h3_cost} | {vlm} | {tail} |".format(
                film=row.get("film", ""),
                timings=timing_text.replace("|", "/"),
                still_calls=row.get("still_calls", ""),
                first_pass=row.get("still_first_pass_rate", ""),
                still_cost=row.get("still_estimated_cost_yuan", ""),
                h3_calls=row.get("h3_calls", ""),
                h3_retries=row.get("h3_retry_calls", ""),
                h3_cost=row.get("h3_estimated_cost_yuan", ""),
                vlm=row.get("vlm_calls", ""),
                tail=tail_text,
            )
        )
    if any(row.get("history") for row in rows):
        lines.extend(["", "## History", "",
                       "Prior resume/retry rows are listed under each film's `history`. "
                       "The table above is the latest result only.", ""])
        for row in rows:
            for item in row.get("history") or []:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    "- {film} prior {status} @ {when} {git} stage={stage} {reason}".format(
                        film=row.get("film", ""),
                        status=item.get("status") or "",
                        when=item.get("recorded_at") or "",
                        git=item.get("git_commit") or "",
                        stage=item.get("failure_stage") or "",
                        reason=str(item.get("root_cause") or item.get("reason") or "").replace("\n", " ")[:180],
                    )
                )
    md = h3_submit.redact_secrets("\n".join(lines) + "\n")

    artifact_io.atomic_write_text(out_dir / BATCH_REPORT_MD, md)
    return summary


def write_batch_manifest(out_dir: Path, films: list[Path], *, options: dict[str, Any]) -> dict[str, Any]:
    """Persist batch identity so ``--resume`` can continue without rebuilding the queue."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "films": [str(Path(f).resolve()) for f in films],
        "options": options,
    }
    artifact_io.atomic_write_json(out_dir / BATCH_MANIFEST, payload)
    return payload


def film_path_from_manifest_entry(entry: Any) -> Path:
    """Accept plain path strings or rich film dicts written by stress-batch scripts."""
    if isinstance(entry, dict):
        film = entry.get("film") or entry.get("path") or entry.get("dir")
        if not film:
            raise ValueError(f"night_batch --resume: film entry missing path: {entry!r}")
        return Path(str(film)).expanduser().resolve()
    if isinstance(entry, (str, os.PathLike)):
        return Path(entry).expanduser().resolve()
    raise ValueError(f"night_batch --resume: unsupported film entry type: {type(entry).__name__}")


def load_batch_manifest(batch_dir: Path) -> dict[str, Any]:
    path = Path(batch_dir).resolve() / BATCH_MANIFEST
    if not path.is_file():
        raise ValueError(f"night_batch --resume: missing {BATCH_MANIFEST} in {batch_dir}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"night_batch --resume: corrupt {BATCH_MANIFEST}: {exc}") from exc
    films = data.get("films")
    if not isinstance(films, list) or not films:
        raise ValueError(f"night_batch --resume: {BATCH_MANIFEST} has no films")
    return data


def load_prior_batch_rows(batch_dir: Path) -> dict[str, dict[str, Any]]:
    path = Path(batch_dir).resolve() / BATCH_REPORT_JSON
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    by_film: dict[str, dict[str, Any]] = {}
    for row in data.get("films") or []:
        if isinstance(row, dict) and row.get("film"):
            by_film[str(Path(row["film"]).resolve())] = dict(row)
    return by_film


def export_intact(film: Path, export: str | None = None) -> bool:
    """True when archived export path exists and passes video integrity."""
    candidates: list[Path] = []
    if export:
        candidates.append(Path(export))
    receipt = film / "qa" / "assemble-export.json"
    if receipt.is_file():
        try:
            value = read_export_path(receipt)
            if value:
                candidates.append(Path(value))
        except Exception:
            pass
    for rel in ("qa/captioned.mp4", "qa/strict-with-bgm.mp4"):
        candidates.append(film / rel)
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        try:
            artifact_io.validate_video_file(resolved)
            return True
        except Exception:
            continue
    return False


def last_fully_passed_stage(film: Path) -> int:
    """Return count of leading fully-passed stages in STAGE_ORDER (0–6).

    Used as ``resume_after`` for autorun (skip stages with index < resume_after).
    """
    film = Path(film).resolve()
    if not film_pipeline.film_pipeline(film).is_file():
        return 0
    try:
        state = film_pipeline.load(film)
    except Exception:
        return 0
    stages = state.get("stages") or {}
    passed = 0
    for name in film_pipeline.STAGE_ORDER:
        entry = stages.get(name) or {}
        if entry.get("status") != "pass":
            break
        passed += 1
    return passed


def classify_film_resume(
    film: Path,
    prior: dict[str, Any] | None,
    *,
    retry_failed: bool,
    assemble: bool,
) -> dict[str, Any]:
    """Decide skip / continue / retry for one film under ``--resume``."""
    film = Path(film).resolve()
    prior = prior or {}
    prior_status = str(prior.get("status") or "")
    export = prior.get("export")

    if prior_status == "PASS" or prior_status.startswith("SKIPPED (cached"):
        if export_intact(film, export if isinstance(export, str) else None):
            return {
                "action": "skip_pass",
                "status": SKIPPED_CACHED_PASS,
                "reason": "cached PASS",
                "export": export or prior.get("export"),
                "resume_after": None,
            }
        # Corrupt/missing export → treat as incomplete and continue.

    if prior_status == "FAIL" or prior_status.startswith("SKIPPED (prior"):
        if not retry_failed:
            return {
                "action": "skip_fail",
                "status": SKIPPED_PRIOR_FAIL,
                "reason": prior.get("reason") or "prior FAIL",
                "failure_stage": prior.get("failure_stage") or prior.get("stage"),
                "export": export,
                "resume_after": None,
            }
        # Retry FAIL from the next unfinished stage (keep intact Stage 1–4 when possible).
        passed = last_fully_passed_stage(film)
        resume_after = min(passed, 4)
        return {
            "action": "retry",
            "status": "pending",
            "reason": "retry-failed",
            "resume_after": resume_after,
        }

    # Mid-run / pending / unknown: resume from next unfinished stage.
    passed = last_fully_passed_stage(film)
    # Cap at stage-5 index for autorun resume_after (< through_stage).
    resume_after = min(passed, 4)
    if assemble and passed >= 5:
        # Stage 5 done but assemble incomplete — continue with assemble path.
        resume_after = 4
    return {
        "action": "continue",
        "status": "pending",
        "reason": f"resume after stage index {resume_after}",
        "resume_after": resume_after,
    }


def prepare_film_for_resume(film: Path, *, action: str) -> None:
    """Clear stale locks / leftover temps; optionally reset failed stage state."""
    film = Path(film).resolve()
    artifact_io.cleanup_leftover_tmps(film)
    lock = film / "qa" / ".autorun.lock"
    try:
        automation.clear_stale_run_lock(lock)
    except Exception:
        pass
    # Drop abandoned lock file when pid marker is gone.
    pid = Path(str(lock) + ".pid")
    if lock.exists() and not pid.is_file():
        try:
            lock.unlink(missing_ok=True)
        except OSError:
            pass
    if action == "retry" and film_pipeline.film_pipeline(film).is_file():
        try:
            state = film_pipeline.load(film)
        except Exception:
            return
        stages = state.get("stages") or {}
        for name, entry in stages.items():
            if isinstance(entry, dict) and entry.get("status") == "fail":
                entry["status"] = "pending"
                entry.pop("note", None)
        for name in film_pipeline.STAGE_ORDER:
            entry = stages.get(name) or {}
            if entry.get("status") != "pass":
                state["current"] = name
                break
        try:
            film_pipeline.save(film, state)
        except Exception:
            pass
        # Clear inflight markers on FAIL shots so retry can resubmit cleanly when reclaim fails.
        tasks = film / "tasks"
        if tasks.is_dir():
            for taskf in tasks.glob("*.task.json"):
                try:
                    task = json.loads(taskf.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    continue
                if task.get("acceptance") == "FAIL" or task.get("state") in h3_submit.FAILURE_STATES:
                    task.pop("inflight_job_id", None)
                    try:
                        artifact_io.atomic_write_json(taskf, task)
                    except Exception:
                        pass


def _best_effort_shots(film: Path) -> list[str]:
    path = film / "qa" / "AUTORUN.json"
    if not path.is_file():
        return []
    try:
        shots = json.loads(path.read_text(encoding="utf-8")).get("shots") or {}
    except (OSError, ValueError, TypeError):
        return []
    found: list[str] = []
    for sid, record in shots.items():
        if not isinstance(record, dict):
            continue
        if record.get("audio_source") == "h3_best_effort" or record.get("mild_asr_accepted"):
            found.append(str(sid))
    return sorted(found)


def _blank_row(film: Path) -> dict[str, Any]:
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    return {
        "film": str(film),
        "status": "FAIL",
        "elapsed_sec": 0.0,
        "failure_stage": None,
        "reason": None,
        "export": None,
        "verdict": None,
        "h3_best_effort_shots": [],
        "stage": None,
        "h3_mode": runtime_opts.h3_mode(),
        "h3_usage": None,
        "still_usage": None,
    }


def _fill_row_from_result(row: dict[str, Any], film: Path, result: dict[str, Any] | None,
                          *, fallback_stage: str | None = None) -> None:
    result = result or {}
    row["verdict"] = result.get("verdict")
    row["status"] = "PASS" if result.get("verdict") == "PASS" else "FAIL"
    row["failure_stage"] = result.get("failure_stage") or result.get("stage") or fallback_stage
    row["failed_stage"] = row["failure_stage"]
    row["stage"] = row["failure_stage"]
    row["reason"] = result.get("stop_reason") or result.get("reason")
    row["root_cause"] = result.get("root_cause") or row["reason"]
    if result.get("attempt_trace"):
        row["attempt_trace"] = result.get("attempt_trace")
    if result.get("failure_detail"):
        row["failure_detail"] = result.get("failure_detail")
    if result.get("failure_type"):
        row["failure_type"] = result.get("failure_type")
    if result.get("diagnostics_path"):
        row["diagnostics_path"] = result.get("diagnostics_path")
    row["export"] = (result.get("export")
                     or (result.get("assemble") or {}).get("export")
                     or (result.get("stages") or {}).get("6_assemble", {}).get("export"))
    export_receipt = film / "qa" / "assemble-export.json"
    if not row["export"] and export_receipt.is_file():
        try:
            row["export"] = read_export_path(export_receipt)
        except Exception:
            pass
    row["h3_best_effort_shots"] = _best_effort_shots(film)
    if row["h3_best_effort_shots"]:
        note = "audio_source=h3_best_effort:" + ",".join(row["h3_best_effort_shots"])
        row["reason"] = f"{row['reason']}; {note}" if row.get("reason") else note
    usage = result.get("h3_usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        stages = (result.get("stages") or {}) if isinstance(result, dict) else {}
        usage = (stages.get("5_h3") or {}).get("h3_usage") if isinstance(stages, dict) else None
    if not isinstance(usage, dict):
        try:
            collected = h3_submit.collect_film_usage(film)
            if int(collected.get("api_submit_count") or 0) or collected.get("total_generated_video_sec"):
                usage = collected
        except Exception:
            usage = None
    if isinstance(usage, dict):
        row["h3_usage"] = json.loads(h3_submit.redact_secrets(json.dumps(usage, ensure_ascii=False)))
        row["h3_mode"] = usage.get("h3_mode") or row.get("h3_mode")
    # else: keep any Stage 5 usage already stamped on the row
    still = result.get("still_usage") if isinstance(result, dict) else None
    if not isinstance(still, dict):
        stages = (result.get("stages") or {}) if isinstance(result, dict) else {}
        still = (stages.get("4_stills") or {}).get("still_usage") if isinstance(stages, dict) else None
    if not isinstance(still, dict):
        try:
            from . import still_usage as still_usage_mod
        except ImportError:
            import still_usage as still_usage_mod  # type: ignore
        try:
            loaded = still_usage_mod.load_film_usage(film)
            if int(loaded.get("calls") or 0) or int(loaded.get("failed_calls") or 0):
                still = loaded
        except Exception:
            still = None
    if isinstance(still, dict):
        row["still_usage"] = still


def _autorun_kwargs(
    *,
    product_kit: Path | None,
    provider: str,
    seed: int,
    closeness: str | None,
    allow_action_swap: bool,
    presenter_template: Path | None,
    master_voice_bank: Path | None,
    export_dir: Path | None,
    enable_tts_fallback: bool,
    require_tts: bool,
    on_stage_cmd: str | None,
    stills_concurrency: int | None,
    h3_concurrency: int | None,
) -> dict[str, Any]:
    return {
        "product_kit": product_kit,
        "provider": provider,
        "seed": seed,
        "closeness": closeness,
        "allow_action_swap": allow_action_swap,
        "presenter_template": presenter_template,
        "master_voice_bank": master_voice_bank,
        "export_dir": export_dir,
        "enable_tts_fallback": enable_tts_fallback,
        "require_tts": require_tts,
        "on_stage_cmd": on_stage_cmd,
        "stills_concurrency": stills_concurrency,
        "h3_concurrency": h3_concurrency,
    }


def batch_autorun(
    films: Iterable[Path],
    *,
    product_kit: Path | None = None,
    provider: str = "auto",
    seed: int = 83,
    assemble: bool = True,
    through_stage: int = 5,
    closeness: str | None = None,
    allow_action_swap: bool = False,
    presenter_template: Path | None = None,
    master_voice_bank: Path | None = None,
    export_dir: Path | None = None,
    report_dir: Path | None = None,
    enable_tts_fallback: bool = False,
    require_tts: bool = False,
    on_stage_cmd: str | None = None,
    stills_concurrency: int | None = None,
    h3_concurrency: int | None = None,
    overlap_stages: bool = True,
    h3_endpoints: str | list[str] | None = None,
    h3_mode: str | None = None,
    h3_batch_slots: int | None = None,
    resume: Path | str | None = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Run autorun across films; optionally overlap Stage 1–4 prefetch / Stage 5 / Stage 6.

    ``resume`` points at an existing batch directory (with BATCH_MANIFEST.json). It continues
    from interrupt points without wiping or rebuilding the batch. ``retry_failed`` (with resume)
    re-runs films previously marked FAIL.
    """
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    profile = runtime_opts.apply_h3_mode_profile(
        h3_mode,
        h3_concurrency_cli=h3_concurrency,
        h3_batch_slots_cli=h3_batch_slots,
    )
    h3_submit.configure_h3_mode(
        profile["h3_mode"],
        h3_endpoints=h3_endpoints,
        fail_fast=True,
    )
    resolved_concurrency = profile["h3_concurrency"]
    resolved_slots = profile["h3_batch_slots"]

    resume_dir: Path | None = Path(resume).expanduser().resolve() if resume else None
    prior_rows: dict[str, dict[str, Any]] = {}
    film_plans: list[dict[str, Any]] | None = None
    if resume_dir is not None:
        if not resume_dir.is_dir():
            raise ValueError(f"night_batch --resume: not a directory: {resume_dir}")
        # Never wipe/rebuild: clean leftover temps only, keep manifest + reports.
        artifact_io.cleanup_leftover_tmps(resume_dir)
        manifest = load_batch_manifest(resume_dir)
        prior_rows = load_prior_batch_rows(resume_dir)
        queue = [film_path_from_manifest_entry(p) for p in manifest["films"]]
        # Prefer options captured at original batch start when CLI left them default-ish.
        saved = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
        if closeness is None and saved.get("closeness") is not None:
            closeness = saved.get("closeness")
        report_dir = resume_dir
        film_plans = []
        for film in queue:
            plan = classify_film_resume(
                film, prior_rows.get(str(film)), retry_failed=retry_failed, assemble=assemble,
            )
            prepare_film_for_resume(film, action=plan["action"])
            film_plans.append(plan)
    else:
        queue = discover_films(films)
    if not queue:
        raise ValueError("night_batch: no runnable film directories found")

    report_root = Path(report_dir) if report_dir is not None else (
        resume_dir if resume_dir is not None else Path(queue[0]).resolve().parent
    )
    write_batch_manifest(
        report_root,
        queue,
        options={
            "assemble": assemble,
            "through_stage": through_stage,
            "overlap_stages": overlap_stages,
            "h3_mode": profile["h3_mode"],
            "h3_concurrency": resolved_concurrency,
            "h3_batch_slots": resolved_slots,
            "closeness": closeness,
            "seed": seed,
            "provider": provider,
            "retry_failed": bool(retry_failed),
            "resume": bool(resume_dir),
        },
    )

    common = _autorun_kwargs(
        product_kit=product_kit,
        provider=provider,
        seed=seed,
        closeness=closeness,
        allow_action_swap=allow_action_swap,
        presenter_template=presenter_template,
        master_voice_bank=master_voice_bank,
        export_dir=export_dir,
        enable_tts_fallback=enable_tts_fallback,
        require_tts=require_tts,
        on_stage_cmd=on_stage_cmd,
        stills_concurrency=stills_concurrency,
        h3_concurrency=resolved_concurrency,
    )
    # Overlap needs Stage 5 + optional Stage 6; otherwise keep the classic serial path.
    if not overlap_stages or through_stage < 5:
        return _batch_serial(
            queue,
            assemble=assemble,
            through_stage=through_stage,
            report_dir=report_root,
            film_plans=film_plans,
            prior_rows=prior_rows,
            **common,
        )
    return _batch_overlap(
        queue,
        assemble=assemble,
        report_dir=report_root,
        h3_batch_slots=resolved_slots,
        film_plans=film_plans,
        prior_rows=prior_rows,
        **common,
    )


def _apply_skip_plan(row: dict[str, Any], plan: dict[str, Any]) -> None:
    row["status"] = plan.get("status") or SKIPPED_CACHED_PASS
    row["verdict"] = "SKIPPED"
    row["reason"] = plan.get("reason") or row.get("reason")
    row["failure_stage"] = plan.get("failure_stage")
    row["stage"] = plan.get("failure_stage") or "skipped"
    if plan.get("export"):
        row["export"] = plan["export"]
    row["elapsed_sec"] = 0.0


def _remember_prior(row: dict[str, Any], prior_rows: dict[str, dict[str, Any]] | None) -> None:
    if not prior_rows or row.get("history"):
        return
    try:
        from . import observability
    except ImportError:
        import observability  # type: ignore
    film = str(Path(row["film"]).resolve()) if row.get("film") else ""
    prior = prior_rows.get(film)
    if prior:
        row["history"] = observability.prior_history(prior)


def _batch_serial(
    queue: list[Path],
    *,
    assemble: bool,
    through_stage: int,
    report_dir: Path | None,
    film_plans: list[dict[str, Any]] | None = None,
    prior_rows: dict[str, dict[str, Any]] | None = None,
    **common: Any,
) -> dict[str, Any]:
    """Original whole-film serial queue (also used by --no-overlap-stages)."""
    started = time.time()
    rows: list[dict[str, Any]] = []
    report_root = Path(report_dir) if report_dir is not None else Path(queue[0]).resolve().parent
    try:
        from . import progress as _progress
    except ImportError:
        import progress as _progress  # type: ignore
    batch_progress = _progress.BatchProgressReporter(
        report_root, queue, on_stage_cmd=common.get("on_stage_cmd"),
    )
    report_lock = threading.Lock()
    for index, film in enumerate(queue):
        film = Path(film).resolve()
        t0 = time.time()
        row = _blank_row(film)
        _remember_prior(row, prior_rows)
        plan = (film_plans[index] if film_plans and index < len(film_plans) else None) or {}
        action = plan.get("action")
        if action in {"skip_pass", "skip_fail"}:
            _apply_skip_plan(row, plan)
            try:
                batch_progress.film_start(index, film, role="SKIPPED")
                batch_progress.film_done(
                    index, film, status=row["status"], elapsed_s=0.0,
                    detail=row.get("reason") or "",
                )
            except Exception:
                pass
            rows.append(row)
            with report_lock:
                _write_reports(report_root, rows + [
                    {**_blank_row(Path(f).resolve()), "status": "pending"}
                    for f in queue[len(rows):]
                ], started=started)
            continue
        film_progress = batch_progress.film_start(index, film, role="RUNNING")
        resume_after = int(plan.get("resume_after") or 0)
        if resume_after >= through_stage:
            resume_after = max(0, through_stage - 1)
        try:
            source = _default_source(film)
            result = automation.autorun(
                film,
                source=source,
                assemble=assemble,
                through_stage=through_stage,
                resume_after=resume_after,
                progress_reporter=film_progress,
                **common,
            )
            _fill_row_from_result(row, film, result)
        except Exception as exc:
            row["status"] = "FAIL"
            row["reason"] = str(exc)
            row["root_cause"] = str(exc)
            row["failure_stage"] = row["failure_stage"] or "autorun"
            row["stage"] = row["failure_stage"]
        row["elapsed_sec"] = round(time.time() - t0, 3)
        try:
            batch_progress.film_done(
                index,
                film,
                status=row["status"],
                elapsed_s=row["elapsed_sec"],
                detail=row.get("failure_stage") or row.get("reason") or "",
            )
        except Exception:
            pass
        rows.append(row)
        with report_lock:
            _write_reports(report_root, rows + [
                {**_blank_row(Path(f).resolve()), "status": "pending"}
                for f in queue[len(rows):]
            ], started=started)
    return _write_reports(report_root, rows, started=started)


def _batch_overlap(
    queue: list[Path],
    *,
    assemble: bool,
    report_dir: Path | None,
    h3_batch_slots: int = 1,
    film_plans: list[dict[str, Any]] | None = None,
    prior_rows: dict[str, dict[str, Any]] | None = None,
    **common: Any,
) -> dict[str, Any]:
    """Producer-consumer overlap: prefetch 1–4 | Stage 5 (up to h3_batch_slots) | async Stage 6.

    Local default keeps slots=1 (exclusive Stage 5). Online profile defaults to 2 so two
    films can generate while others prefetch or export.
    """
    started = time.time()
    report_root = Path(report_dir) if report_dir is not None else Path(queue[0]).resolve().parent
    try:
        from . import progress as _progress
    except ImportError:
        import progress as _progress  # type: ignore
    batch_progress = _progress.BatchProgressReporter(
        report_root, queue, on_stage_cmd=common.get("on_stage_cmd"),
    )
    rows: list[dict[str, Any]] = [_blank_row(Path(film).resolve()) for film in queue]
    for row in rows:
        row["status"] = "pending"
        _remember_prior(row, prior_rows)

    plans = list(film_plans or [{} for _ in queue])
    while len(plans) < len(queue):
        plans.append({})
    rows_lock = threading.Lock()
    slots = max(1, int(h3_batch_slots or 1))
    h3_slot = threading.Semaphore(slots)

    def publish_reports() -> None:
        with rows_lock:
            snapshot = [dict(row) for row in rows]
        _write_reports(report_root, snapshot, started=started)

    # Apply cached PASS / prior FAIL skips before scheduling work.
    for index, plan in enumerate(plans):
        if plan.get("action") in {"skip_pass", "skip_fail"}:
            with rows_lock:
                _apply_skip_plan(rows[index], plan)
            try:
                film = Path(queue[index]).resolve()
                batch_progress.film_start(index, film, role="SKIPPED")
                batch_progress.film_done(
                    index, film, status=rows[index]["status"], elapsed_s=0.0,
                    detail=rows[index].get("reason") or "",
                )
            except Exception:
                pass
    publish_reports()

    def run_prefetch(index: int, film: Path) -> dict[str, Any]:
        film = Path(film).resolve()
        plan = plans[index] if index < len(plans) else {}
        action = plan.get("action")
        if action in {"skip_pass", "skip_fail"}:
            return {"verdict": "SKIPPED", "skip": True}
        resume_after = int(plan.get("resume_after") or 0)
        # Stages 1–4 already green → skip prefetch; H3 path will continue mid-Stage 5.
        if resume_after >= 4:
            batch_progress.film_start(index, film, role="READY")
            batch_progress.set_film_role(index, "READY", stage="5_h3",
                                        detail="resume · stages 1–4 cached")
            return {"verdict": "PASS", "skipped_prefetch": True, "resume_after": resume_after}
        reporter = batch_progress.film_start(index, film, role="PREFETCH")
        batch_progress.set_film_role(index, "PREFETCH", stage="1_read_source",
                                     detail="Stage 1–4 prefetching")
        t0 = time.time()
        try:
            result = automation.autorun(
                film,
                source=_default_source(film),
                assemble=False,
                through_stage=4,
                resume_after=min(resume_after, 3),
                progress_reporter=reporter,
                **common,
            )
        except Exception as exc:
            result = {
                "verdict": "FAIL",
                "failure_stage": "prefetch",
                "stop_reason": str(exc),
                "reason": str(exc),
            }
        elapsed = round(time.time() - t0, 3)
        if result.get("verdict") != "PASS":
            with rows_lock:
                rows[index].update({
                    "status": "FAIL",
                    "verdict": "FAIL",
                    "failure_stage": result.get("failure_stage") or result.get("stage") or "4_stills",
                    "stage": result.get("failure_stage") or result.get("stage") or "4_stills",
                    "reason": result.get("stop_reason") or result.get("reason"),
                    "root_cause": result.get("root_cause") or result.get("stop_reason") or result.get("reason"),
                    "attempt_trace": result.get("attempt_trace"),
                    "elapsed_sec": elapsed,
                })
            try:
                batch_progress.film_done(
                    index, film, status="FAIL", elapsed_s=elapsed,
                    detail=rows[index].get("failure_stage") or rows[index].get("reason") or "",
                )
            except Exception:
                pass
            publish_reports()
        else:
            batch_progress.set_film_role(index, "READY", stage="5_h3",
                                        detail="prefetch done · waiting H3 slot")
        return result

    def run_h3(index: int, film: Path) -> dict[str, Any]:
        film = Path(film).resolve()
        reporter = batch_progress.attach_reporter(index, film, role="H3")
        batch_progress.set_film_role(index, "H3", stage="5_h3", detail="Stage 5 H3")
        plan = plans[index] if index < len(plans) else {}
        resume_after = int(plan.get("resume_after") or 4)
        resume_after = min(max(resume_after, 4), 4) if resume_after >= 4 else 4
        try:
            return automation.autorun(
                film,
                source=_default_source(film),
                assemble=False,
                through_stage=5,
                resume_after=resume_after,
                progress_reporter=reporter,
                **common,
            )
        except Exception as exc:
            return {
                "verdict": "FAIL",
                "failure_stage": "5_h3",
                "stop_reason": str(exc),
                "reason": str(exc),
            }

    def run_export(index: int, film: Path, t0: float) -> None:
        film = Path(film).resolve()
        reporter = batch_progress.attach_reporter(index, film, role="EXPORT")
        batch_progress.set_film_role(index, "EXPORT", stage="6_assemble",
                                     detail="Stage 6 exporting")
        try:
            result = automation.autorun(
                film,
                source=_default_source(film),
                assemble=True,
                through_stage=5,
                resume_after=4,
                progress_reporter=reporter,
                **common,
            )
        except Exception as exc:
            result = {
                "verdict": "FAIL",
                "failure_stage": "6_assemble",
                "stop_reason": str(exc),
                "reason": str(exc),
            }
        elapsed = round(time.time() - t0, 3)
        with rows_lock:
            _fill_row_from_result(rows[index], film, result, fallback_stage="6_assemble")
            rows[index]["elapsed_sec"] = elapsed
            status = rows[index]["status"]
            detail = rows[index].get("failure_stage") or rows[index].get("reason") or ""
        try:
            batch_progress.film_done(index, film, status=status, elapsed_s=elapsed, detail=detail)
        except Exception:
            pass
        publish_reports()

    prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nb-prefetch")
    h3_pool = ThreadPoolExecutor(max_workers=slots, thread_name_prefix="nb-h3")
    export_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nb-export")
    export_futures: list[Future] = []
    export_futures_lock = threading.Lock()
    h3_futures: list[Future] = []

    def _queue_export(index: int, film: Path, t0: float) -> None:
        fut = export_pool.submit(run_export, index, film, t0)
        with export_futures_lock:
            export_futures.append(fut)

    def run_h3_then_export_safe(index: int, film: Path, t0: float) -> None:
        with h3_slot:
            h3_result = run_h3(index, film)
        # Always capture Stage 5 usage onto the row before optional Stage 6 overwrites status.
        with rows_lock:
            _fill_row_from_result(rows[index], film, h3_result, fallback_stage="5_h3")
        if h3_result.get("verdict") != "PASS":
            elapsed = round(time.time() - t0, 3)
            with rows_lock:
                rows[index]["elapsed_sec"] = elapsed
                status = rows[index]["status"]
                detail = rows[index].get("failure_stage") or rows[index].get("reason") or ""
            try:
                batch_progress.film_done(index, film, status=status, elapsed_s=elapsed, detail=detail)
            except Exception:
                pass
            publish_reports()
            return
        if assemble:
            _queue_export(index, film, t0)
            return
        elapsed = round(time.time() - t0, 3)
        with rows_lock:
            rows[index]["elapsed_sec"] = elapsed
            status = rows[index]["status"]
            detail = rows[index].get("failure_stage") or rows[index].get("reason") or ""
        try:
            batch_progress.film_done(index, film, status=status, elapsed_s=elapsed, detail=detail)
        except Exception:
            pass
        publish_reports()

    try:
        next_prefetch: Future | None = prefetch_pool.submit(run_prefetch, 0, queue[0])
        for index, film in enumerate(queue):
            film = Path(film).resolve()
            t0 = time.time()
            assert next_prefetch is not None
            prefetch_result = next_prefetch.result()
            # Kick next film's Stage 1–4 while this film takes an H3 slot.
            if index + 1 < len(queue):
                next_prefetch = prefetch_pool.submit(run_prefetch, index + 1, queue[index + 1])
            else:
                next_prefetch = None

            if prefetch_result.get("skip"):
                continue
            if prefetch_result.get("verdict") != "PASS":
                # Prefetch FAIL already recorded; do not touch the live H3 film.
                continue

            # Submit Stage 5 onto the slot pool so up to `slots` films run concurrently.
            h3_futures.append(h3_pool.submit(run_h3_then_export_safe, index, film, t0))

        for fut in h3_futures:
            fut.result()
        with export_futures_lock:
            pending_exports = list(export_futures)
        for fut in pending_exports:
            fut.result()
    finally:
        prefetch_pool.shutdown(wait=True, cancel_futures=False)
        h3_pool.shutdown(wait=True, cancel_futures=False)
        export_pool.shutdown(wait=True, cancel_futures=False)

    with rows_lock:
        final_rows = [dict(row) for row in rows]
    return _write_reports(report_root, final_rows, started=started)


def read_export_path(receipt: Path) -> str | None:
    data = json.loads(Path(receipt).read_text())
    value = data.get("export")
    return str(value) if value else None


# Alias used by CLI docs / operators.
night_batch = batch_autorun
