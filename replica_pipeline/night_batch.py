"""Multi-film overnight autorun queue with optional Stage 1–4 / 5 / 6 overlap."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

try:
    from . import automation
    from . import h3_submit
except ImportError:
    import automation
    import h3_submit


SOURCE_CANDIDATES = ("source-excerpt.mp4", "source.mp4", "qa/source.mp4")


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


def _write_reports(out_dir: Path, rows: list[dict[str, Any]], *, started: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h3_usage = _rollup_h3_usage(rows)
    summary = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - started, 3),
        "total": len(rows),
        "passed": sum(1 for row in rows if row.get("status") == "PASS"),
        "failed": sum(1 for row in rows if row.get("status") == "FAIL"),
        "h3_mode": h3_usage.get("h3_mode"),
        "h3_usage": h3_usage,
        "films": rows,
    }
    json_text = h3_submit.redact_secrets(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "BATCH_REPORT.json").write_text(json_text, encoding="utf-8")
    cost = h3_usage.get("estimated_cost_yuan", "N/A")
    lines = [
        f"# Batch report",
        "",
        f"- total: {summary['total']}",
        f"- passed: {summary['passed']}",
        f"- failed: {summary['failed']}",
        f"- elapsed_sec: {summary['elapsed_sec']}",
        f"- h3_mode: {h3_usage.get('h3_mode')}",
        f"- api_submit_count: {h3_usage.get('api_submit_count', 0)}",
        f"- transport_retry_count (429/5xx): {h3_usage.get('transport_retry_count', 0)}",
        f"- business_qc_retry_count: {h3_usage.get('business_qc_retry_count', 0)}",
        f"- total_generated_video_sec: {h3_usage.get('total_generated_video_sec', 0)}",
        f"- estimated_cost_yuan: {cost}",
        "",
        "| film | status | elapsed_sec | stage | reason | export | h3_best_effort |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for row in rows:
        best = row.get("h3_best_effort_shots") or []
        lines.append(
            "| {film} | {status} | {elapsed_sec} | {stage} | {reason} | {export} | {best} |".format(
                film=row.get("film", ""),
                status=row.get("status", ""),
                elapsed_sec=row.get("elapsed_sec", ""),
                stage=row.get("failure_stage") or row.get("stage") or "",
                reason=(row.get("reason") or "").replace("|", "/"),
                export=row.get("export") or "",
                best=",".join(best) if best else "",
            )
        )
    md = h3_submit.redact_secrets("\n".join(lines) + "\n")
    (out_dir / "BATCH_REPORT.md").write_text(md, encoding="utf-8")
    return summary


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
    }


def _fill_row_from_result(row: dict[str, Any], film: Path, result: dict[str, Any] | None,
                          *, fallback_stage: str | None = None) -> None:
    result = result or {}
    row["verdict"] = result.get("verdict")
    row["status"] = "PASS" if result.get("verdict") == "PASS" else "FAIL"
    row["failure_stage"] = result.get("failure_stage") or result.get("stage") or fallback_stage
    row["stage"] = row["failure_stage"]
    row["reason"] = result.get("stop_reason") or result.get("reason")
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
) -> dict[str, Any]:
    """Run autorun across films; optionally overlap Stage 1–4 prefetch / Stage 5 / Stage 6."""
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
    queue = discover_films(films)
    if not queue:
        raise ValueError("night_batch: no runnable film directories found")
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
            report_dir=report_dir,
            **common,
        )
    return _batch_overlap(
        queue,
        assemble=assemble,
        report_dir=report_dir,
        h3_batch_slots=resolved_slots,
        **common,
    )


def _batch_serial(
    queue: list[Path],
    *,
    assemble: bool,
    through_stage: int,
    report_dir: Path | None,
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
        film_progress = batch_progress.film_start(index, film, role="RUNNING")
        try:
            source = _default_source(film)
            result = automation.autorun(
                film,
                source=source,
                assemble=assemble,
                through_stage=through_stage,
                progress_reporter=film_progress,
                **common,
            )
            _fill_row_from_result(row, film, result)
        except Exception as exc:
            row["status"] = "FAIL"
            row["reason"] = str(exc)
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
    rows_lock = threading.Lock()
    slots = max(1, int(h3_batch_slots or 1))
    h3_slot = threading.Semaphore(slots)

    def publish_reports() -> None:
        with rows_lock:
            snapshot = [dict(row) for row in rows]
        _write_reports(report_root, snapshot, started=started)

    def run_prefetch(index: int, film: Path) -> dict[str, Any]:
        film = Path(film).resolve()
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
                resume_after=0,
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
        try:
            return automation.autorun(
                film,
                source=_default_source(film),
                assemble=False,
                through_stage=5,
                resume_after=4,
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
