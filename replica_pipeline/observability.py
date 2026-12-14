"""Failure traces, external-tool field notes, and FAIL diagnostics snapshots.

No network calls. Git metadata is a local ``rev-parse`` only.
"""
from __future__ import annotations

import json
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from . import artifact_io
except ImportError:
    import artifact_io  # type: ignore

STDERR_TAIL = artifact_io.STDERR_TAIL
MEDIA_SUFFIXES = {
    ".mp4", ".mov", ".m4v", ".webm", ".mkv", ".wav", ".mp3", ".m4a", ".aac",
    ".jpg", ".jpeg", ".png", ".webp",
}
TOOL_NAMES = ("ffmpeg", "ffprobe", "demucs", "whisperx", "codex")
_failure_lock = threading.Lock()
_recent_failures: list[dict[str, Any]] = []
_git_lock = threading.Lock()
_git_cache: str | None = None


class ExternalToolError(subprocess.CalledProcessError):
    """Non-zero ffmpeg/ffprobe/demucs/whisperx/codex exit with a field note."""

    def __init__(self, cmd, returncode: int, stderr: str, media: list[dict]):
        tail = str(stderr or "")[-STDERR_TAIL:]
        super().__init__(returncode, cmd, stderr=tail)
        self.stderr_tail = tail
        self.media = media
        self.cmd = [str(part) for part in cmd]

    def __str__(self) -> str:
        return (
            f"external tool failed rc={self.returncode} cmd={self.cmd} "
            f"media={self.media} stderr={self.stderr_tail}"
        )


def tool_name(argv: list[str]) -> str:
    names = [Path(part).name for part in argv]
    for known in TOOL_NAMES:
        if known in names:
            return known
    return names[0] if names else ""


def _looks_like_media(text: str) -> bool:
    if not text or text.startswith("-"):
        return False
    return Path(text).suffix.lower() in MEDIA_SUFFIXES


def input_media_args(cmd: list[str]) -> list[str]:
    """Input media paths a tool will read. Output destinations are left alone."""
    argv = [str(part) for part in cmd]
    tool = tool_name(argv)
    inputs: list[str] = []
    if tool == "ffprobe":
        for part in reversed(argv[1:]):
            if _looks_like_media(part):
                inputs.append(part)
                break
    elif tool in {"ffmpeg", "whisperx", "codex"}:
        index = 1
        while index < len(argv):
            if argv[index] == "-i" and index + 1 < len(argv):
                candidate = argv[index + 1]
                if _looks_like_media(candidate):
                    inputs.append(candidate)
                index += 2
                continue
            index += 1
        if tool == "whisperx":
            for part in reversed(argv[1:]):
                if _looks_like_media(part):
                    inputs.append(part)
                    break
    elif tool == "demucs":
        for part in reversed(argv[1:]):
            if _looks_like_media(part):
                inputs.append(part)
                break
    else:
        inputs.extend(part for part in argv[1:] if _looks_like_media(part))
    seen: set[str] = set()
    ordered: list[str] = []
    for item in inputs:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def record_tool_failure(cmd, returncode: int, stderr, media_paths) -> dict[str, Any]:
    """Keep cmd, media existence/size, and the last 500 stderr characters."""
    paths = list(media_paths or input_media_args([str(part) for part in cmd]))
    media = [artifact_io.media_facts(Path(path)) for path in paths]
    entry = {
        "cmd": [str(part) for part in cmd],
        "returncode": int(returncode),
        "stderr_tail": str(stderr or "")[-STDERR_TAIL:],
        "media": media,
    }
    with _failure_lock:
        _recent_failures.append(entry)
        del _recent_failures[:-30]
    return entry


def recent_tool_failures() -> list[dict[str, Any]]:
    with _failure_lock:
        return list(_recent_failures)


def run_external(cmd: list[str], *, timeout: float | None = None, input=None, text: bool = True,
                 check: bool = True, extra_media: list | None = None):
    """Run ffmpeg/ffprobe/demucs/whisperx/codex. Missing or empty inputs raise MediaArtifactError."""
    argv = [str(part) for part in cmd]
    media_inputs = input_media_args(argv)
    if extra_media:
        media_inputs.extend(str(path) for path in extra_media)
    for path in media_inputs:
        artifact_io.require_media(path, cmd=argv)
    try:
        result = subprocess.run(
            argv,
            input=input,
            text=text,
            timeout=timeout,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        record_tool_failure(argv, 124, exc.stderr or exc.stdout or "timeout", media_inputs)
        raise
    if result.returncode and check:
        stderr = result.stderr if isinstance(result.stderr, str) else (
            (result.stderr or b"").decode("utf-8", "replace") if result.stderr else ""
        )
        record_tool_failure(argv, result.returncode, stderr, media_inputs)
        raise ExternalToolError(argv, result.returncode, stderr, [artifact_io.media_facts(Path(p)) for p in media_inputs])
    return result


def note_checked_call(cmd, completed, media_paths) -> None:
    """Record a non-zero exit from an existing ``subprocess.run(..., check=True)`` site."""
    returncode = getattr(completed, "returncode", None)
    if not returncode:
        return
    stderr = getattr(completed, "stderr", None) or getattr(completed, "stdout", None) or ""
    record_tool_failure(cmd, int(returncode), stderr, media_paths)


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_head_short(start: Path | None = None) -> str:
    global _git_cache
    with _git_lock:
        if _git_cache:
            return _git_cache
        root = Path(start) if start else Path(__file__).resolve().parents[1]
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            out = "unknown"
        _git_cache = out or "unknown"
        return _git_cache


def _text_diff(planned, heard) -> str:
    if planned in (None, "") and heard in (None, ""):
        return ""
    if planned == heard:
        return ""
    return f"planned={planned!r} heard={heard!r}"


def summarize_attempt(item: dict, index: int) -> dict[str, Any]:
    asr = item.get("asr_verdict") if isinstance(item.get("asr_verdict"), dict) else {}
    speech = item.get("speech_failure") if isinstance(item.get("speech_failure"), dict) else {}
    meaning = item.get("meaning") if isinstance(item.get("meaning"), dict) else {}
    planned = (
        asr.get("planned") or speech.get("expected") or speech.get("planned")
        or meaning.get("expected_spoken") or item.get("planned")
    )
    heard = (
        asr.get("heard") or speech.get("heard") or speech.get("recognized")
        or meaning.get("recognized") or item.get("heard")
    )
    coverage = asr.get("coverage", speech.get("coverage", meaning.get("coverage", item.get("coverage"))))
    cer = asr.get("cer", speech.get("cer", meaning.get("cer", item.get("cer"))))
    diff = asr.get("diff") or _text_diff(planned, heard)
    visual = item.get("visual_verdict") if isinstance(item.get("visual_verdict"), dict) else {}
    checks = list(visual.get("blocking_checks") or item.get("blocking_checks") or [])
    if not checks:
        issues = item.get("blocking_issues") or visual.get("blocking_issues") or []
        checks = [issue.get("check") for issue in issues if isinstance(issue, dict) and issue.get("check")]
    if not checks:
        skip = {
            "asr_meaning", "audio", "tool_error", "gate_error",
            "infra_poll_timeout", "submit_missing_task_id",
        }
        checks = [name for name in (item.get("failure_categories") or []) if name not in skip]
    return {
        "attempt_idx": item.get("attempt_idx") if item.get("attempt_idx") is not None else (
            (item.get("attempt") + 1) if isinstance(item.get("attempt"), int) else index
        ),
        "task_id": item.get("task_id"),
        "endpoint": item.get("endpoint") or item.get("h3_endpoint"),
        "h3_state": item.get("h3_state") or item.get("state"),
        "http_code": item.get("http_code") if item.get("http_code") is not None else item.get("http_status"),
        "asr_verdict": {
            "planned": planned,
            "heard": heard,
            "coverage": coverage,
            "cer": cer,
            "diff": diff,
        },
        "visual_verdict": {
            "blocking_checks": checks,
            "verdict": visual.get("verdict") or item.get("visual_status"),
        },
        "issues": item.get("issues") or [],
        "failure_categories": list(item.get("failure_categories") or []),
    }


def summarize_attempts(attempts) -> list[dict[str, Any]]:
    rows = []
    for index, item in enumerate(attempts or [], 1):
        if isinstance(item, dict):
            rows.append(summarize_attempt(item, index))
    return rows


def format_attempt_trace(attempts: list[dict]) -> str:
    lines = []
    for item in attempts:
        asr = item.get("asr_verdict") or {}
        visual = item.get("visual_verdict") or {}
        lines.append(
            "attempt {idx}: task_id={task_id} endpoint={endpoint} http={http} state={state} "
            "asr planned={planned!r} heard={heard!r} coverage={coverage} cer={cer} diff={diff} "
            "blocking={blocking}".format(
                idx=item.get("attempt_idx"),
                task_id=item.get("task_id"),
                endpoint=item.get("endpoint"),
                http=item.get("http_code"),
                state=item.get("h3_state"),
                planned=asr.get("planned"),
                heard=asr.get("heard"),
                coverage=asr.get("coverage"),
                cer=asr.get("cer"),
                diff=asr.get("diff"),
                blocking=visual.get("blocking_checks") or [],
            )
        )
    return "\n".join(lines)


def raw_attempts_from_film(film: Path, shot: str | None = None) -> list[dict]:
    path = Path(film) / "qa" / "SHOT-FAILURES.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    shots = data.get("shots") if isinstance(data, dict) else None
    if not isinstance(shots, dict):
        return []
    if shot and isinstance(shots.get(shot), list):
        return [item for item in shots[shot] if isinstance(item, dict)]
    found = []
    for items in shots.values():
        if isinstance(items, list):
            found.extend(item for item in items if isinstance(item, dict))
    return found


def format_stage2_suffix(detail: dict) -> str:
    if not detail:
        return ""
    return (
        "failure_type={failure_type} shot={shot} remake/source={ratio} "
        "facts_exhausted={facts} clause={clause}".format(
            failure_type=detail.get("failure_type"),
            shot=detail.get("shot"),
            ratio=detail.get("shown_ratio", detail.get("ratio")),
            facts=detail.get("facts_exhausted"),
            clause=detail.get("clause"),
        )
    )


def stage2_density_detail(density: dict, timings: dict | None, *, shown_ratio) -> dict:
    worst_sid = None
    worst_ratio = None
    worst_clause = None
    for sid, item in (timings or {}).items():
        if not isinstance(item, dict):
            continue
        src = item.get("source_chars") or 0
        rem = item.get("remake_chars") or 0
        try:
            ratio = (float(rem) / float(src)) if src else None
        except (TypeError, ValueError):
            ratio = None
        if ratio is None:
            continue
        if worst_ratio is None or ratio < worst_ratio:
            worst_ratio = ratio
            worst_sid = sid
            worst_clause = item.get("spoken") or item.get("clause")
    return {
        "failure_type": "vo-density",
        "ratio": density.get("ratio"),
        "shown_ratio": shown_ratio,
        "source_chars": density.get("source_chars"),
        "remake_chars": density.get("remake_chars"),
        "facts_exhausted": density.get("facts_exhausted"),
        "shot": worst_sid,
        "clause": worst_clause,
    }


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def progress_tail(film: Path, limit: int = 15) -> list[dict]:
    path = Path(film) / "qa" / "progress.jsonl"
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    events = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            item = {"event": "raw", "detail": line[-300:]}
        if isinstance(item, dict):
            events.append(item)
    return events


def stage_timings_from_film(film: Path) -> dict[str, float]:
    report = _read_json(Path(film) / "qa" / "AUTORUN.json")
    timings = {}
    stages = report.get("stages") if isinstance(report.get("stages"), dict) else {}
    for name, record in stages.items():
        if isinstance(record, dict) and isinstance(record.get("wall_sec"), (int, float)):
            timings[name] = record["wall_sec"]
    return timings


def still_first_pass_rate(film: Path) -> float | None:
    data = _read_json(Path(film) / "qa" / "MAKE-STILLS.json")
    history = data.get("history") if isinstance(data.get("history"), list) else []
    first: dict[tuple, dict] = {}
    for item in history:
        if not isinstance(item, dict) or not item.get("shot"):
            continue
        key = (item.get("shot"), item.get("kind") or "first")
        first.setdefault(key, item)
    if not first:
        return None
    passed = sum(1 for item in first.values() if item.get("status") in {"pass", "locks_pass"})
    return round(passed / len(first), 4)


def speech_tail_summary(film: Path) -> dict[str, Any]:
    data = _read_json(Path(film) / "qa" / "assemble-check.json")
    pads = data.get("speech_tail_pads") if isinstance(data.get("speech_tail_pads"), list) else []
    trimmed = [item for item in pads if isinstance(item, dict) and item.get("trimmed_tail")]
    applied = [
        float(item["tail_pad_applied"]) for item in pads
        if isinstance(item, dict) and isinstance(item.get("tail_pad_applied"), (int, float))
    ]
    return {
        "has_trimmed_tail": bool(trimmed),
        "trimmed_shots": [item.get("shot") for item in trimmed],
        "min_tail_pad_sec": min(applied) if applied else None,
        "speech_tail_pad_sec": data.get("speech_tail_pad_sec"),
    }


def vlm_call_count(film: Path) -> int:
    usage = _read_json(Path(film) / "qa" / "VLM-USAGE.json")
    counted = int(usage.get("calls") or 0)
    raw = Path(film) / "qa" / "vlm-raw"
    files = len(list(raw.glob("*.json"))) if raw.is_dir() else 0
    return max(counted, files)


def note_vlm_call(images) -> None:
    """Count one VLM invocation onto the film that owns the reference images."""
    film = None
    for image in images or []:
        path = Path(image)
        for parent in (path, *path.parents):
            qa = parent / "qa"
            if qa.is_dir() and any((qa / name).exists() for name in (
                "PIPELINE.json", "AUTORUN.json", "REBEAT-PLAN.json", "source.json",
            )):
                film = parent
                break
        if film:
            break
    if film is None:
        return
    path = film / "qa" / "VLM-USAGE.json"
    payload = _read_json(path)
    payload["calls"] = int(payload.get("calls") or 0) + 1
    try:
        artifact_io.atomic_write_json(path, payload)
    except OSError:
        pass


def film_meta(film: Path) -> dict[str, Any]:
    film = Path(film)
    pipeline = _read_json(film / "qa" / "PIPELINE.json")
    person = _read_json(film / "qa" / "PERSON-LOCK.json")
    kit = _read_json(film / "qa" / "BRIEF-RULES.json")
    receipt = _read_json(film / "qa" / "KIT-RECEIPT.json")
    presenter = person.get("presenter_mode") or person.get("mode")
    if not presenter and isinstance(person.get("traits"), dict):
        presenter = "person" if any(person["traits"].values()) else None
    return {
        "film": str(film),
        "film_name": film.name,
        "sku": receipt.get("sku") or kit.get("sku") or kit.get("product_name"),
        "kit": receipt.get("kit") or kit.get("product_name"),
        "presenter_mode": presenter,
        "h3_mode": pipeline.get("h3_mode"),
        "closeness": pipeline.get("closeness"),
    }


def film_observation(film: Path) -> dict[str, Any]:
    film = Path(film)
    still = _read_json(film / "qa" / "STILL-USAGE.json")
    h3 = _read_json(film / "qa" / "H3-USAGE.json")
    h3_submits = int(h3.get("api_submit_count") or 0)
    h3_retries = int(h3.get("transport_retry_count") or 0) + int(h3.get("business_qc_retry_count") or 0)
    return {
        "stage_timings": stage_timings_from_film(film),
        "still_calls": int(still.get("calls") or 0),
        "still_failed_calls": int(still.get("failed_calls") or 0),
        "still_retry_calls": int(still.get("retry_calls") or 0),
        "still_first_pass_rate": still_first_pass_rate(film),
        "still_estimated_cost_yuan": still.get("estimated_cost_yuan", "N/A"),
        "h3_calls": h3_submits,
        "h3_retry_calls": h3_retries,
        "h3_estimated_cost_yuan": h3.get("estimated_cost_yuan", "N/A"),
        "vlm_calls": vlm_call_count(film),
        "speech_tail": speech_tail_summary(film),
    }


def log_paths(film: Path) -> list[str]:
    names = (
        "qa/progress.jsonl",
        "qa/PROGRESS.md",
        "qa/AUTORUN.json",
        "qa/SHOT-FAILURES.json",
        "qa/MAKE-STILLS.json",
        "qa/STILL-USAGE.json",
        "qa/H3-USAGE.json",
        "qa/assemble-check.json",
    )
    return [str(film / name) for name in names if (film / name).is_file()]


def diagnostics_payload(film: Path, result: dict | None, *, stderr_tail: str = "") -> dict[str, Any]:
    film = Path(film)
    result = result if isinstance(result, dict) else {}
    detail = result.get("failure_detail") if isinstance(result.get("failure_detail"), dict) else {}
    trace = result.get("attempt_trace") or detail.get("attempt_trace") or []
    if not trace:
        shot = result.get("shot") or detail.get("shot")
        exhaustion = result.get("h3_exhaustion") if isinstance(result.get("h3_exhaustion"), dict) else {}
        raw = exhaustion.get("attempts") or result.get("attempts") or raw_attempts_from_film(film, shot)
        trace = summarize_attempts(raw)
    stage = result.get("failure_stage") or result.get("failed_stage") or result.get("stage")
    root = result.get("root_cause") or detail.get("root_cause") or result.get("stop_reason") or result.get("reason")
    tail = (stderr_tail or result.get("stderr_tail") or "")[-STDERR_TAIL:]
    if not tail:
        recent = recent_tool_failures()
        if recent:
            tail = recent[-1].get("stderr_tail") or ""
    meta = film_meta(film)
    meta["h3_mode"] = result.get("h3_mode") or meta.get("h3_mode")
    return {
        "recorded_at": result.get("recorded_at") or iso_now(),
        "git_commit": result.get("git_commit") or git_head_short(),
        **meta,
        "failed_stage": stage,
        "status": result.get("status") or result.get("verdict") or "FAIL",
        "root_cause": root,
        "failure_type": result.get("failure_type") or detail.get("failure_type"),
        "failure_detail": detail or None,
        "attempt_trace": trace,
        "stage_timings": result.get("stage_timings") or stage_timings_from_film(film),
        "observation": film_observation(film),
        "progress_tail": progress_tail(film, 15),
        "stderr_tail": tail,
        "tool_failures": recent_tool_failures()[-5:],
        "log_paths": log_paths(film),
    }


def write_diagnostics(film: Path, result: dict | None = None, *, batch_dir: Path | None = None,
                      stderr_tail: str = "") -> Path:
    film = Path(film)
    payload = diagnostics_payload(film, result, stderr_tail=stderr_tail)
    name = f"DIAGNOSTICS_{film.name}.json"
    qa = film / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    destination = qa / name
    artifact_io.atomic_write_json(destination, payload)
    if batch_dir is not None:
        batch = Path(batch_dir)
        batch.mkdir(parents=True, exist_ok=True)
        artifact_io.atomic_write_json(batch / name, payload)
    return destination


def prior_history(row: dict) -> list[dict]:
    """Keep earlier resume/retry rows distinct from the latest result."""
    older = [item for item in (row.get("history") or []) if isinstance(item, dict)]
    snap = {
        "recorded_at": row.get("recorded_at"),
        "git_commit": row.get("git_commit"),
        "status": row.get("status"),
        "failure_stage": row.get("failure_stage") or row.get("stage"),
        "reason": row.get("reason"),
        "root_cause": row.get("root_cause"),
        "elapsed_sec": row.get("elapsed_sec"),
        "result_generation": "prior",
    }
    return (older + [snap])[-8:]


def combined_cost(*values) -> float | str:
    numbers = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numbers.append(float(value))
    if not numbers:
        return "N/A"
    return round(sum(numbers), 4)

