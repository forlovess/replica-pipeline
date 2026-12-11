"""Real-time pipeline progress: stdout briefs, PROGRESS.md, progress.jsonl, optional hooks.

Zero external deps. Failures in progress I/O or notification hooks never abort the pipeline.
"""
from __future__ import annotations

import contextvars
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .stages import STAGE_ORDER, STAGE_TITLE
except ImportError:
    from stages import STAGE_ORDER, STAGE_TITLE

PROGRESS_MD = "qa/PROGRESS.md"
PROGRESS_JSONL = "qa/progress.jsonl"
BATCH_PROGRESS_MD = "BATCH_PROGRESS.md"
BATCH_PROGRESS_JSONL = "batch-progress.jsonl"

_active: contextvars.ContextVar["ProgressReporter | None"] = contextvars.ContextVar(
    "replica_progress_reporter", default=None
)
_lock = threading.Lock()


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _fmt_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    sec = max(0, int(round(float(seconds))))
    if sec < 60:
        return f"{sec}s"
    minutes, rem = divmod(sec, 60)
    if minutes < 60:
        return f"{minutes}m{rem:02d}s" if rem else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _stage_num(stage: str | None) -> str:
    if not stage:
        return "?"
    head = str(stage).split("_", 1)[0]
    return head if head.isdigit() else str(stage)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            if not text.endswith("\n"):
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    with _lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()


def _safe_print(line: str) -> None:
    try:
        print(line, flush=True)
    except Exception:
        pass


def current() -> "ProgressReporter | None":
    return _active.get()


def bind(reporter: "ProgressReporter | None"):
    return _active.set(reporter)


def reset(token) -> None:
    _active.reset(token)


class ProgressReporter:
    """Per-film live progress board + event stream."""

    def __init__(
        self,
        film: Path,
        *,
        on_stage_cmd: str | None = None,
        shot_ids: list[str] | None = None,
        webhook_url: str | None = None,
    ) -> None:
        self.film = Path(film).resolve()
        self.film_name = self.film.name
        self.on_stage_cmd = (on_stage_cmd or "").strip() or None
        self.webhook_url = (webhook_url if webhook_url is not None else os.environ.get("PROGRESS_WEBHOOK_URL", "")).strip() or None
        self.started = time.time()
        self.status = "RUNNING"
        self.stage: str | None = None
        self._stage_started: dict[str, float] = {}
        self._shot_started: dict[str, float] = {}
        self.shots: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.batch: "BatchProgressReporter | None" = None
        if shot_ids:
            for sid in shot_ids:
                self.ensure_shot(sid)

    def ensure_shot(self, shot_id: str) -> dict[str, Any]:
        record = self.shots.get(shot_id)
        if record is None:
            record = {
                "status": "pending",
                "attempts": 0,
                "subclips": "",
                "audio": "",
                "elapsed_s": None,
                "note": "",
            }
            self.shots[shot_id] = record
        return record

    def set_shot_ids(self, shot_ids: list[str]) -> None:
        for sid in shot_ids:
            self.ensure_shot(sid)
        self._write_board()

    def elapsed(self) -> float:
        return time.time() - self.started

    def emit(
        self,
        event: str,
        *,
        stage: str | None = None,
        shot: str | None = None,
        part: str | int | None = None,
        status: str | None = None,
        detail: str | None = None,
        elapsed_s: float | None = None,
        stdout_line: str | None = None,
    ) -> None:
        with _lock:
            stage = stage or self.stage
            payload = {
                "ts": _iso(),
                "event": event,
                "film": self.film_name,
                "stage": stage,
                "shot": shot,
                "part": part,
                "status": status,
                "elapsed_s": None if elapsed_s is None else round(float(elapsed_s), 3),
                "detail": detail,
            }
            try:
                # Nested _append_jsonl also takes _lock (RLock would be nicer; serialize via held lock + direct write).
                path = self.film / PROGRESS_JSONL
                path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
            except Exception:
                pass
            self.events.append(payload)
            if len(self.events) > 40:
                self.events = self.events[-40:]
            if stdout_line:
                _safe_print(f"[{_ts()}] {stdout_line}")
            try:
                self._write_board()
            except Exception:
                pass
            notify_payload = dict(payload)
            notify_message = stdout_line or detail or event
            batch = self.batch
        self._notify(notify_payload, notify_message)
        if batch is not None:
            try:
                batch.on_film_event(self, notify_payload)
            except Exception:
                pass

    def stage_start(self, stage: str) -> None:
        self.stage = stage
        self.status = "RUNNING"
        self._stage_started[stage] = time.time()
        title = STAGE_TITLE.get(stage, stage)
        num = _stage_num(stage)
        self.emit(
            "stage_start",
            stage=stage,
            status="running",
            detail=title,
            stdout_line=f"[Stage {num} START] {stage} — {title}",
        )

    def stage_done(self, stage: str, status: str = "pass", *, detail: str | None = None) -> None:
        started = self._stage_started.get(stage, self.started)
        elapsed_s = time.time() - started
        num = _stage_num(stage)
        label = "DONE" if status in {"pass", "PASS", "done"} else status.upper()
        self.emit(
            "stage_done",
            stage=stage,
            status=status,
            detail=detail,
            elapsed_s=elapsed_s,
            stdout_line=f"[Stage {num} {label}] {stage} elapsed={_fmt_elapsed(elapsed_s)}"
            + (f" ({detail})" if detail else ""),
        )
        if status in {"pass", "PASS"}:
            # Advance pointer to next pending stage name for the board.
            try:
                idx = STAGE_ORDER.index(stage)
                if idx + 1 < len(STAGE_ORDER):
                    self.stage = STAGE_ORDER[idx + 1]
            except ValueError:
                pass

    def shot_start(self, shot: str, *, stage: str | None = None, detail: str | None = None) -> None:
        stage = stage or self.stage or "5_h3"
        self.stage = stage
        record = self.ensure_shot(shot)
        if record.get("status") in {"PASS", "FAIL", "passed", "failed"}:
            return
        record["status"] = "running"
        self._shot_started.setdefault(shot, time.time())
        idx, total = self._shot_progress(shot)
        self.emit(
            "shot_start",
            stage=stage,
            shot=shot,
            status="running",
            detail=detail or "submit",
            stdout_line=f"[Stage {_stage_num(stage)} | {idx}/{total}] {shot} START {detail or 'submit'}",
        )

    def shot_retry(
        self,
        shot: str,
        *,
        attempt: int,
        max_attempts: int | None = None,
        reason: str | None = None,
        stage: str | None = None,
    ) -> None:
        stage = stage or self.stage or "5_h3"
        record = self.ensure_shot(shot)
        record["status"] = "retrying"
        record["attempts"] = max(int(record.get("attempts") or 0), int(attempt))
        record["note"] = reason or record.get("note") or ""
        idx, total = self._shot_progress(shot)
        cap = f"/{max_attempts}" if max_attempts else ""
        why = reason or "retry"
        self.emit(
            "shot_retry",
            stage=stage,
            shot=shot,
            status="retrying",
            detail=f"retry {attempt}{cap}: {why}",
            stdout_line=f"[Stage {_stage_num(stage)} | {idx}/{total}] {shot} retry {attempt}{cap}: {why}",
        )

    def shot_part(
        self,
        shot: str,
        part: int,
        parts_total: int | None = None,
        *,
        attempt: int | None = None,
        stage: str | None = None,
        detail: str | None = None,
    ) -> None:
        stage = stage or self.stage or "5_h3"
        record = self.ensure_shot(shot)
        record["status"] = "running"
        if parts_total:
            record["subclips"] = f"P{part}/{parts_total}"
        else:
            record["subclips"] = f"P{part}"
        if attempt:
            record["attempts"] = max(int(record.get("attempts") or 0), int(attempt))
        idx, total = self._shot_progress(shot)
        part_label = f"P{part}/{parts_total}" if parts_total else f"P{part}"
        extra = detail or (f"take {attempt}" if attempt else "submit")
        self.emit(
            "shot_part",
            stage=stage,
            shot=shot,
            part=part,
            status="running",
            detail=f"{part_label} {extra}",
            stdout_line=f"[Stage {_stage_num(stage)} | {idx}/{total}] {shot} {part_label} {extra}",
        )

    def shot_done(
        self,
        shot: str,
        *,
        status: str,
        audio_source: str | None = None,
        attempts: int | None = None,
        note: str | None = None,
        stage: str | None = None,
        elapsed_s: float | None = None,
    ) -> None:
        stage = stage or self.stage or "5_h3"
        record = self.ensure_shot(shot)
        started = self._shot_started.get(shot)
        if elapsed_s is None and started is not None:
            elapsed_s = time.time() - started
        record["status"] = status
        if attempts is not None:
            record["attempts"] = attempts
        if audio_source:
            record["audio"] = audio_source
        if note:
            record["note"] = note
        record["elapsed_s"] = elapsed_s
        idx, total = self._shot_progress(shot)
        audio = audio_source or record.get("audio") or ""
        if status.upper().startswith("PASS"):
            label = f"PASS ({audio})" if audio else "PASS"
        else:
            label = status.upper() if status.upper() == "FAIL" else status
            if note:
                label = f"{label}: {note}"
        self.emit(
            "shot_done",
            stage=stage,
            shot=shot,
            status=status,
            detail=label,
            elapsed_s=elapsed_s,
            stdout_line=(
                f"[Stage {_stage_num(stage)} | {idx}/{total}] {shot} {label}"
                f" elapsed={_fmt_elapsed(elapsed_s)}"
            ),
        )

    def film_done(self, verdict: str, *, detail: str | None = None) -> None:
        self.status = verdict
        self.emit(
            "film_done",
            status=verdict,
            detail=detail,
            elapsed_s=self.elapsed(),
            stdout_line=f"[Film DONE] {self.film_name} -> {verdict} (elapsed={_fmt_elapsed(self.elapsed())})"
            + (f" {detail}" if detail else ""),
        )

    def sync_from_report(self, report: dict[str, Any] | None) -> None:
        if not isinstance(report, dict):
            return
        shots = report.get("shots") or {}
        if not isinstance(shots, dict):
            return
        for sid, raw in shots.items():
            if not isinstance(raw, dict):
                continue
            record = self.ensure_shot(sid)
            status = raw.get("status") or raw.get("video_status") or raw.get("still_status") or record["status"]
            if status in {"passed", "pass"}:
                status = "PASS"
            elif status in {"failed", "fail"}:
                status = "FAIL"
            elif status in {"running"}:
                status = "running"
            record["status"] = status
            for key, dest in (
                ("video_attempts", "attempts"),
                ("still_attempts", "attempts"),
                ("attempts", "attempts"),
            ):
                if raw.get(key) is not None:
                    try:
                        record["attempts"] = max(int(record.get("attempts") or 0), int(raw[key]))
                    except (TypeError, ValueError):
                        pass
                    break
            if raw.get("audio_source"):
                record["audio"] = raw["audio_source"]
            if raw.get("stop_reason"):
                record["note"] = str(raw["stop_reason"])[:120]
            if raw.get("part_trusted_stitch"):
                note = record.get("note") or ""
                tag = "part_trusted_stitch"
                record["note"] = f"{note}; {tag}".strip("; ") if tag not in note else note
        self._write_board()

    def note_h3_log(self, shot: str, *parts: Any) -> None:
        if not shot:
            return
        tokens = [str(p) for p in parts if p is not None]
        if not tokens:
            return
        head = tokens[0]
        joined = " ".join(tokens)
        self.ensure_shot(shot)
        if head == "SUBMITTED":
            self.shot_start(shot, detail="submit")
            return
        if head == "CANDIDATE":
            record = self.ensure_shot(shot)
            record["attempts"] = max(int(record.get("attempts") or 0), 1)
            record["note"] = tokens[1] if len(tokens) > 1 else "candidate"
            self.emit(
                "shot_candidate",
                shot=shot,
                status="running",
                detail=joined,
                stdout_line=None,
            )
            return
        if head == "SUBCLIP":
            # Forms: SUBCLIP <index> TAKE <n>  |  SUBCLIP reuse...  |  SUBCLIP stitched...
            part = None
            attempt = None
            if len(tokens) >= 2 and str(tokens[1]).isdigit():
                part = int(tokens[1])
                if len(tokens) >= 4 and tokens[2].upper() == "TAKE" and str(tokens[3]).isdigit():
                    attempt = int(tokens[3])
                parts_total = None
                try:
                    parts_total = int(self.shots[shot].get("_parts_total") or 0) or None
                except Exception:
                    parts_total = None
                self.shot_part(shot, part, parts_total, attempt=attempt, detail="submit" if not attempt else f"take {attempt}")
            else:
                self.emit("shot_subclip", shot=shot, status="running", detail=joined, stdout_line=None)
            return
        if head == "H3_BEST_EFFORT":
            record = self.ensure_shot(shot)
            record["audio"] = "h3_best_effort"
            record["note"] = joined[:120]
            self.emit(
                "shot_best_effort",
                shot=shot,
                status="h3_best_effort",
                detail=joined,
                stdout_line=f"[Stage {_stage_num(self.stage or '5_h3')} | {self._shot_progress(shot)[0]}/{self._shot_progress(shot)[1]}] {shot} h3_best_effort: {joined[:80]}",
            )
            return
        # Ignore noisy STATUS / QUEUE_FULL / POLL_ERROR for board spam; still jsonl via generic.
        if head in {"STATUS", "QUEUE_FULL", "POLL_ERROR", "PROMPT_WARN", "DURATION_KEEP", "TTS_FALLBACK"}:
            self.emit("h3_log", shot=shot, status=head.lower(), detail=joined, stdout_line=None)
            return

    def note_retry_categories(
        self,
        shot: str,
        categories: list[str] | tuple[str, ...] | set[str],
        *,
        attempt: int,
        max_attempts: int | None = None,
        stage: str | None = None,
    ) -> None:
        interesting = [
            c for c in categories
            if c in {
                "low_motion_loop", "structure_hallucination", "hook_composition",
                "impossible_contact", "asr_meaning", "audio", "beat_action", "beat_intent",
                "duration", "technical_decode", "subclip_visual",
            }
        ]
        reason = "/".join(interesting) if interesting else (",".join(categories) if categories else "retry")
        self.shot_retry(shot, attempt=attempt, max_attempts=max_attempts, reason=reason, stage=stage)

    def _shot_progress(self, shot: str) -> tuple[int, int]:
        ids = sorted(self.shots) if self.shots else [shot]
        if shot not in ids:
            ids.append(shot)
            ids.sort()
        try:
            idx = ids.index(shot) + 1
        except ValueError:
            idx = len(ids)
        return idx, max(len(ids), 1)

    def _counts(self) -> tuple[int, int]:
        total = len(self.shots)
        done = sum(1 for r in self.shots.values() if str(r.get("status", "")).upper() in {"PASS", "FAIL"})
        return done, total

    def _write_board(self) -> None:
        done, total = self._counts()
        lines = [
            f"# Progress — {self.film_name}",
            "",
            f"- status: {self.status}",
            f"- stage: {self.stage or '—'}",
            f"- elapsed: {_fmt_elapsed(self.elapsed())}",
            f"- shots: {done}/{total} finished",
            "",
            "| Shot | Status | Attempts | Subclips | Audio | Elapsed | Note |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
        for sid in sorted(self.shots):
            r = self.shots[sid]
            lines.append(
                "| {shot} | {status} | {attempts} | {subclips} | {audio} | {elapsed} | {note} |".format(
                    shot=sid,
                    status=r.get("status") or "pending",
                    attempts=r.get("attempts") or 0,
                    subclips=r.get("subclips") or "—",
                    audio=r.get("audio") or "—",
                    elapsed=_fmt_elapsed(r.get("elapsed_s")),
                    note=(r.get("note") or "").replace("|", "/"),
                )
            )
        lines.extend(["", "## Recent events", ""])
        for item in self.events[-5:]:
            raw_ts = item.get("ts") or ""
            if "T" in raw_ts:
                clock = raw_ts.split("T", 1)[1][:8]
            else:
                clock = _ts()
            bits = [item.get("event") or ""]
            if item.get("shot"):
                bits.append(str(item["shot"]))
            if item.get("detail"):
                bits.append(str(item["detail"]))
            elif item.get("status"):
                bits.append(str(item["status"]))
            lines.append(f"- [{clock}] " + " — ".join(b for b in bits if b))
        if len(self.events) == 0:
            lines.append("- (none yet)")
        lines.append("")
        _atomic_write_text(self.film / PROGRESS_MD, "\n".join(lines))

    def _notify(self, payload: dict[str, Any], message: str) -> None:
        if self.on_stage_cmd:
            try:
                env = os.environ.copy()
                env.update({
                    "PROGRESS_EVENT": str(payload.get("event") or ""),
                    "PROGRESS_FILM": self.film_name,
                    "PROGRESS_FILM_PATH": str(self.film),
                    "PROGRESS_STAGE": str(payload.get("stage") or ""),
                    "PROGRESS_SHOT": str(payload.get("shot") or ""),
                    "PROGRESS_PART": str(payload.get("part") or ""),
                    "PROGRESS_STATUS": str(payload.get("status") or ""),
                    "PROGRESS_DETAIL": str(payload.get("detail") or ""),
                    "PROGRESS_ELAPSED_S": str(payload.get("elapsed_s") or ""),
                    "PROGRESS_MESSAGE": message,
                })
                subprocess.run(
                    self.on_stage_cmd,
                    shell=True,
                    env=env,
                    timeout=15,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        if self.webhook_url:
            try:
                body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                req = urllib.request.Request(
                    self.webhook_url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=5).read(256)
            except Exception:
                pass


class BatchProgressReporter:
    """Live BATCH_PROGRESS.md for night_batch queues (thread-safe for overlap)."""

    _ACTIVE_STATUSES = frozenset({"RUNNING", "PREFETCH", "H3", "EXPORT", "READY"})

    def __init__(
        self,
        out_dir: Path,
        films: list[Path],
        *,
        on_stage_cmd: str | None = None,
        webhook_url: str | None = None,
    ) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.films = [Path(f).resolve() for f in films]
        self.on_stage_cmd = (on_stage_cmd or "").strip() or None
        self.webhook_url = (webhook_url if webhook_url is not None else os.environ.get("PROGRESS_WEBHOOK_URL", "")).strip() or None
        self.started = time.time()
        self.rows: list[dict[str, Any]] = [
            {"film": f.name, "path": str(f), "status": "pending", "stage": "—", "elapsed_s": None, "detail": ""}
            for f in self.films
        ]
        self.current_index: int | None = None
        self._by_path = {str(f): i for i, f in enumerate(self.films)}
        self._reporters: dict[int, ProgressReporter] = {}
        self._lock = threading.RLock()
        self._write_board()

    def _index_for(self, film: Path | str) -> int | None:
        key = str(Path(film).resolve())
        return self._by_path.get(key)

    def film_start(self, index: int, film: Path, *, role: str = "RUNNING") -> ProgressReporter:
        with self._lock:
            self.current_index = index
            row = self.rows[index]
            row.update(status=role or "RUNNING", stage="starting", detail="", elapsed_s=None)
            name = Path(film).name
            total = len(self.films)
            line = f"[Batch {index + 1}/{total}] {name} START ({role})"
            _safe_print(f"[{_ts()}] {line}")
            payload = {
                "ts": _iso(),
                "event": "batch_film_start",
                "film": name,
                "stage": None,
                "shot": None,
                "part": None,
                "status": role or "RUNNING",
                "elapsed_s": None,
                "detail": f"{index + 1}/{total}",
            }
            try:
                _append_jsonl(self.out_dir / BATCH_PROGRESS_JSONL, payload)
            except Exception:
                pass
            self._notify(payload, line)
            reporter = ProgressReporter(
                film,
                on_stage_cmd=self.on_stage_cmd,
                webhook_url=self.webhook_url,
            )
            reporter.batch = self
            self._reporters[index] = reporter
            self._write_board()
            return reporter

    def attach_reporter(self, index: int, film: Path, *, role: str = "RUNNING") -> ProgressReporter:
        """Reuse or create a ProgressReporter bound to this batch row (overlap phases)."""
        with self._lock:
            existing = self._reporters.get(index)
            if existing is not None and Path(existing.film).resolve() == Path(film).resolve():
                existing.batch = self
                return existing
            return self.film_start(index, film, role=role)

    def set_film_role(self, index: int, role: str, *, stage: str | None = None,
                      detail: str | None = None) -> None:
        with self._lock:
            row = self.rows[index]
            row["status"] = role
            if stage:
                row["stage"] = stage
            if detail is not None:
                row["detail"] = detail
            self._write_board()

    def film_done(self, index: int, film: Path, *, status: str, elapsed_s: float, detail: str | None = None) -> None:
        with self._lock:
            row = self.rows[index]
            row.update(
                status=status,
                stage=detail or row.get("stage") or "—",
                elapsed_s=elapsed_s,
                detail=detail or "",
            )
            name = Path(film).name
            total = len(self.films)
            line = f"[Batch {index + 1}/{total}] {name} DONE -> {status} (elapsed={_fmt_elapsed(elapsed_s)})"
            _safe_print(f"[{_ts()}] {line}")
            payload = {
                "ts": _iso(),
                "event": "batch_film_done",
                "film": name,
                "stage": row.get("stage"),
                "shot": None,
                "part": None,
                "status": status,
                "elapsed_s": round(float(elapsed_s), 3),
                "detail": detail,
            }
            try:
                _append_jsonl(self.out_dir / BATCH_PROGRESS_JSONL, payload)
            except Exception:
                pass
            self._notify(payload, line)
            if self.current_index == index:
                self.current_index = None
            self._reporters.pop(index, None)
            self._write_board()

    def on_film_event(self, reporter: ProgressReporter, payload: dict[str, Any]) -> None:
        with self._lock:
            index = self._index_for(reporter.film)
            if index is None:
                index = self.current_index
            if index is None:
                return
            row = self.rows[index]
            if payload.get("stage"):
                row["stage"] = payload["stage"]
            if payload.get("event") == "shot_done" and payload.get("shot"):
                done, total = reporter._counts()
                row["detail"] = f"shots {done}/{total}"
            elif payload.get("event") == "stage_start" and payload.get("stage"):
                # Keep role labels visible while stages advance under overlap.
                if row.get("status") in self._ACTIVE_STATUSES and not (row.get("detail") or "").startswith("shots "):
                    role = row.get("status")
                    stage = str(payload["stage"])
                    num = _stage_num(stage) or stage
                    if role == "PREFETCH":
                        row["detail"] = f"Stage {num} prefetching"
                    elif role == "H3":
                        row["detail"] = f"Stage {num} H3"
                    elif role == "EXPORT":
                        row["detail"] = f"Stage {num} exporting"
            self._write_board()

    def _write_board(self) -> None:
        passed = sum(1 for r in self.rows if r.get("status") == "PASS")
        failed = sum(1 for r in self.rows if r.get("status") == "FAIL")
        active = [r for r in self.rows if r.get("status") in self._ACTIVE_STATUSES]
        parallel = " · ".join(
            f"{r.get('film')}: {r.get('detail') or r.get('stage') or r.get('status')}"
            for r in active
        ) or "—"
        lines = [
            "# Batch progress",
            "",
            f"- elapsed: {_fmt_elapsed(time.time() - self.started)}",
            f"- total: {len(self.rows)}",
            f"- passed: {passed}",
            f"- failed: {failed}",
            f"- running: {parallel}",
            "",
            "| # | film | status | stage | elapsed | detail |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
        for i, row in enumerate(self.rows, 1):
            lines.append(
                "| {i} | {film} | {status} | {stage} | {elapsed} | {detail} |".format(
                    i=i,
                    film=row.get("film") or "",
                    status=row.get("status") or "",
                    stage=row.get("stage") or "—",
                    elapsed=_fmt_elapsed(row.get("elapsed_s")),
                    detail=(row.get("detail") or "").replace("|", "/"),
                )
            )
        lines.append("")
        _atomic_write_text(self.out_dir / BATCH_PROGRESS_MD, "\n".join(lines))

    def _notify(self, payload: dict[str, Any], message: str) -> None:
        if self.on_stage_cmd:
            try:
                env = os.environ.copy()
                env.update({
                    "PROGRESS_EVENT": str(payload.get("event") or ""),
                    "PROGRESS_FILM": str(payload.get("film") or ""),
                    "PROGRESS_STATUS": str(payload.get("status") or ""),
                    "PROGRESS_DETAIL": str(payload.get("detail") or ""),
                    "PROGRESS_MESSAGE": message,
                })
                subprocess.run(
                    self.on_stage_cmd,
                    shell=True,
                    env=env,
                    timeout=15,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        if self.webhook_url:
            try:
                body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                req = urllib.request.Request(
                    self.webhook_url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=5).read(256)
            except Exception:
                pass


def note_h3_log(shot: str, *parts: Any) -> None:
    reporter = current()
    if reporter is None:
        return
    try:
        reporter.note_h3_log(shot, *parts)
    except Exception:
        pass


def note_retry(shot: str, categories, *, attempt: int, max_attempts: int | None = None) -> None:
    reporter = current()
    if reporter is None:
        return
    try:
        reporter.note_retry_categories(shot, categories, attempt=attempt, max_attempts=max_attempts)
    except Exception:
        pass


def load_shot_ids(film: Path) -> list[str]:
    plan = Path(film) / "qa" / "REBEAT-PLAN.json"
    if not plan.is_file():
        return []
    try:
        data = json.loads(plan.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    shots = data.get("shots") or []
    ids = []
    for row in shots:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            ids.append(row["id"])
    return ids
