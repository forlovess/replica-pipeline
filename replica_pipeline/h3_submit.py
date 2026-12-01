#!/usr/bin/env python3
"""Gated serial H3 submission, recovery and shot acceptance."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

try:
    from .asr_verify import validate_meaning_lock_data, verify_shot_meaning
    from .candidates import archive_current_shot, load_candidates
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, VIDEO_HEIGHT, VIDEO_WIDTH, motion_config
    from .gate import require as pipeline_require
    from .reference_clip import PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row
    from .script_lint import SHOT_RE, compile_shot_text, lint_prompt, load_brief_rules, read_strict_json
    from .shot_review import checked_review, matching_override, record_human_override, review_shot
    from .video_qa import VISUAL_LOCK_NAME, ffprobe_duration, file_sha256, has_audio_stream, scan_audio_glitches, validate_visual_lock_data
    from .vlm_review import _load_person_traits, product_refs, write_json
    from .voice_lock import ensure_voice_lock, voice_requirements
except ImportError:  # flat `_pipeline/` on disk
    from asr_verify import validate_meaning_lock_data, verify_shot_meaning
    from candidates import archive_current_shot, load_candidates
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, VIDEO_HEIGHT, VIDEO_WIDTH, motion_config
    from gate import require as pipeline_require
    from reference_clip import PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row
    from script_lint import SHOT_RE, compile_shot_text, lint_prompt, load_brief_rules, read_strict_json
    from shot_review import checked_review, matching_override, record_human_override, review_shot
    from video_qa import VISUAL_LOCK_NAME, ffprobe_duration, file_sha256, has_audio_stream, scan_audio_glitches, validate_visual_lock_data
    from vlm_review import _load_person_traits, product_refs, write_json
    from voice_lock import ensure_voice_lock, voice_requirements

BASE = "http://10.10.254.110:28000"
FAILURES_NAME = "qa/SHOT-FAILURES.json"
MAX_ATTEMPTS = 4
SUCCESS_STATES = {"COMPLETED", "SUCCEEDED", "SUCCESS"}
FAILURE_STATES = {"FAILED", "ERROR", "CANCELLED", "CANCELED", "REJECTED"}


class AttemptFailed(ValueError):
    pass


def base_url() -> str:
    return (os.environ.get("H3_BASE_URL") or BASE).rstrip("/")


def log(shot: str, *a) -> None:
    print(time.strftime("%H:%M:%S"), shot, *a, flush=True)


def api_key() -> str:
    env_key = os.environ.get("H3_API_KEY", "").strip()
    if env_key:
        return env_key
    return subprocess.check_output(
        [
            "/usr/bin/security",
            "find-generic-password",
            "-s",
            "video_remix.api",
            "-a",
            "H3_API_KEY",
            "-w",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def req(key: str, path: str, method: str = "GET", body=None, timeout: int = 120):
    headers = {"X-API-Key": key}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode()
    r = urllib.request.Request(base_url() + path, headers=headers, data=data, method=method)
    with urllib.request.urlopen(r, timeout=timeout) as res:
        return res.read()


def inject_audio_tag(prompt: str, *, role: str | None = None) -> str:
    """Ensure prompt references <Audio 1> for voice-timbre lock."""
    if "<Audio 1>" in prompt:
        return prompt
    speaker = f"the {role} speaker" if role and role != "HOST" else "(S1)"
    tag = (
        f"<Audio 1> is the voice-timbre lock for {speaker} across the whole film; "
        "keep the same speaker identity and room tone.\n"
    )
    # Prefer insert after Picture line if present
    lines = prompt.splitlines(keepends=True)
    out = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and "<Picture 1>" in line:
            out.append(("" if line.endswith("\n") else "\n") + tag)
            inserted = True
    if not inserted:
        out.insert(0, tag if tag.endswith("\n") else tag + "\n")
    return "".join(out)


def active_task_guard(tasks_dir: Path, taskf: Path) -> None:
    inactive = SUCCESS_STATES | FAILURE_STATES | {"DOWNLOADED", "ASR_SCREENED", "NEEDS_ACCEPTANCE"}
    for other in tasks_dir.glob("*.task.json"):
        if other == taskf:
            continue
        state = read_strict_json(other)
        status = str(state.get("state", "")).upper()
        if status in {"SUBMITTING", "UNCERTAIN_SUBMIT"} or (state.get("task_id") and status not in inactive):
            raise ValueError(f"Active task exists: {other.name} state={status}")


@contextmanager
def _submission_lock(film: Path):
    tasks = film / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    with (tasks / ".submission.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"H3 submission already running for {film.name}") from exc
        yield


def output_video_from_history(history: dict, engine_id: str) -> dict | None:
    item = history.get(engine_id) or {}
    for node in (item.get("outputs") or {}).values():
        for key in ("images", "videos", "gifs"):
            for media in node.get(key) or []:
                name = str(media.get("filename") or "")
                if media.get("type") == "output" and name.lower().endswith(".mp4"):
                    return media
    return None


def _recover_false_failure(task: dict) -> bytes | None:
    error = task.get("error")
    message = error.get("message", "") if isinstance(error, dict) else error
    engine_id = str(task.get("engineTaskId") or "")
    if "reference_video_" not in str(message) or not re.fullmatch(r"[A-Za-z0-9_-]+", engine_id):
        return None
    host = urllib.parse.urlparse(base_url()).hostname
    if host and ":" in host:
        host = f"[{host}]"
    base = (os.environ.get("COMFY_BASE_URL") or f"http://{host or '127.0.0.1'}:8188").rstrip("/")
    with urllib.request.urlopen(f"{base}/history/{engine_id}", timeout=30) as response:
        history = json.loads(response.read())
    media = output_video_from_history(history, engine_id)
    if not media:
        return None
    query = urllib.parse.urlencode({"filename": media["filename"], "subfolder": media.get("subfolder") or "", "type": "output"})
    with urllib.request.urlopen(f"{base}/view?{query}", timeout=180) as response:
        return response.read() or None


def shot_prompt(film: Path, row: dict, mode: str, image_count: int) -> str:
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    if mode == "motion":
        lines = [
            "<Video 1> controls the action, hand positions, camera angle, distance and timing. Do not reproduce its product or text.",
            "<Picture 1> defines the presenter, setting, and target product scale on the presenter.",
        ]
        product_start = 2
    else:
        lines = [
            "<Picture 1> is the starting appearance and pose. Match its presenter, setting and product scale.",
            "<Picture 2> shows the completed action. Reach that pose while preserving framing and product scale.",
        ]
        product_start = 3
    pictures = ", ".join(f"<Picture {i}>" for i in range(product_start, image_count + 1))
    lines.extend([
        f"{pictures} define the target product's visual identity only.",
        f"Presenter traits: {json.dumps(_load_person_traits(film), ensure_ascii=False)}.",
        f"Product size and proportions: {json.dumps({k: size[k] for k in ('physical_cm', 'phrase', 'worn_rule') if k in size}, ensure_ascii=False)}.",
        f"Action: {row.get('job') or ''}",
        "No subtitles, price tags, or watermarks.",
    ])
    spoken = compile_shot_text(row.get("vo") or row.get("spoken") or "")["spoken"]
    if spoken:
        lines.append(f"<d>{spoken}</d>")
    else:
        lines.append("No dialogue.")
    return "\n".join(lines)


def _generation_inputs(film: Path, row: dict) -> tuple[str, list[Path], Path | None, dict]:
    sid = row["id"]
    mode = row.get("generation_mode", {}).get("mode")
    if mode not in {"motion", "first_frame"}:
        raise ValueError(f"{sid}: missing reviewed generation_mode")
    frames = [film / "first-frames/h3" / f"{sid}-first.jpg"]
    if mode == "first_frame":
        frames.append(frames[0].with_name(f"{sid}-end.jpg"))
    clean, _ = product_refs(film, read_strict_json(film / "qa/SIZE-LOCK.json"))
    images = frames + clean[:4 - len(frames)]
    prompt = shot_prompt(film, row, mode, len(images))
    role, bootstrap, voice = voice_requirements(film, sid, strict=False)
    if sid == bootstrap:
        voice = None
    if voice is not None:
        prompt = inject_audio_tag(prompt, role=role)
    inputs = {
        "generation_mode": row["generation_mode"], "mode": "ref2v", "role": role,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "image_sha256": [file_sha256(path) for path in images],
        "frame_sha256": file_sha256(frames[0]),
        "voice_ref": str(voice) if voice else None,
        "voice_sha256": file_sha256(voice) if voice else None,
    }
    if mode == "motion":
        inputs.update(source_regions_sha256=file_sha256(film / SOURCE_REGIONS_NAME), motion_config=motion_config(film),
                      source_span=[row["t0"], row["t1"]], ref_speed=row.get("ref_speed", 1))
    return prompt, images, voice, inputs


def build_payload(film: Path, shot: str, duration: float, seed: int = 83) -> tuple[dict, dict]:
    row = shot_row(film, shot)
    prompt, images, voice, meta = _generation_inputs(film, row)
    payload = {
        "mode": meta["mode"], "prompt": prompt, "width": VIDEO_WIDTH, "height": VIDEO_HEIGHT,
        "durationSeconds": duration, "seed": seed,
        "referenceImagesBase64": [base64.b64encode(path.read_bytes()).decode() for path in images],
    }
    if voice:
        payload["referenceAudiosBase64"] = [base64.b64encode(voice.read_bytes()).decode()]
    if meta["generation_mode"]["mode"] == "motion":
        with tempfile.TemporaryDirectory(prefix="replica-reference-") as directory:
            clip = prepare_reference_clip(film, row, Path(directory) / "reference.mp4")
            payload["referenceVideosBase64"] = [base64.b64encode(clip.read_bytes()).decode()]
    return payload, meta


def _save_task(path: Path, state: dict) -> None:
    write_json(path, state)


def _validate_task_inputs(film: Path, shot: str, state: dict) -> None:
    row = shot_row(film, shot)
    if not state.get("generation_mode"):
        if state.get("task_id") and row.get("generation_mode"):
            raise ValueError(f"{shot}: task predates reviewed generation inputs; archive before reroll")
        return
    meta = _generation_inputs(film, row)[3]
    if any(state.get(key) != value for key, value in meta.items()) or state["duration_requested"] != _planned_shot_sec(film, shot):
        raise ValueError(f"{shot}: generation inputs changed since submission; archive before reroll")


def _visual_lock(film: Path) -> dict:
    path = film / VISUAL_LOCK_NAME
    return read_strict_json(path) if path.is_file() else {"shots": {}}


def accepted_shot_errors(film: Path, row: dict, *, overrides: list | None = None) -> list[str]:
    sid = row["id"]
    errors = validate_visual_lock_data(_visual_lock(film), film, [row], overrides=overrides)
    errors.extend(validate_meaning_lock_data(film, [row]))
    try:
        role, bootstrap, bank = voice_requirements(film, sid)
        video = film / "shots" / f"{sid}.mp4"
        task = read_strict_json(film / "tasks" / f"{sid}.task.json")
        meaning = read_strict_json(film / "qa/H3-MEANING.json")["shots"][sid]
        _validate_task_inputs(film, sid, task)
        if (task.get("state") != "DOWNLOADED" or task.get("acceptance") != "PASS"
                or task.get("technical_decode") != "PASS" or task.get("sha256") != file_sha256(video)
                or task.get("role") != role or task.get("acceptance_asr_sha256") != meaning["asr_sha256"]):
            raise ValueError("missing or stale acceptance; run accept-shot")
        if role and (bank is None or (sid != bootstrap and not task.get("voice_ref"))):
            raise ValueError(f"{role} voice lock missing or shot did not use its voice bank")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{sid}: {exc}")
    return errors


def accept_downloaded_shot(film: Path, shot: str, *, vlm_provider: str = "auto", asr_path=None) -> dict:
    if vlm_provider not in {"none", "auto", "codex", "openai"}:
        raise ValueError("invalid video VLM provider")
    if vlm_provider == "none" and os.environ.get("REPLICA_TEST_ALLOW_NO_VLM") != "1":
        raise ValueError("video VLM review is required")
    film = Path(film).resolve()
    pipeline_require(film, "h3_submit", shot=shot)
    role, bootstrap, _ = voice_requirements(film, shot)
    video = film / "shots" / f"{shot}.mp4"
    task = film / "tasks" / f"{shot}.task.json"
    state = read_strict_json(task) if task.is_file() else {}
    state.update(state="NEEDS_ACCEPTANCE", shot=shot)
    state.pop("acceptance_error", None)
    state.pop("technical_decode", None)
    state.pop("visual_issues", None)
    _save_task(task, state)
    try:
        _validate_task_inputs(film, shot, state)
        digest = file_sha256(video)
        if state.get("download_sha256", state.get("sha256", digest)) != digest:
            raise ValueError(f"{shot}: downloaded video changed; select a tracked candidate or reroll")
        duration = ffprobe_duration(video)
        planned = _planned_shot_sec(film, shot)
        if not math.isfinite(duration) or duration <= 0 or abs(duration - planned) > 0.5:
            raise ValueError(f"{shot}: decoded duration {duration}s disagrees with {planned}s")
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"], check=True)
        audio = has_audio_stream(video)
        if not role and asr_path is None and not audio:
            write_json(film / "qa/asr" / f"{shot}.json", {"segments": [], "video_sha256": digest})
        meaning = verify_shot_meaning(film, shot, asr_path=asr_path)
        if meaning["verdict"] != "PASS":
            raise ValueError(f"{shot}: ASR meaning failed: " + ", ".join(meaning["issues"]))
        glitches = scan_audio_glitches(video) if audio else {}
        if role and (not glitches.get("segments") or glitches.get("mid_speech_glitches") or
                     any(pause["duration"] >= 1.5 for pause in glitches.get("long_pauses", []))):
            raise ValueError(f"{shot}: missing audio or unrecoverable mid-speech glitches")
        state.update(technical_decode="PASS", acceptance_asr_sha256=meaning["asr_sha256"])
        override = None
        if vlm_provider != "none":
            row = shot_row(film, shot)
            previous = _visual_lock(film)["shots"].get(shot)
            if isinstance(previous, dict) and previous.get("shot_sha256") == digest and previous.get("status") == "FAIL":
                try:
                    checked_review(film, row, previous)
                    override = matching_override(film, shot, previous)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if not override:
                reviewed = review_shot(film, shot, provider=vlm_provider)
                if reviewed["status"] != "PASS":
                    state["visual_issues"] = reviewed["issues"]
                    raise ValueError(f"{shot}: VLM video review failed: " + ", ".join(reviewed["issues"]))
        if file_sha256(video) != digest:
            raise ValueError(f"{shot}: video changed during acceptance")
        voice = ensure_voice_lock(film, role=role, shot=shot) if role and shot == bootstrap else None
        state.update(state="DOWNLOADED", sha256=digest, duration=duration, role=role, acceptance="PASS")
        _save_task(task, state)
        return {"ok": True, "shot": shot, "meaning": meaning, "voice": voice, "human_override": [override] if override else []}
    except Exception as exc:
        state.update(state="NEEDS_ACCEPTANCE", acceptance="FAIL", acceptance_error=str(exc))
        _save_task(task, state)
        raise


def override_shot(film: Path, shot: str, reason: str) -> dict:
    film = film.resolve()
    with _submission_lock(film):
        override = record_human_override(film, shot, reason)
        path = film / "tasks" / f"{shot}.task.json"
        state = read_strict_json(path) if path.is_file() else {}
        if state.get("state") == "NEEDS_ACCEPTANCE" and state.get("technical_decode") == "PASS":
            meaning = read_strict_json(film / "qa/H3-MEANING.json")["shots"][shot]
            accept_downloaded_shot(film, shot, asr_path=film / meaning["asr_path"])
        return override


def _planned_shot_sec(film: Path, shot: str) -> float:
    row = shot_row(film, shot)
    return row.get("audio_source_sec", row["sec"])


def _accept_attempt(film: Path, shot: str, provider: str) -> None:
    try:
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise AttemptFailed(str(exc)) from exc


def _run(
    film: Path,
    shot: str,
    duration: float | None = None,
    seed: int = 83,
    *,
    reroll: bool = False,
    provider: str = "auto",
    generation: dict | None = None,
) -> int:
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    pipeline_require(film, "h3_submit", shot=shot)
    row = shot_row(film, shot)
    planned = _planned_shot_sec(film, shot)
    if duration is None:
        duration = planned
    if not MIN_SHOT_SEC <= duration <= MAX_SHOT_SEC or duration != planned:
        raise ValueError(f"{shot}: requested duration={duration}s disagrees with planned {planned}s")
    taskf = film / "tasks" / f"{shot}.task.json"
    video = film / "shots" / f"{shot}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    state = read_strict_json(taskf) if taskf.is_file() else {}
    active_task_guard(taskf.parent, taskf)
    if state.get("state") in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        raise ValueError(f"{shot}: recover uncertain submission before reposting")
    if reroll and (video.is_file() or state):
        if state.get("task_id") and state.get("state") not in SUCCESS_STATES | FAILURE_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED"}:
            raise ValueError(f"{shot}: finish polling the active task before rerolling")
        archive_current_shot(film, shot, note="archived before reroll", clear_active=True)
        state = {}

    if state.get("task_id"):
        _validate_task_inputs(film, shot, state)
    if generation is not None and state and state.get("generation") != generation:
        raise ValueError(f"{shot}: existing attempt belongs to another generation run")
    if state.get("state") == "REJECTED":
        raise AttemptFailed(state.get("error") or f"{shot}: rejected by H3")
    if video.is_file():
        if state.get("state") not in SUCCESS_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED"}:
            raise ValueError(f"{shot}: existing untracked video; run accept-shot or use --reroll")
        if accepted_shot_errors(film, row):
            _accept_attempt(film, shot, provider)
        return 0

    if not state.get("task_id"):
        prompt, _, _, meta = _generation_inputs(film, row)
        role, bootstrap, _ = voice_requirements(film, shot)
        lint = lint_prompt(prompt, shot_id=shot, shot_sec=duration, is_first_shot=shot == bootstrap,
                           rules=load_brief_rules(film), silent=not role, mode=meta["generation_mode"]["mode"])
        for warning in lint["warnings"]:
            log(shot, "PROMPT_WARN", warning)
        if not lint["ok"]:
            raise ValueError("PROMPT LINT FAIL:\n  - " + "\n  - ".join(lint["errors"]))
        payload, submitted_meta = build_payload(film, shot, duration, seed=seed)
        if submitted_meta != meta:
            raise ValueError(f"{shot}: generation inputs changed during payload construction")
        key = api_key()
        state = {**meta, "state": "SUBMITTING", "shot": shot, "duration_requested": duration, "seed": seed,
                 "generation": generation, "task_id": None, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        _save_task(taskf, state)
        try:
            response = json.loads(req(key, "/v1/videos", "POST", payload, timeout=180))
            obj = response.get("data") or response
            tid = obj.get("taskId") or obj.get("task_id") or obj.get("id")
            if tid is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(tid)):
                raise ValueError("Submission response missing a valid task ID")
        except urllib.error.HTTPError as exc:
            err = exc.read(2000).decode("utf-8", "replace")
            state.update(state="REJECTED" if 400 <= exc.code < 500 else "UNCERTAIN_SUBMIT",
                         error=f"HTTP {exc.code}: {err[:500]}")
            _save_task(taskf, state)
            if state["state"] == "REJECTED":
                raise AttemptFailed(state["error"]) from exc
            raise
        except Exception as exc:
            state.update(state="UNCERTAIN_SUBMIT", error=f"{type(exc).__name__}: {exc}")
            _save_task(taskf, state)
            raise
        state.update(state="SUBMITTED", task_id=str(tid))
        _save_task(taskf, state)
        log(shot, "SUBMITTED", tid, meta["generation_mode"]["mode"])
    else:
        key = api_key()

    deadline = time.monotonic() + 3600
    status = state["state"]
    endpoint = "/v1/videos/" + state["task_id"]
    while time.monotonic() < deadline:
        try:
            raw = json.loads(req(key, endpoint, timeout=40))
            obj = raw.get("data") or raw
            next_status = str(obj.get("status", "")).upper()
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            log(shot, "POLL_ERROR", type(exc).__name__, str(exc)[:120])
            time.sleep(15)
            continue
        if next_status != status:
            log(shot, "STATUS", next_status)
        status = next_status
        state.update(state=status, last_polled_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        _save_task(taskf, state)
        recovered = None
        if status in FAILURE_STATES:
            state["terminal_error"] = obj
            if status == "FAILED":
                try:
                    recovered = _recover_false_failure(obj)
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    state["recovery_error"] = str(exc)
            _save_task(taskf, state)
            if not recovered:
                raise AttemptFailed(f"Remote failure: {json.dumps(obj, ensure_ascii=False)[:700]}")
        if status in SUCCESS_STATES or recovered:
            content = recovered or req(key, endpoint + "/file", timeout=300)
            part = video.with_suffix(".part")
            part.write_bytes(content)
            part.replace(video)
            if recovered:
                state["recovered_from_comfy"] = True
            state.update(state="NEEDS_ACCEPTANCE", file=str(video), download_sha256=file_sha256(video))
            _save_task(taskf, state)
            break
        time.sleep(12)
    else:
        raise ValueError("Timeout waiting for completion")

    _accept_attempt(film, shot, provider)
    candidate = archive_current_shot(film, shot, note="h3 completed download", clear_active=False)
    if candidate:
        log(shot, "CANDIDATE", candidate["candidate_id"])
    print(json.dumps({"ok": True, "shot": shot, "task_id": state["task_id"], "file": str(video)}, ensure_ascii=False))
    return 0


def run(film: Path, shot: str, duration: float | None = None, seed: int = 83, *, reroll: bool = False) -> int:
    film = Path(film).resolve()
    with _submission_lock(film):
        return _run(film, shot, duration, seed, reroll=reroll)


def generate(film: Path, *, shots: list[str] | None = None, base_seed: int = 83, provider: str = "auto") -> dict:
    film = Path(film).resolve()
    selected, skipped = [], []
    path = film / FAILURES_NAME
    with _submission_lock(film):
        pipeline_require(film, "h3_submit")
        rows = read_strict_json(film / PLAN_NAME)["shots"]
        known = {row["id"] for row in rows}
        if shots and set(shots) - known:
            raise ValueError("Unknown shots: " + ", ".join(sorted(set(shots) - known)))
        report = read_strict_json(path) if path.is_file() else {"shots": {}}
        for row in rows:
            sid = row["id"]
            if shots and sid not in shots:
                continue
            selected.append(sid)
            if not accepted_shot_errors(film, row):
                skipped.append(sid)
            else:
                items = load_candidates(film).get("shots", {}).get(sid, {}).get("items", [])
                attempts = [
                    {"seed": item["seed"], "candidate": item["video"] or item["task"], "issues": item["issues"]}
                    for item in items if item.get("issues") and (item.get("generation") or {}).get("base_seed") == base_seed
                ]
                for attempt in range(len(attempts), MAX_ATTEMPTS):
                    seed = base_seed + 1000 * attempt
                    taskf = film / "tasks" / f"{sid}.task.json"
                    if taskf.is_file():
                        active = read_strict_json(taskf)
                        if active.get("generation") == {"base_seed": base_seed, "attempt": attempt - 1} and attempts:
                            if active.get("state") not in FAILURE_STATES | {"NEEDS_ACCEPTANCE"}:
                                raise ValueError(f"{sid}: cannot replace a nonterminal submission")
                            archive_current_shot(film, sid, note="failed H3 attempt", issues=attempts[-1]["issues"], clear_active=True)
                    try:
                        _run(film, sid, seed=seed, provider=provider, generation={"base_seed": base_seed, "attempt": attempt})
                    except AttemptFailed as exc:
                        state = read_strict_json(taskf)
                        issues = state.get("visual_issues") or [str(exc)]
                        candidate = archive_current_shot(film, sid, note="failed H3 attempt", issues=issues,
                                                         clear_active=attempt + 1 < MAX_ATTEMPTS)
                        attempts.append({"seed": seed, "candidate": candidate["video"] or candidate["task"], "issues": issues})
                    else:
                        break
                else:
                    report["shots"][sid] = attempts
                    write_json(path, report)
                    return {"ok": False, "shot": sid, "failures": str(path), "attempts": attempts}
            if sid in report["shots"]:
                del report["shots"][sid]
                write_json(path, report)
        complete = all(not accepted_shot_errors(film, row) for row in rows)
    return {"ok": True, "shots": selected, "skipped": skipped, "complete": complete}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    reroll = False
    if "--reroll" in argv:
        reroll = True
        argv.remove("--reroll")
    if len(argv) < 2:
        print(
            "Usage: h3_submit.py FILM_DIR SHOT [DURATION] [SEED] [--reroll]",
            file=sys.stderr,
        )
        return 3
    film = Path(argv[0])
    shot = argv[1]
    duration = float(argv[2]) if len(argv) > 2 else None
    seed = int(argv[3]) if len(argv) > 3 else 83
    return run(film, shot, duration, seed=seed, reroll=reroll)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
