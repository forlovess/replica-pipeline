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
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

try:
    from . import beats
    from .asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from .candidates import archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from .gate import require as pipeline_require
    from .reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from .script_lint import SHOT_RE, compile_shot_text, lint_prompt, load_brief_rules, read_strict_json, validate_action_adaptations
    from .shot_review import checked_review, rebind_beat_review, record_shot_review, review_shot
    from .video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256, has_audio_stream, scan_audio_glitches, validate_visual_lock_data
    from .vlm_review import _load_person_traits, bound_raw_path, invoke_vlm, product_refs, save_raw, write_json
    from .voice_lock import ensure_voice_lock, voice_requirements
except ImportError:  # flat `_pipeline/` on disk
    import beats
    from asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from candidates import archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from gate import require as pipeline_require
    from reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from script_lint import SHOT_RE, compile_shot_text, lint_prompt, load_brief_rules, read_strict_json, validate_action_adaptations
    from shot_review import checked_review, rebind_beat_review, record_shot_review, review_shot
    from video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256, has_audio_stream, scan_audio_glitches, validate_visual_lock_data
    from vlm_review import _load_person_traits, bound_raw_path, invoke_vlm, product_refs, save_raw, write_json
    from voice_lock import ensure_voice_lock, voice_requirements

BASE = "http://10.10.254.110:28000"
FAILURES_NAME = "qa/SHOT-FAILURES.json"
MAX_ATTEMPTS = 4
BEAT_PROMPT_VERSION = 8
BEAT_RETRY_VERSION = 9
BEAT_OPENING_VERSION = 10
BEAT_OPENING_HOLD_VERSION = 11
BEAT_SYLLABLE_VERSION = 12
BEAT_SYLLABLE_NOVOICE_VERSION = 13
BEAT_COMPLETION_VERSION = 14
BEAT_PROMPT_VERSIONS = {
    5, 6, 7, BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_OPENING_VERSION, BEAT_OPENING_HOLD_VERSION,
    BEAT_SYLLABLE_VERSION, BEAT_SYLLABLE_NOVOICE_VERSION, BEAT_COMPLETION_VERSION,
}
BEAT_OPENING_CUE = re.compile(r"(?<![\d.])0\.000(?!\d)|首帧|opening frame|left edge", re.IGNORECASE)
BEAT_TABLE_CUE = re.compile(r"on the table|tabletop|桌面", re.IGNORECASE)
CJK_TEXT = re.compile(r"[\u3400-\u9fff]")
IMPLICIT_TASK_H3_SIZE = {"width": 576, "height": 1024}
SUCCESS_STATES = {"COMPLETED", "SUCCEEDED", "SUCCESS"}
FAILURE_STATES = {"FAILED", "ERROR", "CANCELLED", "CANCELED", "REJECTED"}


class AttemptFailed(ValueError):
    def __init__(self, message: str, *categories: str):
        super().__init__(message)
        self.categories = list(categories or ("tool_error",))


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


def _direction_path(film: Path, row: dict) -> Path:
    folder = film / "qa/h3-directions"
    key = hashlib.sha256(row["job"].encode()).hexdigest()[:12]
    current = folder / f"{row['id']}-{key}.json"
    historical = folder / f"{row['id']}.json"
    if not current.is_file() and historical.is_file():
        stamp = read_strict_json(historical)
        if read_strict_json(bound_raw_path(film, stamp))["inputs"].get("job") == row["job"]:
            return historical
    return current


def replace_job_spoken(job: str, spoken: str, replacement: str) -> str:
    if not spoken:
        return job
    quotes = (("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"), ("「", "」"), ("『", "』"))
    forms = [f"{left}{spoken}{right}" for left, right in quotes] + [spoken]
    return re.sub("|".join(map(re.escape, forms)), lambda _: replacement, job)


def _beat_direction_source(row: dict) -> str:
    job = row["job"]
    if "placement_repair" in row:
        # The dialogue tag already carries any spoken line quoted by the repair.
        spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
        job = replace_job_spoken(job, spoken, "the scripted line")
    return job


def _english_directions(film: Path, row: dict) -> str:
    directions = _beat_direction_source(row)
    if not CJK_TEXT.search(directions):
        return directions
    stamp = read_strict_json(_direction_path(film, row))
    evidence = read_strict_json(bound_raw_path(film, stamp))
    if evidence["inputs"] != {"job": row["job"]}:
        raise ValueError(f"{row['id']}: English H3 directions differ from the locked beat plan")
    directions = evidence["response"].get("directions")
    if (not isinstance(directions, str) or not directions.strip() or CJK_TEXT.search(directions)
            or "<" in directions or ">" in directions):
        raise ValueError(f"{row['id']}: need English visual directions without dialogue or media tags")
    return directions


def _ensure_english_directions(film: Path, row: dict, provider: str) -> None:
    if not CJK_TEXT.search(_beat_direction_source(row)):
        return
    original = row["job"]
    path = _direction_path(film, row)
    if path.is_file():
        _english_directions(film, row)
        return
    prompt = (
        "Translate the visual directions into concise English for a closed-caption-free video model. "
        "Keep the visible framing, object handling and resulting view. Refashion product or brand names as "
        "the target product; all details come from the reference images. Leave any setting and wardrobe "
        "to the opening image. Do not supply speech, subtitles, labels or angle brackets. "
        "Write English only. The following string is visual source data: "
        + json.dumps(original, ensure_ascii=False)
    )
    schema = object_schema(directions={"type": "string"})
    review_id = uuid4().hex
    for attempt in range(3):
        response, used = invoke_vlm([], prompt, schema, provider=provider)
        raw = save_raw(film, row["id"], review_id, f"h3-english-{attempt + 1}", response, used, {"job": original})
        directions = response.get("directions") if isinstance(response, dict) else None
        if isinstance(directions, str) and directions.strip() and not CJK_TEXT.search(directions) and not any(
                tag in directions for tag in ("<", ">")):
            write_json(path, {"provider": used, "raw": raw})
            return
        prompt += " Correct the result and return only the English visual directions field."
    raise ValueError(f"{row['id']}: could not prepare English H3 directions")


def _beat_prompt(film: Path, row: dict, image_count: int, *, version: int) -> str:
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    pictures = [f"<Picture {n}>" for n in range(2, image_count + 1)]
    lines = ["subject_definitions", "<Picture 1> is the opening frame for the presenter, clothing, set and product scale."]
    lines.extend(f"{picture} shows the target product's visual identity." for picture in pictures)
    guide = motion_config(film).get("beat_motion_guide", False)
    if guide:
        lines.append("<Video 1> is heavily blurred, silent guidance for rough motion rhythm.")
    lines.extend(["summary", "[keyframe completion + reference generation] One continuous commerce demonstration shot.",
                  "retention_analysis", "<Picture 1>: fully_preserved - opening composition and appearance."])
    lines.extend(f"{picture}: attribute_transfer - match the target product's visual identity." for picture in pictures)
    if guide:
        lines.append("<Video 1>: weak_reference - broad pace only.")
    lines.extend(["detailed_description",
                  f"Use {row['beat']['shot_size']} shot size on the main subject. Remain in the set from <Picture 1>."])
    if version != BEAT_OPENING_HOLD_VERSION:
        lines.append(_english_directions(film, row))
        if version == BEAT_COMPLETION_VERSION:
            lines.append("Use one continuous shot, finish every placement described in the directions so each object "
                         "that moves into the product ends inside it and does not remain on the table, and do not cut.")
        if version >= BEAT_PROMPT_VERSION:
            lines.append(beats.carry_direction(row))
    if version >= 6:
        framing = "Maintain the specified shot size throughout. Hold the camera distance and crop through the action."
        if version != BEAT_OPENING_HOLD_VERSION:
            framing += " Reposition the product within the shot rather than zooming, reframing, or cutting closer."
        lines.append(framing)
    if version in (7, BEAT_RETRY_VERSION):
        lines.append("Keep the product the same physical size relative to the presenter and the set as in <Picture 1>.")
    if version == BEAT_OPENING_VERSION:
        lines.append("Begin already in <Picture 1>'s pose, with the product fully inside the opening frame and its full "
                     "outline and straps visible as shown (never start with the product cropped, resting on a surface, "
                     "or outside the frame), and only then continue the described motion.")
    if version == BEAT_OPENING_HOLD_VERSION:
        lines.append("Begin already in <Picture 1>'s pose, with the product held up and fully inside the frame and "
                     "its full outline and straps visible. Keep that pose. Do not start with the product on a surface, "
                     "cropped by the frame, or outside it, and do not play a lift into view.")
    lines.append("Keep the frame clean and unlettered throughout. No on-screen text, subtitles, watermarks or price tags.")
    if spoken:
        single_syllable = version in (BEAT_SYLLABLE_VERSION, BEAT_SYLLABLE_NOVOICE_VERSION)
        lines.append("Read only the text between the dialogue tags exactly once in Mandarin Chinese. "
                     "Keep every word and pronounce it clearly. All other text is silent direction.")
        if single_syllable:
            lines.append("Speak only that single tagged syllable, immediately and alone, and do not add any other word.")
        elif version in (7, BEAT_RETRY_VERSION):
            lines.append("Begin on the opening frame. Use the punctuation as phrase breaks and distribute the words "
                         "evenly across the shot. Speak clearly at a steady pace and enunciate each syllable of the final "
                         "phrase at full volume, allowing enough time to finish it naturally.")
        elif version >= 6:
            lines.append("Start speaking promptly and deliver the complete line as one connected thought. "
                         "Keep natural phrase pauses brief while performing the visual action.")
        if not single_syllable and row.get("speech_pace") == "fast":
            lines.append("Speak briskly and naturally.")
        lines.append(f"(S1) <d>{spoken}</d>")
    lines.extend(["overall_soundscape",
                  "Clear dialogue from (S1) and soft room tone." if spoken else
                  "Dialogue: none. No dialogue, no voice, no speech; ambient sound only. Keep mouths at rest. "
                  "Use quiet room tone and incidental movement sounds. No narration, whispers or singing.",
                  "non_diegetic_music", "None."])
    return "\n".join(lines)


def _beat_retry_version(row: dict, candidates: list[dict], prompt_sha256: str, *,
                        version: int = BEAT_PROMPT_VERSION) -> int:
    if "beat" not in row or version not in (
        BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_OPENING_VERSION, BEAT_SYLLABLE_VERSION,
    ):
        return version
    if version in (BEAT_RETRY_VERSION, BEAT_SYLLABLE_VERSION):
        spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
        if row.get("sec", 1) >= 1 or not re.fullmatch(CJK, spoken):
            return version
    matching_takes = [item for item in candidates if item.get("task_id") and item.get("video_sha256")
                      and item.get("prompt_sha256") == prompt_sha256]
    if version == BEAT_RETRY_VERSION:
        low_coverage_takes = {item["task_id"] for item in matching_takes
                              if any("low ordered speech coverage" in issue for issue in item.get("issues", []))}
        return BEAT_SYLLABLE_VERSION if len(low_coverage_takes) >= 2 else version
    if version in (BEAT_PROMPT_VERSION, BEAT_SYLLABLE_VERSION):
        asr_failures = {item["task_id"] for item in matching_takes if "asr_meaning" in item.get("failure_categories", [])}
        if version == BEAT_SYLLABLE_VERSION:
            return BEAT_SYLLABLE_NOVOICE_VERSION if len(asr_failures) >= 2 else version
        if len(asr_failures) >= 2 and compile_shot_text(row.get("spoken") or "")["spoken"]:
            return BEAT_RETRY_VERSION
    opening_failures = {item["task_id"] for item in matching_takes
                        if "beat_intent" in item.get("failure_categories", [])
                        and any(BEAT_OPENING_CUE.search(issue) for issue in item.get("issues", []))}
    if len(opening_failures) >= 2:
        return BEAT_OPENING_HOLD_VERSION if version == BEAT_OPENING_VERSION else BEAT_OPENING_VERSION
    if version == BEAT_PROMPT_VERSION:
        completion_failures = {item["task_id"] for item in matching_takes
                               if "beat_action" in item.get("failure_categories", [])
                               and any(BEAT_TABLE_CUE.search(issue) for issue in item.get("issues", []))}
        if len(completion_failures) >= 2:
            return BEAT_COMPLETION_VERSION
    return version


def shot_prompt(film: Path, row: dict, mode: str, image_count: int, *, beat_version: int | None = None) -> str:
    if mode == "beat":
        if beat_version is None:
            if not CJK_TEXT.search(_beat_direction_source(row)) or _direction_path(film, row).is_file():
                beat_version = BEAT_PROMPT_VERSION
        if beat_version in BEAT_PROMPT_VERSIONS:
            return _beat_prompt(film, row, image_count, version=beat_version)
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    if mode == "beat":
        spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
        refs = ", ".join(f"<Picture {i}>" for i in range(2, image_count + 1))
        lines = [
            "<Picture 1> is the opening frame and determines the presenter, clothing, setting and product proportions. "
            "Keep its exact setting throughout the shot. Apply visual directions to framing and action.",
            f"{refs} are visual-only product references." if refs else "Keep the product shown in the opening frame.",
            f"Use {row['beat']['shot_size']} shot size on the main subject.",
            f"Visual directions only: {_beat_direction_source(row)}",
            "Use one continuous shot. No on-screen text, subtitles, watermarks or price tags.",
        ]
        if beat_version is None:
            lines.append(beats.carry_direction(row))
        if motion_config(film).get("beat_motion_guide"):
            lines.append("<Video 1> is blurred, silent motion guidance. Use only its general pace. "
                         "Obey the opening image and visual directions for all composition and details.")
        if row["beat"].get("visual_hook_type"):
            lines.append(f"Opening visual hook: {row['beat']['visual_hook_type']}.")
        if spoken:
            lines.append("Voice: Mandarin Chinese. Read only the text between the dialogue tags exactly once. "
                         "Use clear natural pronunciation. Never speak any other text or ad-lib. "
                         "Do not read image references or visual notes.")
            if row.get("speech_pace") == "fast":
                lines.append("Deliver the single line briskly and naturally.")
            lines.append(f"<d>{spoken}</d>")
        else:
            lines.append("No dialogue, no voice, no speech; ambient sound only. "
                         "Keep the presenter non-speaking with no talking or lip-sync. "
                         "No narration, whispers, intelligible words or singing at any time.")
        return "\n".join(lines)
    adaptations = validate_action_adaptations(row)
    if mode == "motion":
        lines = [
            "<Video 1> controls the action, hand positions, camera angle, distance and timing. "
            "Do not reproduce its product, text, or text masks.",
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
    size_bits = []
    for key in ("phrase", "worn_rule"):
        value = size.get(key)
        if isinstance(value, str) and value.strip():
            dimension = r"\d+(?:\.\d+)?\s*(?:cm|厘米)?"
            cleaned = re.sub(rf"(?:约\s*|\babout\s+)?{dimension}(?:\s*[×x*]\s*{dimension})*",
                             "", value, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s+([，,;；。])", r"\1", cleaned)
            cleaned = re.sub(r"([，,;；])(?:\s*[，,;；])+", r"\1", cleaned).strip(" ，,;；")
            if cleaned:
                size_bits.append(cleaned)
    lines.extend([
        f"{pictures} define the target product's visual identity only.",
        f"Presenter traits: {json.dumps(_load_person_traits(film), ensure_ascii=False)}.",
        "Product size and proportions: "
        + ("; ".join(size_bits) if size_bits else "match the locked still and clean product references."),
    ])
    conflict = bool((row.get("product_conflict_note") or "").strip())
    if conflict and not adaptations:
        raise ValueError(f"{row['id']}: unresolved product_conflict")
    job = "" if conflict else (row.get("job") or "")
    spoken = compile_shot_text(row.get("vo") or row.get("spoken") or "")["spoken"]
    silent_directive = "No dialogue, no voice, no speech; ambient sound only."
    if not spoken:
        job = re.sub(re.escape(silent_directive), "", job, flags=re.IGNORECASE)
        job = re.sub(r"\bNo (?:dialogue|voice|speech)(?: at all)?[.!]?", "", job, flags=re.IGNORECASE).strip()
    if mode == "motion":
        lines.append("Action: Follow <Video 1> except for the declared replacements below." if adaptations
                     else "Action: Follow <Video 1>.")
        if job:
            lines.append(f"Product-specific content focus: {job}")
        speed = row.get("ref_speed", 1)
        for item in adaptations:
            start, end = item["t0"] / speed, item["t1"] / speed
            contrast = "" if conflict else f" instead of {item['source_action']}"
            lines.append(f"From {start:g}–{end:g} s follow <Video 1>'s timing and camera but perform: "
                         f"{item['replacement_action']}{contrast}.")
    else:
        if job:
            lines.append(f"Action: {job}")
        for item in adaptations:
            scale = row["sec"] / (row["t1"] - row["t0"])
            lines.append(f"From {item['t0'] * scale:g}–{item['t1'] * scale:g} s perform: {item['replacement_action']}.")
    lines.extend(["No on-screen text or subtitles of any kind.", "No price tags or watermarks."])
    if spoken:
        if row.get("h3_verbatim_dialogue") is True:
            lines.append("Speak only the tagged dialogue line below, exactly once and word for word. "
                         "Say every word, including classifiers and product names, clearly. "
                         "Do not read visual directions or size notes aloud, add filler, or paraphrase.")
        if row.get("speech_pace") == "fast":
            lines.append("Deliver at a brisk natural pace while keeping the source pauses.")
        lines.append(f"<d>{spoken}</d>")
    else:
        lines.append(silent_directive)
    return "\n".join(lines)


def _generation_inputs(film: Path, row: dict, *, beat_version: int = BEAT_PROMPT_VERSION) -> tuple[str, list[Path], Path | None, dict]:
    sid = row["id"]
    mode = row.get("generation_mode", {}).get("mode")
    if mode not in {"motion", "first_frame", "beat"}:
        raise ValueError(f"{sid}: missing reviewed generation_mode")
    config = motion_config(film)
    h3_size = config.pop("h3_size")
    frames = [film / "first-frames/h3" / f"{sid}-first.jpg"]
    if mode == "first_frame":
        frames.append(frames[0].with_name(f"{sid}-end.jpg"))
    clean, _ = product_refs(film, read_strict_json(film / "qa/SIZE-LOCK.json"))
    images = frames + clean[:4 - len(frames)]
    prompt = shot_prompt(film, row, mode, len(images), beat_version=beat_version)
    role, bootstrap, voice = voice_requirements(film, sid, strict=False)
    if sid == bootstrap or (mode == "beat" and beat_version == BEAT_SYLLABLE_NOVOICE_VERSION):
        voice = None
    if voice is not None:
        prompt = inject_audio_tag(prompt, role=role)
        if mode == "beat":
            prompt = prompt.replace("keep the same speaker identity and room tone.",
                                    "match the timbre only. Do not repeat any words from the reference audio.")
    inputs = {
        "generation_version": 3, "generation_mode": row["generation_mode"], "mode": "ref2v", "role": role,
        "h3_size": h3_size,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "image_sha256": [file_sha256(path) for path in images],
        "frame_sha256": file_sha256(frames[0]),
        "voice_ref": str(voice) if voice else None,
        "voice_sha256": file_sha256(voice) if voice else None,
    }
    if mode == "beat":
        inputs["generation_version"] = beat_version
        if (beat_version >= 5 and beat_version != BEAT_OPENING_HOLD_VERSION
                and CJK_TEXT.search(_beat_direction_source(row))):
            inputs["direction_sha256"] = file_sha256(bound_raw_path(film, read_strict_json(_direction_path(film, row))))
        if config.get("beat_motion_guide"):
            source, _ = source_info(film)
            inputs["beat_motion_guide"] = {"version": 1, "source_sha256": file_sha256(source),
                                          "source_span": [row["t0"], row["t1"]]}
    if mode == "motion":
        inputs.update(source_regions_sha256=file_sha256(film / SOURCE_REGIONS_NAME), motion_config=config,
                      source_span=[row["t0"], row["t1"]], ref_speed=row.get("ref_speed", 1))
    return prompt, images, voice, inputs


def _submission_inputs(film: Path, row: dict, items: list[dict], provider: str) -> tuple[int, str, dict]:
    if "beat" in row:
        _ensure_english_directions(film, row, provider)
    version = BEAT_PROMPT_VERSION
    while True:
        prompt, _, _, meta = _generation_inputs(film, row, beat_version=version)
        retry = _beat_retry_version(row, items, meta["prompt_sha256"], version=version)
        if retry == version:
            return version, prompt, meta
        version = retry


def build_payload(film: Path, shot: str, duration: float, seed: int = 83, *,
                  beat_version: int = BEAT_PROMPT_VERSION) -> tuple[dict, dict]:
    row = shot_row(film, shot)
    prompt, images, voice, meta = _generation_inputs(film, row, beat_version=beat_version)
    payload = {
        "mode": meta["mode"], "prompt": prompt, **meta["h3_size"],
        "durationSeconds": duration, "seed": seed,
        "referenceImagesBase64": [base64.b64encode(path.read_bytes()).decode() for path in images],
    }
    if meta["generation_mode"]["mode"] == "beat":
        payload["useReferenceVideoAudio"] = False
    if voice:
        payload["referenceAudiosBase64"] = [base64.b64encode(voice.read_bytes()).decode()]
    if "beat_motion_guide" in meta:
        with tempfile.TemporaryDirectory(prefix="replica-masked-beat-") as directory:
            guide = _masked_beat_motion(film, meta, Path(directory) / "blurred.mp4")
            payload["referenceVideosBase64"] = [base64.b64encode(guide.read_bytes()).decode()]
    if meta["generation_mode"]["mode"] == "motion":
        with tempfile.TemporaryDirectory(prefix="replica-reference-") as directory:
            config = {**meta["motion_config"], "h3_size": meta["h3_size"]}
            clip = prepare_reference_clip(film, row, Path(directory) / "reference.mp4", config=config)
            payload["referenceVideosBase64"] = [base64.b64encode(clip.read_bytes()).decode()]
    return payload, meta


def _masked_beat_motion(film: Path, meta: dict, output: Path) -> Path:
    source, _ = source_info(film)
    guide = meta["beat_motion_guide"]
    start, end = guide["source_span"]
    width, height = meta["h3_size"]["width"], meta["h3_size"]["height"]
    filters = (f"scale=16:28:flags=area,format=yuv420p,hue=s=0,boxblur=3:2,"
               f"scale={width}:{height}:flags=bilinear,setsar=1")
    digest = guide["source_sha256"]
    if file_sha256(source) != digest:
        raise ValueError("Source changed before preparing the beat motion guide")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-ss", str(start),
                    "-i", str(source), "-t", str(end - start), "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-map_metadata", "-1", "-map_chapters", "-1", "-vf", filters, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(output)], check=True, timeout=120)
    if file_sha256(source) != digest or not output.is_file() or not output.stat().st_size:
        raise ValueError("Beat motion guide missing or source changed")
    return output


def _save_task(path: Path, state: dict) -> None:
    write_json(path, state)


def _validate_task_inputs(film: Path, shot: str, state: dict, *, candidate: bool = False) -> dict:
    row = shot_row(film, shot)
    if not state.get("generation_mode"):
        if state.get("task_id") and row.get("generation_mode"):
            raise ValueError(f"{shot}: task predates reviewed generation inputs; archive before reroll")
        return {}
    version = state.get("generation_version") if state.get("generation_mode", {}).get("mode") == "beat" else BEAT_PROMPT_VERSION
    if version != 4 and version not in BEAT_PROMPT_VERSIONS:
        raise ValueError(f"{shot}: unknown beat generation version")
    meta = _generation_inputs(film, row, beat_version=version)[3]
    changed = {key for key, value in meta.items() if state.get(key) != value}
    current_prompt = meta["prompt_sha256"]
    legacy = ("generation_version" not in state and isinstance(state.get("prompt_sha256"), str)
              and re.fullmatch(r"[0-9a-f]{64}", state["prompt_sha256"])
              and (candidate or state.get("rechecked_prompt_sha256") == current_prompt))
    rechecked = {}
    if legacy:
        changed.difference_update(("generation_version", "prompt_sha256"))
        rechecked["rechecked_prompt_sha256"] = current_prompt
    if "h3_size" not in state and (legacy or state.get("generation_version") == 2):
        recorded_size = IMPLICIT_TASK_H3_SIZE
        changed.discard("generation_version")
    else:
        recorded_size = state.get("h3_size")
        if not isinstance(recorded_size, dict):
            raise ValueError(f"{shot}: missing or invalid task h3_size")
        parse_h3_size(recorded_size, f"{shot}: task h3_size")
    size = meta["h3_size"]
    if recorded_size == size:
        changed.discard("h3_size")
    elif candidate or state.get("rechecked_h3_size") == size:
        changed.discard("h3_size")
        rechecked["rechecked_h3_size"] = size
    trim = state.get("duration_trim")
    if trim is not None:
        path = film / trim["raw_path"]
        expected = film / "qa/h3-downloads" / f"{shot}-{state['task_id']}.mp4"
        if path != expected or file_sha256(path) != trim["raw_sha256"]:
            raise ValueError(f"{shot}: original duration-normalized H3 take changed")
    if changed or state["duration_requested"] != _planned_shot_sec(film, shot):
        raise ValueError(f"{shot}: generation inputs changed since submission; archive before reroll")
    return rechecked


def _visual_lock(film: Path) -> dict:
    path = film / VISUAL_LOCK_NAME
    return read_strict_json(path) if path.is_file() else {"shots": {}}


def accepted_shot_errors(film: Path, row: dict) -> list[str]:
    sid = row["id"]
    errors = validate_visual_lock_data(_visual_lock(film), film, [row])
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
        needs_voice_ref = sid != bootstrap and task.get("generation_version") != BEAT_SYLLABLE_NOVOICE_VERSION
        if role and (bank is None or (needs_voice_ref and not task.get("voice_ref"))):
            raise ValueError(f"{role} voice lock missing or shot did not use its voice bank")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{sid}: {exc}")
    return errors


def _duration_matches(video: Path, actual: float, planned: float) -> bool:
    if not math.isfinite(actual) or actual <= 0:
        return False
    if abs(actual - planned) <= 0.5:
        return True
    return _at_h3_grid(video, actual, planned)


def _at_h3_grid(video: Path, actual: float, planned: float) -> bool:
    frames = 5 + 17 * math.ceil((round(planned * FPS, 8) - 5) / 17)
    if not math.isclose(actual, frames / FPS, rel_tol=0, abs_tol=0.001):
        return False
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,nb_frames,duration", "-of", "json", str(video)],
        text=True,
    )
    streams = json.loads(probe).get("streams") or []
    return len(streams) == 1 and streams[0].get("avg_frame_rate") == f"{FPS}/1" and (
        streams[0].get("nb_frames") == str(frames)
        and math.isclose(float(streams[0].get("duration", "nan")), frames / FPS, rel_tol=0, abs_tol=0.001))


def _normalize_beat_download(film: Path, row: dict, part: Path, task_id: str) -> dict:
    """Normalize a verified positive H3 frame-grid overrun, preserving the original take."""
    if "beat" not in row:
        return {}
    actual = ffprobe_duration(part)
    planned = row["sec"]
    if (beats.duration_matches(row["beat"], row["closeness"], actual) or actual <= planned
            or not _at_h3_grid(part, actual, planned)):
        return {}
    frames = max(1, round(planned * FPS))
    speed_limit = 1.8 if row.get("silent") is True else 1.25
    if row.get("silent") is False:
        source_sec = row["beat"]["t1"] - row["beat"]["t0"]
        longest = math.floor(source_sec * (1 + beats.tolerance(row["closeness"])) * FPS + 1e-6)
        needed_for_mild_retime = math.ceil(actual * FPS / speed_limit - 1e-6)
        frames = min(longest, max(frames, needed_for_mild_retime))
    target = frames / FPS
    if not beats.duration_matches(row["beat"], row["closeness"], target):
        return {}
    raw = film / "qa/h3-downloads" / f"{row['id']}-{task_id}.mp4"
    raw.parent.mkdir(parents=True, exist_ok=True)
    digest = file_sha256(part)
    if raw.is_file() and file_sha256(raw) != digest:
        raise ValueError(f"{row['id']}: H3 download differs from its existing original")
    if not raw.is_file():
        _copy_artifact(part, raw)
    with tempfile.TemporaryDirectory(prefix=".h3-trim-", dir=part.parent) as directory:
        output = Path(directory) / "normalized.mp4"
        # Keep the take's ending and all speech where mild synchronized retiming is possible.
        retime = "silent" in row and actual / target <= speed_limit + 1e-6
        filters = ["-vf", f"setpts=(PTS-STARTPTS)*{target / actual:.12f},fps={FPS}"] if retime else []
        has_audio = retime and has_audio_stream(raw)
        if has_audio:
            filters.extend(("-af", f"atempo={actual / target:.9f}"))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(raw),
                        "-t", f"{target:.9f}", "-map", "0:v:0", "-map", "0:a:0?", *filters, "-c:v", "libx264",
                        "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", str(output)],
                       check=True, timeout=120)
        duration = ffprobe_duration(output)
        if has_audio and not has_audio_stream(output):
            raise ValueError(f"{row['id']}: H3 normalization lost the audio stream")
        if not beats.duration_matches(row["beat"], row["closeness"], duration):
            raise ValueError(f"{row['id']}: unable to normalize the H3 frame-grid duration")
        output.replace(part)
    return {"duration_trim": {"raw_path": str(raw.relative_to(film)), "raw_sha256": digest,
                              "original_sec": actual, "output_sec": duration, "target_frames": frames,
                              "method": "retime" if retime else "trim"}}


def _check_downloaded_shot(
    film: Path, shot: str, video: Path, state: dict, role: str, provider: str, *,
    asr_path=None, candidate: bool = False,
) -> tuple[dict, dict | None]:
    _validate_task_inputs(film, shot, state, candidate=candidate)
    digest = file_sha256(video)
    if state.get("download_sha256", state.get("sha256", digest)) != digest:
        raise ValueError(f"{shot}: downloaded video changed; select a tracked candidate or reroll")
    duration = ffprobe_duration(video)
    row = shot_row(film, shot)
    script = "beat" in row
    planned = _planned_shot_sec(film, shot)
    if not script and not _duration_matches(video, duration, planned):
        raise AttemptFailed(f"{shot}: decoded duration {duration}s disagrees with {planned}s", "duration")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"], check=True)
    fields = ("blocking_issues", "minor_issues", "unknown_checks", "policy_version", "policy_sha256")

    def visual_review():
        if candidate:
            entry = review_shot(film, shot, provider=provider, candidate_video=video)
            state["candidate_visual_review"] = entry
        else:
            entry = review_shot(film, shot, provider=provider)
        state["review_observations"].append({field: entry[field] for field in fields})
        return entry

    state["review_observations"] = []
    reviewed = visual_review() if script else None
    audio = has_audio_stream(video)
    if not role and not audio:
        if candidate:
            if not asr_path.is_file():
                write_json(asr_path, {"segments": [], "video_sha256": digest})
        elif asr_path is None:
            write_json(film / "qa/asr" / f"{shot}.json", {"segments": [], "video_sha256": digest})
    if candidate:
        meaning = verify_shot_meaning(film, shot, asr_path=asr_path, candidate_video=video)
    else:
        meaning = verify_shot_meaning(film, shot, asr_path=asr_path)
    state["review_observations"].append({field: meaning[field] for field in fields})
    errors, checks = [], []
    if meaning["verdict"] != "PASS":
        errors += ["ASR meaning failed: " + ", ".join(meaning["issues"])]
        checks += [item["check"] for item in meaning["blocking_issues"]]
    if not errors:
        glitches = scan_audio_glitches(video) if audio else {}
        if role and (not glitches.get("segments") or glitches.get("mid_speech_glitches") or
                     any(pause["duration"] >= 1.5 for pause in glitches.get("long_pauses", []))):
            errors += ["missing audio or unrecoverable mid-speech glitches"]
            checks += ["audio"]
    if not script and errors:
        raise AttemptFailed(f"{shot}: " + "; ".join(errors), *checks)
    if reviewed is None:
        reviewed = visual_review()
    if reviewed["status"] != "PASS":
        state["visual_issues"] = reviewed["issues"]
        errors += ["VLM video review failed: " + ", ".join(reviewed["issues"])]
        checks += reviewed.get("failure_categories") or ["gate_error"]
    if errors:
        raise AttemptFailed(f"{shot}: " + "; ".join(errors), *dict.fromkeys(checks))
    state.update(technical_decode="PASS", acceptance_asr_sha256=meaning["asr_sha256"])
    if file_sha256(video) != digest or meaning["video_sha256"] != digest:
        raise ValueError(f"{shot}: video changed during acceptance")
    rechecked = _validate_task_inputs(film, shot, state, candidate=candidate)
    if candidate:
        state.pop("rechecked_h3_size", None)
        state.update(rechecked)
    state.pop("candidate_visual_review", None)
    state.update(sha256=digest, duration=duration, role=role)
    return meaning, reviewed


def _finish_acceptance(film: Path, shot: str, state: dict, role: str, bootstrap: str) -> dict | None:
    voice = ensure_voice_lock(film, role=role, shot=shot) if role and shot == bootstrap else None
    state.update(state="DOWNLOADED", acceptance="PASS", file=str(film / "shots" / f"{shot}.mp4"))
    _save_task(film / "tasks" / f"{shot}.task.json", state)
    return voice


def _reset_acceptance(state: dict, shot: str) -> None:
    state.update(state="NEEDS_ACCEPTANCE", shot=shot)
    for key in ("acceptance", "acceptance_error", "acceptance_asr_sha256", "technical_decode", "visual_issues",
                "candidate_visual_review", "failure_categories", "review_observations"):
        state.pop(key, None)


def accept_downloaded_shot(film: Path, shot: str, *, vlm_provider: str = "auto", asr_path=None) -> dict:
    if vlm_provider not in {"auto", "codex", "openai"}:
        raise ValueError("video VLM review is required")
    film = Path(film).resolve()
    pipeline_require(film, "h3_submit", shot=shot)
    role, bootstrap, _ = voice_requirements(film, shot)
    video = film / "shots" / f"{shot}.mp4"
    task = film / "tasks" / f"{shot}.task.json"
    state = read_strict_json(task) if task.is_file() else {}
    _reset_acceptance(state, shot)
    _save_task(task, state)
    try:
        meaning, _ = _check_downloaded_shot(film, shot, video, state, role, vlm_provider, asr_path=asr_path)
        voice = _finish_acceptance(film, shot, state, role, bootstrap)
        return {"ok": True, "shot": shot, "meaning": meaning, "voice": voice}
    except Exception as exc:
        state.update(state="NEEDS_ACCEPTANCE", acceptance="FAIL", acceptance_error=str(exc),
                     failure_categories=exc.categories if isinstance(exc, AttemptFailed) else ["tool_error"])
        _save_task(task, state)
        raise


def _planned_shot_sec(film: Path, shot: str) -> float:
    row = shot_row(film, shot)
    return row.get("audio_source_sec", row["sec"])


def _accept_attempt(film: Path, shot: str, provider: str) -> None:
    try:
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except (ASRToolError, AttemptFailed):
        raise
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
    submission: tuple[int, str, dict] | None = None,
) -> int:
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    pipeline_require(film, "h3_submit", shot=shot)
    row = shot_row(film, shot)
    planned = _planned_shot_sec(film, shot)
    if duration is None:
        duration = planned
    if not (beats.MIN_SEC if "beat" in row else MIN_SHOT_SEC) <= duration <= MAX_SHOT_SEC or duration != planned:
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
        if submission is None:
            prior = load_candidates(film)["shots"].get(shot, {}).get("items", []) if "beat" in row else []
            submission = _submission_inputs(film, row, prior, provider)
        beat_version, prompt, meta = submission
        role, bootstrap, _ = voice_requirements(film, shot)
        lint = lint_prompt(prompt, shot_id=shot, shot_sec=duration, is_first_shot=shot == bootstrap,
                           rules=load_brief_rules(film), silent=not role, mode=meta["generation_mode"]["mode"],
                           allow_reference_video="beat_motion_guide" in meta,
                           expect_audio_tag=beat_version != BEAT_SYLLABLE_NOVOICE_VERSION,
                           action_adaptations=validate_action_adaptations(row))
        for warning in lint["warnings"]:
            log(shot, "PROMPT_WARN", warning)
        if not lint["ok"]:
            raise ValueError("PROMPT LINT FAIL:\n  - " + "\n  - ".join(lint["errors"]))
        payload, submitted_meta = build_payload(film, shot, duration, seed=seed, beat_version=beat_version)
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
            trim = _normalize_beat_download(film, row, part, state["task_id"])
            part.replace(video)
            if recovered:
                state["recovered_from_comfy"] = True
            state.update(state="NEEDS_ACCEPTANCE", file=str(video), download_sha256=file_sha256(video), **trim)
            _save_task(taskf, state)
            if recovered:
                log(shot, f"recovered {state['task_id']} from ComfyUI")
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


def _pending_task(film: Path, shot: str, state: dict) -> bool:
    status = state.get("state")
    if status in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        return True
    if not state.get("task_id") or status in FAILURE_STATES:
        return False
    return (status not in SUCCESS_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED", "ASR_SCREENED"}
            or not (film / "shots" / f"{shot}.mp4").is_file())


def _copy_artifact(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    try:
        shutil.copy2(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _promote_candidate(
    film: Path, shot: str, entry: dict, video: Path, state: dict, meaning: dict, reviewed: dict, role: str, bootstrap: str,
) -> None:
    archive_current_shot(film, shot, note="archived before candidate promotion")
    task = film / "tasks" / f"{shot}.task.json"
    active_video = film / "shots" / f"{shot}.mp4"
    asr = film / meaning["asr_path"]
    if file_sha256(asr) != meaning["asr_sha256"] or file_sha256(video) != state["sha256"]:
        raise ValueError(f"{shot}: candidate video or ASR changed before promotion")
    _save_task(task, state)
    _copy_artifact(video, active_video)
    active_asr = film / "qa/asr" / f"{shot}.json"
    _copy_artifact(asr, active_asr)
    write_meaning(film, shot, {**meaning, "asr_path": str(active_asr.relative_to(film))})
    record_shot_review(film, shot, reviewed)
    _finish_acceptance(film, shot, state, role, bootstrap)

    data = load_candidates(film)
    shot_rec = data["shots"][shot]
    candidate = next(item for item in shot_rec["items"] if item["candidate_id"] == entry["candidate_id"])
    sheet = video.with_name("contact-sheet.jpg")
    _copy_artifact(film / CONTACT_DIR_NAME / f"{shot}.jpg", sheet)
    _save_task(film / candidate["task"], state)
    candidate.update(issues=[], visual_status="PASS", visual_review=reviewed, contact_sheet=str(sheet.relative_to(film)))
    candidate.pop("failure_categories", None)
    shot_rec["active"] = candidate["candidate_id"]
    save_candidates(film, data)


def _recheck_shot(film: Path, row: dict, provider: str, *, h3_size: dict | None = None) -> dict:
    shot = row["id"]
    data = load_candidates(film)
    items = data["shots"].get(shot, {}).get("items", [])
    result = {"candidate_id": None, "failures": {}, "tool_errors": []}
    if not items:
        return {**result, "blocked": "no archived candidates"}
    task = film / "tasks" / f"{shot}.task.json"
    if task.is_file() and _pending_task(film, shot, read_strict_json(task)):
        return {**result, "blocked": "finish polling or recover the active task first"}
    try:
        role, bootstrap, _ = voice_requirements(film, shot)
        if role and bootstrap != shot and accepted_shot_errors(film, shot_row(film, bootstrap)):
            raise ValueError(f"{bootstrap}: accept {role} bootstrap shot first")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {**result, "blocked": str(exc)}
    pipeline_require(film, "h3_submit", shot=shot)
    for item in sorted(items, key=lambda entry: entry["attempt"], reverse=True):
        if h3_size is not None and item.get("h3_size", IMPLICIT_TASK_H3_SIZE) != h3_size:
            continue
        candidate_id = item["candidate_id"]
        state = {}
        if not item.get("video"):
            if not item.get("issues"):
                item["issues"] = ["archived candidate has no video"]
                save_candidates(film, data)
            result["failures"][candidate_id] = item["issues"]
            continue
        try:
            video = film / item["video"]
            digest = file_sha256(video)
            if digest != item.get("video_sha256"):
                raise ValueError("archived candidate video hash mismatch")
            if not item.get("task"):
                raise ValueError("archived candidate has no task record")
            state = read_strict_json(film / item["task"])
            if not state.get("task_id") or any(state.get(key) != item.get(key) for key in
                                               ("task_id", "prompt_sha256", "frame_sha256", "mode", "h3_size")):
                raise ValueError("archived candidate task record mismatch")
            if "placement_repair" in row and state.get("generation_version") in BEAT_PROMPT_VERSIONS:
                _, _, inputs = _generation_inputs(film, row, beat_version=state["generation_version"])
                if state["prompt_sha256"] != inputs["prompt_sha256"]:
                    continue
            _reset_acceptance(state, shot)
            asr = video.with_name("asr.json")
            cache_candidate_asr(film, shot, digest, asr)
            meaning, reviewed = _check_downloaded_shot(
                film, shot, video, state, role, provider, asr_path=asr, candidate=True,
            )
            checked_review(film, row, reviewed, video=video)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
            issues = state.get("visual_issues") or [str(exc)]
            item.update(issues=issues, visual_status="FAIL" if state.get("visual_issues") else "UNREVIEWED",
                        failure_categories=exc.categories if isinstance(exc, AttemptFailed) else ["tool_error"])
            if state.get("candidate_visual_review"):
                item["visual_review"] = state["candidate_visual_review"]
            if state.get("review_observations"):
                item["review_observations"] = state["review_observations"]
            save_candidates(film, data)
            result["failures"][candidate_id] = issues
            if isinstance(exc, ASRToolError):
                result["tool_errors"].append(str(exc))
        else:
            _promote_candidate(film, shot, item, video, state, meaning, reviewed, role, bootstrap)
            result["candidate_id"] = candidate_id
            break
    return result


def _plan_rows(film: Path, shots: list[str] | None) -> list[dict]:
    rows = read_strict_json(film / PLAN_NAME)["shots"]
    unknown = set(shots or ()) - {row["id"] for row in rows}
    if unknown:
        raise ValueError("Unknown shots: " + ", ".join(sorted(unknown)))
    return rows


def _clear_shot_failure(path: Path, report: dict, shot: str) -> None:
    if shot in report["shots"]:
        del report["shots"][shot]
        write_json(path, report)


def recheck_candidates(film: Path, *, shots: list[str] | None = None, provider: str = "auto") -> dict:
    if provider not in {"auto", "codex", "openai"}:
        raise ValueError("video VLM review is required")
    film = Path(film).resolve()
    path = film / FAILURES_NAME
    results = {}
    with _submission_lock(film):
        pipeline_require(film, "h3_submit")
        rows = _plan_rows(film, shots)
        selected = shots or list(load_candidates(film)["shots"])
        report = read_strict_json(path) if path.is_file() else {"shots": {}}
        for row in rows:
            shot = row["id"]
            if shot in selected:
                results[shot] = _recheck_shot(film, row, provider)
                if results[shot]["candidate_id"]:
                    _clear_shot_failure(path, report, shot)
        promoted = [result["candidate_id"] for result in results.values() if result["candidate_id"]]
        ok = bool(results) and len(promoted) == len(results)
        complete = bool(promoted) and all(not accepted_shot_errors(film, row) for row in rows)
    return {"ok": ok, "shots": results, "complete": complete}


def generation_attempt_counts(film: Path, seed: int) -> dict:
    size = motion_config(film)["h3_size"]
    candidates = load_candidates(film)["shots"]
    counts = {}
    for row in _plan_rows(film, None):
        sid = row["id"]
        task = film / "tasks" / f"{sid}.task.json"
        records = list(candidates.get(sid, {}).get("items", []))
        if task.is_file():
            records.append(read_strict_json(task))
        counts[sid] = len({gen["attempt"] for item in records if item.get("h3_size", IMPLICIT_TASK_H3_SIZE) == size
                           and (gen := item.get("generation") or {}).get("base_seed") == seed})
    return counts


def beat_review_presenter(film: Path) -> dict:
    path = film / "qa/PERSON-LOCK.json"
    person = read_strict_json(path) if path.is_file() else {}
    return {key: person.get(key) for key in ("traits", "place", "canon_still")}


def _rebind_passed_beat(film: Path, row: dict, *, placement: bool = False) -> None:
    sid = row["id"]
    task = read_strict_json(film / "tasks" / f"{sid}.task.json")
    evidence = read_strict_json(film / "qa/H3-MEANING.json")["shots"][sid]
    asr = film / evidence["asr_path"]
    video = film / "shots" / f"{sid}.mp4"
    _validate_task_inputs(film, sid, task)
    video_sha, asr_sha = file_sha256(video), file_sha256(asr)
    if (task.get("acceptance") != "PASS" or evidence.get("verdict") != "PASS"
            or video_sha != task.get("sha256") or video_sha != evidence.get("video_sha256")
            or asr_sha != task.get("acceptance_asr_sha256") or asr_sha != evidence.get("asr_sha256")
            or compile_shot_text(row["spoken"])["spoken"] != evidence.get("expected_spoken")):
        raise ValueError(f"{sid}: accepted video, dialogue or ASR changed during repair")
    if placement:
        rebind_beat_review(film, row, _visual_lock(film)["shots"][sid])
    errors = validate_visual_lock_data(_visual_lock(film), film, [row])
    if errors:
        raise ValueError("; ".join(errors))
    verify_shot_meaning(film, sid, asr_path=asr)
    errors = accepted_shot_errors(film, row)
    if errors:
        raise ValueError("; ".join(errors))


def generate(film: Path, *, shots: list[str] | None = None, base_seed: int = 83, provider: str = "auto") -> dict:
    film = Path(film).resolve()
    selected, skipped, reused = [], [], {}
    path = film / FAILURES_NAME
    with _submission_lock(film):
        pipeline_require(film, "h3_submit")
        rows = _plan_rows(film, shots)
        h3_size = motion_config(film)["h3_size"]
        report = read_strict_json(path) if path.is_file() else {"shots": {}}
        pipeline_doc = film / beats.STATE
        state = read_strict_json(pipeline_doc) if pipeline_doc.is_file() else {}
        protected = set(state.get("vo_pronunciation_repair", {}).get("accepted", []))
        placement = state.get("placement_repair_accepted", {})
        placement_protected = set(placement.get("shots", []))
        for row in rows:
            sid = row["id"]
            if shots and sid not in shots:
                continue
            selected.append(sid)
            if not accepted_shot_errors(film, row):
                skipped.append(sid)
            elif sid in placement_protected:
                if beat_review_presenter(film) != placement["presenter"]:
                    raise ValueError(f"{sid}: presenter contract changed during placement repair")
                _rebind_passed_beat(film, row, placement=True)
                skipped.append(sid)
            elif sid in protected:
                _rebind_passed_beat(film, row)
                skipped.append(sid)
            else:
                rechecked = _recheck_shot(film, row, provider, h3_size=h3_size)
                if rechecked["candidate_id"]:
                    reused[sid] = rechecked["candidate_id"]
                    _clear_shot_failure(path, report, sid)
                    continue
                if rechecked["tool_errors"]:
                    raise ASRToolError("; ".join(rechecked["tool_errors"]))
                items = load_candidates(film).get("shots", {}).get(sid, {}).get("items", [])
                while True:
                    submission = _submission_inputs(film, row, items, provider)
                    _, _, meta = submission
                    failed = [item for item in items if item.get("issues")
                              and item.get("prompt_sha256") == meta["prompt_sha256"]
                              and item.get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]
                              and (item.get("generation") or {}).get("base_seed") == base_seed]
                    attempt = 1 + max((item["generation"]["attempt"] for item in failed), default=-1)
                    if attempt >= MAX_ATTEMPTS:
                        attempts = [
                            {"seed": item["seed"], "candidate": item["video"] or item["task"], "issues": item["issues"],
                             "failure_categories": item.get("failure_categories", ["tool_error"])}
                            for item in failed
                        ]
                        report["shots"][sid] = attempts
                        write_json(path, report)
                        return {"ok": False, "shot": sid, "failures": str(path), "attempts": attempts,
                                "prompt_sha256": meta["prompt_sha256"]}
                    seed = base_seed + 1000 * attempt
                    taskf = film / "tasks" / f"{sid}.task.json"
                    if taskf.is_file():
                        active = read_strict_json(taskf)
                        archived = next((item for item in items if item.get("issues")
                                         and item.get("prompt_sha256") == active.get("prompt_sha256")
                                         and item.get("h3_size") == active.get("h3_size")
                                         and (item.get("task_id"), item.get("generation"))
                                         == (active.get("task_id"), active.get("generation"))), None)
                        if archived and not _pending_task(film, sid, active):
                            video = film / "shots" / f"{sid}.mp4"
                            if archived.get("video_sha256") == (file_sha256(video) if video.is_file() else None):
                                archive_current_shot(film, sid, note="failed H3 attempt", issues=archived["issues"], clear_active=True)
                    try:
                        _run(film, sid, seed=seed, provider=provider, submission=submission,
                             generation={"base_seed": base_seed, "attempt": attempt})
                    except AttemptFailed as exc:
                        state = read_strict_json(taskf)
                        issues = ([str(exc)] if "beat" in row else state.get("visual_issues") or [str(exc)])
                        archive_current_shot(film, sid, note="failed H3 attempt", issues=issues,
                                             clear_active=attempt + 1 < MAX_ATTEMPTS)
                        items = load_candidates(film)["shots"][sid]["items"]
                    else:
                        break
            _clear_shot_failure(path, report, sid)
        complete = all(not accepted_shot_errors(film, row) for row in rows)
    return {"ok": True, "shots": selected, "skipped": skipped, "reused": reused, "complete": complete}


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
