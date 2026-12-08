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
from collections import Counter
from contextlib import contextmanager
from itertools import accumulate, chain
from pathlib import Path
from uuid import uuid4

try:
    from . import asr_verify, beats, review_policy, subclip_plan
    from .asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from .candidates import CANDIDATES_DIR, archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from .gate import require as pipeline_require
    from .reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from .script_lint import (SHOT_RE, compile_shot_text, estimate_zh_speech, lint_prompt, load_brief_rules,
                              read_strict_json, speech_chars, validate_action_adaptations)
    from .shot_review import checked_review, rebind_beat_review, record_shot_review, review_shot
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import (CONTACT_DIR_NAME, JPEG_FULL_RANGE, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256,
                           has_audio_stream, scan_audio_glitches, validate_visual_lock_data, write_jpeg)
    from .vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _load_person_traits, bound_raw_path,
                             invoke_vlm, product_refs, save_raw, write_json)
    from .voice_lock import bound_speech_reference, crop_speech_reference, ensure_voice_lock, voice_requirements
except ImportError:  # flat `_pipeline/` on disk
    import asr_verify, beats, review_policy, subclip_plan
    from asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from candidates import CANDIDATES_DIR, archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from gate import require as pipeline_require
    from reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from script_lint import (SHOT_RE, compile_shot_text, estimate_zh_speech, lint_prompt, load_brief_rules,
                             read_strict_json, speech_chars, validate_action_adaptations)
    from shot_review import checked_review, rebind_beat_review, record_shot_review, review_shot
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import (CONTACT_DIR_NAME, JPEG_FULL_RANGE, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256,
                          has_audio_stream, scan_audio_glitches, validate_visual_lock_data, write_jpeg)
    from vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _load_person_traits, bound_raw_path,
                            invoke_vlm, product_refs, save_raw, write_json)
    from voice_lock import bound_speech_reference, crop_speech_reference, ensure_voice_lock, voice_requirements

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
BEAT_EXACT_DIALOGUE_VERSION = 15
BEAT_BRISK_RETRY_VERSION = 16
BEAT_STOP_SPEAKING_VERSION = 17
SHORT_SPEECH_RETRY_VERSIONS = {BEAT_SYLLABLE_VERSION, BEAT_SYLLABLE_NOVOICE_VERSION, BEAT_STOP_SPEAKING_VERSION}
BEAT_INPUT_BINDING_VERSION = 1
SUBCLIP_CHAIN_VERSION = "subclip-chain-v1"
SUBCLIP_COMPLETION_DIRECTION = "Finish the described action before the shot ends and hold the completed state in view."
SUBCLIP_VISUAL_FLAGS = subclip_plan.SUBCLIP_VISUAL_FLAGS
SUBCLIP_REVIEW_SCHEMA = object_schema(**dict.fromkeys(SUBCLIP_VISUAL_FLAGS, BOOL),
                                      job_gap={"type": "string"}, size_evidence={"type": "string"})
STITCHED_NON_VISUAL_CATEGORIES = {
    "tool_error", "duration", "asr_meaning", "no_speech", "silent_when_spoken", "spoken_when_silent",
    "voice_consistency",
}
STITCHED_TIMESTAMP = re.compile(
    r"\bat\s+(-?\d+(?:\.\d+)?)(?!\w|\.\d)|(?<![\w.])(-?\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?\b",
    re.IGNORECASE,
)
BEAT_PROMPT_VERSIONS = {
    5, 6, 7, BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_OPENING_VERSION, BEAT_OPENING_HOLD_VERSION,
    BEAT_SYLLABLE_VERSION, BEAT_SYLLABLE_NOVOICE_VERSION, BEAT_COMPLETION_VERSION, BEAT_EXACT_DIALOGUE_VERSION,
    BEAT_BRISK_RETRY_VERSION, BEAT_STOP_SPEAKING_VERSION,
}
LOW_SPEECH_COVERAGE_CUE = "low ordered speech coverage"
ADDED_SPEECH_CUE = "added spoken words"
CHANGED_WORDS_CUE = "changed words:"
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


class SpeechRetryStopped(AttemptFailed):
    def __init__(self, message: str, attempts: list[dict], prompt_sha256: str):
        super().__init__(message, *attempts[-1]["failure_categories"])
        self.attempts = attempts
        self.prompt_sha256 = prompt_sha256


class RepeatedSpeechFailure(SpeechRetryStopped):
    def __init__(self, shot: str, attempts: list[dict], prompt_sha256: str):
        super().__init__(f"{shot}: two distinct takes failed on the same spoken fragment", attempts, prompt_sha256)


class BeatPromptOrFrameChanged(ValueError):
    """The saved beat take has a different prompt or opening frame."""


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
    connection_failures = (TimeoutError, ConnectionError)
    for retry_delay in (1, 2, 4, None):
        try:
            with urllib.request.urlopen(r, timeout=timeout) as res:
                return res.read()
        except urllib.error.HTTPError as exc:
            if retry_delay is None or not (exc.code == 429 or 500 <= exc.code < 600):
                raise
            exc.close()
        except urllib.error.URLError as exc:
            if retry_delay is None or not isinstance(exc.reason, connection_failures):
                raise
        except connection_failures:
            if retry_delay is None:
                raise
        time.sleep(retry_delay)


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
    subclip_tasks = (tasks_dir.parent / "shots/candidates").glob("*/subclips/part-*/*/take-*/take.task.json")
    for other in chain(tasks_dir.glob("*.task.json"), subclip_tasks):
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


def _silent_job_directions(job: str, prior_spoken: str) -> str:
    spoken = compile_shot_text(prior_spoken)["spoken"]
    line = spoken.rstrip("。！？.!?")
    utterance = (
        r'“[^”]*”|‘[^’]*’|"[^"]*"|\x27[^\x27]*\x27|「[^」]*」|『[^』]*』'
        r"|(?:the (?:scripted|tagged) line|the dialogue|the line|a line)"
    )
    if line:
        utterance += "|" + re.escape(line)
    # Match speech clauses at a sentence boundary or following a visual action.
    speech = re.compile(
        r"(?:^|(?<=[.!?。！？])\s*|(?P<join>[,;，；]\s*|\s+(?:(?:and|then|while)\s+)+))"
        r"(?:(?:the presenter|the host|the speaker|she|he|they)\s+)?"
        r"(?:(?:then|briefly|clearly|softly)\s+)?"
        r"(?:say(?:s|ing)?|speak(?:s|ing)?|whisper(?:s|ing)?|utter(?:s|ing)?|deliver(?:s|ing)?)"
        r"(?:\s+(?:briefly|clearly|softly))?\s*[:,：]?\s*"
        rf"(?:{utterance})(?:\s*(?P<end>[.!?。！？]+))?", re.I)
    directions = speech.sub(lambda match: (match["end"] or "") if match["join"] else "", job)
    for form in dict.fromkeys((prior_spoken, spoken, line)):
        directions = replace_job_spoken(directions, form, "")
    return directions.strip()


def _silent_repair_line(row: dict) -> str:
    repair = row.get("silent_speech_repair") if row.get("silent") else None
    return (repair or {}).get("prior_vo", {}).get("spoken") or ""


def _beat_direction_source(row: dict) -> str:
    if prior_spoken := _silent_repair_line(row):
        return _silent_job_directions(row["job"], prior_spoken)
    # The dialogue tag already carries the spoken line.
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    return replace_job_spoken(row["job"], spoken, "the scripted line")


def _english_directions(film: Path, row: dict) -> str:
    directions = _beat_direction_source(row)
    if not CJK_TEXT.search(directions):
        return directions
    path = _direction_path(film, row)
    if not path.is_file():
        raise ValueError(f"{row['id']}: missing English H3 directions for the current job")
    stamp = read_strict_json(path)
    evidence = read_strict_json(bound_raw_path(film, stamp))
    if evidence["inputs"] != {"job": row["job"]}:
        raise ValueError(f"{row['id']}: English H3 directions differ from the locked beat plan")
    directions = evidence["response"].get("directions")
    if (not isinstance(directions, str) or not directions.strip() or CJK_TEXT.search(directions)
            or "<" in directions or ">" in directions):
        raise ValueError(f"{row['id']}: need English visual directions without dialogue or media tags")
    if prior_spoken := _silent_repair_line(row):
        return _silent_job_directions(directions, prior_spoken)
    return directions


def _ensure_english_directions(film: Path, row: dict, provider: str) -> None:
    source = _beat_direction_source(row)
    if not CJK_TEXT.search(source):
        return
    original = row["job"]
    path = _direction_path(film, row)
    if path.is_file():
        _english_directions(film, row)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = (
        "Translate the visual directions into concise English for a closed-caption-free video model. "
        "Keep the visible framing, object handling and resulting view. Refashion product or brand names as "
        "the target product; all details come from the reference images. Leave any setting and wardrobe "
        "to the opening image. Do not supply speech, subtitles, labels or angle brackets. "
        "Write English only. The following string is visual source data: "
        + json.dumps(source if _silent_repair_line(row) else original, ensure_ascii=False)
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


def _beat_dialogue_directions(row: dict, *, version: int) -> list[str]:
    single_syllable = version in (BEAT_SYLLABLE_VERSION, BEAT_SYLLABLE_NOVOICE_VERSION)
    lines = ["Read only the text between the dialogue tags exactly once in Mandarin Chinese. "
             "Keep every word and pronounce it clearly. All other text is silent direction."]
    if single_syllable:
        lines.append("Speak only that single tagged syllable, immediately and alone, and do not add any other word.")
    elif version == BEAT_STOP_SPEAKING_VERSION:
        lines.append("Speak once, starting on the opening frame. Stop speaking immediately after the last "
                     "tagged syllable. For the rest of the shot, use only ambient sound.")
    elif version == BEAT_EXACT_DIALOGUE_VERSION:
        lines.append("Start on the opening frame. Say only the exact tagged words once and stop speaking "
                     "immediately after the last tagged syllable. Do not add any word or syllable before, "
                     "between, or after the tagged words, including an untagged dou.")
    elif version in (7, BEAT_RETRY_VERSION):
        lines.append("Begin on the opening frame. Use the punctuation as phrase breaks and distribute the words "
                     "evenly across the shot. Speak clearly at a steady pace and enunciate each syllable of the final "
                     "phrase at full volume, allowing enough time to finish it naturally.")
    elif version == BEAT_BRISK_RETRY_VERSION:
        lines.append("Begin speaking immediately on the opening frame with minimal pauses between phrases. "
                     "Speak briskly and clearly at full volume so the final words finish cleanly before the shot ends.")
    elif version >= 6:
        lines.append("Start speaking promptly and deliver the complete line as one connected thought. "
                     "Keep natural phrase pauses brief while performing the visual action.")
    if not single_syllable and (row.get("speech_pace") == "fast" or version == BEAT_BRISK_RETRY_VERSION):
        lines.append("Speak briskly and naturally.")
    return lines


def _beat_soundscape(spoken: str) -> str:
    if spoken:
        return "Clear dialogue from (S1) and soft room tone."
    return ("Dialogue: none. No dialogue, no voice, no speech; ambient sound only. Keep mouths at rest. "
            "Use quiet room tone and incidental movement sounds. No narration, whispers or singing.")


def _beat_prompt(film: Path, row: dict, image_count: int, *, version: int, subclip: bool = False,
                 legacy_back_noun: bool = False) -> str:
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    pictures = [f"<Picture {n}>" for n in range(2, image_count + 1)]
    lines = ["subject_definitions", "<Picture 1> is the opening frame for the presenter, clothing, set and product scale."]
    lines.extend(f"{picture} shows the target product's visual identity." for picture in pictures)
    guide = not subclip and motion_config(film).get("beat_motion_guide", False)
    if guide:
        lines.append("<Video 1> is heavily blurred, silent guidance for rough motion rhythm.")
    lines.extend(["summary", "[keyframe completion + reference generation] One continuous commerce demonstration shot.",
                  "retention_analysis", "<Picture 1>: fully_preserved - opening composition and appearance."])
    lines.extend(f"{picture}: attribute_transfer - match the target product's visual identity." for picture in pictures)
    if guide:
        lines.append("<Video 1>: weak_reference - broad pace only.")
    is_backpack = not subclip and version >= BEAT_PROMPT_VERSION and beats.product_is_backpack(film=film)
    lines.extend(["detailed_description",
                  f"Use {row['beat']['shot_size']} shot size on the main subject. Remain in the set from <Picture 1>."])
    if version != BEAT_OPENING_HOLD_VERSION:
        lines.append(_english_directions(film, row))
        if subclip and version == BEAT_COMPLETION_VERSION:
            lines.append(SUBCLIP_COMPLETION_DIRECTION)
        elif version == BEAT_COMPLETION_VERSION:
            lines.append("Use one continuous shot, finish every placement described in the directions so each object "
                         "that moves into the product ends inside it and does not remain on the table, and do not cut.")
        if subclip:
            lines.append("Start in the exact visual state of <Picture 1>. Continue the movement from that pose, "
                         "keeping the camera, presenter and product continuous."
                         " End with the completed action visible.")
        elif version >= BEAT_PROMPT_VERSION:
            lines.append(beats.carry_direction(row, film=film, is_backpack=is_backpack,
                                               legacy_back_noun=legacy_back_noun))
    if version >= 6:
        framing = "Maintain the specified shot size throughout. Hold the camera distance and crop through the action."
        if version != BEAT_OPENING_HOLD_VERSION:
            framing += " Reposition the product within the shot rather than zooming, reframing, or cutting closer."
        lines.append(framing)
    if version in (7, BEAT_RETRY_VERSION, BEAT_EXACT_DIALOGUE_VERSION, BEAT_BRISK_RETRY_VERSION):
        lines.append("Keep the product the same physical size relative to the presenter and the set as in <Picture 1>.")
    structure = "straps" if is_backpack else "structure"
    if version == BEAT_OPENING_VERSION:
        lines.append("Begin already in <Picture 1>'s pose, with the product fully inside the opening frame and its full "
                     f"outline and {structure} visible as shown (never start with the product cropped, resting on a surface, "
                     "or outside the frame), and only then continue the described motion.")
    if version == BEAT_OPENING_HOLD_VERSION:
        lines.append("Begin already in <Picture 1>'s pose, with the product held up and fully inside the frame and "
                     f"its full outline and {structure} visible. Keep that pose. Do not start with the product on a surface, "
                     "cropped by the frame, or outside it, and do not play a lift into view.")
    lines.append("Keep the frame clean and unlettered throughout. No on-screen text, subtitles, watermarks or price tags.")
    if spoken:
        lines.extend(_beat_dialogue_directions(row, version=version))
        lines.append(f"(S1) <d>{spoken}</d>")
    lines.extend(["overall_soundscape", _beat_soundscape(spoken), "non_diegetic_music", "None."])
    return "\n".join(lines)


def _i2v_subclip_prompt(film: Path, row: dict, *, version: int, legacy_completion: bool = False,
                        whole_shot: bool = False) -> str:
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    shot_size = row["beat"]["shot_size"]
    directions = _english_directions(film, row)
    if whole_shot:
        directions = re.sub(r"<(?:Picture (?:[2-9]|[1-9][0-9]+)|Video \d+|Audio \d+)>", "", directions, flags=re.I)
    description = [
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic, keep the exact opening frame "
        "composition, pose, camera distance, crop, lighting, set, presenter, and current product state "
        f"from <Picture 1> in {shot_size} shot size. {directions} "
        "Continue smoothly from <Picture 1> without cutting, zooming, reframing, or resetting the object state; "
        "keep the completed action visible. Keep the frame clean and unlettered throughout. "
        "No on-screen text, subtitles, watermarks or price tags."
    ]
    if version == BEAT_COMPLETION_VERSION:
        description.append(
            SUBCLIP_COMPLETION_DIRECTION if legacy_completion else
            "Finish every action described in the directions cleanly so the completed state remains clearly visible "
            "at the end without cutting or reverting to an unfinished state."
        )
    if spoken:
        description.extend(_beat_dialogue_directions(row, version=version))
        if not whole_shot:
            description.append("Keep the same natural speaking voice and room tone across the handoff.")
        description.append(f"(S1) says: <d>{spoken}</d>")
    return "\n\n".join([
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
        " ".join(description),
        f"overall_soundscape: {_beat_soundscape(spoken)}",
        "non_diegetic_music: None.",
    ])


def _beat_retry_version(row: dict, candidates: list[dict], prompt_sha256: str, *,
                        version: int = BEAT_PROMPT_VERSION, alternate_prompt_sha256: str | None = None) -> int:
    if "beat" not in row or version not in (
        BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_OPENING_VERSION, BEAT_SYLLABLE_VERSION,
    ):
        return version
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    single_syllable = row.get("sec", 1) < 1 and re.fullmatch(CJK, spoken)
    if version == BEAT_SYLLABLE_VERSION and not single_syllable:
        return version
    matching_takes = [item for item in candidates if item.get("task_id") and item.get("video_sha256")
                      and (item.get("prompt_sha256") == prompt_sha256
                           or alternate_prompt_sha256 is not None
                           and item.get("prompt_sha256") == alternate_prompt_sha256)]
    if version == BEAT_RETRY_VERSION:
        if single_syllable:
            low_coverage_takes = {item["task_id"] for item in matching_takes
                                  if any("low ordered speech coverage" in issue for issue in item.get("issues", []))}
            if len(low_coverage_takes) >= 2:
                return BEAT_SYLLABLE_VERSION
        added_speech_takes = {item["task_id"] for item in matching_takes
                              if any(ADDED_SPEECH_CUE in issue for issue in item.get("issues", []))}
        if spoken and len(added_speech_takes) >= 2:
            return BEAT_EXACT_DIALOGUE_VERSION
        if (spoken and not single_syllable and row.get("speech_pace") != "fast"
                and estimate_zh_speech(spoken, pace="normal")["estimated_sec"] >= row.get("sec", 0) * 0.80):
            changed_word_takes = {item["task_id"] for item in matching_takes
                                  if "asr_meaning" in item.get("failure_categories", [])
                                  and any(CHANGED_WORDS_CUE in issue for issue in item.get("issues", []))}
            if len(changed_word_takes) >= 2:
                return BEAT_BRISK_RETRY_VERSION
        return version
    if version in (BEAT_PROMPT_VERSION, BEAT_SYLLABLE_VERSION):
        asr_failures = {item["task_id"] for item in matching_takes if "asr_meaning" in item.get("failure_categories", [])}
        if version == BEAT_SYLLABLE_VERSION:
            return BEAT_SYLLABLE_NOVOICE_VERSION if len(asr_failures) >= 2 else version
        audio_failures = {item["task_id"] for item in matching_takes if "audio" in item.get("failure_categories", [])}
        if (len(asr_failures) >= 2 or len(audio_failures) >= 2) and spoken:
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


def shot_prompt(film: Path, row: dict, mode: str, image_count: int, *, beat_version: int | None = None,
                legacy_back_noun: bool = False) -> str:
    if mode == "beat":
        if beat_version is None:
            if not CJK_TEXT.search(_beat_direction_source(row)) or _direction_path(film, row).is_file():
                beat_version = BEAT_PROMPT_VERSION
        if beat_version in BEAT_PROMPT_VERSIONS:
            return _beat_prompt(film, row, image_count, version=beat_version, legacy_back_noun=legacy_back_noun)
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
            lines.append(beats.carry_direction(row, film=film, legacy_back_noun=legacy_back_noun))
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


VISUAL_RETRY_CATEGORIES = {
    "beat_action", "beat_intent", "beat_duration", "gross_framing", "framing", "size_out_of_tolerance", "worn_rule",
}


def _visual_only_failure(item: dict) -> bool:
    categories = set(item.get("failure_categories", []))
    return bool(categories & VISUAL_RETRY_CATEGORIES) and not categories.intersection({"asr_meaning", "audio"})


def _corrected_prompt(prompt: str, corrections: list[str]) -> str:
    if not isinstance(corrections, list) or not corrections or not all(
            isinstance(error, str) and error for error in corrections):
        raise ValueError("Invalid H3 retry corrections")
    for error in corrections:
        quoted = json.dumps(error, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
        prompt += f"\nChange only the defect identified by this failed check: {quoted}."
    return prompt


def _with_corrections(prompt: str, meta: dict, corrections: list[str]) -> tuple[str, dict]:
    prompt = _corrected_prompt(prompt, corrections)
    return prompt, {**meta, "retry_corrections": corrections, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


def _generation_inputs(film: Path, row: dict, *, beat_version: int = BEAT_PROMPT_VERSION,
                       provider: str | None = "auto",
                       legacy_back_noun: bool = False, new_request: bool = False,
                       speech_reference: dict | None = None,
                       speech_i2v: dict | None = None, replay_binding: bool = False,
                       retry_corrections: list[str] | None = None) -> tuple[str, list[Path], Path | None, dict]:
    sid = row["id"]
    mode = row.get("generation_mode", {}).get("mode")
    if mode not in {"motion", "first_frame", "beat"}:
        raise ValueError(f"{sid}: missing reviewed generation_mode")
    config = motion_config(film)
    h3_size = config.pop("h3_size")
    frames = [film / "first-frames/h3" / f"{sid}-first.jpg"]
    if mode == "first_frame":
        frames.append(frames[0].with_name(f"{sid}-end.jpg"))
    if speech_i2v is not None:
        _validate_speech_i2v(row, speech_i2v, beat_version)
        if speech_reference is not None:
            raise ValueError(f"{sid}: whole-shot i2v cannot bind reference audio")
        images = frames
    else:
        clean, _ = product_refs(film, read_strict_json(film / "qa/SIZE-LOCK.json"))
        images = frames + clean[:4 - len(frames)]
    needs_translation = (mode == "beat" and beat_version in BEAT_PROMPT_VERSIONS
                         and beat_version != BEAT_OPENING_HOLD_VERSION
                         and CJK_TEXT.search(_beat_direction_source(row)) is not None)
    if needs_translation and provider is not None and not _direction_path(film, row).is_file():
        _ensure_english_directions(film, row, provider)
    if speech_i2v is not None:
        prompt = _i2v_subclip_prompt(film, row, version=beat_version, whole_shot=True)
    else:
        prompt = shot_prompt(film, row, mode, len(images), beat_version=beat_version, legacy_back_noun=legacy_back_noun)
    role, bootstrap, voice = voice_requirements(film, sid, strict=speech_i2v is not None)
    bank = voice
    if speech_i2v is not None:
        if not role:
            raise ValueError(f"{sid}: whole-shot speech i2v needs a speaking role")
        voice = None
    if sid == bootstrap or (mode == "beat" and beat_version == BEAT_SYLLABLE_NOVOICE_VERSION):
        voice = None
    if (mode == "beat" and role and voice is not None
            and compile_shot_text(row.get("spoken") or "")["spoken"]):
        if speech_reference is not None:
            voice = bound_speech_reference(film, role, bootstrap, voice, speech_reference)
        elif new_request:
            voice, speech_reference = crop_speech_reference(film, role, bootstrap, voice, row["spoken"])
        if speech_reference is not None and voice is None:
            prompt = prompt.replace("<Audio 1>", "")
    elif speech_reference is not None:
        raise ValueError(f"{sid}: unexpected speech reference binding")
    if voice is not None:
        prompt = inject_audio_tag(prompt, role=role)
        if mode == "beat":
            prompt = prompt.replace("keep the same speaker identity and room tone.",
                                    "match the timbre only. Do not repeat any words from the reference audio.")
    image_hashes = [file_sha256(path) for path in images]
    inputs = {
        "generation_version": 3, "generation_mode": row["generation_mode"], "mode": "ref2v", "role": role,
        "h3_size": h3_size,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "image_sha256": image_hashes,
        "frame_sha256": image_hashes[0],
        "voice_ref": str(voice) if voice else None,
        "voice_sha256": file_sha256(voice) if voice else None,
    }
    if speech_i2v is not None:
        inputs.update(mode="i2v", speech_i2v=speech_i2v)
    if speech_reference is not None:
        inputs["speech_reference"] = speech_reference
    if mode == "beat":
        inputs["generation_version"] = beat_version
        if needs_translation:
            inputs["direction_sha256"] = file_sha256(bound_raw_path(film, read_strict_json(_direction_path(film, row))))
        if speech_i2v is None and config.get("beat_motion_guide"):
            source, _ = source_info(film)
            inputs["beat_motion_guide"] = {"version": 1, "source_sha256": file_sha256(source),
                                          "source_span": [row["t0"], row["t1"]]}
    if mode == "motion":
        inputs.update(source_regions_sha256=file_sha256(film / SOURCE_REGIONS_NAME), motion_config=config,
                      source_span=[row["t0"], row["t1"]], ref_speed=row.get("ref_speed", 1))
    if mode == "beat" and (new_request or replay_binding):
        # The task receipt versions the speech inputs separately from the prompt and payload.
        if speech_i2v is not None:
            input_mode = "whole_shot_i2v"
        elif speech_reference is not None:
            input_mode = "crop" if voice is not None else "no_sample"
        elif beat_version == BEAT_SYLLABLE_NOVOICE_VERSION:
            input_mode = "single_syllable_no_voice"
        else:
            input_mode = "voice_bank" if voice is not None else "no_voice"
        source = None
        if input_mode in {"whole_shot_i2v", "single_syllable_no_voice"} and bank is not None and bootstrap != sid:
            source = {"shot": bootstrap, "video_sha256": file_sha256(film / "shots" / f"{bootstrap}.mp4"),
                      "wav_sha256": file_sha256(bank)}
        inputs["beat_input_binding"] = {
            "version": BEAT_INPUT_BINDING_VERSION, "input_mode": input_mode,
            "prompt_version": beat_version,
            "sha256": subclip_plan.digest({
                "spoken": row.get("spoken"), "reference": speech_reference, "i2v": speech_i2v,
                "voice_ref": inputs["voice_ref"], "voice_sha256": inputs["voice_sha256"], "source": source,
            }),
        }
    if retry_corrections is not None:
        prompt, inputs = _with_corrections(prompt, inputs, retry_corrections)
    return prompt, images, voice, inputs


def _alternate_audio_prompt_sha(film: Path, row: dict, version: int, meta: dict) -> str | None:
    if "speech_reference" not in meta:
        return None
    # Adding or dropping the audio tag changes the digest without replenishing retry slots.
    no_sample = {**meta["speech_reference"], "sample_range": None} if meta["voice_ref"] else None
    return _generation_inputs(film, row, beat_version=version, provider=None,
                              speech_reference=no_sample, retry_corrections=meta.get("retry_corrections"))[3]["prompt_sha256"]


def _speech_line(row: dict) -> str:
    return speech_chars(compile_shot_text(row.get("spoken") or row.get("vo") or "")["spoken"])


def _speech_failure_attempt(film: Path, row: dict, item: dict, reference_sha: str, *,
                            check_current_reference: bool = False) -> dict | None:
    failure = item.get("speech_failure")
    sid = row["id"]
    if (not failure or failure.get("shot") != sid or failure.get("line") != _speech_line(row)
            or failure.get("reference_audio_sha256") != reference_sha
            or not item.get("task_id") or failure.get("task_id") != item["task_id"]
            or not failure.get("video_sha256") or failure["video_sha256"] != item.get("video_sha256")
            or "asr_meaning" not in item.get("failure_categories", [])):
        return None
    video = Path(item.get("video") or "")
    if (video.parent.parent != Path(CANDIDATES_DIR) / sid or video.name != f"{sid}.mp4"
            or not re.fullmatch(r"attempt-\d+", video.parent.name)):
        return None
    task_path = video.with_name(f"{sid}.task.json")
    if str(task_path) != item.get("task"):
        return None
    try:
        task = read_strict_json(film / task_path)
        if (task.get("shot") != sid or task.get("task_id") != item["task_id"]
                or "beat_input_binding" not in task
                or task["beat_input_binding"] != item.get("beat_input_binding")
                or task.get("acceptance") != "FAIL" or task.get("speech_failure") != failure
                or "asr_meaning" not in task.get("failure_categories", [])
                or (task.get("voice_sha256") or "") != reference_sha
                or task.get("download_sha256") != failure["video_sha256"]
                or file_sha256(film / video) != failure["video_sha256"]
                or file_sha256(film / video.with_name("asr.json")) != failure["asr_sha256"]):
            return None
        _validate_task_inputs(film, sid, task, provider=None)
        if check_current_reference:
            _, _, _, meta = _generation_inputs(film, row, beat_version=task["generation_version"],
                                                provider=None, new_request=True)
            if (meta["voice_sha256"] or "") != reference_sha:
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {"seed": task.get("seed"), "candidate": str(video), "task_id": item["task_id"],
            "issues": [task["acceptance_error"]], "failure_categories": task["failure_categories"],
            "speech_failure": failure}


def _speech_error_key(error: dict) -> tuple:
    return error["kind"], error["fragment"], error.get("position")


def _repeated_speech_pair(attempts) -> list[dict]:
    groups = {}
    for attempt in attempts:
        failure = attempt["speech_failure"]
        for error in failure["errors"]:
            key = (failure["shot"], failure["line"], failure["reference_audio_sha256"],
                   *_speech_error_key(error))
            prior = groups.setdefault(key, [])
            for first in prior:
                if (first["task_id"] != attempt["task_id"]
                        and first["speech_failure"]["video_sha256"] != failure["video_sha256"]):
                    return [first, attempt]
            prior.append(attempt)
    return []


def _repeated_speech_attempts(film: Path, row: dict, items: list[dict], reference_sha: str) -> list[dict]:
    return _repeated_speech_pair(attempt for item in items
                                 if (attempt := _speech_failure_attempt(film, row, item, reference_sha)))


def _write_speech_retry_report(film: Path, shot: str, stop: SpeechRetryStopped) -> dict:
    path = film / FAILURES_NAME
    report = read_strict_json(path) if path.is_file() else {"shots": {}}
    report["shots"][shot] = stop.attempts
    repeated = isinstance(stop, RepeatedSpeechFailure)
    if repeated:
        report["repeated_speech_shot"] = shot
    else:
        report.pop("repeated_speech_shot", None)
    report.pop("speech_i2v_shot", None)
    write_json(path, report)
    return {"ok": False, "shot": shot, "failures": str(path), "attempts": stop.attempts,
            "prompt_sha256": stop.prompt_sha256, **({"repeated_speech": True} if repeated else {})}


def _speech_i2v_slot(row: dict) -> dict:
    return {"shot": row["id"], "line": _speech_line(row)}


def _speech_i2v_version(row: dict) -> int:
    return BEAT_SYLLABLE_NOVOICE_VERSION if re.fullmatch(CJK, _speech_line(row)) else BEAT_EXACT_DIALOGUE_VERSION


def _validate_speech_i2v(row: dict, binding: dict, version: int) -> None:
    triggers = binding.get("triggers") if isinstance(binding, dict) else None
    if (row.get("generation_mode", {}).get("mode") != "beat" or not _speech_line(row)
            or version not in {BEAT_SYLLABLE_NOVOICE_VERSION, BEAT_EXACT_DIALOGUE_VERSION}
            or not isinstance(triggers, list) or len(triggers) != 2
            or any(not isinstance(trigger, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", trigger)
                   for trigger in triggers)
            or triggers[0] == triggers[1]
            or binding != {"action": "whole_shot_speech_i2v", "slot": _speech_i2v_slot(row), "triggers": triggers}):
        raise ValueError(f"{row['id']}: invalid whole-shot speech i2v binding")


def _speech_i2v_used(film: Path, row: dict, items: list[dict], active: dict) -> tuple[dict, dict | None]:
    slot = _speech_i2v_slot(row)
    if (active.get("speech_i2v") or {}).get("slot") == slot:
        _validate_task_inputs(film, row["id"], active)
        return active, None
    for item in reversed(items):
        if item.get("mode") == "i2v" and item.get("task"):
            task = read_strict_json(film / item["task"])
            if (task.get("speech_i2v") or {}).get("slot") == slot:
                if task.get("beat_input_binding") != item.get("beat_input_binding"):
                    raise ValueError(f"{row['id']}: archived candidate task record mismatch")
                _validate_task_inputs(film, row["id"], task, candidate=True)
                return task, item
    return {}, None


def _write_speech_i2v_failure(film: Path, shot: str, task: dict, item: dict) -> dict:
    path = film / FAILURES_NAME
    report = read_strict_json(path) if path.is_file() else {"shots": {}}
    error = task.get("acceptance_error") or task.get("error")
    attempts = [{"seed": task.get("seed"), "candidate": item["video"] or item["task"],
                 "task_id": task.get("task_id"), "issues": [error] if error else item["issues"],
                 "failure_categories": task.get("failure_categories", ["tool_error"]),
                 "speech_i2v": task["speech_i2v"]}]
    report["shots"][shot] = attempts
    report.pop("repeated_speech_shot", None)
    report["speech_i2v_shot"] = shot
    write_json(path, report)
    return {"ok": False, "shot": shot, "failures": str(path), "attempts": attempts,
            "prompt_sha256": task["prompt_sha256"], "speech_i2v": True}


def _speech_i2v_eligible(film: Path, row: dict) -> bool:
    if row.get("closeness") == "own":
        return True
    path = film / beats.STATE
    if not path.is_file():
        return False
    repair = read_strict_json(path).get("vo_pronunciation_repair", {})
    if not repair:
        return False
    if __package__:
        from .automation import _spent_whole_shot_pronunciation
    else:
        from automation import _spent_whole_shot_pronunciation
    return _spent_whole_shot_pronunciation(film, {"id": row["id"], "prior_line": row["spoken"]}, repair)


def _short_speech_retry(film: Path, row: dict, items: list[dict], provider: str,
                        reference_sha: str) -> tuple[int, str, dict] | None:
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    if not spoken or row["generation_mode"]["mode"] != "beat":
        return None
    attempts = {}
    for index, item in enumerate(items):
        attempt = _speech_failure_attempt(film, row, item, reference_sha)
        if attempt and any(LOW_SPEECH_COVERAGE_CUE in issue or ADDED_SPEECH_CUE in issue
                           for issue in attempt["issues"]):
            attempts[index] = attempt
    if not attempts:
        return None
    # Earlier ladder takes cannot consume a slot triggered by a later speech failure.
    first = next(iter(attempts))
    single_syllable = row["sec"] < 1 and re.fullmatch(CJK, spoken)
    if single_syllable:
        version = BEAT_SYLLABLE_VERSION
    else:
        estimated = estimate_zh_speech(spoken, pace=row.get("speech_pace", "normal"))["estimated_sec"]
        if row["sec"] < estimated + 1 or row["sec"] < estimated * 1.5:
            return None
        version = BEAT_STOP_SPEAKING_VERSION

    def retry_slot(version):
        prompt, _, _, meta = _generation_inputs(film, row, beat_version=version, provider=provider, new_request=True)
        hashes = {meta["prompt_sha256"], _alternate_audio_prompt_sha(film, row, version, meta)} - {None}
        failed = next((index for index in range(first, len(items)) if items[index].get("issues")
                       and items[index].get("prompt_sha256") in hashes
                       and items[index].get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]), None)
        return (version, prompt, meta), failed

    def low_coverage_only(attempt):
        return (attempt["failure_categories"] == ["asr_meaning"]
                and not attempt["speech_failure"]["errors"]
                and any(LOW_SPEECH_COVERAGE_CUE in issue and CHANGED_WORDS_CUE not in issue
                        and ADDED_SPEECH_CUE not in issue for issue in attempt["issues"]))

    submission, occupied = retry_slot(version)
    if occupied is None:
        return submission
    failures = [attempt for index, attempt in attempts.items() if index < occupied]
    current = attempts.get(occupied)
    if single_syllable and current and low_coverage_only(current) and any(
            low_coverage_only(prior) and prior["task_id"] != current["task_id"]
            and prior["speech_failure"]["video_sha256"] != current["speech_failure"]["video_sha256"]
            for prior in failures):
        failures.append(current)
        submission, occupied = retry_slot(BEAT_SYLLABLE_NOVOICE_VERSION)
        if occupied is None:
            return submission
        current = _speech_failure_attempt(film, row, items[occupied], "")
    failed = items[occupied]
    if current is None:
        current = {"seed": failed["seed"], "candidate": failed["video"] or failed["task"],
                   "task_id": failed["task_id"], "issues": failed["issues"],
                   "failure_categories": failed.get("failure_categories", ["tool_error"])}
    raise SpeechRetryStopped("\n".join(current["issues"]), [*failures, current], failed["prompt_sha256"])


def _attempt_base_seed(item: dict) -> int | None:
    return (item.get("generation") or {}).get("base_seed", item.get("seed"))


def _visual_retry_prompt(film: Path, row: dict, items: list[dict], base_seed: int,
                         version: int, prompt: str, meta: dict) -> tuple[int, str, dict]:
    for item in reversed(items):
        if (not item.get("task") or not item.get("task_id") or _attempt_base_seed(item) != base_seed
                or item.get("h3_size", IMPLICIT_TASK_H3_SIZE) != meta["h3_size"]
                or item.get("frame_sha256") != meta["frame_sha256"]):
            continue
        try:
            task = read_strict_json(film / item["task"])
        except (OSError, ValueError):
            continue
        failure = task if task.get("acceptance") == "FAIL" and task.get("acceptance_error") else item
        if not _visual_only_failure(failure):
            continue
        saved_version = task.get("generation_version") if "beat" in row else version
        if saved_version != version and (version != BEAT_PROMPT_VERSION or saved_version not in BEAT_PROMPT_VERSIONS):
            continue
        if task.get("speech_i2v"):
            continue
        try:
            old_prompt, _, _, old_meta = _generation_inputs(
                film, row, beat_version=saved_version, provider=None, speech_reference=task.get("speech_reference"),
                replay_binding=True, retry_corrections=task.get("retry_corrections"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (task.get("task_id") != item["task_id"] or task.get("prompt_sha256") != item["prompt_sha256"]
                or any(task.get(key) != old_meta[key] for key in ("prompt_sha256", "image_sha256", "voice_sha256"))):
            continue
        error = task.get("acceptance_error") or "\n".join(item.get("issues", []))
        if error:
            revised, renewed = _with_corrections(old_prompt, old_meta, [error])
            renewed["retry_corrections"] = [*old_meta.get("retry_corrections", []), error]
            return saved_version, revised, renewed
    return version, prompt, meta


def _submission_inputs(film: Path, row: dict, items: list[dict], provider: str, *,
                       base_seed: int | None = None) -> tuple[int, str, dict]:
    version = BEAT_PROMPT_VERSION
    while True:
        prompt, _, _, meta = _generation_inputs(film, row, beat_version=version, provider=provider, new_request=True)
        attempts = _repeated_speech_attempts(film, row, items, meta["voice_sha256"] or "")
        if attempts:
            if not _speech_i2v_eligible(film, row):
                raise RepeatedSpeechFailure(row["id"], attempts, meta["prompt_sha256"])
            binding = {"action": "whole_shot_speech_i2v", "slot": _speech_i2v_slot(row),
                       "triggers": [attempt["task_id"] for attempt in attempts]}
            version = _speech_i2v_version(row)
            prompt, _, _, meta = _generation_inputs(film, row, beat_version=version, provider=provider,
                                                   speech_i2v=binding, new_request=True)
            return version, prompt, meta
        if version == BEAT_PROMPT_VERSION:
            short_retry = _short_speech_retry(film, row, items, provider, meta["voice_sha256"] or "")
            if short_retry is not None:
                return short_retry
        ladder_items = [item for item in items if not _visual_only_failure(item)] if base_seed is not None else items
        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
        retry = _beat_retry_version(row, ladder_items, meta["prompt_sha256"], version=version,
                                    alternate_prompt_sha256=alternate_sha)
        if retry != version:
            version = retry
            continue
        if base_seed is None:
            return version, prompt, meta
        version, prompt, meta = _visual_retry_prompt(film, row, items, base_seed, version, prompt, meta)
        if "retry_corrections" not in meta:
            return version, prompt, meta
        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
        retry = _beat_retry_version(row, ladder_items, meta["prompt_sha256"], version=version,
                                    alternate_prompt_sha256=alternate_sha)
        if retry == version:
            return version, prompt, meta
        version = retry


def build_payload(film: Path, shot: str, duration: float, seed: int = 83, *,
                  beat_version: int = BEAT_PROMPT_VERSION, speech_i2v: dict | None = None) -> tuple[dict, dict]:
    row = shot_row(film, shot)
    inputs = _generation_inputs(film, row, beat_version=beat_version, new_request=True, speech_i2v=speech_i2v)
    return _payload_from_inputs(film, row, inputs, duration, seed)


def _payload_from_inputs(film: Path, row: dict, inputs: tuple, duration: float, seed: int) -> tuple[dict, dict]:
    prompt, images, voice, meta = inputs
    payload = _ref2v_payload(prompt, images, voice, meta, duration, seed)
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


def _ref2v_payload(prompt: str, images: list[Path], voice: Path | None, meta: dict, duration: float, seed: int) -> dict:
    payload = {
        "mode": meta["mode"], "prompt": prompt, **meta["h3_size"],
        "durationSeconds": duration, "seed": seed,
    }
    if meta["mode"] == "i2v":
        payload["firstFrameBase64"] = base64.b64encode(images[0].read_bytes()).decode()
        return payload
    payload["referenceImagesBase64"] = [base64.b64encode(path.read_bytes()).decode() for path in images]
    if meta["generation_mode"]["mode"] == "beat":
        payload["useReferenceVideoAudio"] = False
    if voice:
        audio = voice.read_bytes()
        if "speech_reference" in meta and hashlib.sha256(audio).hexdigest() != meta["voice_sha256"]:
            raise ValueError("speech reference changed during payload construction")
        payload["referenceAudiosBase64"] = [base64.b64encode(audio).decode()]
    return payload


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


def _validate_task_inputs(film: Path, shot: str, state: dict, *, candidate: bool = False,
                          provider: str | None = None) -> dict:
    row = shot_row(film, shot)
    bound = "beat_input_binding" in state
    if ("subclip_chain" in state or state.get("generation_version") == SUBCLIP_CHAIN_VERSION
            or re.fullmatch(r"subclip-[0-9a-f]{64}", str(state.get("task_id")))):
        if bound or "speech_i2v" in state or "speech_reference" in state:
            raise ValueError(f"{shot}: unexpected whole-shot speech binding on a subclip chain")
        _validate_subclip_task(film, row, state, candidate=candidate)
        return {}
    if (state.get("acceptance") == "PASS" and "download_sha256" in state
            and state["download_sha256"] != state.get("sha256")):
        raise ValueError(f"{shot}: downloaded video changed; select a tracked candidate or reroll")
    if "silent_speech_repair" in row and state.get("role") != "":
        raise BeatPromptOrFrameChanged(f"{shot}: task predates the silent speech repair")
    if bound:
        binding = state["beat_input_binding"]
        if (not isinstance(binding, dict) or type(binding.get("version")) is not int
                or binding["version"] != BEAT_INPUT_BINDING_VERSION
                or (state.get("generation_mode") or {}).get("mode") != "beat"):
            raise ValueError(f"{shot}: invalid beat input binding version")
    elif any(key in state for key in ("speech_reference", "speech_i2v")) or (
            state.get("generation_version") == BEAT_STOP_SPEAKING_VERSION):
        raise ValueError(f"{shot}: missing beat input binding")
    speech_i2v = state.get("speech_i2v")
    if ("speech_i2v" in state or state.get("mode") == "i2v") and (
            not speech_i2v or state.get("mode") != "i2v" or not state.get("generation_mode")):
        raise ValueError(f"{shot}: missing or invalid whole-shot speech i2v record")
    if not state.get("generation_mode"):
        if "speech_reference" in state or state.get("task_id") and row.get("generation_mode"):
            raise ValueError(f"{shot}: task predates reviewed generation inputs; archive before reroll")
        return {}
    version = state.get("generation_version") if state.get("generation_mode", {}).get("mode") == "beat" else BEAT_PROMPT_VERSION
    if version != 4 and version not in BEAT_PROMPT_VERSIONS:
        raise ValueError(f"{shot}: unknown beat generation version")
    speech_reference = state.get("speech_reference")
    if "speech_reference" in state and not isinstance(speech_reference, dict):
        raise ValueError(f"{shot}: invalid speech reference binding")
    meta = _generation_inputs(film, row, beat_version=version, provider=provider,
                              speech_reference=speech_reference, speech_i2v=speech_i2v,
                              replay_binding=bound, retry_corrections=state.get("retry_corrections"))[3]
    if speech_i2v is not None:
        role, bootstrap, _ = voice_requirements(film, shot)
        if role and bootstrap != shot and accepted_shot_errors(film, shot_row(film, bootstrap)):
            raise ValueError(f"{bootstrap}: accept {role} bootstrap shot first")
    changed = {key for key, value in meta.items() if state.get(key) != value}
    if bound and changed.intersection(("beat_input_binding", "speech_reference", "speech_i2v")):
        raise ValueError(f"{shot}: generation inputs changed since submission; archive before reroll")
    changed.update(key for key in ("direction_sha256", "beat_motion_guide") if key in state and key not in meta)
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
    duration_changed = state["duration_requested"] != _planned_shot_sec(film, shot)
    if (not bound and not candidate and state.get("acceptance") == "PASS" and not duration_changed
            and meta["generation_mode"]["mode"] == "beat" and changed == {"prompt_sha256"}):
        legacy_meta = _generation_inputs(film, row, beat_version=version, provider=provider, legacy_back_noun=True,
                                         speech_reference=speech_reference)[3]
        if legacy_meta["prompt_sha256"] == state.get("prompt_sha256"):
            changed.discard("prompt_sha256")
    if changed or duration_changed:
        message = f"{shot}: generation inputs changed since submission; archive before reroll"
        if not duration_changed and meta["generation_mode"]["mode"] == "beat":
            old_frame = state.get("frame_sha256")
            if ({"frame_sha256", "image_sha256"} <= changed and isinstance(old_frame, str)
                    and state.get("image_sha256") == [old_frame, *meta["image_sha256"][1:]]):
                changed.difference_update(("frame_sha256", "image_sha256"))
            if changed <= {"prompt_sha256"}:
                raise BeatPromptOrFrameChanged(message)
        raise ValueError(message)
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
        no_sample = "speech_reference" in task and task["speech_reference"]["sample_range"] is None
        if role and no_sample and accepted_shot_errors(film, shot_row(film, bootstrap)):
            raise ValueError(f"{bootstrap}: accept {role} bootstrap shot first")
        if role and (bank is None or (
                needs_voice_ref and not task.get("voice_ref") and not (no_sample or task.get("speech_i2v")))):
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
    _validate_task_inputs(film, shot, state, candidate=candidate, provider=provider)
    digest = file_sha256(video)
    if state.get("download_sha256", state.get("sha256", digest)) != digest:
        raise ValueError(f"{shot}: downloaded video changed; select a tracked candidate or reroll")
    if candidate:
        cache_candidate_asr(film, shot, digest, asr_path)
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
        leading_glitch = glitches.get("leading_glitch")
        speech_pauses = (
            pause for pause in glitches.get("long_pauses", [])
            if not (leading_glitch and pause["start"] == leading_glitch["end"]
                    and pause["duration"] == leading_glitch["gap_after"])
        )
        if role and (not glitches.get("segments") or glitches.get("mid_speech_glitches") or
                     any(pause["duration"] >= 1.5 for pause in speech_pauses)):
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
        if (not candidate and "beat_input_binding" in state
                and state.get("track_speech_failure") and state.get("task_id")
                and meaning.get("video_sha256") == state.get("download_sha256") == digest
                and meaning["verdict"] != "PASS"
                and _speech_line(row) == speech_chars(meaning["expected_spoken"])):
            blocked = {issue["evidence"] for issue in meaning["blocking_issues"] if issue["check"] == "asr_meaning"}
            failures = [{**item, "fragment": speech_chars(item["fragment"])}
                        for item in meaning.get("speech_errors", []) if item["evidence"] in blocked]
            if failures or LOW_SPEECH_COVERAGE_CUE in blocked:
                if file_sha256(video) != digest:
                    raise ValueError(f"{shot}: video changed during acceptance")
                _validate_task_inputs(film, shot, state, provider=provider)
                state["speech_failure"] = {
                    "shot": shot, "line": _speech_line(row), "reference_audio_sha256": state.get("voice_sha256") or "",
                    "task_id": state["task_id"], "video_sha256": digest, "asr_sha256": meaning["asr_sha256"],
                    "errors": failures,
                }
        raise AttemptFailed(f"{shot}: " + "; ".join(errors), *dict.fromkeys(checks))
    state.update(technical_decode="PASS", acceptance_asr_sha256=meaning["asr_sha256"])
    if file_sha256(video) != digest or meaning["video_sha256"] != digest:
        raise ValueError(f"{shot}: video changed during acceptance")
    rechecked = _validate_task_inputs(film, shot, state, candidate=candidate, provider=provider)
    if candidate:
        state.pop("rechecked_h3_size", None)
        state.update(rechecked)
    state.pop("candidate_visual_review", None)
    state.update(sha256=digest, duration=duration, role=role)
    return meaning, reviewed


def _finish_acceptance(film: Path, shot: str, state: dict, role: str, bootstrap: str) -> dict | None:
    voice = ensure_voice_lock(film, role=role, shot=shot) if role and shot == bootstrap else None
    state.pop("track_speech_failure", None)
    state.update(state="DOWNLOADED", acceptance="PASS", file=str(film / "shots" / f"{shot}.mp4"))
    _save_task(film / "tasks" / f"{shot}.task.json", state)
    return voice


def _reset_acceptance(state: dict, shot: str) -> None:
    state.update(state="NEEDS_ACCEPTANCE", shot=shot)
    for key in ("acceptance", "acceptance_error", "acceptance_asr_sha256", "technical_decode", "visual_issues",
                "candidate_visual_review", "failure_categories", "review_observations", "speech_failure"):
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
        state.pop("track_speech_failure", None)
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


def _submit_and_download(film: Path, row: dict, taskf: Path, video: Path, state: dict,
                         payload: dict | None, *, normalize: bool = True) -> dict:
    shot = row["id"]
    active_task_guard(film / "tasks", taskf)
    if payload is None and state.get("state") in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        raise ValueError(f"{shot}: recover uncertain submission before reposting")
    key = api_key()
    if not state.get("task_id"):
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
        log(shot, "SUBMITTED", tid, state["generation_mode"]["mode"])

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
            trim = _normalize_beat_download(film, row, part, state["task_id"]) if normalize else {}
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

    return state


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
    prior = load_candidates(film)["shots"].get(shot, {}).get("items", [])
    if "beat" in row:
        used, _ = _speech_i2v_used(film, row, prior, state)
        if used and not _pending_task(film, shot, state) and (
                used is not state or used.get("acceptance") == "FAIL" or used.get("state") in FAILURE_STATES or reroll):
            raise AttemptFailed(used.get("acceptance_error") or used.get("error") or
                                f"{shot}: whole-shot speech i2v slot already used",
                                *used.get("failure_categories", []))
        if used is state:
            reroll = False
    if reroll and (video.is_file() or state):
        if state.get("task_id") and state.get("state") not in SUCCESS_STATES | FAILURE_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED"}:
            raise ValueError(f"{shot}: finish polling the active task before rerolling")
        issues = [state["acceptance_error"]] if _visual_only_failure(state) and state.get("acceptance_error") else None
        archived = archive_current_shot(film, shot, note="archived before reroll", issues=issues, clear_active=True)
        if archived and archived not in prior:
            prior.append(archived)
        state = {}

    if state.get("task_id"):
        _validate_task_inputs(film, shot, state, provider=provider)
    if generation is not None and state and state.get("generation") != generation:
        raise ValueError(f"{shot}: existing attempt belongs to another generation run")
    if state.get("state") == "REJECTED":
        raise AttemptFailed(state.get("error") or f"{shot}: rejected by H3")
    if video.is_file():
        if state.get("state") not in SUCCESS_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED"}:
            raise ValueError(f"{shot}: existing untracked video; run accept-shot or use --reroll")
        if accepted_shot_errors(film, row):
            if state.get("acceptance") == "PASS" and state.get("sha256") != file_sha256(video):
                raise ValueError(f"{shot}: downloaded video changed; select a tracked candidate or reroll")
            _accept_attempt(film, shot, provider)
        if state.get("speech_i2v"):
            archive_current_shot(film, shot, note="h3 completed download")
        return 0

    payload = None
    if not state.get("task_id"):
        if submission is None:
            submission = _submission_inputs(film, row, prior, provider, base_seed=seed)
        beat_version, prompt, meta = submission
        if generation is None and "retry_corrections" in meta:
            used = {item["task_id"] for item in prior if item.get("task_id") and _attempt_base_seed(item) == seed
                    and item.get("frame_sha256") == meta["frame_sha256"]
                    and item.get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]}
            if len(used) >= MAX_ATTEMPTS:
                raise ValueError(f"{shot}: visual generation attempts exhausted for seed {seed}")
        role, bootstrap, _ = voice_requirements(film, shot)
        lint = lint_prompt(prompt, shot_id=shot, shot_sec=duration, is_first_shot=shot == bootstrap,
                           rules=load_brief_rules(film), silent=not role, mode=meta["generation_mode"]["mode"],
                           allow_reference_video="beat_motion_guide" in meta,
                           expect_audio_tag=bool(meta["voice_ref"]) if "speech_reference" in meta or "speech_i2v" in meta
                           else beat_version != BEAT_SYLLABLE_NOVOICE_VERSION,
                           action_adaptations=validate_action_adaptations(row))
        for warning in lint["warnings"]:
            log(shot, "PROMPT_WARN", warning)
        if not lint["ok"]:
            raise ValueError("PROMPT LINT FAIL:\n  - " + "\n  - ".join(lint["errors"]))
        inputs = _generation_inputs(film, row, beat_version=beat_version, provider=provider,
                                    speech_reference=meta.get("speech_reference"), speech_i2v=meta.get("speech_i2v"),
                                    replay_binding="beat_input_binding" in meta,
                                    retry_corrections=meta.get("retry_corrections"))
        payload, submitted_meta = _payload_from_inputs(film, row, inputs, duration, seed)
        if submitted_meta != meta:
            raise ValueError(f"{shot}: generation inputs changed during payload construction")
        state = {**meta, "state": "SUBMITTING", "shot": shot, "duration_requested": duration, "seed": seed,
                 "generation": generation, "task_id": None, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if "beat_input_binding" in meta and "speech_i2v" not in meta:
            # Only the first acceptance of a newly submitted take can supply retry evidence.
            state["track_speech_failure"] = True
    state = _submit_and_download(film, row, taskf, video, state, payload)

    _accept_attempt(film, shot, provider)
    candidate = archive_current_shot(film, shot, note="h3 completed download", clear_active=False)
    if candidate:
        log(shot, "CANDIDATE", candidate["candidate_id"])
    print(json.dumps({"ok": True, "shot": shot, "task_id": state["task_id"], "file": str(video)}, ensure_ascii=False))
    return 0


def run(film: Path, shot: str, duration: float | None = None, seed: int = 83, *, reroll: bool = False) -> int:
    film = Path(film).resolve()
    with _submission_lock(film):
        try:
            return _run(film, shot, duration, seed, reroll=reroll)
        except SpeechRetryStopped as stop:
            _write_speech_retry_report(film, shot, stop)
            raise
        except AttemptFailed as exc:
            task_path = film / "tasks" / f"{shot}.task.json"
            task = read_strict_json(task_path) if task_path.is_file() else {}
            if task.get("speech_i2v") and (task.get("acceptance") == "FAIL" or task.get("state") in FAILURE_STATES):
                item = archive_current_shot(film, shot, note="failed H3 attempt",
                                            issues=[task.get("acceptance_error") or str(exc)])
                _write_speech_i2v_failure(film, shot, task, item)
            elif "beat_input_binding" in task and (
                    task.get("speech_failure") or task.get("generation_version") in SHORT_SPEECH_RETRY_VERSIONS):
                archive_current_shot(film, shot, note="failed H3 attempt", issues=[str(exc)])
                items = load_candidates(film)["shots"][shot]["items"]
                attempts = _repeated_speech_attempts(film, shot_row(film, shot), items, task.get("voice_sha256") or "")
                if attempts:
                    _write_speech_retry_report(
                        film, shot, RepeatedSpeechFailure(shot, attempts, task["prompt_sha256"]))
                elif task.get("generation_version") in SHORT_SPEECH_RETRY_VERSIONS:
                    try:
                        _submission_inputs(film, shot_row(film, shot), items, "auto")
                    except SpeechRetryStopped as stop:
                        _write_speech_retry_report(film, shot, stop)
            raise


def _pending_task(film: Path, shot: str, state: dict) -> bool:
    status = state.get("state")
    if status in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        return True
    if not state.get("task_id") or status in FAILURE_STATES:
        return False
    if (status in SUCCESS_STATES | {"NEEDS_ACCEPTANCE"} and not state.get("acceptance")
            and not state.get("failure_categories") and "subclip_chain" not in state
            and (state.get("generation_mode") or {}).get("mode") == "beat"):
        return True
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


def _recheck_shot(film: Path, row: dict, provider: str, *, h3_size: dict | None = None,
                  only_candidate: str | None = None) -> dict:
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
        if only_candidate is not None and item["candidate_id"] != only_candidate:
            continue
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
                                               ("task_id", "prompt_sha256", "frame_sha256", "mode", "h3_size",
                                                "beat_input_binding")):
                raise ValueError("archived candidate task record mismatch")
            if "silent_speech_repair" in row and state.get("role") != "":
                continue
            if "placement_repair" in row and state.get("generation_version") in BEAT_PROMPT_VERSIONS:
                _, _, _, inputs = _generation_inputs(film, row, beat_version=state["generation_version"],
                                                     provider=provider, speech_reference=state.get("speech_reference"),
                                                     speech_i2v=state.get("speech_i2v"),
                                                     retry_corrections=state.get("retry_corrections"))
                if state["prompt_sha256"] != inputs["prompt_sha256"]:
                    continue
            _reset_acceptance(state, shot)
            asr = video.with_name("asr.json")
            meaning, reviewed = _check_downloaded_shot(
                film, shot, video, state, role, provider, asr_path=asr, candidate=True,
            )
            checked_review(film, row, reviewed, video=video)
        except BeatPromptOrFrameChanged as exc:
            result["failures"][candidate_id] = [str(exc)]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
            failure = str(exc)
            issues = state.get("visual_issues") or [failure]
            if "beat" in row and isinstance(exc, AttemptFailed) and (
                    ADDED_SPEECH_CUE in failure or ("asr_meaning" in exc.categories and CHANGED_WORDS_CUE in failure)):
                issues = [failure]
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
        if report.get("repeated_speech_shot") == shot:
            report.pop("repeated_speech_shot")
        if report.get("speech_i2v_shot") == shot:
            report.pop("speech_i2v_shot")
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


def _rebind_passed_beat(film: Path, row: dict, *, provider: str = "auto") -> None:
    sid = row["id"]
    task = read_strict_json(film / "tasks" / f"{sid}.task.json")
    evidence = read_strict_json(film / "qa/H3-MEANING.json")["shots"][sid]
    asr = film / evidence["asr_path"]
    video = film / "shots" / f"{sid}.mp4"
    _validate_task_inputs(film, sid, task, provider=provider)
    video_sha, asr_sha = file_sha256(video), file_sha256(asr)
    if (task.get("acceptance") != "PASS" or evidence.get("verdict") not in ("PASS", "FAIL")
            or video_sha != task.get("sha256") or video_sha != evidence.get("video_sha256")
            or asr_sha != task.get("acceptance_asr_sha256") or asr_sha != evidence.get("asr_sha256")
            or compile_shot_text(row["spoken"])["spoken"] != evidence.get("expected_spoken")):
        raise ValueError(f"{sid}: accepted video, dialogue or ASR changed during repair")
    entry = (_visual_lock(film).get("shots") or {}).get(sid)
    if "beat" in row and entry is not None:
        rebind_beat_review(film, row, entry)
    errors = validate_visual_lock_data(_visual_lock(film), film, [row])
    if errors:
        raise ValueError("; ".join(errors))
    verify_shot_meaning(film, sid, asr_path=asr)
    errors = accepted_shot_errors(film, row)
    if errors:
        raise ValueError("; ".join(errors))


def _subclip_speech_pace(row: dict, part: dict) -> str:
    pace = row.get("speech_pace", "normal")
    if pace == "fast":
        return pace
    spoken = compile_shot_text(part["spoken"])["spoken"]
    if estimate_zh_speech(spoken)["estimated_sec"] >= part["sec"] * 0.80:
        return "fast"
    return pace


def _subclip_take_inputs(film: Path, row: dict, part: dict, index: int, attempt: int, plan_sha: str,
                         images: list[Path], voice: Path | None, meta: dict, base_seed: int,
                         part_mode: str | None = None, *, saved_prompt_sha256: str | None = None,
                         saved_version: int | None = None,
                         corrections: list[str] | None = None) -> tuple[str, dict]:
    pace = _subclip_speech_pace(row, part)
    part_row = {**row, **part, "speech_pace": pace}
    if pace == "fast" and index == 1 and part_mode == "i2v":
        versions = (BEAT_EXACT_DIALOGUE_VERSION, BEAT_PROMPT_VERSION, BEAT_BRISK_RETRY_VERSION, BEAT_COMPLETION_VERSION)
    elif pace == "fast":
        versions = (BEAT_PROMPT_VERSION, BEAT_BRISK_RETRY_VERSION, BEAT_EXACT_DIALOGUE_VERSION, BEAT_COMPLETION_VERSION)
    else:
        versions = (BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_EXACT_DIALOGUE_VERSION, BEAT_BRISK_RETRY_VERSION)
    version = versions[0] if saved_version is None else saved_version
    if version not in versions:
        raise ValueError(f"{row['id']}: invalid saved subclip prompt version")
    if index > 1 or (part_mode or meta["mode"]) == "i2v":
        part_meta = {**meta, "mode": "i2v", "voice_ref": None, "voice_sha256": None}
        prompt = _i2v_subclip_prompt(film, part_row, version=version)
    else:
        part_meta = meta
        prompt = _beat_prompt(film, part_row, len(images), version=version, subclip=True)
        if voice:
            prompt = inject_audio_tag(prompt, role=meta["role"]).replace(
                "keep the same speaker identity and room tone.",
                "match the timbre only. Do not repeat any words from the reference audio.",
            )
    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    # Saved i2v completion takes can replay their original prompt binding.
    if (part_meta["mode"] == "i2v" and version == BEAT_COMPLETION_VERSION
            and saved_prompt_sha256 and saved_prompt_sha256 != prompt_sha256):
        legacy_prompt = _i2v_subclip_prompt(film, part_row, version=version, legacy_completion=True)
        if hashlib.sha256(legacy_prompt.encode()).hexdigest() == saved_prompt_sha256:
            prompt, prompt_sha256 = legacy_prompt, saved_prompt_sha256
    image_hashes = [file_sha256(path) for path in images]
    # The stitched task binds the full plan. Each take binds its part and opening frame.
    inputs = {**part_meta, "generation_version": version, "speech_pace": pace, "shot": row["id"], "part": index,
              "part_sha256": subclip_plan.digest(part), "base_seed": base_seed, "attempt": attempt,
              "seed": base_seed + (index - 1) * MAX_ATTEMPTS * 1000 + attempt * 1000,
              "duration_requested": part["sec"], "prompt_sha256": prompt_sha256,
              "image_sha256": image_hashes, "frame_sha256": image_hashes[0]}
    if corrections is not None:
        prompt, inputs = _with_corrections(prompt, inputs, corrections)
    return prompt, inputs


def _subclip_visual_failures(row: dict, response: object, *, require_gap: bool = False) -> list[str]:
    if not subclip_plan.valid_visual_response(response, require_gap=require_gap):
        return ["invalid structured response"]
    expected = dict(SUBCLIP_VISUAL_FLAGS)
    if not row["beat"]["product_visible"] and type(response["product_visible"]) is bool:
        expected["product_visible"] = response["product_visible"]
    return [name for name, value in expected.items() if response[name] is not value]


def _review_subclip(film: Path, row: dict, part: dict, take: Path, images: list[Path],
                    state: dict, actual: float, provider: str) -> None:
    last = take / f"part-{state['part']}-last.jpg"
    video = take / "video.mp4"
    write_jpeg(last, ["-i", str(video), "-map", "0:v:0", "-vf", JPEG_FULL_RANGE], last_frame=True)
    state["last_frame_sha256"] = file_sha256(last)
    with tempfile.TemporaryDirectory(prefix="replica-subclip-review-") as directory:
        work = Path(directory)
        frames = [(f"GEN {i + 1}", extract_review_frame(video, actual * i / 6, work / f"gen-{i}.jpg"))
                  for i in range(6)]
        refs = [("OPENING ANCHOR", images[0]), *(("PRODUCT REF", image) for image in images[1:])]
        build_review_sheet([*refs, *frames, ("GEN LAST", last)], take / "review.jpg", cols=5, work=work)
    size = review_policy.size_context(read_strict_json(film / "qa/SIZE-LOCK.json"))
    tolerance = review_policy.load_policy()["size_block_tolerance"]
    prompt = (
        "Judge the numbered generated frames in time order against the labeled hand-off opening and target references. "
        "Opening continuity requires the exact opening composition and pose, product state, lighting and set. "
        f"Check the {row['beat']['shot_size']} framing and this part's required action and visible completion: "
        f"{json.dumps(part['job'], ensure_ascii=False)}. "
        f"Target product visibility required: {row['beat']['product_visible']}. Report whether it is visible. "
        "Require job_achieved and no baked captions, watermarks or newly invented attached tags absent from "
        "OPENING ANCHOR and PRODUCT REF. Treat sewn-in details visible in either reference as existing details. "
        "Reject any newly added price tags, stickers or hangtags. "
        "Check for impossible contact such as intersection with hands or props, or unsupported objects "
        "floating, levitating, or sliding on their own without visible hand grip or physical support. "
        f"Set size_out_of_tolerance when product scale visibly falls outside the {tolerance:.0%} tolerance for "
        f"the locked product size {json.dumps(size, ensure_ascii=False)} and the opening anchor. "
        "For size_evidence, name the numbered GEN frame showing the mismatch and the anthropometric cue "
        "used to judge it. Use an empty string when size_out_of_tolerance is false. "
        "Set person_consistent true for a product-only part when no person is expected. "
        f"{PRODUCT_IDENTITY_RULE} {OUTFIT_RULE}"
    )
    prompt += (
        " For job_gap, return an empty string if job_achieved is true. If job_achieved is false, "
        "write one non-empty English sentence naming the required end state that is missing and what the frames show instead."
    )
    response, used = invoke_vlm([take / "review.jpg"], prompt, SUBCLIP_REVIEW_SCHEMA, provider=provider)
    inputs = subclip_plan.review_inputs(take, state, part)
    raw = save_raw(film, row["id"], uuid4().hex, "subclip-review", response, used, inputs)
    state["review"] = {"provider": used, "raw": raw}
    failures = _subclip_visual_failures(row, response, require_gap=True)
    if "job_achieved" in failures:
        failures[failures.index("job_achieved")] = f"job_achieved: {response['job_gap'].strip()}"
    if "size_out_of_tolerance" in failures:
        detail = response.get("size_evidence", "").strip()
        if detail:
            failures[failures.index("size_out_of_tolerance")] = f"size_out_of_tolerance: {detail}"
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}",
                            "subclip_visual", "size_out_of_tolerance")
    if failures:
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}", "subclip_visual")


_subclip_asr = subclip_plan.compare_part_asr


def _checked_subclip_take(film: Path, row: dict, part: dict, take: Path, state: dict, inputs: dict) -> Path:
    video = take / "video.mp4"
    last = take / f"part-{inputs['part']}-last.jpg"
    asr = take / "asr.json"
    if (state.get("state") != "DOWNLOADED" or state.get("acceptance") != "PASS"
            or state.get("technical_decode") != "PASS"
            or any(state.get(key) != value for key, value in inputs.items())
            or file_sha256(video) != state.get("download_sha256")
            or file_sha256(last) != state.get("last_frame_sha256")
            or file_sha256(asr) != state.get("asr_sha256")
            or _subclip_asr(part, asr, row["id"], state["download_sha256"])["verdict"] != "PASS"):
        raise ValueError(f"{row['id']}: accepted subclip take or its input binding changed")
    review = read_strict_json(bound_raw_path(film, state["review"]))
    if (review.get("inputs") != subclip_plan.review_inputs(take, state, part)
            or _subclip_visual_failures(row, review.get("response"))):
        raise ValueError(f"{row['id']}: accepted subclip visual evidence changed")
    return last


def _subclip_folder(film: Path, shot: str, index: int, inputs: dict) -> Path:
    scope = subclip_plan.digest(inputs)
    return film / "shots/candidates" / shot / "subclips" / f"part-{index}" / scope


def _generate_subclip_part(film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
                           voice: Path | None, meta: dict, base_seed: int, provider: str, *,
                           part_mode: str | None = None) -> tuple[dict | None, list]:
    _, first = _subclip_take_inputs(film, row, part, index, 0, plan_sha, images, voice, meta, base_seed,
                                   part_mode=part_mode)
    folder = _subclip_folder(film, row["id"], index, first)
    pace = _subclip_speech_pace(row, part)
    attempts = []
    previous = {}
    for attempt in range(MAX_ATTEMPTS):
        take = folder / f"take-{attempt + 1:02d}"
        taskf, video, asr = take / "take.task.json", take / "video.mp4", take / "asr.json"
        state = read_strict_json(taskf) if taskf.is_file() else {}
        corrections = state.get("retry_corrections")
        version = state.get("generation_version")
        if not state and previous:
            version = previous["generation_version"]
            corrections = [*previous.get("retry_corrections", []), previous["acceptance_error"]]
        prompt, inputs = _subclip_take_inputs(film, row, part, index, attempt, plan_sha, images, voice, meta, base_seed,
                                              part_mode=part_mode, saved_prompt_sha256=state.get("prompt_sha256"),
                                              saved_version=version, corrections=corrections)
        if state and any(state.get(key) != value for key, value in inputs.items()):
            raise ValueError(f"{row['id']}: saved subclip submission inputs changed")
        if state.get("acceptance") == "PASS":
            _checked_subclip_take(film, row, part, take, state, inputs)
        elif state.get("acceptance") != "FAIL":
            take.mkdir(parents=True, exist_ok=True)
            try:
                if not state.get("download_sha256"):
                    payload = None
                    if not state:
                        lint = lint_prompt(prompt, shot_id=row["id"], shot_sec=part["sec"], mode="beat", pace=pace,
                                           is_first_shot=voice is None or inputs["mode"] == "i2v",
                                           expect_audio_tag=inputs["mode"] != "i2v",
                                           silent=not part["spoken"], rules=load_brief_rules(film))
                        if not lint["ok"]:
                            raise ValueError("subclip prompt lint failed: " + "; ".join(lint["errors"]))
                        payload = _ref2v_payload(prompt, images, voice, inputs, part["sec"], inputs["seed"])
                        state = {**inputs, "state": "SUBMITTING", "task_id": None}
                        log(row["id"], "SUBCLIP", index, "TAKE", attempt + 1)
                    _submit_and_download(film, row, taskf, video, state, payload, normalize=False)
                video_sha = file_sha256(video)
                if video_sha != state["download_sha256"]:
                    raise ValueError(f"{row['id']}: downloaded subclip changed")
                try:
                    actual = ffprobe_duration(video)
                    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(video),
                                    "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], check=True)
                except (ValueError, subprocess.CalledProcessError) as exc:
                    raise AttemptFailed("subclip video and audio decode failed", "technical_decode") from exc
                if not math.isfinite(actual) or abs(actual - part["sec"]) > .75:
                    raise AttemptFailed(f"subclip duration {actual}s differs from {part['sec']}s", "duration")
                asr_verify._transcribe(film, row["id"], video, asr, "zh")
                meaning = _subclip_asr(part, asr, row["id"], video_sha)
                state["asr_sha256"] = file_sha256(asr)
                if meaning["verdict"] != "PASS":
                    raise AttemptFailed("subclip ASR failed: " + ", ".join(meaning["issues"]), "asr_meaning")
                _review_subclip(film, row, part, take, images, state, actual, provider)
                state.update(state="DOWNLOADED", acceptance="PASS", technical_decode="PASS")
                _save_task(taskf, state)
            except AttemptFailed as exc:
                state.update(acceptance="FAIL", acceptance_error=str(exc), failure_categories=exc.categories)
                _save_task(taskf, state)

        if state["acceptance"] == "PASS":
            return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts
        previous = state
        attempts.append({"part": index, "seed": inputs["seed"], "task_id": state.get("task_id"),
                         "candidate": str(take.relative_to(film)), "issues": [state["acceptance_error"]],
                         "failure_categories": state["failure_categories"]})
    return None, attempts


def _part_artifacts(film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
                    voice: Path | None, meta: dict, base_seed: int, receipt: dict, *,
                    part_mode: str | None = None) -> tuple[Path, Path]:
    if (not isinstance(receipt, dict) or type(receipt.get("attempt")) is not int
            or not 0 <= receipt["attempt"] < MAX_ATTEMPTS):
        raise ValueError(f"{row['id']}: invalid subclip attempt")
    _, first = _subclip_take_inputs(film, row, part, index, 0, plan_sha, images, voice, meta, base_seed,
                                   part_mode=part_mode)
    folder = _subclip_folder(film, row["id"], index, first)
    take = folder / f"take-{receipt['attempt'] + 1:02d}"
    task = take / "take.task.json"
    if file_sha256(task) != receipt.get("task_sha256"):
        raise ValueError(f"{row['id']}: subclip task hash changed")
    state = read_strict_json(task)
    _, inputs = _subclip_take_inputs(film, row, part, index, receipt["attempt"], plan_sha, images, voice, meta,
                                    base_seed, part_mode=part_mode, saved_prompt_sha256=state.get("prompt_sha256"),
                                    saved_version=state.get("generation_version"),
                                    corrections=state.get("retry_corrections"))
    last = _checked_subclip_take(film, row, part, take, state, inputs)
    return take / "video.mp4", last


def _validate_subclip_task(film: Path, row: dict, state: dict, *, candidate: bool = False) -> None:
    entry = subclip_plan.current(film, row)
    chain = state.get("subclip_chain") or {}
    if (entry is None or not isinstance(chain, dict) or chain.get("plan_sha256") != subclip_plan.digest(entry)
            or type(chain.get("base_seed")) is not int or not isinstance(chain.get("parts"), list)
            or len(chain["parts"]) != len(entry["parts"])):
        raise ValueError(f"{row['id']}: missing or changed subclip plan binding")
    _, images, voice, meta = _generation_inputs(film, row, provider=None)
    expected = {**meta, "generation_version": SUBCLIP_CHAIN_VERSION, "duration_requested": row["sec"],
                "task_id": f"subclip-{subclip_plan.digest(chain)}"}
    changed = {key for key, value in expected.items() if state.get(key) != value}
    # The stitched task also records the parent beat prompt, even though each part binds its own prompt.
    if not candidate and state.get("acceptance") == "PASS" and changed == {"prompt_sha256"}:
        legacy_meta = _generation_inputs(film, row, provider=None, legacy_back_noun=True)[3]
        if legacy_meta["prompt_sha256"] == state.get("prompt_sha256"):
            changed.discard("prompt_sha256")
    if changed or state["download_sha256"] != state["sha256"]:
        raise ValueError(f"{row['id']}: subclip shot generation inputs changed")
    for index, (part, receipt) in enumerate(zip(entry["parts"], chain["parts"]), 1):
        _, last = _part_artifacts(film, row, part, index, chain["plan_sha256"], images, voice, meta,
                                  chain["base_seed"], receipt, part_mode=subclip_plan.part_mode(entry, index, meta["mode"]))
        images[0] = last


def _stitch_subclips(videos: list[Path], output: Path, sec: float, size: dict) -> None:
    target = round(sec * FPS)
    counts = [math.ceil(ffprobe_duration(video) * FPS - .001) for video in videos]
    tempo = sum(counts) / target
    if not .85 <= tempo <= 1.15:
        raise AttemptFailed(f"subclip chain requires excessive retiming ({tempo:.3f}x)", "duration")
    width, height = size["width"], size["height"]
    args, filters, streams = [], [], []
    for i, (video, count) in enumerate(zip(videos, counts)):
        duration = count / FPS
        args.extend(["-i", str(video)])
        filters.extend([
            f"[{i}:v:0]setpts=PTS-STARTPTS,fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration={duration},trim=end_frame={count}[v{i}]",
            f"[{i}:a:0]aresample=48000:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"apad,atrim=duration={duration},asetpts=PTS-STARTPTS[a{i}]",
        ])
        streams.append(f"[v{i}][a{i}]")
    filters.extend([
        f"{''.join(streams)}concat=n={len(videos)}:v=1:a=1[v][a]",
        f"[v]setpts=N*{target - 1}/({sum(counts) - 1}*{FPS}*TB),"
        f"fps={FPS}:round=near,tpad=stop_mode=clone:stop=1,trim=end_frame={target}[outv]",
        f"[a]atempo={tempo}[outa]",
    ])
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", *args,
                    "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
                    "-map", "[outv]", "-map", "[outa]", "-c:v", "libx264", "-c:a", "aac", "-ar", "48000",
                    "-movflags", "+faststart", str(output)], check=True)
    if abs(ffprobe_duration(output) - sec) > .1:
        raise AttemptFailed("stitched subclip duration differs from planned shot duration", "duration")


def _stitched_subclip_failure_part(entry: dict, task: dict, issue: str) -> int:
    evidence = [issue]
    visual_issues = task.get("visual_issues")
    if isinstance(visual_issues, list):
        evidence.extend(item["evidence"] for item in visual_issues
                        if isinstance(item, dict) and isinstance(item.get("evidence"), str))
    timestamps = (float(match[1] or match[2]) for detail in evidence for match in STITCHED_TIMESTAMP.finditer(detail))
    earliest = min((timestamp for timestamp in timestamps if math.isfinite(timestamp)), default=None)
    part_count = len(entry["parts"])
    if earliest is not None:
        ends = list(accumulate(float(part["sec"]) for part in entry["parts"]))
        timestamp = max(0.0, min(earliest, ends[-1]))
        return next((index for index, end in enumerate(ends, 1) if timestamp < end), part_count)
    if any(re.search(r"\b(?:opening|first[ -]frame)\b", detail, re.I) for detail in evidence):
        return 1
    if any(re.search(r"\b(?:ending|final|last[ -]frame)\b", detail, re.I) for detail in evidence):
        return part_count
    repairs = Counter((repair["part"], repair.get("mode")) for repair in entry.get("visual_repairs", []))
    part_modes = entry.get("part_modes", {})
    for index in range(1, part_count + 1):
        mode = part_modes.get(str(index), {}).get("mode")
        if repairs[index, mode] < subclip_plan.visual_repair_limit(mode):
            return index
    return 1


def _stitched_subclip_failure_record(film: Path, row: dict, entry: dict, task: dict, video: Path,
                                     videos: list[Path], exc: AttemptFailed) -> dict:
    stitched = str(video.relative_to(film))
    record = {"candidate": stitched, "task_id": task.get("task_id"), "issues": [str(exc)],
              "failure_categories": exc.categories}
    if STITCHED_NON_VISUAL_CATEGORIES.issuperset(exc.categories):
        return record

    part_index = _stitched_subclip_failure_part(entry, task, str(exc))
    record.update(part=part_index, stitched_candidate=stitched,
                  failure_categories=list(dict.fromkeys([*exc.categories, "subclip_visual"])))
    try:
        part_take = videos[part_index - 1].parent if len(videos) >= part_index else None
        if part_take is None:
            saved_chain = task["subclip_chain"]
            _, images, voice, meta = _generation_inputs(film, row, provider=None)
            for index, (part, receipt) in enumerate(zip(entry["parts"], saved_chain["parts"], strict=True), 1):
                part_video, last = _part_artifacts(
                    film, row, part, index, saved_chain["plan_sha256"], images, voice, meta, saved_chain["base_seed"],
                    receipt, part_mode=subclip_plan.part_mode(entry, index, meta["mode"]),
                )
                if index == part_index:
                    part_take = part_video.parent
                    break
                images[0] = last
        if part_take is not None:
            root = film.resolve()
            sheet = part_take / "review.jpg"
            if (part_take.resolve().is_relative_to(root) and sheet.is_file()
                    and sheet.resolve().is_relative_to(root)):
                record["candidate"] = str(part_take.relative_to(film))
    except (OSError, ValueError, KeyError, TypeError):
        # A failed artifact lookup still leaves the stitched video as evidence.
        pass
    return record


def _generate_subclip_chain(film: Path, row: dict, entry: dict, base_seed: int, provider: str) -> list[dict]:
    """Return failure records, or accept the finished shot and return an empty list."""
    shot = row["id"]
    taskf = film / "tasks" / f"{shot}.task.json"
    video = film / "shots" / f"{shot}.mp4"
    pipeline_require(film, "h3_submit", shot=shot)
    plan_sha = subclip_plan.digest(entry)
    task = read_strict_json(taskf) if taskf.is_file() else {}
    chain = task.get("subclip_chain") or {}
    if task or video.is_file():
        if not chain or (_pending_task(film, shot, task) and video.is_file()):
            raise ValueError(f"{shot}: archive the active H3 shot before generating its subclips")
        if (chain.get("plan_sha256"), chain.get("base_seed")) != (plan_sha, base_seed):
            archive_current_shot(film, shot, note="archived before subclip reroll", clear_active=True)
            chain = {}

    videos = []
    try:
        if not chain or not video.is_file():
            _, images, voice, meta = _generation_inputs(film, row, provider=provider)
            receipts = []
            for index, part in enumerate(entry["parts"], 1):
                part_mode = subclip_plan.part_mode(entry, index, meta["mode"])
                receipt, failures = _generate_subclip_part(film, row, part, index, plan_sha, images, voice, meta,
                                                           base_seed, provider, part_mode=part_mode)
                if receipt is None:
                    return failures
                part_video, last = _part_artifacts(film, row, part, index, plan_sha, images, voice, meta,
                                                   base_seed, receipt, part_mode=part_mode)
                receipts.append(receipt)
                videos.append(part_video)
                images[0] = last
            chain = {"plan_sha256": plan_sha, "base_seed": base_seed, "parts": receipts}
            video.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".subclip-stitch-", dir=video.parent) as directory:
                output = Path(directory) / "stitched.mp4"
                _stitch_subclips(videos, output, row["sec"], meta["h3_size"])
                digest = file_sha256(output)
                task = {**meta, "generation_version": SUBCLIP_CHAIN_VERSION, "state": "DOWNLOADED", "shot": shot,
                        "file": str(video), "task_id": f"subclip-{subclip_plan.digest(chain)}",
                        "duration_requested": row["sec"], "download_sha256": digest, "sha256": digest,
                        "subclip_chain": chain}
                _validate_subclip_task(film, row, task)
                _save_task(taskf, task)
                output.replace(video)
        if task.get("acceptance") == "FAIL" and task.get("failure_categories") != ["tool_error"]:
            raise AttemptFailed(task["acceptance_error"], *task["failure_categories"])
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except AttemptFailed as exc:
        # Acceptance persists its evidence to disk in a separate task object.
        if taskf.is_file():
            task = read_strict_json(taskf)
        return [_stitched_subclip_failure_record(film, row, entry, task, video, videos, exc)]
    archive_current_shot(film, shot, note="accepted H3 subclip chain", clear_active=False)
    return []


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
        repair = state.get("vo_pronunciation_repair", {})
        protected = set(repair.get("accepted", []))
        locked = protected if repair.get("second_repair_shot_id") else set()
        outcome_locked = {sid for receipt in state.get("visible_outcome_repairs", {}).values()
                          for sid in receipt["inputs"]["accepted"]}
        placement = state.get("placement_repair_accepted", {})
        placement_protected = set(placement.get("shots", []))
        for row in rows:
            sid = row["id"]
            if shots and sid not in shots:
                continue
            selected.append(sid)
            if not accepted_shot_errors(film, row):
                skipped.append(sid)
                _clear_shot_failure(path, report, sid)
            else:
                if sid in placement_protected and beat_review_presenter(film) != placement["presenter"]:
                    raise ValueError(f"{sid}: presenter contract changed during placement repair")
                repair_protected = sid in protected or sid in placement_protected or sid in outcome_locked
                if "beat" in row or repair_protected:
                    taskf = film / "tasks" / f"{sid}.task.json"
                    task = read_strict_json(taskf) if taskf.is_file() else {}
                    if task.get("acceptance") == "PASS":
                        try:
                            _rebind_passed_beat(film, row, provider=provider)
                        except BeatPromptOrFrameChanged:
                            if (sid in locked or sid in outcome_locked or not repair_protected
                                    or _pending_task(film, sid, task)):
                                raise
                            archive_current_shot(film, sid, note="archived before reroll after prompt or opening frame change",
                                                 clear_active=True)
                        else:
                            skipped.append(sid)
                            _clear_shot_failure(path, report, sid)
                            continue
                if sid in outcome_locked:
                    raise ValueError(f"{sid}: protected accepted take is unavailable during visible outcome repair")
                if sid in locked:
                    raise ValueError(f"{sid}: protected accepted take is unavailable during VO repair")
                taskf = film / "tasks" / f"{sid}.task.json"
                active = read_strict_json(taskf) if taskf.is_file() else {}
                items = load_candidates(film)["shots"].get(sid, {}).get("items", [])
                used, archived_i2v = _speech_i2v_used(film, row, items, active)
                resume_i2v = used is active and not (
                    active.get("acceptance") == "FAIL" or active.get("state") in FAILURE_STATES)
                if used and not resume_i2v and not _pending_task(film, sid, active):
                    if archived_i2v is None:
                        error = (used.get("acceptance_error") or used.get("error")
                                 or f"Remote failure: {used.get('terminal_error', used.get('state'))}")
                        archived_i2v = archive_current_shot(film, sid, note="failed H3 attempt", issues=[error],
                                                            clear_active=True)
                    if archived_i2v["issues"]:
                        return _write_speech_i2v_failure(film, sid, used, archived_i2v)
                    rechecked = _recheck_shot(film, row, provider, h3_size=h3_size,
                                              only_candidate=archived_i2v["candidate_id"])
                    if not rechecked["candidate_id"]:
                        raise ValueError(f"{sid}: saved whole-shot speech i2v could not be reused")
                    reused[sid] = rechecked["candidate_id"]
                    _clear_shot_failure(path, report, sid)
                    continue
                split = None if resume_i2v or _pending_task(film, sid, active) else subclip_plan.current(film, row)
                if split is not None:
                    attempts = _generate_subclip_chain(film, row, split, base_seed, provider)
                    if attempts:
                        report["shots"][sid] = attempts
                        report.pop("repeated_speech_shot", None)
                        report.pop("speech_i2v_shot", None)
                        write_json(path, report)
                        return {"ok": False, "shot": sid, "failures": str(path), "attempts": attempts,
                                "subclip_chain": True}
                    _clear_shot_failure(path, report, sid)
                    continue
                rechecked = ({"candidate_id": None, "tool_errors": []} if resume_i2v else
                             _recheck_shot(film, row, provider, h3_size=h3_size))
                if rechecked["candidate_id"]:
                    reused[sid] = rechecked["candidate_id"]
                    _clear_shot_failure(path, report, sid)
                    continue
                if rechecked["tool_errors"]:
                    raise ASRToolError("; ".join(rechecked["tool_errors"]))
                items = load_candidates(film)["shots"].get(sid, {}).get("items", [])
                while True:
                    active = read_strict_json(taskf) if taskf.is_file() else {}
                    if _pending_task(film, sid, active) or resume_i2v:
                        submission = None
                        generation = active.get("generation")
                        attempt = generation["attempt"] if generation else 0
                        seed = active.get("seed", base_seed)
                    else:
                        retry_take = "beat_input_binding" in active and (
                            active.get("speech_failure") or active.get("generation_version") in SHORT_SPEECH_RETRY_VERSIONS
                        )
                        if (retry_take or _visual_only_failure(active)) and (
                                active.get("acceptance") == "FAIL" or active.get("state") in FAILURE_STATES):
                            # Recover a failure saved just before interruption.
                            error = active.get("acceptance_error") or active.get("error") or "H3 task failed"
                            archived = archive_current_shot(film, sid, note="failed H3 attempt", issues=[error])
                            if archived and not any(item["candidate_id"] == archived["candidate_id"] for item in items):
                                items.append(archived)
                        try:
                            submission = _submission_inputs(film, row, items, provider, base_seed=base_seed)
                        except SpeechRetryStopped as stop:
                            return _write_speech_retry_report(film, sid, stop)
                        version, _, meta = submission
                        prompt_hashes = {meta["prompt_sha256"]}
                        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
                        if alternate_sha is not None:
                            prompt_hashes.add(alternate_sha)
                        visual_retry = "retry_corrections" in meta
                        failed = [item for item in items if item.get("issues")
                                  and (item.get("prompt_sha256") in prompt_hashes or
                                       visual_retry and item.get("frame_sha256") == meta["frame_sha256"])
                                  and item.get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]
                                  and (_attempt_base_seed(item) == base_seed if visual_retry else
                                       (item.get("generation") or {}).get("base_seed") == base_seed)]
                        attempt = 1 + max(((item.get("generation") or {}).get("attempt", 0) for item in failed),
                                          default=-1)
                        if visual_retry:
                            attempt = max(attempt, len({(item["prompt_sha256"], item.get("task_id"), item["seed"])
                                                        for item in failed}))
                        if attempt >= MAX_ATTEMPTS:
                            exhausted_sha = failed[-1]["prompt_sha256"] if visual_retry else meta["prompt_sha256"]
                            attempts = [
                                {"seed": item["seed"], "candidate": item["video"] or item["task"], "issues": item["issues"],
                                 "task_id": item.get("task_id"),
                                 "failure_categories": item.get("failure_categories", ["tool_error"])}
                                for item in failed
                            ]
                            report["shots"][sid] = attempts
                            report.pop("repeated_speech_shot", None)
                            report.pop("speech_i2v_shot", None)
                            write_json(path, report)
                            return {"ok": False, "shot": sid, "failures": str(path), "attempts": attempts,
                                    "prompt_sha256": exhausted_sha}
                        seed = base_seed + 1000 * attempt
                        generation = {"base_seed": base_seed, "attempt": attempt}
                        if active:
                            archived = next((item for item in items if item.get("issues")
                                             and item.get("prompt_sha256") == active.get("prompt_sha256")
                                             and item.get("h3_size") == active.get("h3_size")
                                             and (item.get("task_id"), item.get("generation"))
                                             == (active.get("task_id"), active.get("generation"))), None)
                            if archived:
                                video = film / "shots" / f"{sid}.mp4"
                                if archived.get("video_sha256") == (file_sha256(video) if video.is_file() else None):
                                    archive_current_shot(film, sid, note="failed H3 attempt", issues=archived["issues"], clear_active=True)
                    try:
                        _run(film, sid, seed=seed, provider=provider, submission=submission, generation=generation)
                    except AttemptFailed as exc:
                        failed_task = read_strict_json(taskf)
                        if failed_task.get("speech_i2v"):
                            item = archive_current_shot(film, sid, note="failed H3 attempt", issues=[str(exc)],
                                                        clear_active=True)
                            return _write_speech_i2v_failure(film, sid, failed_task, item)
                        issues = ([str(exc)] if "beat" in row else failed_task.get("visual_issues") or [str(exc)])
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
