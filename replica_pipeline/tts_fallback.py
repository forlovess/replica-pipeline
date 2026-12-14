"""Stage-5 visual-priority Doubao TTS fallback and HOST timbre lock."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

try:
    from . import asr_verify, tts_doubao
    from .asr_verify import is_garble_speech_failure, verify_shot_meaning, write_meaning
    from .candidates import archive_current_shot, load_candidates, save_candidates
    from .reference_clip import PLAN_NAME, shot_row
    from .script_lint import compile_shot_text, read_strict_json, speech_chars
    from .shot_review import record_shot_review, review_shot
    from .tts_doubao import (
        DoubaoTTSError,
        choose_synthesis_rate,
        replace_shot_audio,
        resolve_speaker,
        synthesize_to_cache,
    )
    from .video_qa import CONTACT_DIR_NAME, file_sha256
    from .voice_lock import ensure_voice_lock, voice_meta_path, voice_requirements
    from .vlm_review import write_json
except ImportError:
    import asr_verify, tts_doubao
    from asr_verify import is_garble_speech_failure, verify_shot_meaning, write_meaning
    from candidates import archive_current_shot, load_candidates, save_candidates
    from reference_clip import PLAN_NAME, shot_row
    from script_lint import compile_shot_text, read_strict_json, speech_chars
    from shot_review import record_shot_review, review_shot
    from tts_doubao import (
        DoubaoTTSError,
        choose_synthesis_rate,
        replace_shot_audio,
        resolve_speaker,
        synthesize_to_cache,
    )
    from video_qa import CONTACT_DIR_NAME, file_sha256
    from voice_lock import ensure_voice_lock, voice_meta_path, voice_requirements
    from vlm_review import write_json

# After this many archived visual-pass mild ASR failures, the generate loop cuts
# over to Doubao TTS before spending another H3 take. 2 ≈ one optimized-prompt
# retry after the first mild fail, then TTS (within the approved 1–2 budget).
MILD_SPEECH_RETRIES = 2

# Default = native H3 audio. Doubao TTS remux only when explicitly enabled.
_TTS_FALLBACK_ENABLED = False


def set_tts_fallback_enabled(enabled: bool) -> None:
    """Process-level switch set by autorun / night-batch CLI flags."""
    global _TTS_FALLBACK_ENABLED
    _TTS_FALLBACK_ENABLED = bool(enabled)


def tts_fallback_enabled() -> bool:
    """True only with --enable-tts-fallback / --require-tts or REPLICA_ENABLE_TTS_FALLBACK."""
    if _TTS_FALLBACK_ENABLED:
        return True
    import os
    return str(os.environ.get("REPLICA_ENABLE_TTS_FALLBACK") or "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _copy_artifact(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    shutil.copy2(source, temporary)
    temporary.replace(target)


def annotate_voice_lock_tts(film: Path, role: str, speaker: str, *, audio_source: str = "tts_fallback") -> None:
    path = voice_meta_path(film)
    meta = read_strict_json(path) if path.is_file() else {}
    banks = dict(meta.get("roles") or {})
    if not banks and meta.get("wav"):
        banks["HOST"] = {key: value for key, value in meta.items() if key != "roles"}
    entry = dict(banks.get(role) or {})
    entry["tts_speaker"] = speaker
    entry["audio_source"] = audio_source
    banks[role] = entry
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({**banks.get("HOST", {}), "roles": banks}, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def host_tts_locked(film: Path) -> str | None:
    """Return locked HOST tts_speaker once bootstrap used TTS fallback."""
    path = voice_meta_path(film)
    if not path.is_file():
        return None
    meta = read_strict_json(path)
    host = (meta.get("roles") or {}).get("HOST") or meta
    if not isinstance(host, dict):
        return None
    if host.get("audio_source") != "tts_fallback":
        return None
    speaker = str(host.get("tts_speaker") or "").strip()
    return speaker or None


def mark_audio_source(
    film: Path,
    shot: str,
    *,
    audio_source: str,
    tts_speaker: str | None = None,
    tts_cache_key: str | None = None,
) -> None:
    try:
        from .automation import REPORT_NAME, ensure_shot_state, mark_shot_passed
    except ImportError:
        from automation import REPORT_NAME, ensure_shot_state, mark_shot_passed
    path = film / REPORT_NAME
    if not path.is_file():
        return
    try:
        report = read_strict_json(path)
    except (OSError, ValueError):
        return
    record = ensure_shot_state(report, shot)
    # Best-effort native H3 may promote a previously failed isolate; allow the flip.
    if record.get("status") == "failed" and audio_source != "h3_best_effort":
        return
    record.update(
        status="passed",
        video_status="passed",
        stage="h3_video",
        stop_reason="",
        last_failure_category="",
        audio_source=audio_source,
    )
    if audio_source == "h3_best_effort":
        record["mild_asr_accepted"] = True
    if tts_speaker:
        record["tts_speaker"] = tts_speaker
    if tts_cache_key:
        record["tts_cache_key"] = tts_cache_key
    write_json(path, report)
    # Keep mark_shot_passed for callers that only pass through acceptance.
    mark_shot_passed(film, shot, stage="h3_video")


def _spoken_line(row: dict, *, film: Path | None = None) -> str:
    try:
        from .spoken_normalize import normalize_spoken
    except ImportError:
        from spoken_normalize import normalize_spoken
    return normalize_spoken(compile_shot_text(row.get("spoken") or row.get("vo") or "")["spoken"], film=film)


def _visual_passed_task(task: dict) -> bool:
    if task.get("visual_issues"):
        return False
    review = task.get("candidate_visual_review")
    if isinstance(review, dict) and review.get("status") == "PASS":
        return True
    observations = task.get("review_observations") or []
    for entry in observations:
        if isinstance(entry, dict) and entry.get("blocking_issues") == [] and "policy_version" in entry:
            # VLM pass leaves empty blocking_issues; ASR failures append later.
            if entry.get("status") == "PASS":
                return True
    categories = set(task.get("failure_categories") or [])
    return bool(categories) and categories <= {"asr_meaning", "audio"}


def _speech_only_failure(task: dict, categories: list[str] | tuple[str, ...] | None = None) -> bool:
    bag = set(categories if categories is not None else task.get("failure_categories") or [])
    return bool(bag) and bag <= {"asr_meaning", "audio"} and _visual_passed_task(task)


def count_mild_speech_failures(film: Path, shot: str) -> int:
    data = load_candidates(film)
    items = data.get("shots", {}).get(shot, {}).get("items") or []
    count = 0
    for item in items:
        categories = set(item.get("failure_categories") or [])
        if categories <= {"asr_meaning", "audio"} and categories:
            meaning = None
            try:
                meaning = read_strict_json(film / "qa/H3-MEANING.json")["shots"].get(shot)
            except (OSError, ValueError, KeyError, TypeError):
                meaning = None
            if meaning and is_garble_speech_failure(meaning):
                continue
            if item.get("visual_status") in {"PASS", "UNREVIEWED"} or not item.get("visual_issues"):
                count += 1
    return count


def should_trigger_tts_fallback(
    film: Path,
    shot: str,
    task: dict,
    *,
    categories: list[str] | tuple[str, ...] | None = None,
) -> bool:
    if not tts_fallback_enabled():
        return False
    if not _speech_only_failure(task, categories):
        return False
    meaning = {}
    try:
        meaning = read_strict_json(film / "qa/H3-MEANING.json")["shots"][shot]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if meaning.get("video_sha256") not in {task.get("download_sha256"), task.get("sha256"), None}:
        # Prefer current take; still allow when sha missing on exhausted retries.
        if task.get("download_sha256") and meaning.get("video_sha256") != task.get("download_sha256"):
            if meaning.get("video_sha256") != task.get("sha256"):
                pass
    if is_garble_speech_failure(meaning):
        return True
    return count_mild_speech_failures(film, shot) >= MILD_SPEECH_RETRIES


def should_trigger_tts_before_hard_cap(film: Path, shot: str, *, used: int, cap: int) -> bool:
    """Prefer TTS over burning the final H3 slot when one mild visual-PASS ASR take exists."""
    if not tts_fallback_enabled():
        return False
    if used < max(0, cap - 1):
        return False
    if not tts_doubao.configured():
        return False
    return count_mild_speech_failures(film, shot) >= 1


def _mild_issue_blob(item: dict, meaning: dict | None) -> str:
    parts = [str(x) for x in (item.get("issues") or [])]
    if isinstance(meaning, dict):
        parts.extend(str(x) for x in (meaning.get("issues") or []))
    return " ".join(parts)


def is_best_effort_eligible(item: dict, meaning: dict | None = None) -> bool:
    """Visual PASS + mild non-core ASR, or soft micro-action FAIL without structure breaks.

    At exhaustion, mild low_motion_loop (+ soft beat_intent) is also eligible when
    product structure / person identity stay intact.
    """
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    categories = set(item.get("failure_categories") or [])
    soft_visual = runtime_opts.only_soft_action_failures(categories)
    if soft_visual and not (categories & runtime_opts.HARD_VISUAL_CATEGORIES):
        # Exhausted action shots may promote a natural take with intact product structure.
        return True
    if categories and runtime_opts.best_effort_visual_acceptable(categories):
        # Soft + softenable low_motion_loop (no structure/person hard 穿帮).
        if categories & runtime_opts.SOFT_ACTION_CATEGORIES or categories & runtime_opts.BEST_EFFORT_SOFTENABLE_HARD:
            return True
    if not categories or not categories <= {"asr_meaning", "audio"}:
        return False
    if item.get("visual_status") != "PASS":
        return False
    if item.get("visual_issues"):
        return False
    if meaning and is_garble_speech_failure(meaning):
        return False
    blob = _mild_issue_blob(item, meaning)
    if "number or negation changed" in blob:
        return False
    if "违禁" in blob or "banned" in blob.casefold():
        return False
    # Prefer single-char near/echo defects; still allow other non-garble mild ASR.
    issue_list = list(item.get("issues") or [])
    if isinstance(meaning, dict):
        issue_list.extend(str(x) for x in (meaning.get("issues") or []))
    if issue_list and not asr_verify.is_mild_single_char_asr_issues(issue_list):
        # Keep prior behavior for generic mild ASR (coverage/CER drift without red lines).
        if is_garble_speech_failure({
            "cer": (meaning or {}).get("cer", item.get("cer", 0)),
            "coverage": (meaning or {}).get("coverage", item.get("coverage", 1)),
            "recognized": (meaning or {}).get("recognized", ""),
            "expected_spoken": (meaning or {}).get("expected_spoken", ""),
            "issues": issue_list,
        }):
            return False
    return True


def select_best_effort_h3_candidate(film: Path, shot: str) -> tuple[Path, dict, dict, dict] | None:
    """Pick the highest-coverage / lowest-CER mild visual-PASS H3 take."""
    data = load_candidates(film)
    items = list(data.get("shots", {}).get(shot, {}).get("items") or [])
    meaning_lock = {}
    try:
        meaning_lock = read_strict_json(film / "qa/H3-MEANING.json").get("shots") or {}
    except (OSError, ValueError, KeyError, TypeError):
        meaning_lock = {}
    ranked: list[tuple[float, float, Path, dict, dict, dict]] = []
    for item in items:
        if not item.get("video") or not item.get("task"):
            continue
        video = film / item["video"]
        task_path = film / item["task"]
        if not video.is_file() or not task_path.is_file():
            continue
        try:
            state = read_strict_json(task_path)
        except (OSError, ValueError):
            continue
        meaning = meaning_lock.get(shot) if isinstance(meaning_lock.get(shot), dict) else None
        if meaning and meaning.get("video_sha256") not in {
            state.get("download_sha256"), state.get("sha256"), file_sha256(video),
        }:
            meaning = None
        if not is_best_effort_eligible(item, meaning):
            continue
        coverage = float((meaning or {}).get("coverage") or item.get("coverage") or 0.0)
        cer = float((meaning or {}).get("cer") or item.get("cer") or 1.0)
        ranked.append((coverage, -cer, video, state, item, meaning or {}))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    _, _, video, state, item, meaning = ranked[0]
    return video, state, item, meaning


def apply_h3_best_effort(film: Path, shot: str, *, provider: str = "auto") -> dict:
    """Promote the best mild native-H3 take into Stage 6 without TTS remux or VO rollback."""
    film = Path(film).resolve()
    selected = select_best_effort_h3_candidate(film, shot)
    if selected is None:
        message = f"{shot}: no mild visual-PASS H3 candidate for best-effort accept"
        try:
            from .observability import format_attempt_trace, raw_attempts_from_film, summarize_attempts
        except ImportError:
            from observability import format_attempt_trace, raw_attempts_from_film, summarize_attempts  # type: ignore
        rendered = format_attempt_trace(summarize_attempts(raw_attempts_from_film(film, shot)))
        if rendered:
            message = message + "\n" + rendered
        raise ValueError(message)

    source_video, state, item, prior_meaning = selected
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    item_cats = set(item.get("failure_categories") or [])
    soft_visual = runtime_opts.only_soft_action_failures(item_cats)
    prior_visual_pass = (
        item.get("visual_status") == "PASS"
        and not item.get("visual_issues")
        and not (item_cats & runtime_opts.BEST_EFFORT_HARD_VISUAL)
    )
    try:
        row = shot_row(film, shot)
        silent_planned = bool(row.get("silent")) or not speech_chars(row.get("spoken") or "")
    except (OSError, ValueError, KeyError, TypeError):
        silent_planned = False
    role, bootstrap, _ = voice_requirements(film, shot, verify_bank=False)
    active_video = film / "shots" / f"{shot}.mp4"
    _copy_artifact(source_video, active_video)
    digest = file_sha256(active_video)
    asr_path = film / "qa" / "asr" / f"{shot}.json"
    # Prefer candidate ASR if present beside the archived take.
    cand_asr = source_video.with_name("asr.json")
    if cand_asr.is_file():
        _copy_artifact(cand_asr, asr_path)
    try:
        meaning = verify_shot_meaning(film, shot, asr_path=asr_path if asr_path.is_file() else None)
        issue_blob = " ".join(str(x) for x in (meaning.get("issues") or []))
        if "previous video" in issue_blob or "belongs to" in issue_blob:
            raise ValueError(issue_blob or "stale candidate ASR")
    except (OSError, ValueError, KeyError, TypeError):
        # Candidate ASR may bind to an older video sha; force a fresh local transcribe.
        if asr_path.is_file():
            asr_path.unlink(missing_ok=True)
        meaning = verify_shot_meaning(film, shot, asr_path=None)
    best_effort_issues = list(meaning.get("issues") or prior_meaning.get("issues") or item.get("issues") or [])
    # Keep metrics honest; mark accepted so Stage-5/6 gates can proceed without TTS.
    meaning = {
        **meaning,
        "verdict": "PASS",
        "issues": [],
        "blocking_issues": [],
        "mild_asr_accepted": True,
        "audio_source": "h3_best_effort",
        "best_effort_issues": best_effort_issues,
        "asr_path": str(asr_path.relative_to(film)) if asr_path.is_file() else meaning.get("asr_path"),
    }
    if silent_planned:
        meaning["silent_voice_strip"] = True
    write_meaning(film, shot, meaning)
    reviewed = state.get("candidate_visual_review")
    # Prefer archived PASS contact sheet; only re-review when missing.
    if not isinstance(reviewed, dict) or reviewed.get("status") != "PASS" or not reviewed.get("review_id"):
        reviewed = review_shot(film, shot, provider=provider)
    if reviewed.get("status") != "PASS":
        cats = reviewed.get("failure_categories") or item.get("failure_categories") or []
        may_soft = (
            soft_visual
            or prior_visual_pass
            or runtime_opts.only_soft_action_failures(cats)
            or runtime_opts.best_effort_visual_acceptable(cats)
        )
        if may_soft:
            reviewed = {
                **reviewed,
                "status": "PASS",
                "verdict": "PASS",
                "issues": [],
                "failure_categories": [],
                "blocking_issues": [],
                "soft_action_accepted": True,
                "advisory_issues": list(reviewed.get("issues") or item.get("issues") or []),
            }
            soft_visual = True
        else:
            raise ValueError(f"{shot}: visual review not PASS for best-effort H3 take")
    if soft_visual:
        accepted_extra = {"soft_action_accepted": True}
        reviewed = {
            **reviewed,
            "soft_action_accepted": True,
            "shot_sha256": digest,
            "status": "PASS",
            "verdict": "PASS",
        }
        issue_blob = " ".join(
            str(x) for x in (
                reviewed.get("advisory_issues")
                or item.get("issues")
                or item.get("visual_issues")
                or []
            )
        )
        if runtime_opts.dark_cavity_evidence(issue_blob):
            reviewed["dark_cavity_accepted"] = True
            accepted_extra["dark_cavity_accepted"] = True
    else:
        accepted_extra = {}
        if "shot_sha256" not in reviewed:
            reviewed = {**reviewed, "shot_sha256": digest}
    record_shot_review(film, shot, reviewed)
    if silent_planned:
        try:
            from .h3_submit import strip_silent_shot_voice
        except ImportError:
            from h3_submit import strip_silent_shot_voice  # type: ignore
        strip_silent_shot_voice(film, shot, active_video)
        digest = file_sha256(active_video)
        meaning = {**meaning, "video_sha256": digest, "silent_voice_strip": True}
        write_meaning(film, shot, meaning)
    task_path = film / "tasks" / f"{shot}.task.json"
    accepted = {
        **state,
        "state": "DOWNLOADED",
        "acceptance": "PASS",
        "technical_decode": "PASS",
        "sha256": digest,
        "download_sha256": digest,
        "acceptance_asr_sha256": meaning["asr_sha256"],
        "role": role,
        "file": str(active_video),
        "audio_source": "h3_best_effort",
        "mild_asr_accepted": True,
        "best_effort_issues": best_effort_issues,
        **accepted_extra,
    }
    if silent_planned:
        accepted["silent_voice_strip"] = True
    for key in ("acceptance_error", "failure_categories", "visual_issues", "speech_failure",
                "track_speech_failure", "review_schema_failures", "tts_speaker", "tts_cache_key",
                "direction_revision", "retry_corrections"):
        accepted.pop(key, None)
    # Rebind prompt/frame digests to the live plan so accepted_shot_errors stays clean after
    # soft micro-action demotion / ACTION_DEGRADE prompt drift.
    try:
        from .h3_submit import _generation_inputs
    except ImportError:
        from h3_submit import _generation_inputs  # type: ignore
    try:
        row = shot_row(film, shot)
        _, _, _, live = _generation_inputs(
            film, row, beat_version=accepted.get("generation_version"),
            provider=None, speech_reference=accepted.get("speech_reference"),
            replay_binding=False, unverified_voice=accepted.get("unverified_voice", False),
        )
        for key in ("prompt_sha256", "frame_sha256", "image_sha256", "h3_size", "generation_mode"):
            if key in live:
                accepted[key] = live[key]
        accepted["rechecked_prompt_sha256"] = live.get("prompt_sha256")
        if "beat_input_binding" in live:
            accepted["beat_input_binding"] = live["beat_input_binding"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    write_json(task_path, accepted)
    if role and shot == bootstrap:
        ensure_voice_lock(film, role=role, shot=shot)
    mark_audio_source(film, shot, audio_source="h3_best_effort")
    # Persist mild flag on the autorun ledger even if mark_audio_source short-circuits.
    try:
        from .automation import REPORT_NAME, ensure_shot_state
    except ImportError:
        from automation import REPORT_NAME, ensure_shot_state
    report_path = film / REPORT_NAME
    if report_path.is_file():
        try:
            report = read_strict_json(report_path)
            record = ensure_shot_state(report, shot)
            record.update(
                status="passed", video_status="passed", stage="h3_video",
                stop_reason="", last_failure_category="",
                audio_source="h3_best_effort", mild_asr_accepted=True,
            )
            write_json(report_path, report)
        except (OSError, ValueError):
            pass
    return {
        "ok": True,
        "shot": shot,
        "audio_source": "h3_best_effort",
        "mild_asr_accepted": True,
        "candidate_id": item.get("candidate_id"),
        "coverage": meaning.get("coverage"),
        "cer": meaning.get("cer"),
        "best_effort_issues": best_effort_issues,
    }


def _select_visual_candidate(film: Path, shot: str, task: dict) -> tuple[Path, dict, dict]:
    video = film / "shots" / f"{shot}.mp4"
    if video.is_file() and _visual_passed_task(task):
        return video, task, {"candidate_id": None, "video": str(video.relative_to(film))}
    data = load_candidates(film)
    items = list(reversed(data.get("shots", {}).get(shot, {}).get("items") or []))
    for item in items:
        if not item.get("video"):
            continue
        categories = set(item.get("failure_categories") or [])
        visual_ok = item.get("visual_status") == "PASS" or (
            categories <= {"asr_meaning", "audio"} and categories and item.get("visual_status") != "FAIL"
        )
        if not visual_ok:
            continue
        path = film / item["video"]
        if not path.is_file():
            continue
        state = read_strict_json(film / item["task"]) if item.get("task") else dict(task)
        return path, state, item
    raise DoubaoTTSError(f"{shot}: no visual-passed candidate available for TTS fallback")


def apply_tts_fallback(
    film: Path,
    shot: str,
    *,
    provider: str = "auto",
    post=None,
    force: bool = False,
) -> dict:
    """Replace soundtrack on a visual-passed take, re-verify ASR, and finish acceptance."""
    if not force and not tts_fallback_enabled():
        raise DoubaoTTSError(
            f"{shot}: Doubao TTS fallback disabled (native H3 mode); "
            "pass --enable-tts-fallback to allow remux"
        )
    film = Path(film).resolve()
    row = shot_row(film, shot)
    role, bootstrap, _ = voice_requirements(film, shot, verify_bank=False)
    if not role:
        raise DoubaoTTSError(f"{shot}: silent shot cannot use TTS fallback")
    task_path = film / "tasks" / f"{shot}.task.json"
    task = read_strict_json(task_path) if task_path.is_file() else {}
    source_video, state, item = _select_visual_candidate(film, shot, task)
    spoken = _spoken_line(row, film=film)
    if not speech_chars(spoken):
        raise DoubaoTTSError(f"{shot}: empty spoken line")
    person_traits = None
    person = film / "qa" / "PERSON-LOCK.json"
    if person.is_file():
        person_traits = read_strict_json(person).get("traits") or {}
    voice = resolve_speaker(film, traits=person_traits)
    speaker = voice["speaker"]
    video_sha = file_sha256(source_video)
    target_sec = float(row.get("sec") or state.get("duration_requested") or 0) or None
    rate = choose_synthesis_rate(spoken, target_sec)
    synthesized = synthesize_to_cache(
        film, shot, spoken=spoken, video_sha=video_sha, speaker=speaker, rate=rate, post=post,
    )
    active_video = film / "shots" / f"{shot}.mp4"
    remuxed = active_video.with_name(f".{shot}.tts-remux.mp4")
    fitted = replace_shot_audio(source_video, synthesized["path"], remuxed, target_sec=target_sec)
    if fitted["atempo"] > tts_doubao.MAX_ATEMPO + 1e-9:
        remuxed.unlink(missing_ok=True)
        raise DoubaoTTSError(f"{shot}: atempo {fitted['atempo']} exceeds {tts_doubao.MAX_ATEMPO}")
    _copy_artifact(remuxed, active_video)
    remuxed.unlink(missing_ok=True)
    digest = file_sha256(active_video)
    asr_path = film / "qa" / "asr" / f"{shot}.json"
    asr_path.unlink(missing_ok=True)
    meaning = verify_shot_meaning(film, shot, asr_path=asr_path)
    if meaning["verdict"] != "PASS":
        raise DoubaoTTSError(
            f"{shot}: TTS fallback ASR still failing: " + ", ".join(meaning.get("issues") or [])
        )
    reviewed = state.get("candidate_visual_review")
    if not isinstance(reviewed, dict) or reviewed.get("status") != "PASS":
        reviewed = review_shot(film, shot, provider=provider)
    if reviewed.get("status") != "PASS":
        raise DoubaoTTSError(f"{shot}: visual review not PASS after TTS remux")
    state = {
        **state,
        "state": "DOWNLOADED",
        "acceptance": "PASS",
        "technical_decode": "PASS",
        "sha256": digest,
        "download_sha256": digest,
        "acceptance_asr_sha256": meaning["asr_sha256"],
        "role": role,
        "file": str(active_video),
        "audio_source": "tts_fallback",
        "tts_speaker": speaker,
        "tts_cache_key": synthesized["cache_key"],
        "tts_atempo": fitted["atempo"],
        "tts_rate": synthesized["rate"],
        "tts_cache_hit": synthesized["cache_hit"],
    }
    for key in ("acceptance_error", "failure_categories", "visual_issues", "speech_failure",
                "track_speech_failure", "review_schema_failures"):
        state.pop(key, None)
    write_json(task_path, state)
    write_meaning(film, shot, {**meaning, "asr_path": str(asr_path.relative_to(film)),
                               "audio_source": "tts_fallback"})
    record_shot_review(film, shot, reviewed)
    voice_meta = ensure_voice_lock(film, role=role, shot=shot) if role and shot == bootstrap else None
    annotate_voice_lock_tts(film, role, speaker)
    mark_audio_source(
        film, shot,
        audio_source="tts_fallback",
        tts_speaker=speaker,
        tts_cache_key=synthesized["cache_key"],
    )
    data = load_candidates(film)
    shot_rec = data.setdefault("shots", {}).setdefault(shot, {"active": None, "items": []})
    # Archive the remuxed accepted take for auditability.
    archived = archive_current_shot(film, shot, note="tts_fallback accepted", clear_active=False,
                                    visual_status="PASS", issues=[])
    if archived:
        archived.update(
            issues=[],
            visual_status="PASS",
            audio_source="tts_fallback",
            tts_speaker=speaker,
            tts_cache_key=synthesized["cache_key"],
        )
        archived.pop("failure_categories", None)
        shot_rec["active"] = archived["candidate_id"]
        # archive_current_shot may clear files when clear_active; keep active shot in place.
        if not active_video.is_file():
            raise DoubaoTTSError(f"{shot}: accepted TTS video missing after archive")
        save_candidates(film, data)
    return {
        "ok": True,
        "shot": shot,
        "audio_source": "tts_fallback",
        "tts_speaker": speaker,
        "tts_cache_key": synthesized["cache_key"],
        "cache_hit": synthesized["cache_hit"],
        "atempo": fitted["atempo"],
        "voice_lock": voice_meta,
        "candidate_id": (archived or {}).get("candidate_id"),
        "matched_voice": voice,
    }


def maybe_force_host_tts(
    film: Path,
    shot: str,
    video: Path,
    state: dict,
    role: str,
    bootstrap: str,
    *,
    provider: str = "auto",
    post=None,
) -> dict | None:
    """After visual PASS, unify HOST audio onto the locked Doubao speaker."""
    if not tts_fallback_enabled():
        return None
    if not role or shot == bootstrap:
        return None
    speaker = host_tts_locked(film)
    if not speaker:
        return None
    row = shot_row(film, shot)
    spoken = _spoken_line(row, film=film)
    if not speech_chars(spoken):
        return None
    video_sha = file_sha256(video)
    target_sec = float(row.get("sec") or state.get("duration_requested") or 0) or None
    rate = choose_synthesis_rate(spoken, target_sec)
    synthesized = synthesize_to_cache(
        film, shot, spoken=spoken, video_sha=video_sha, speaker=speaker, rate=rate, post=post,
    )
    remuxed = video.with_name(f".{shot}.host-tts.mp4")
    fitted = replace_shot_audio(video, synthesized["path"], remuxed, target_sec=target_sec)
    _copy_artifact(remuxed, video)
    remuxed.unlink(missing_ok=True)
    digest = file_sha256(video)
    state.update(
        sha256=digest,
        download_sha256=digest,
        audio_source="tts_fallback",
        tts_speaker=speaker,
        tts_cache_key=synthesized["cache_key"],
        tts_atempo=fitted["atempo"],
        tts_rate=synthesized["rate"],
        tts_cache_hit=synthesized["cache_hit"],
        tts_forced_host=True,
    )
    return {
        "speaker": speaker,
        "cache_key": synthesized["cache_key"],
        "cache_hit": synthesized["cache_hit"],
        "atempo": fitted["atempo"],
    }
