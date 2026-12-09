"""Film-level voice lock: extract S01 spoken audio and reuse on later shots."""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import subprocess
import tempfile
import time
import wave
from decimal import Decimal
from pathlib import Path

try:
    from . import asr_verify
    from .video_qa import scan_audio_glitches
    from .script_lint import SHOT_RE, compile_shot_text, read_strict_json, speech_chars
except ImportError:
    import asr_verify
    from video_qa import scan_audio_glitches
    from script_lint import SHOT_RE, compile_shot_text, read_strict_json, speech_chars


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_shot_id(film: Path) -> str:
    plan = film / "qa" / "REBEAT-PLAN.json"
    if plan.is_file():
        shots = json.loads(plan.read_text()).get("shots") or []
        if shots:
            return str(shots[0]["id"])
    return "S01"


def voice_lock_dir(film: Path) -> Path:
    return film / "qa" / "voice-lock"


def voice_lock_path(film: Path) -> Path:
    return voice_lock_dir(film) / "S01-voice.wav"


def voice_meta_path(film: Path) -> Path:
    return film / "qa" / "VOICE-LOCK.json"


def shot_roles(film: Path, *, prompt_overrides: dict[str, str] | None = None) -> dict[str, str]:
    plan = film / "qa/REBEAT-PLAN.json"
    rows = (read_strict_json(plan).get("shots") or []) if plan.is_file() else [{"id": "S01"}]
    if not plan.is_file():
        rows.extend({"id": sid} for sid in (prompt_overrides or {}) if sid != "S01" and SHOT_RE.fullmatch(sid))
    roles = {}
    for row in rows:
        if row.get("silent") or row.get("audio_owner", row["id"]) != row["id"]:
            roles[row["id"]] = ""
            continue
        prompt = film / "prompts" / f"{row['id']}.txt"
        prompt_text = (prompt_overrides or {}).get(row["id"])
        if prompt_text is None and prompt.is_file():
            prompt_text = prompt.read_text()
        projected = compile_shot_text(prompt_text, default_role=row.get("role", "HOST")) if prompt_text else None
        raw = row.get("spoken") or row.get("vo") or ""
        role = compile_shot_text(raw, default_role=row.get("role", projected["role"] if projected else "HOST"))["role"]
        if row.get("role", role) != role or (projected and projected["role"] != role and "<" + projected["role"] + ">" in prompt_text):
            raise ValueError(f"{row['id']}: conflicting role cues")
        roles[row["id"]] = role
    return roles


def voice_requirements(film: Path, shot: str, *, strict: bool = True, prompt: str | None = None,
                       verify_bank: bool = True) -> tuple[str, str, Path | None]:
    roles = shot_roles(film, prompt_overrides={shot: prompt} if prompt is not None else None)
    if shot not in roles:
        raise ValueError(f"{shot}: not in REBEAT-PLAN")
    role = roles[shot]
    if not role:
        return role, shot, None
    bootstrap = next(sid for sid, value in roles.items() if value == role)
    meta_path = voice_meta_path(film)
    meta = read_strict_json(meta_path) if meta_path.is_file() else {}
    entry = (meta.get("roles") or {}).get(role)
    if entry is None and role == "HOST" and not meta.get("roles") and meta:
        entry = meta
    if not entry:
        if not strict and role == "HOST" and not meta and shot != bootstrap and voice_lock_path(film).is_file():
            return role, bootstrap, voice_lock_path(film)
        if shot != bootstrap:
            raise ValueError(f"{shot}: missing {role} voice bank; accept {bootstrap} first")
        return role, bootstrap, None
    wav = film / (entry.get("wav") or "qa/voice-lock/S01-voice.wav")
    seeded = bool(entry.get("seeded_master") or entry.get("master") or meta.get("seeded_master"))
    if not verify_bank:
        # New bootstrap takes only attach an external seeded master/template bank.
        if shot == bootstrap:
            return role, bootstrap, wav if seeded and wav.is_file() else None
        return role, bootstrap, wav
    source = film / "shots" / f"{bootstrap}.mp4"
    if (not wav.is_file() or not source.is_file() or entry.get("source_shot", bootstrap) != bootstrap
            or _file_sha256(source) not in (entry.get("source_sha256"), entry.get("preserved_for_source_sha256"))
            or (entry.get("wav_sha256") or strict) and entry.get("wav_sha256") != _file_sha256(wav)):
        if shot == bootstrap:
            # Seeded global/template bank is usable as first-take timbre ref before S01 exists.
            return role, bootstrap, wav if seeded and wav.is_file() else None
        if seeded and wav.is_file() and shot != bootstrap:
            # Later shots still require an accepted bootstrap bank with matching source hashes.
            raise ValueError(f"{shot}: missing {role} voice bank; accept {bootstrap} first")
        raise ValueError(f"{shot}: stale {role} voice bank; re-accept {bootstrap}")
    return role, bootstrap, wav


def extract_voice_from_shot(
    film: Path,
    shot: str | None = None,
    *,
    max_sec: float = 12.0,
    force: bool = False,
    role: str | None = None,
) -> dict:
    """Pull mono 16k WAV from the first shot for film-wide timbre lock."""
    film = Path(film)
    roles = shot_roles(film)
    shot = shot or (next((sid for sid, value in roles.items() if value == role), None) if role else first_shot_id(film))
    if not shot or not SHOT_RE.fullmatch(shot) or not roles.get(shot) or (role is not None and roles[shot] != role):
        raise ValueError("shot and role must identify a voiced shot in the plan")
    role = roles[shot]
    if shot != next(sid for sid, value in roles.items() if value == role):
        raise ValueError(f"{shot}: voice must be extracted from the {role} bootstrap shot")
    src = film / "shots" / f"{shot}.mp4"
    if not src.is_file():
        raise FileNotFoundError(f"missing {src} — generate {shot} before voice lock")

    out_dir = voice_lock_dir(film)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = voice_lock_path(film) if role == "HOST" else out_dir / f"{role}-voice.wav"
    src_sha = _file_sha256(src)
    meta_p = voice_meta_path(film)
    existing = read_strict_json(meta_p) if meta_p.is_file() else {}
    banks = dict(existing.get("roles") or {})
    if not banks and existing.get("source_shot") and existing.get("wav") and voice_lock_path(film).is_file():
        banks["HOST"] = {**existing, "wav_sha256": _file_sha256(voice_lock_path(film))}
    bank = banks.get(role, {})
    if wav.is_file() and not force and bank.get("wav_sha256") == _file_sha256(wav):
        if bank.get("source_sha256") == src_sha:
            return {**bank, "roles": banks}
        later = list(roles)[list(roles).index(shot) + 1:]
        index = film / "qa/CANDIDATES.json"
        candidates = read_strict_json(index).get("shots", {}) if index.is_file() else {}
        for sid in later:
            if roles[sid] != role:
                continue
            folder = film / "shots/candidates" / sid
            if ((film / "shots" / f"{sid}.mp4").is_file()
                    or (film / "tasks" / f"{sid}.task.json").is_file()
                    or candidates.get(sid, {}).get("items")
                    or any(folder.rglob("*.mp4")) or any(folder.rglob("*.task.json"))):
                bank = {**bank, "preserved_for_source_sha256": src_sha}
                banks[role] = bank
                _write_voice_banks(meta_p, banks)
                return {**bank, "roles": banks}

    # Skip leading silence or isolated glitch burst so S01-voice.wav holds clean speech.
    trim_start = 0.0
    try:
        glitch_info = scan_audio_glitches(src)
        trim_start = float(glitch_info["recommended_trim"][0])
    except Exception:
        trim_start = 0.0

    temporary = wav.with_suffix(".tmp.wav")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if trim_start > 0.05:
        cmd.extend(["-ss", f"{trim_start:.3f}"])
    cmd.extend(
        [
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-t",
            str(max_sec),
            str(temporary),
        ]
    )
    subprocess.run(cmd, check=True)

    # Duration probe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nk=1:nw=1",
            str(temporary),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dur = float(probe.stdout.strip() or 0)
    if dur <= 0:
        raise ValueError(f"{shot}: empty voice reference")
    temporary.replace(wav)

    meta = {
        "source_shot": shot,
        "source_sha256": src_sha,
        "trim_start_sec": trim_start,
        "wav": str(wav.relative_to(film)),
        "wav_sha256": _file_sha256(wav),
        "sample_rate": 16000,
        "channels": 1,
        "duration_sec": dur,
        "max_sec": max_sec,
        "prompt_tag": (
            f"<Audio 1> is the voice-timbre lock for {role} across the film; "
            "keep the same speaker identity and room tone."
        ),
        "rule": "Subsequent shots of this role use ref2v with its WAV and the shot's still",
        "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    banks[role] = meta
    _write_voice_banks(meta_p, banks)
    return {**meta, "roles": banks}


def _write_voice_banks(meta_p: Path, banks: dict) -> None:
    temporary_meta = meta_p.with_suffix(".tmp")
    temporary_meta.write_text(json.dumps({**banks.get("HOST", {}), "roles": banks}, ensure_ascii=False, indent=2) + "\n")
    temporary_meta.replace(meta_p)


def ensure_voice_lock(film: Path, *, force: bool = False, role: str | None = None, shot: str | None = None) -> dict:
    film = Path(film)
    return extract_voice_from_shot(film, shot, force=force, role=role)


_SPEECH_REFERENCE_VERSION = 1
_SAMPLE_RATE = 16000


def _accepted_word_times(film: Path, bootstrap: str, source_sha: str, trim: Decimal) -> list:
    evidence = read_strict_json(film / "qa/H3-MEANING.json")["shots"][bootstrap]
    task = read_strict_json(film / "tasks" / f"{bootstrap}.task.json")
    asr_path = film / evidence["asr_path"]
    asr = read_strict_json(asr_path)
    if (task.get("acceptance") != "PASS" or evidence.get("verdict") != "PASS"
            or task.get("sha256") != source_sha or evidence.get("video_sha256") != source_sha
            or asr.get("video_sha256", source_sha) != source_sha
            or task.get("acceptance_asr_sha256") != evidence["asr_sha256"]
            or _file_sha256(asr_path) != evidence["asr_sha256"]):
        return []

    parts = asr.get("passages") or asr.get("segments") or []
    words = ([word for part in parts for word in part.get("words") or part.get("word_segments") or []]
             or asr.get("word_segments") or asr.get("words") or [])
    timed = []
    for word in words:
        chars = speech_chars(word.get("word") or word.get("text") or "")
        if not chars:
            continue
        start = word.get("start_seconds", word.get("start"))
        end = word.get("end_seconds", word.get("end"))
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end < math.inf):
            return []
        start, end = ((Decimal(str(value)) - trim) * _SAMPLE_RATE for value in (start, end))
        if timed and start < timed[-1][1]:
            return []
        timed.append((chars, start, end))

    # PASS permits some transcription differences. A crop requires complete timing
    # coverage of both the accepted line and the actual recognized text.
    covered = "".join(chars for chars, _, _ in timed)
    _, _, expected, _ = asr_verify._inputs(film, bootstrap)
    if (not covered or covered != speech_chars(expected)
            or covered != speech_chars(evidence["expected_spoken"])
            or covered != speech_chars(evidence["recognized"])
            or covered != speech_chars(asr_verify.transcript_text(asr))):
        return []
    return timed


def _read_voice_pcm(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, _SAMPLE_RATE):
            raise ValueError("expected mono 16 kHz PCM16 voice bank")
        count = source.getnframes()
        pcm = source.readframes(count)
        if len(pcm) != count * 2:
            raise ValueError("truncated voice bank")
        return pcm


def _speech_window(words: list, target: set[str], pcm: bytes, *,
                   exclude_phrase: str | None = None) -> tuple[int, int] | None:
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    # Use the same 50 ms RMS threshold as the existing audio activity check,
    # restricted to ASR word spans so silence between words cannot qualify.
    activity_floor = (32768 * 10 ** (-34 / 20)) ** 2
    voiced = []
    for _, start, end in words:
        left, right = max(0, math.ceil(start)), min(len(samples), math.floor(end))
        voiced.append(any(sum(value * value for value in chunk) > len(chunk) * activity_floor
                          for offset in range(left, right, 800)
                          if (chunk := samples[offset:min(right, offset + 800)])))

    best = None
    earliest_start = None
    preceding_end = 0
    for index, (_, start, word_end) in enumerate(words):
        left = math.floor(start)
        outside_end = preceding_end
        preceding_end = max(preceding_end, word_end)
        if earliest_start is not None and start > earliest_start:
            break
        if left < outside_end:
            continue
        end = start
        has_voice = False
        phrase = ""
        for last in range(index, len(words)):
            chars, _, word_end = words[last]
            end = max(end, word_end)
            right = math.ceil(end)
            phrase += chars
            repeats_line = exclude_phrase and exclude_phrase in phrase
            if (not target.isdisjoint(chars) or repeats_line
                    or right > len(samples) or right - left > 4 * _SAMPLE_RATE):
                break
            has_voice |= voiced[last]
            if (not has_voice or end - start < 2 * _SAMPLE_RATE
                    or (exclude_phrase is None and index == 0 and last == len(words) - 1)
                    or (last + 1 < len(words) and right > words[last + 1][1])):
                continue
            if best is None or right > best[1]:
                best = left, right
                earliest_start = start
    return best


def _crop_path(film: Path, source_sha: str, start: int, end: int) -> Path:
    name = f"speech-v{_SPEECH_REFERENCE_VERSION}-{source_sha}-{start}-{end}.wav"
    return voice_lock_dir(film) / name


def _crop_wav(pcm: bytes, start: int, end: int) -> bytes:
    if not (0 <= start < end <= len(pcm) // 2 and 2 * _SAMPLE_RATE <= end - start <= 4 * _SAMPLE_RATE):
        raise ValueError("invalid speech reference sample range")
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
        clip.writeframes(pcm[2 * start:2 * end])
    return output.getvalue()


def voice_bank_source_sha(film: Path, role: str, bootstrap: str, wav_sha: str) -> str:
    source_sha = _file_sha256(film / "shots" / f"{bootstrap}.mp4")
    meta = read_strict_json(voice_meta_path(film)) if voice_meta_path(film).is_file() else {}
    bank = (meta.get("roles") or {}).get(role, meta)
    if bank.get("preserved_for_source_sha256") == source_sha and bank.get("wav_sha256") == wav_sha:
        source_sha = bank["source_sha256"]
    return source_sha


def _speech_reference_binding(film: Path, role: str, bootstrap: str, wav_sha: str) -> dict:
    source_sha = voice_bank_source_sha(film, role, bootstrap, wav_sha)
    return {"version": _SPEECH_REFERENCE_VERSION, "source_role": role, "source_shot": bootstrap,
            "source_video_sha256": source_sha,
            "source_wav_sha256": wav_sha, "sample_range": None}


def crop_speech_reference(film: Path, role: str, bootstrap: str, wav: Path, spoken: str) -> tuple[Path | None, dict | None]:
    """Select a voiced sample or fall back to the verified role voice bank."""
    try:
        data = wav.read_bytes()
        binding = _speech_reference_binding(film, role, bootstrap, hashlib.sha256(data).hexdigest())
        meta = read_strict_json(voice_meta_path(film))
        bank = meta["roles"][role] if meta.get("roles") else meta
        if (bank.get("source_shot", bootstrap) != bootstrap
                or bank["wav_sha256"] != binding["source_wav_sha256"]
                or bank["source_sha256"] != binding["source_video_sha256"]):
            return None, None
        trim_start = bank["trim_start_sec"]
        if type(trim_start) not in (int, float) or not 0 <= trim_start < math.inf:
            return None, None
        trim = Decimal(f"{trim_start:.3f}") if trim_start > 0.05 else Decimal(0)
        pcm = _read_voice_pcm(data)
        try:
            words = _accepted_word_times(film, bootstrap, binding["source_video_sha256"], trim)
        except (OSError, ValueError, KeyError, TypeError):
            words = []
        target = speech_chars(compile_shot_text(spoken)["spoken"])
        interval = (_speech_window(words, set(target), pcm)
                    or _speech_window(words, set(), pcm, exclude_phrase=target))
        if interval is None:
            return wav, binding

        start, end = interval
        clip = _crop_wav(pcm, start, end)
        if len(_read_voice_pcm(clip)) // 2 != end - start:
            return None, None
        path = _crop_path(film, binding["source_wav_sha256"], start, end)
        if not path.is_file() or path.read_bytes() != clip:
            temporary = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
            pending = Path(temporary.name)
            try:
                with temporary:
                    temporary.write(clip)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        return path, {**binding, "sample_range": [start, end]}
    except Exception:
        return None, None


def bound_speech_reference(film: Path, role: str, bootstrap: str, wav: Path, binding: dict) -> Path | None:
    """Recover a recorded selection without re-reading ASR or choosing a new window."""
    data = wav.read_bytes()
    wav_sha = hashlib.sha256(data).hexdigest()
    expected = _speech_reference_binding(film, role, bootstrap, wav_sha)
    interval = binding.get("sample_range") if isinstance(binding, dict) else None
    if binding != {**expected, "sample_range": interval}:
        raise ValueError("speech reference source changed")
    if interval is None:
        return None
    if not isinstance(interval, list) or len(interval) != 2 or any(type(value) is not int for value in interval):
        raise ValueError("invalid speech reference sample range")
    start, end = interval
    path = _crop_path(film, wav_sha, start, end)
    if path.read_bytes() != _crop_wav(_read_voice_pcm(data), start, end):
        raise ValueError("speech reference crop changed")
    return path
