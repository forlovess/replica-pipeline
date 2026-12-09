"""Doubao / Volcengine seed-tts-2.0 client for Stage-5 speech fallback.

Thin port of eclatly video-factory VolcTTS: single-utterance synthesis, local
cache, dynamic voice selection from PERSON-LOCK traits. No global default voice.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

try:
    from .script_lint import estimate_zh_speech, read_strict_json, speech_chars
    from .video_qa import ffprobe_duration, file_sha256
    from .voice_lock import voice_meta_path
except ImportError:
    from script_lint import estimate_zh_speech, read_strict_json, speech_chars
    from video_qa import ffprobe_duration, file_sha256
    from voice_lock import voice_meta_path

MAX_ATEMPO = 1.2
_MAX_AUDIO_BYTES = 64 * 1024 * 1024
_SYNTHESIS_COMPLETE_CODE = 20000000
_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

# Catalog entries include gender / age_band / style for PERSON-LOCK matching.
# Speaker IDs match eclatly video-factory VOLC_TTS_VOICES.
VOICE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "speaker": "ICL_uranus_zh_female_kefuwanjun_tob",
        "preset": "doubao_customer_wanjun",
        "gender": "female",
        "age_band": "young_adult",
        "style": "warm_customer",
    },
    {
        "speaker": "zh_female_yingyujiaoxue_uranus_bigtts",
        "preset": "doubao_tina_teacher",
        "gender": "female",
        "age_band": "young_adult",
        "style": "clear_teacher",
    },
    {
        "speaker": "zh_male_jieshuoxiaoming_uranus_bigtts",
        "preset": "doubao_explainer_xiaoming",
        "gender": "male",
        "age_band": "young_adult",
        "style": "friendly_explainer",
    },
    {
        "speaker": "zh_male_guanggaojieshuo_uranus_bigtts",
        "preset": "doubao_ad_narrator",
        "gender": "male",
        "age_band": "adult",
        "style": "ad_narration",
    },
)


class DoubaoTTSError(RuntimeError):
    """Doubao speech endpoint or local fitting failed."""


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default


def tts_credentials() -> dict[str, str]:
    """Resolve Agent-Plan Ark key or dedicated Volc app credentials."""
    return {
        "api_key": _env("REPLICA_VOLC_TTS_API_KEY", "VIDEO_FACTORY_ARK_API_KEY", "ARK_API_KEY"),
        "app_id": _env("REPLICA_VOLC_TTS_APP_ID", "VIDEO_FACTORY_VOLC_TTS_APP_ID", "VOLC_TTS_APP_ID"),
        "access_token": _env(
            "REPLICA_VOLC_TTS_ACCESS_TOKEN",
            "VIDEO_FACTORY_VOLC_TTS_ACCESS_TOKEN",
            "VOLC_TTS_ACCESS_TOKEN",
        ),
        "resource_id": _env(
            "REPLICA_VOLC_TTS_RESOURCE_ID",
            "VIDEO_FACTORY_VOLC_TTS_RESOURCE_ID",
            "VOLC_TTS_RESOURCE_ID",
            default="seed-tts-2.0",
        ),
        "base_url": _env(
            "REPLICA_VOLC_TTS_BASE_URL",
            "VIDEO_FACTORY_VOLC_TTS_BASE_URL",
            "VOLC_TTS_BASE_URL",
            default="https://openspeech.bytedance.com/api/v3/plan/tts/unidirectional",
        ),
    }


def configured() -> bool:
    creds = tts_credentials()
    if creds["app_id"] and creds["access_token"]:
        return True
    return bool(creds["api_key"] and creds["resource_id"] and creds["base_url"])


def _normalize_gender(traits: dict) -> str | None:
    text = str(traits.get("gender") or "").casefold()
    if any(token in text for token in ("女", "female", "woman", "girl", "lady")):
        return "female"
    if any(token in text for token in ("男", "male", "man", "boy", "gentleman")):
        return "male"
    return None


def _normalize_age_band(traits: dict) -> str:
    text = str(traits.get("apparent_age") or "").casefold()
    if any(token in text for token in ("老年", "senior", "elder", "长者")):
        return "senior"
    if any(token in text for token in ("中年", "middle")):
        return "adult"
    if any(token in text for token in ("青年", "年轻", "young", "少女", "少年")):
        return "young_adult"
    if any(token in text for token in ("成年", "adult")):
        return "adult"
    return "young_adult"


def _style_preference(traits: dict) -> tuple[str, ...]:
    blob = " ".join(str(traits.get(key) or "") for key in ("outfit", "hair", "gender", "apparent_age"))
    if any(token in blob for token in ("针织", "休闲", "柔", "温")):
        return ("warm_customer", "clear_teacher", "friendly_explainer", "ad_narration")
    if any(token in blob for token in ("正式", "西装", "职业")):
        return ("clear_teacher", "ad_narration", "warm_customer", "friendly_explainer")
    return ("warm_customer", "clear_teacher", "friendly_explainer", "ad_narration")


def match_speaker_from_traits(traits: dict) -> dict[str, str]:
    """Pick the best catalog voice for locked presenter traits. Never silent-fallback."""
    gender = _normalize_gender(traits)
    if not gender:
        raise DoubaoTTSError(
            "cannot select Doubao TTS speaker: PERSON-LOCK traits.gender is missing or unrecognized"
        )
    age = _normalize_age_band(traits)
    preferred_styles = _style_preference(traits)
    gendered = [entry for entry in VOICE_CATALOG if entry["gender"] == gender]
    if not gendered:
        raise DoubaoTTSError(f"no Doubao TTS voices in catalog for gender={gender!r}")
    ranked = sorted(
        gendered,
        key=lambda entry: (
            0 if entry["age_band"] == age else 1,
            preferred_styles.index(entry["style"])
            if entry["style"] in preferred_styles
            else len(preferred_styles),
            entry["speaker"],
        ),
    )
    return dict(ranked[0])


def explicit_speaker_override(film: Path | None = None) -> str | None:
    """Env or film-level override. Empty means dynamic match is required."""
    env_speaker = _env("REPLICA_TTS_SPEAKER", "REPLICA_VOLC_TTS_SPEAKER", "VIDEO_FACTORY_TTS_SPEAKER")
    if env_speaker:
        return env_speaker
    if film is None:
        return None
    meta_path = voice_meta_path(film)
    if meta_path.is_file():
        meta = read_strict_json(meta_path)
        host = (meta.get("roles") or {}).get("HOST") or meta
        if isinstance(host, dict) and host.get("tts_speaker"):
            return str(host["tts_speaker"]).strip() or None
    config = film / "qa" / "TTS-CONFIG.json"
    if config.is_file():
        payload = read_strict_json(config)
        speaker = str(payload.get("tts_speaker") or "").strip()
        if speaker:
            return speaker
    return None


def resolve_speaker(film: Path, *, traits: dict | None = None) -> dict[str, str]:
    """Resolve locked or newly matched speaker. Locks into VOICE-LOCK when newly matched."""
    override = explicit_speaker_override(film)
    if override:
        known = next((entry for entry in VOICE_CATALOG if entry["speaker"] == override), None)
        return dict(known) if known else {
            "speaker": override, "preset": "custom", "gender": "", "age_band": "", "style": "custom",
        }
    meta_path = voice_meta_path(film)
    if meta_path.is_file():
        meta = read_strict_json(meta_path)
        host = (meta.get("roles") or {}).get("HOST") or meta
        if isinstance(host, dict) and host.get("tts_speaker"):
            speaker = str(host["tts_speaker"])
            known = next((entry for entry in VOICE_CATALOG if entry["speaker"] == speaker), None)
            return dict(known) if known else {
                "speaker": speaker, "preset": "custom", "gender": "", "age_band": "", "style": "custom",
            }
    if traits is None:
        person = film / "qa" / "PERSON-LOCK.json"
        if not person.is_file():
            raise DoubaoTTSError("cannot select Doubao TTS speaker: qa/PERSON-LOCK.json missing")
        traits = read_strict_json(person).get("traits") or {}
    return match_speaker_from_traits(traits)


def cache_key(video_sha: str, spoken: str, speaker: str, rate: float) -> str:
    payload = f"{video_sha}\0{speech_chars(spoken)}\0{speaker}\0{rate:.4f}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def cache_path(film: Path, shot: str, digest: str) -> Path:
    return film / "qa" / "tts" / f"{shot}-{digest}.wav"


def _speech_rate_delta(rate: float) -> int:
    return max(-50, min(100, round((rate - 1.0) * 100)))


def choose_synthesis_rate(spoken: str, target_sec: float | None) -> float:
    """Prefer native Doubao speech_rate before any ffmpeg atempo."""
    if not target_sec or target_sec <= 0:
        return 1.0
    estimated = float(estimate_zh_speech(spoken, pace="normal")["estimated_sec"])
    if estimated <= 0:
        return 1.0
    return max(0.5, min(2.0, estimated / target_sec))


def _auth_headers(creds: dict[str, str]) -> tuple[dict[str, str], str, str]:
    if creds["app_id"] and creds["access_token"]:
        return (
            {"X-Api-App-Id": creds["app_id"], "X-Api-Access-Key": creds["access_token"]},
            "https://openspeech.bytedance.com/api/v3/tts/unidirectional",
            "seed-tts-2.0",
        )
    if not creds["api_key"]:
        raise DoubaoTTSError("Doubao TTS credentials are incomplete")
    return {"X-Api-Key": creds["api_key"]}, creds["base_url"], creds["resource_id"]


def _decode_stream(body: str) -> bytes:
    audio = bytearray()
    terminated = False
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DoubaoTTSError("Doubao TTS returned an invalid response") from exc
        if not isinstance(event, dict):
            raise DoubaoTTSError("Doubao TTS returned an invalid response")
        code = event.get("code")
        if code == _SYNTHESIS_COMPLETE_CODE:
            terminated = True
            continue
        if code not in (0, None):
            message = event.get("message")
            detail = f"Doubao TTS rejected the request with code {code}"
            if isinstance(message, str) and message.strip():
                detail = f"{detail}: {message.strip()[:300]}"
            raise DoubaoTTSError(detail)
        encoded = event.get("data")
        if not encoded:
            continue
        if not isinstance(encoded, str):
            raise DoubaoTTSError("Doubao TTS returned invalid audio data")
        try:
            audio.extend(base64.b64decode(encoded, validate=True))
        except (binascii.Error, ValueError) as exc:
            raise DoubaoTTSError("Doubao TTS returned invalid audio data") from exc
        if len(audio) > _MAX_AUDIO_BYTES:
            raise DoubaoTTSError("Doubao TTS returned an invalid audio size")
    if not audio:
        raise DoubaoTTSError("Doubao TTS returned no audio data")
    if not terminated:
        raise DoubaoTTSError("Doubao TTS response ended before completion")
    return bytes(audio)


def _post_tts(text: str, speaker: str, rate: float, *, timeout: float = 150.0) -> bytes:
    if not configured():
        raise DoubaoTTSError("Doubao TTS is not configured")
    creds = tts_credentials()
    headers, base_url, resource_id = _auth_headers(creds)
    payload = json.dumps({
        "user": {"uid": "replica-pipeline"},
        "req_params": {
            "text": text,
            "speaker": speaker,
            "audio_params": {
                "format": "mp3",
                "sample_rate": 24000,
                "speech_rate": _speech_rate_delta(rate),
            },
        },
    }).encode()
    request = urllib.request.Request(
        base_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Api-Resource-Id": resource_id,
            "X-Api-Request-Id": str(uuid4()),
            **headers,
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return _decode_stream(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in _TRANSIENT_STATUS_CODES or attempt == 3:
                raise DoubaoTTSError(f"Doubao TTS HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt == 3:
                raise DoubaoTTSError(f"Doubao TTS transport failed: {exc}") from exc
        time.sleep(min(8.0, 1.0 * 2**attempt))
    raise DoubaoTTSError(f"Doubao TTS failed: {last_error}")


def _mp3_to_wav(mp3_bytes: bytes, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = wav_path.with_suffix(".tmp.wav")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
        handle.write(mp3_bytes)
        source = Path(handle.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(source),
             "-ac", "1", "-ar", "48000", str(temporary)],
            check=True,
        )
        temporary.replace(wav_path)
    finally:
        source.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def synthesize_to_cache(
    film: Path,
    shot: str,
    *,
    spoken: str,
    video_sha: str,
    speaker: str,
    rate: float = 1.0,
    force: bool = False,
    post=None,
) -> dict:
    """Synthesize spoken line with idempotent qa/tts cache. `post` is injectable for tests."""
    spoken = (spoken or "").strip()
    if not speech_chars(spoken):
        raise DoubaoTTSError(f"{shot}: empty spoken line for Doubao TTS")
    digest = cache_key(video_sha, spoken, speaker, rate)
    path = cache_path(film, shot, digest)
    if path.is_file() and not force:
        return {
            "path": path,
            "cache_key": digest,
            "speaker": speaker,
            "rate": rate,
            "cache_hit": True,
            "duration_sec": ffprobe_duration(path),
        }
    poster = post or _post_tts
    audio = poster(spoken, speaker, rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    _mp3_to_wav(audio, path)
    return {
        "path": path,
        "cache_key": digest,
        "speaker": speaker,
        "rate": rate,
        "cache_hit": False,
        "duration_sec": ffprobe_duration(path),
    }


def replace_shot_audio(
    video: Path,
    audio: Path,
    output: Path,
    *,
    target_sec: float | None = None,
    max_atempo: float = MAX_ATEMPO,
) -> dict:
    """Keep picture, replace soundtrack. Cap ffmpeg atempo at 1.2 to avoid pitch artifacts."""
    if max_atempo > MAX_ATEMPO + 1e-9:
        raise DoubaoTTSError(f"atempo {max_atempo} exceeds hard cap {MAX_ATEMPO}")
    video_dur = ffprobe_duration(video)
    audio_dur = ffprobe_duration(audio)
    if video_dur <= 0 or audio_dur <= 0:
        raise DoubaoTTSError("replace_shot_audio requires positive video and audio durations")
    target = float(target_sec) if target_sec and target_sec > 0 else video_dur
    atempo = 1.0
    filters: list[str] = []
    if audio_dur > target + 0.05:
        atempo = min(max_atempo, audio_dur / target)
        if atempo > 1.0 + 1e-6:
            filters.append(f"atempo={atempo:.6f}")
    # Pad or trim to the picture duration so Stage-5 duration checks stay stable.
    filters.append(f"apad,atrim=duration={target:.6f},asetpts=PTS-STARTPTS")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tts.mp4")
    command = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-af", ",".join(filters),
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-movflags", "+faststart",
        str(temporary),
    ]
    try:
        subprocess.run(command, check=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "output": output,
        "atempo": atempo,
        "target_sec": target,
        "source_audio_sec": audio_dur,
        "output_sha256": file_sha256(output),
        "output_duration_sec": ffprobe_duration(output),
    }
