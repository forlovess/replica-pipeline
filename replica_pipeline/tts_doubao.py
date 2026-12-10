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


_DOTENV_LOADED = False
_DOTENV_FILES: tuple[Path, ...] = ()

# Keys accepted from .env / process env for Doubao speech (video-factory + replica aliases).
_API_KEY_NAMES = (
    "REPLICA_VOLC_TTS_API_KEY",
    "VIDEO_FACTORY_VOLC_TTS_API_KEY",
    "VIDEO_FACTORY_ARK_API_KEY",
    "ARK_API_KEY",
    "VOLC_TTS_API_KEY",
)
_APP_ID_NAMES = (
    "REPLICA_VOLC_TTS_APP_ID",
    "VIDEO_FACTORY_VOLC_TTS_APP_ID",
    "VOLC_TTS_APP_ID",
)
_ACCESS_TOKEN_NAMES = (
    "REPLICA_VOLC_TTS_ACCESS_TOKEN",
    "VIDEO_FACTORY_VOLC_TTS_ACCESS_TOKEN",
    "VOLC_TTS_ACCESS_TOKEN",
)
_RESOURCE_ID_NAMES = (
    "REPLICA_VOLC_TTS_RESOURCE_ID",
    "VIDEO_FACTORY_VOLC_TTS_RESOURCE_ID",
    "VOLC_TTS_RESOURCE_ID",
)
_BASE_URL_NAMES = (
    "REPLICA_VOLC_TTS_BASE_URL",
    "VIDEO_FACTORY_VOLC_TTS_BASE_URL",
    "VOLC_TTS_BASE_URL",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def dotenv_search_paths(*, cwd: Path | None = None) -> list[Path]:
    """Candidate .env locations: explicit override, repo root, cwd, sibling video-factory."""
    paths: list[Path] = []
    override = os.environ.get("REPLICA_DOTENV") or os.environ.get("REPLICA_ENV_FILE")
    if override and override.strip():
        paths.append(Path(override).expanduser())
    root = _repo_root()
    paths.append(root / ".env")
    paths.append(root / ".env.local")
    here = Path(cwd) if cwd is not None else Path.cwd()
    paths.append(here / ".env")
    paths.append(here / ".env.local")
    # Adjacent eclatly video-factory (…/code/replica-pipeline → …/code/eclatly/…)
    sibling = root.parent / "eclatly" / "services" / "video-factory" / ".env"
    paths.append(sibling)
    paths.append(sibling.with_name(".env.local"))
    # De-dupe while preserving order.
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def _parse_dotenv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or any(char.isspace() for char in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values


_TTS_DOTENV_KEYS = frozenset(
    _API_KEY_NAMES + _APP_ID_NAMES + _ACCESS_TOKEN_NAMES + _RESOURCE_ID_NAMES + _BASE_URL_NAMES
    + ("REPLICA_DOTENV", "REPLICA_ENV_FILE")
)


def load_tts_dotenv(*, force: bool = False, paths: list[Path] | None = None) -> tuple[Path, ...]:
    """Load Doubao/Volc TTS keys from .env into os.environ without overriding exports.

    Only TTS credential keys are applied so autorun preflight cannot leak unrelated
    film settings (for example a master voice bank path) into the process environment.
    Returns the files that contributed at least one new key. Safe to call repeatedly.
    """
    global _DOTENV_LOADED, _DOTENV_FILES
    if _DOTENV_LOADED and not force:
        return _DOTENV_FILES
    loaded: list[Path] = []
    for path in paths if paths is not None else dotenv_search_paths():
        if not path.is_file():
            continue
        try:
            payload = _parse_dotenv(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        contributed = False
        for key, value in payload.items():
            if key not in _TTS_DOTENV_KEYS:
                continue
            if key in os.environ and str(os.environ.get(key) or "").strip():
                continue
            if not str(value).strip():
                continue
            os.environ[key] = value
            contributed = True
        if contributed:
            loaded.append(path)
    _DOTENV_FILES = tuple(loaded)
    _DOTENV_LOADED = True
    return _DOTENV_FILES


def _env(*names: str, default: str = "") -> str:
    load_tts_dotenv()
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default


def tts_credentials() -> dict[str, str]:
    """Resolve Agent-Plan Ark key, dedicated Volc TTS API key, or app-id token pair."""
    load_tts_dotenv()
    return {
        "api_key": _env(*_API_KEY_NAMES),
        "app_id": _env(*_APP_ID_NAMES),
        "access_token": _env(*_ACCESS_TOKEN_NAMES),
        "resource_id": _env(*_RESOURCE_ID_NAMES, default="seed-tts-2.0"),
        "base_url": _env(
            *_BASE_URL_NAMES,
            default="https://openspeech.bytedance.com/api/v3/plan/tts/unidirectional",
        ),
        "dotenv_files": ",".join(str(path) for path in _DOTENV_FILES),
    }


def configured() -> bool:
    creds = tts_credentials()
    if creds["app_id"] and creds["access_token"]:
        return True
    return bool(creds["api_key"] and creds["resource_id"] and creds["base_url"])


def credential_source_summary() -> dict[str, object]:
    """Non-secret summary for logs/reports: which .env files and which key *names* hit."""
    load_tts_dotenv()
    hits = {
        "api_key": next((name for name in _API_KEY_NAMES if str(os.environ.get(name) or "").strip()), None),
        "app_id": next((name for name in _APP_ID_NAMES if str(os.environ.get(name) or "").strip()), None),
        "access_token": next((name for name in _ACCESS_TOKEN_NAMES if str(os.environ.get(name) or "").strip()), None),
    }
    return {
        "configured": configured(),
        "dotenv_files": [str(path) for path in _DOTENV_FILES],
        "env_key_names": {field: name for field, name in hits.items() if name},
    }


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


def apply_phoneme_hints(spoken: str, *, hints: dict[str, str] | None = None) -> str:
    """Optional SSML <phoneme> wrap for Doubao TTS.

    Default is a no-op so native-H3 mode never injects phoneme markup. Callers
    that explicitly enable TTS may pass a small word→IPA map when needed.
    """
    text = (spoken or "").strip()
    if not text or not hints:
        return text
    result = text
    # Longer keys first so multi-char phrases win over single glyphs.
    for word, ipa in sorted(hints.items(), key=lambda item: len(item[0] or ""), reverse=True):
        if not word or not ipa or word not in result:
            continue
        result = result.replace(word, f'<phoneme alphabet="ipa" ph="{ipa}">{word}</phoneme>')
    return result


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
    phoneme_hints: dict[str, str] | None = None,
) -> dict:
    """Synthesize spoken line with idempotent qa/tts cache. `post` is injectable for tests."""
    spoken = (spoken or "").strip()
    if not speech_chars(spoken):
        raise DoubaoTTSError(f"{shot}: empty spoken line for Doubao TTS")
    # Phoneme markup stays opt-in; default native-H3 path never supplies hints.
    rendered = apply_phoneme_hints(spoken, hints=phoneme_hints)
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
    audio = poster(rendered, speaker, rate)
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
