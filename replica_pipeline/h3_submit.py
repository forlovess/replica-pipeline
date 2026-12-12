#!/usr/bin/env python3
"""Gated serial H3 submission, recovery and shot acceptance."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import io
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
import contextlib
import threading
from contextlib import contextmanager
from itertools import accumulate, chain
from pathlib import Path
from uuid import uuid4

_h3_active_limit = threading.local()

try:
    from . import artifact_io, asr_verify, beats, review_policy, subclip_plan
    from .asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from .candidates import CANDIDATES_DIR, archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from .gate import require as pipeline_require
    from .reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from .script_lint import (SHOT_RE, compile_shot_text, estimate_zh_speech, lint_prompt, load_brief_rules,
                              non_dialogue_cjk, read_strict_json, speech_chars, validate_action_adaptations)
    from .shot_review import ReviewSchemaError, checked_review, rebind_beat_review, record_shot_review, review_shot
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import (CONTACT_DIR_NAME, JPEG_FULL_RANGE, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256,
                           has_audio_stream, scan_audio_glitches, validate_visual_lock_data, write_jpeg)
    from .vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _load_person_traits, bound_raw_path,
                             invoke_vlm, product_refs, save_raw, write_json)
    from .tts_fallback import (
        apply_h3_best_effort, apply_tts_fallback, mark_audio_source, maybe_force_host_tts,
        should_trigger_tts_before_hard_cap, should_trigger_tts_fallback, tts_fallback_enabled,
    )
    from .tts_doubao import DoubaoTTSError
    from .voice_lock import (
        bound_speech_reference, crop_speech_reference, ensure_voice_lock, voice_bank_source_sha,
        voice_lock_dir, voice_lock_path, voice_requirements,
    )
except ImportError:  # flat `_pipeline/` on disk
    import artifact_io  # type: ignore
    import asr_verify, beats, review_policy, subclip_plan
    from asr_verify import ASRToolError, CJK, validate_meaning_lock_data, verify_shot_meaning, write_meaning
    from candidates import CANDIDATES_DIR, archive_current_shot, cache_candidate_asr, load_candidates, save_candidates
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config, parse_h3_size
    from gate import require as pipeline_require
    from reference_clip import FPS, PLAN_NAME, SOURCE_REGIONS_NAME, prepare_reference_clip, shot_row, source_info, object_schema
    from script_lint import (SHOT_RE, compile_shot_text, estimate_zh_speech, lint_prompt, load_brief_rules,
                              non_dialogue_cjk, read_strict_json, speech_chars, validate_action_adaptations)
    from shot_review import ReviewSchemaError, checked_review, rebind_beat_review, record_shot_review, review_shot
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import (CONTACT_DIR_NAME, JPEG_FULL_RANGE, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256,
                          has_audio_stream, scan_audio_glitches, validate_visual_lock_data, write_jpeg)
    from vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _load_person_traits, bound_raw_path,
                            invoke_vlm, product_refs, save_raw, write_json)
    from tts_fallback import (
        apply_h3_best_effort, apply_tts_fallback, mark_audio_source, maybe_force_host_tts,
        should_trigger_tts_before_hard_cap, should_trigger_tts_fallback, tts_fallback_enabled,
    )
    from tts_doubao import DoubaoTTSError
    from voice_lock import (
        bound_speech_reference, crop_speech_reference, ensure_voice_lock, voice_bank_source_sha,
        voice_lock_dir, voice_lock_path, voice_requirements,
    )

BASE = "http://10.10.254.110:28000"
FAILURES_NAME = "qa/SHOT-FAILURES.json"
USAGE_NAME = "qa/H3-USAGE.json"
# Online prompt soft cap (chars). Oversized prompts fail before spend.
ONLINE_PROMPT_MAX_CHARS = 12_000
# Transport/rate-limit retries are independent of business QC MAX_ATTEMPTS.
DEFAULT_TRANSPORT_MAX_RETRIES = 5
DEFAULT_KEY_COOLDOWN_SEC = 15.0
# H3_ONLINE_UNIT_PRICE convention: yuan per successful API submit call by default;
# set H3_ONLINE_UNIT_PRICE_PER=sec to treat the price as yuan per generated video second.


class H3EndpointPool:
    """Least-inflight multi-node H3 base URL pool with soft unhealthy backoff."""

    def __init__(self, urls: list[str] | None = None) -> None:
        cleaned = [str(u).strip().rstrip("/") for u in (urls or []) if str(u).strip()]
        if not cleaned:
            cleaned = [BASE.rstrip("/")]
        self._urls = list(dict.fromkeys(cleaned))
        self._inflight: dict[str, int] = {u: 0 for u in self._urls}
        self._unhealthy_until: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def urls(self) -> list[str]:
        return list(self._urls)

    def acquire(self) -> str:
        with self._lock:
            now = time.time()
            healthy = [u for u in self._urls if self._unhealthy_until.get(u, 0) <= now]
            candidates = healthy or list(self._urls)
            chosen = min(candidates, key=lambda u: (self._inflight.get(u, 0), self._urls.index(u)))
            self._inflight[chosen] = self._inflight.get(chosen, 0) + 1
            return chosen

    def acquire_existing(self, url: str) -> str:
        """Pin a previously recorded endpoint and count it as in-flight."""
        key = str(url).strip().rstrip("/")
        with self._lock:
            if key not in self._inflight:
                self._urls.append(key)
                self._inflight[key] = 0
            self._inflight[key] = self._inflight.get(key, 0) + 1
        return key

    def release(self, url: str | None) -> None:
        if not url:
            return
        key = str(url).rstrip("/")
        with self._lock:
            if key in self._inflight:
                self._inflight[key] = max(0, self._inflight[key] - 1)

    def mark_unhealthy(self, url: str | None, *, ttl_sec: float = 30.0) -> None:
        if not url:
            return
        key = str(url).rstrip("/")
        with self._lock:
            if key in self._inflight:
                self._unhealthy_until[key] = time.time() + max(1.0, float(ttl_sec))

    def inflight_snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._inflight)


class H3KeyPool:
    """Least-inflight / round-robin multi-key pool with per-key 429 cooldown (online mode)."""

    def __init__(self, keys: list[str] | None = None) -> None:
        cleaned = [str(k).strip() for k in (keys or []) if str(k).strip()]
        if not cleaned:
            raise ValueError("H3KeyPool requires at least one API key")
        self._keys = cleaned
        self._inflight: dict[int, int] = {i: 0 for i in range(len(cleaned))}
        self._cooldown_until: dict[int, float] = {}
        self._lock = threading.Lock()
        self._rr = 0

    @property
    def size(self) -> int:
        return len(self._keys)

    def acquire(self) -> tuple[int, str]:
        with self._lock:
            now = time.time()
            healthy = [i for i in range(len(self._keys)) if self._cooldown_until.get(i, 0) <= now]
            candidates = healthy or list(range(len(self._keys)))
            # Prefer least inflight; break ties with rotating index for fairness.
            chosen = min(
                candidates,
                key=lambda i: (self._inflight.get(i, 0), (i - self._rr) % len(self._keys)),
            )
            self._inflight[chosen] = self._inflight.get(chosen, 0) + 1
            self._rr = (chosen + 1) % len(self._keys)
            return chosen, self._keys[chosen]

    def release(self, index: int | None) -> None:
        if index is None:
            return
        with self._lock:
            if index in self._inflight:
                self._inflight[index] = max(0, self._inflight[index] - 1)

    def mark_rate_limited(self, index: int | None, *, ttl_sec: float | None = None) -> None:
        if index is None:
            return
        cool = DEFAULT_KEY_COOLDOWN_SEC if ttl_sec is None else max(1.0, float(ttl_sec))
        with self._lock:
            if 0 <= index < len(self._keys):
                self._cooldown_until[index] = time.time() + cool

    def inflight_snapshot(self) -> dict[int, int]:
        with self._lock:
            return dict(self._inflight)

    def cooldown_snapshot(self) -> dict[int, float]:
        with self._lock:
            return dict(self._cooldown_until)


class H3UsageStats:
    """Thread-safe usage counters; never stores API key material."""

    __slots__ = ("_lock", "h3_mode", "api_submit_count", "transport_retry_count",
                 "business_qc_retry_count", "total_generated_video_sec")

    def __init__(self, *, h3_mode: str = "local") -> None:
        self._lock = threading.Lock()
        self.h3_mode = h3_mode
        self.api_submit_count = 0
        self.transport_retry_count = 0
        self.business_qc_retry_count = 0
        self.total_generated_video_sec = 0.0

    def record_submit(self) -> None:
        with self._lock:
            self.api_submit_count += 1

    def record_transport_retry(self, n: int = 1) -> None:
        with self._lock:
            self.transport_retry_count += max(0, int(n))

    def record_business_qc_retry(self, n: int = 1) -> None:
        with self._lock:
            self.business_qc_retry_count += max(0, int(n))

    def record_generated_sec(self, sec: float) -> None:
        with self._lock:
            if isinstance(sec, (int, float)) and math.isfinite(sec) and sec > 0:
                self.total_generated_video_sec += float(sec)

    def merge(self, other: "H3UsageStats | dict | None") -> None:
        if other is None:
            return
        if isinstance(other, H3UsageStats):
            data = other.as_dict()
        else:
            data = other
        with self._lock:
            if data.get("h3_mode"):
                self.h3_mode = str(data["h3_mode"])
            self.api_submit_count += int(data.get("api_submit_count") or 0)
            self.transport_retry_count += int(data.get("transport_retry_count") or 0)
            self.business_qc_retry_count += int(data.get("business_qc_retry_count") or 0)
            sec = data.get("total_generated_video_sec") or 0
            if isinstance(sec, (int, float)) and math.isfinite(sec):
                self.total_generated_video_sec += float(sec)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "h3_mode": self.h3_mode,
                "api_submit_count": self.api_submit_count,
                "transport_retry_count": self.transport_retry_count,
                "business_qc_retry_count": self.business_qc_retry_count,
                "total_generated_video_sec": round(self.total_generated_video_sec, 3),
                "estimated_cost_yuan": estimate_h3_cost(
                    api_submit_count=self.api_submit_count,
                    total_generated_video_sec=self.total_generated_video_sec,
                ),
                "unit_price": _unit_price_raw(),
                "unit_price_per": _unit_price_per(),
            }


_endpoint_pool_guard = threading.Lock()
_endpoint_pool: H3EndpointPool | None = None
_key_pool_guard = threading.Lock()
_key_pool: H3KeyPool | None = None
_online_base_url: str | None = None
_usage_guard = threading.Lock()
_usage_stats = H3UsageStats()


def _unit_price_raw() -> float | None:
    raw = os.environ.get("H3_ONLINE_UNIT_PRICE", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _unit_price_per() -> str:
    raw = (os.environ.get("H3_ONLINE_UNIT_PRICE_PER") or "call").strip().lower()
    return "sec" if raw in {"sec", "second", "seconds", "s"} else "call"


def estimate_h3_cost(*, api_submit_count: int, total_generated_video_sec: float) -> float | str:
    """Estimated yuan from H3_ONLINE_UNIT_PRICE; N/A when unset.

    Convention: H3_ONLINE_UNIT_PRICE is yuan per successful API submit call unless
    H3_ONLINE_UNIT_PRICE_PER=sec (then yuan per generated video second).
    """
    price = _unit_price_raw()
    if price is None:
        return "N/A"
    if _unit_price_per() == "sec":
        return round(price * float(total_generated_video_sec or 0), 4)
    return round(price * int(api_submit_count or 0), 4)


def redact_secrets(text: str, secrets: list[str] | None = None) -> str:
    """Strip known API key plaintext from logs / JSON / Markdown dumps."""
    blob = str(text or "")
    keys = list(secrets or [])
    with _key_pool_guard:
        if _key_pool is not None:
            keys.extend(_key_pool._keys)
    for key in keys:
        if key and key in blob:
            blob = blob.replace(key, f"key[…{key[-4:]}]" if len(key) >= 4 else "key[redacted]")
    # Also scrub common env dumps if present.
    for env_name in ("H3_ONLINE_API_KEYS", "H3_ONLINE_API_KEY", "H3_API_KEY"):
        val = os.environ.get(env_name, "")
        if val and val in blob:
            blob = blob.replace(val, f"${{{env_name}}}")
        for part in val.split(","):
            part = part.strip()
            if part and part in blob:
                blob = blob.replace(part, f"key[…{part[-4:]}]" if len(part) >= 4 else "key[redacted]")
    return blob


def parse_online_api_keys(value: str | list[str] | None = None) -> list[str]:
    if isinstance(value, list):
        items = [str(k).strip() for k in value if str(k).strip()]
        return list(dict.fromkeys(items))
    raw = (value if value is not None else (
        os.environ.get("H3_ONLINE_API_KEYS") or os.environ.get("H3_ONLINE_API_KEY") or ""
    )).strip()
    if not raw:
        return []
    return list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))


def resolve_online_config(*, base_url: str | None = None,
                          api_keys: str | list[str] | None = None) -> dict:
    """Validate online auth/endpoints; fail fast with a clear message."""
    base = (base_url if base_url is not None else os.environ.get("H3_ONLINE_BASE_URL", "")).strip().rstrip("/")
    keys = parse_online_api_keys(api_keys)
    missing = []
    if not base:
        missing.append("H3_ONLINE_BASE_URL")
    if not keys:
        missing.append("H3_ONLINE_API_KEYS (or H3_ONLINE_API_KEY)")
    if missing:
        raise ValueError(
            "online H3 mode requires " + " and ".join(missing)
            + "; set them before --h3-mode online / H3_MODE=online"
        )
    return {"base_url": base, "api_keys": keys}


def parse_h3_endpoints(value: str | None = None) -> list[str]:
    """Parse comma-separated H3 base URLs.

    Local priority when value is unset: H3_LOCAL_ENDPOINTS > H3_ENDPOINTS > H3_BASE_URL.
    """
    if value is not None:
        raw = value.strip()
    else:
        raw = (os.environ.get("H3_LOCAL_ENDPOINTS") or os.environ.get("H3_ENDPOINTS") or "").strip()
    if raw:
        items = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
        if items:
            return list(dict.fromkeys(items))
    single = (os.environ.get("H3_BASE_URL") or BASE).rstrip("/")
    return [single]


def configure_h3_endpoints(value: str | list[str] | None = None) -> H3EndpointPool:
    """Install (or reset) the process-wide H3 endpoint pool."""
    global _endpoint_pool
    if isinstance(value, list):
        urls = [str(u).strip().rstrip("/") for u in value if str(u).strip()]
        if not urls:
            urls = parse_h3_endpoints(None)
    else:
        urls = parse_h3_endpoints(value)
    pool = H3EndpointPool(urls)
    with _endpoint_pool_guard:
        _endpoint_pool = pool
    return pool


def endpoint_pool() -> H3EndpointPool:
    global _endpoint_pool
    with _endpoint_pool_guard:
        if _endpoint_pool is None:
            _endpoint_pool = H3EndpointPool(parse_h3_endpoints(None))
        return _endpoint_pool


def reset_h3_endpoint_pool() -> None:
    """Test helper: drop the cached pool so the next call re-reads env."""
    global _endpoint_pool
    with _endpoint_pool_guard:
        _endpoint_pool = None


def configure_h3_key_pool(keys: str | list[str] | None = None) -> H3KeyPool:
    global _key_pool
    parsed = parse_online_api_keys(keys)
    if not parsed:
        raise ValueError("online H3 mode requires H3_ONLINE_API_KEYS (or H3_ONLINE_API_KEY)")
    pool = H3KeyPool(parsed)
    with _key_pool_guard:
        _key_pool = pool
    return pool


def key_pool() -> H3KeyPool | None:
    with _key_pool_guard:
        return _key_pool


def reset_h3_key_pool() -> None:
    global _key_pool, _online_base_url
    with _key_pool_guard:
        _key_pool = None
        _online_base_url = None


def online_base_url() -> str | None:
    with _key_pool_guard:
        return _online_base_url


def usage_stats() -> H3UsageStats:
    with _usage_guard:
        return _usage_stats


def reset_usage_stats(*, h3_mode: str | None = None) -> H3UsageStats:
    global _usage_stats
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    mode = h3_mode or runtime_opts.h3_mode()
    with _usage_guard:
        _usage_stats = H3UsageStats(h3_mode=mode)
        return _usage_stats


def configure_h3_mode(mode: str | None = None, *,
                      h3_endpoints: str | list[str] | None = None,
                      online_base_url_value: str | None = None,
                      online_api_keys: str | list[str] | None = None,
                      fail_fast: bool = True) -> dict:
    """Apply local|online profile: endpoints/keys + usage ledger. Fail fast for online misconfig."""
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    resolved = runtime_opts.set_h3_mode(mode) if mode is not None else runtime_opts.h3_mode()
    reset_usage_stats(h3_mode=resolved)
    global _online_base_url
    if resolved == "online":
        cfg = resolve_online_config(base_url=online_base_url_value, api_keys=online_api_keys)
        with _key_pool_guard:
            _online_base_url = cfg["base_url"]
        configure_h3_key_pool(cfg["api_keys"])
        configure_h3_endpoints([cfg["base_url"]])
        return {
            "h3_mode": resolved,
            "base_url": cfg["base_url"],
            "key_count": len(cfg["api_keys"]),
            "h3_concurrency": runtime_opts.h3_concurrency(mode=resolved),
            "h3_batch_slots": runtime_opts.h3_batch_slots(mode=resolved),
        }
    reset_h3_key_pool()
    if h3_endpoints is not None:
        configure_h3_endpoints(h3_endpoints)
    else:
        # Re-read local env (H3_LOCAL_ENDPOINTS / H3_ENDPOINTS / H3_BASE_URL).
        reset_h3_endpoint_pool()
        configure_h3_endpoints(None)
    if fail_fast:
        pass  # local tolerates missing key until first submit (existing keychain behavior)
    return {
        "h3_mode": resolved,
        "endpoints": endpoint_pool().urls,
        "h3_concurrency": runtime_opts.h3_concurrency(mode=resolved),
        "h3_batch_slots": runtime_opts.h3_batch_slots(mode=resolved),
    }


def transport_max_retries() -> int:
    raw = os.environ.get("H3_TRANSPORT_MAX_RETRIES", "").strip()
    if raw.isdigit():
        return max(0, int(raw))
    return DEFAULT_TRANSPORT_MAX_RETRIES


def _retry_after_seconds(exc: urllib.error.HTTPError, fallback: float) -> float:
    header = ""
    try:
        header = exc.headers.get("Retry-After") if exc.headers else ""
    except Exception:
        header = ""
    if header:
        try:
            return max(0.1, float(header.strip()))
        except ValueError:
            pass
    # Exponential base with small deterministic jitter from attempt number.
    return max(0.1, float(fallback))


def _transport_backoff_delay(attempt: int, *, retry_after: float | None = None) -> float:
    """Backoff seconds for transport retries.

    Keeps the historic local cadence (1, 2, 4, …) so existing callers/tests stay stable;
    honors Retry-After when the server sends it (online rate limits).
    """
    if retry_after is not None:
        return max(0.1, float(retry_after))
    table = (1.0, 2.0, 4.0, 8.0, 16.0)
    if 0 <= attempt < len(table):
        return table[attempt]
    return 30.0


def empty_usage_dict(*, h3_mode: str | None = None) -> dict:
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    stats = H3UsageStats(h3_mode=h3_mode or runtime_opts.h3_mode())
    return stats.as_dict()


def persist_usage_to_task(state: dict, *, extra: dict | None = None) -> dict:
    """Merge process usage delta fields into task.json-safe h3_usage (no secrets)."""
    blob = usage_stats().as_dict()
    if extra:
        for key, value in extra.items():
            if key in {"api_submit_count", "transport_retry_count", "business_qc_retry_count"}:
                blob[key] = int(blob.get(key) or 0) + int(value or 0)
            elif key == "total_generated_video_sec":
                blob[key] = round(float(blob.get(key) or 0) + float(value or 0), 3)
            elif key == "key_index" and value is not None:
                blob["key_index"] = int(value)
            elif key == "h3_mode" and value:
                blob["h3_mode"] = str(value)
    # Never allow accidental secret fields.
    for banned in ("api_key", "api_keys", "H3_ONLINE_API_KEYS", "H3_ONLINE_API_KEY", "H3_API_KEY"):
        blob.pop(banned, None)
    state["h3_usage"] = blob
    return blob


def write_film_usage_report(film: Path, stats: dict | None = None) -> dict:
    film = Path(film)
    data = dict(stats or usage_stats().as_dict())
    for banned in ("api_key", "api_keys", "H3_ONLINE_API_KEYS", "H3_ONLINE_API_KEY", "H3_API_KEY"):
        data.pop(banned, None)
    path = film / USAGE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(redact_secrets(text), encoding="utf-8")
    return data


def collect_film_usage(film: Path) -> dict:
    """Roll up usage from qa/H3-USAGE.json and per-shot task.json h3_usage."""
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    rollup = H3UsageStats(h3_mode=runtime_opts.h3_mode())
    report = film / USAGE_NAME
    if report.is_file():
        try:
            rollup.merge(json.loads(report.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            pass
    tasks = film / "tasks"
    if tasks.is_dir():
        for path in sorted(tasks.glob("*.task.json")):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            usage = state.get("h3_usage") if isinstance(state, dict) else None
            if isinstance(usage, dict):
                rollup.merge(usage)
    return rollup.as_dict()


def online_preflight_inputs(*, still_path: Path | None, prompt: str | None,
                            max_chars: int = ONLINE_PROMPT_MAX_CHARS) -> None:
    """Fail before spending: still readable + prompt non-empty / not oversized."""
    if still_path is None:
        raise AttemptFailed("online preflight: still image path missing", "gate_error")
    path = Path(still_path)
    if not path.is_file():
        raise AttemptFailed(f"online preflight: still image missing: {path}", "gate_error")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise AttemptFailed(f"online preflight: still image unreadable: {exc}", "gate_error") from exc
    if not data:
        raise AttemptFailed(f"online preflight: still image empty: {path}", "gate_error")
    text = (prompt or "").strip()
    if not text:
        raise AttemptFailed("online preflight: prompt is empty", "prompt_lint")
    if len(text) > max_chars:
        raise AttemptFailed(
            f"online preflight: prompt oversized ({len(text)} > {max_chars} chars)",
            "prompt_lint",
        )


def should_skip_online_submit(state: dict, *, prompt_sha256: str | None = None,
                              seed: int | None = None, duration: float | None = None,
                              h3_size: dict | None = None) -> bool:
    """Idempotent resume: valid accepted clip with matching params skips a new online submit."""
    if state.get("acceptance") != "PASS" or state.get("state") not in {"DOWNLOADED", "NEEDS_ACCEPTANCE"}:
        return False
    if not state.get("task_id") or not state.get("sha256"):
        return False
    if prompt_sha256 is not None and state.get("prompt_sha256") not in {None, prompt_sha256}:
        if state.get("prompt_sha256") != prompt_sha256:
            return False
    if seed is not None and state.get("seed") not in {None, seed}:
        if state.get("seed") != seed:
            return False
    if duration is not None and state.get("duration_requested") not in {None, duration}:
        if state.get("duration_requested") != duration:
            return False
    if h3_size is not None:
        saved = {"width": state.get("width"), "height": state.get("height")}
        if state.get("h3_size"):
            saved = state["h3_size"] if isinstance(state["h3_size"], dict) else saved
        if saved.get("width") and saved.get("height"):
            if saved.get("width") != h3_size.get("width") or saved.get("height") != h3_size.get("height"):
                return False
    return True


def compute_request_hash(state: dict) -> str:
    """Stable hash of stills + prompt + generation params for inflight reclaim."""
    size = state.get("h3_size") if isinstance(state.get("h3_size"), dict) else {}
    blob = {
        "prompt_sha256": state.get("prompt_sha256") or state.get("speech_prompt_sha256"),
        "image_sha256": state.get("image_sha256"),
        "voice_sha256": state.get("voice_sha256"),
        "seed": state.get("seed"),
        "duration_requested": state.get("duration_requested"),
        "width": state.get("width") or size.get("width"),
        "height": state.get("height") or size.get("height"),
        "mode": state.get("mode") or (state.get("generation_mode") or {}).get("mode"),
        "generation_mode": (state.get("generation_mode") or {}).get("mode")
        if isinstance(state.get("generation_mode"), dict) else state.get("generation_mode"),
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def clear_inflight_job(state: dict) -> dict:
    for key in ("inflight_job_id", "inflight_endpoint", "inflight_key_index",
                "inflight_h3_mode", "inflight_request_hash", "inflight_submitted_at"):
        state.pop(key, None)
    return state


def persist_inflight_job(state: dict, *, job_id: str, endpoint: str | None = None,
                         key_index: int | None = None, h3_mode: str | None = None,
                         request_hash: str | None = None) -> dict:
    """Record reclaimable in-flight H3 job BEFORE polling starts."""
    state["inflight_job_id"] = str(job_id)
    if endpoint:
        state["inflight_endpoint"] = endpoint
        state["h3_endpoint"] = endpoint
    if key_index is not None:
        state["inflight_key_index"] = int(key_index)
        state["key_index"] = int(key_index)
    mode = h3_mode
    if mode is None:
        try:
            from . import runtime_opts
        except ImportError:
            import runtime_opts  # type: ignore
        mode = runtime_opts.h3_mode()
    state["inflight_h3_mode"] = mode
    state["h3_mode"] = mode
    state["inflight_request_hash"] = request_hash or compute_request_hash(state)
    state["request_hash"] = state["inflight_request_hash"]
    state["inflight_submitted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state.setdefault("submitted_at", state["inflight_submitted_at"])
    return state


def query_remote_job_status(job_id: str, *, key: str, base: str,
                            key_index: int | None = None) -> str:
    """Return uppercased remote status or NOT_FOUND / ERROR."""
    endpoint = "/v1/videos/" + str(job_id)
    kwargs = {"timeout": 40, "base": base}
    if key_index is not None:
        kwargs["key_index"] = key_index
    try:
        raw = json.loads(req(key, endpoint, **kwargs))
        obj = raw.get("data") or raw
        status = str(obj.get("status", "")).upper()
        return status or "NOT_FOUND"
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "NOT_FOUND"
        return "ERROR"
    except (OSError, ValueError, TypeError, AttributeError):
        return "ERROR"


def reclaim_inflight_job(state: dict, *, current_hash: str | None = None) -> str:
    """Try to reclaim a persisted inflight_job_id.

    Returns one of: ``reattach`` (poll existing), ``completed`` (download ready),
    ``resubmit`` (clear and submit again), ``none`` (no inflight to reclaim).
    """
    job_id = state.get("inflight_job_id") or state.get("task_id")
    if not job_id or state.get("acceptance") == "PASS":
        return "none"
    expected = state.get("inflight_request_hash") or state.get("request_hash")
    actual = current_hash or compute_request_hash(state)
    if expected and actual and expected != actual:
        clear_inflight_job(state)
        if state.get("task_id") == job_id and state.get("state") not in SUCCESS_STATES | {"NEEDS_ACCEPTANCE", "DOWNLOADED"}:
            state.pop("task_id", None)
        return "resubmit"
    # Prefer original endpoint / mode / key.
    base = state.get("inflight_endpoint") or state.get("h3_endpoint")
    key_index = state.get("inflight_key_index")
    if key_index is None:
        key_index = state.get("key_index")
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    mode = state.get("inflight_h3_mode") or state.get("h3_mode") or runtime_opts.h3_mode()
    if mode == "online":
        idx, key, online_base = acquire_online_credentials()
        base = base or online_base
        try:
            status = query_remote_job_status(
                str(job_id), key=key, base=base,
                key_index=int(key_index) if isinstance(key_index, int) else idx,
            )
        finally:
            release_online_credentials(idx)
    else:
        key = api_key()
        pool = endpoint_pool()
        if isinstance(base, str) and base.strip():
            h3_base = pool.acquire_existing(base)
        else:
            h3_base = pool.acquire()
            base = h3_base
        try:
            status = query_remote_job_status(str(job_id), key=key, base=h3_base)
        finally:
            pool.release(h3_base)
    if status in SUCCESS_STATES:
        state["task_id"] = str(job_id)
        state["state"] = status
        state["h3_endpoint"] = base
        return "completed"
    if status in {"QUEUED", "RUNNING", "PENDING", "PROCESSING", "SUBMITTED"} or (
            status and status not in FAILURE_STATES | {"NOT_FOUND", "ERROR"}
    ):
        state["task_id"] = str(job_id)
        state["state"] = status if status not in {"", "ERROR"} else "SUBMITTED"
        state["h3_endpoint"] = base
        return "reattach"
    # FAILED / NOT_FOUND / ERROR → clear and resubmit.
    clear_inflight_job(state)
    if state.get("task_id") == job_id:
        state.pop("task_id", None)
    state["state"] = "SUBMITTING"
    return "resubmit"


MAX_ATTEMPTS = 3  # tightened from 4: ordinary shots / subclips get 3 content takes
VIDEO_HARD_CAP = MAX_ATTEMPTS + 1
DEFAULT_POLL_TIMEOUT_SEC = 45 * 60
# Today's short-shot generation cap. Longer requested durations add poll budget.
# MAX_SHOT_SEC is left unchanged; this baseline is only the timeout curve.
POLL_SHORT_SHOT_SEC = 15
POLL_EXTRA_SEC_PER_PLANNED_SEC = 60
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
    r"(?P<clock>(?<![\w.:])(?:\d+:)?[0-5]?\d:[0-5]\d(?:\.\d+)?)(?![\w:]|\.\d)"
    r"|\bat\s+(?P<at>-?\d+(?:\.\d+)?)(?![\w:]|\.\d)"
    r"|(?<![\w.:])(?P<seconds>-?\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?\b",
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


class PollPending(ValueError):
    pass


class PollTimeout(AttemptFailed):
    def __init__(self, message: str):
        super().__init__(message, "infra_poll_timeout")


class SubmitMissingTaskId(AttemptFailed):
    def __init__(self, message: str):
        super().__init__(message, "submit_missing_task_id")


def poll_timeout_sec(duration_sec: float | None = None) -> float:
    """Per-task poll budget.

    ``H3_POLL_TIMEOUT_SEC`` overrides the curve. When it is unset, a shot at the
    15s baseline keeps the 45 minute default. Each planned second beyond that
    adds one minute. Callers must time one task with ``poll_elapsed_sec``
    (unix timestamps). Do not share one film-level clock across shots.
    """
    raw = os.environ.get("H3_POLL_TIMEOUT_SEC", "").strip()
    if raw:
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError("H3_POLL_TIMEOUT_SEC must be a non-negative finite number")
        return value
    timeout = float(DEFAULT_POLL_TIMEOUT_SEC)
    if type(duration_sec) in (int, float) and math.isfinite(duration_sec):
        extra = float(duration_sec) - POLL_SHORT_SHOT_SEC
        if extra > 0:
            timeout += extra * POLL_EXTRA_SEC_PER_PLANNED_SEC
    return timeout


def poll_elapsed_sec(started_epoch: float, now: float | None = None) -> float:
    """Seconds since this task's poll start. Unix timestamps do not reset at midnight."""
    current = time.time() if now is None else float(now)
    return current - float(started_epoch)


def content_attempt_ids(items: list[dict], active: dict | None = None) -> set[str]:
    """Task ids for one shot, ignoring seed, opening-frame hash, and output size."""
    found = set()
    for item in [*(items or []), *([active] if active else [])]:
        if not isinstance(item, dict):
            continue
        task_id = item.get("task_id")
        if isinstance(task_id, str) and task_id and not task_id.startswith("subclip-"):
            found.add(task_id)
    return found


def _autorun_shot_record(film: Path, shot: str) -> dict:
    path = film / "qa/AUTORUN.json"
    if not path.is_file():
        return {}
    try:
        record = read_strict_json(path).get("shots", {}).get(shot, {})
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return record if isinstance(record, dict) else {}


def video_attempt_cap(film: Path, shot: str) -> int:
    record = _autorun_shot_record(film, shot)
    return VIDEO_HARD_CAP if record.get("video_rollback_used") else MAX_ATTEMPTS


def video_attempts_used(film: Path, shot: str, items: list[dict], active: dict | None = None) -> int:
    logged = _autorun_shot_record(film, shot).get("video_attempts") or 0
    if not isinstance(logged, int):
        logged = 0
    return max(logged, len(content_attempt_ids(items, active)))


def _lookup_recent_task(key: str, state: dict, *, base: str | None = None,
                        key_index: int | None = None) -> str | None:
    """Ask once for the task created by this submission. Never posts a replacement."""
    if state.get("task_lookup_attempted"):
        return None
    state["task_lookup_attempted"] = True
    request_id = state.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        return None
    try:
        lookup_kwargs = {
            "timeout": 30,
            "base": base or state.get("h3_endpoint"),
        }
        idx = key_index if key_index is not None else state.get("key_index")
        if idx is not None:
            lookup_kwargs["key_index"] = idx
        raw = json.loads(req(
            key,
            "/v1/videos?request_id=" + urllib.parse.quote(request_id),
            **lookup_kwargs,
        ))
    except (OSError, ValueError, TypeError, AttributeError, urllib.error.URLError):
        return None
    obj = raw.get("data") if isinstance(raw, dict) else None
    if isinstance(obj, list):
        obj = obj[0] if obj else {}
    if not isinstance(obj, dict):
        obj = raw if isinstance(raw, dict) else {}
    task_id = obj.get("taskId") or obj.get("task_id") or obj.get("id")
    if task_id is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(task_id)):
        return None
    return str(task_id)


class StitchDurationError(AttemptFailed):
    def __init__(self, message: str, part: int):
        super().__init__(message, "duration")
        self.part = part


class ShotStopped(AttemptFailed):
    pass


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
    """Default single-node base; multi-node callers should use endpoint_pool()."""
    return parse_h3_endpoints(None)[0]


def log(shot: str, *a) -> None:
    parts = [redact_secrets(str(x)) for x in a]
    print(time.strftime("%H:%M:%S"), shot, *parts, flush=True)
    try:
        from . import progress as _progress
    except ImportError:
        try:
            import progress as _progress  # type: ignore
        except ImportError:
            return
    try:
        _progress.note_h3_log(shot, *parts)
    except Exception:
        pass


def api_key() -> str:
    """Local-mode API key (H3_API_KEY env or macOS keychain). Online mode uses key_pool()."""
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    if runtime_opts.h3_mode() == "online":
        pool = key_pool()
        if pool is None:
            configure_h3_mode("online")
            pool = key_pool()
        if pool is None:
            raise ValueError("online H3 mode requires H3_ONLINE_API_KEYS (or H3_ONLINE_API_KEY)")
        # Prefer an already-acquired pattern via acquire_online_credentials().
        idx, key = pool.acquire()
        pool.release(idx)
        return key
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


def acquire_online_credentials() -> tuple[int, str, str]:
    """Return (key_index, api_key, base_url) for online mode. Caller must release_online_credentials."""
    pool = key_pool()
    base = online_base_url()
    if pool is None or not base:
        configure_h3_mode("online")
        pool = key_pool()
        base = online_base_url()
    if pool is None or not base:
        raise ValueError("online H3 mode requires H3_ONLINE_BASE_URL and H3_ONLINE_API_KEYS")
    idx, key = pool.acquire()
    return idx, key, base


def release_online_credentials(key_index: int | None) -> None:
    pool = key_pool()
    if pool is not None:
        pool.release(key_index)


def req(key: str, path: str, method: str = "GET", body=None, timeout: int = 120,
        *, base: str | None = None, key_index: int | None = None,
        max_transport_retries: int | None = None, count_submit: bool = False):
    """HTTP helper with transport/rate-limit retries that do NOT consume MAX_ATTEMPTS.

    Retries HTTP 429 / 502 / 503 / 504 and network timeouts with exponential backoff +
    jitter (honors Retry-After). Online multi-key: 429 cools down that key_index.
    """
    headers = {"X-API-Key": key}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        # Never serialize secrets into accidental debug dumps of body elsewhere.
        data = json.dumps(body, ensure_ascii=False).encode()
    root = (base or base_url()).rstrip("/")
    connection_failures = (TimeoutError, ConnectionError)
    limit = transport_max_retries() if max_transport_retries is None else max(0, int(max_transport_retries))
    transport_retries = 0
    last_exc: BaseException | None = None
    if count_submit:
        usage_stats().record_submit()
    for attempt in range(limit + 1):
        request = urllib.request.Request(root + path, headers=headers, data=data, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as res:
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                if key_index is not None:
                    # Redacted only — callers may persist key_index on the task.
                    pass
                return res.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            retryable = exc.code in {429, 502, 503, 504} or (500 <= exc.code < 600)
            if not retryable:
                # Leave the body intact for callers / tests (e.g. HTTP 400).
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            try:
                err_body = exc.read()
            except Exception:
                err_body = b""
            if not isinstance(err_body, (bytes, bytearray)):
                err_body = b""
            err_text = err_body.decode("utf-8", "replace")
            setattr(exc, "_replica_body", err_text)
            try:
                exc.fp = io.BytesIO(err_body)
            except Exception:
                pass
            # Local capacity pressure is handled by the submit loop (30s waits) — do not
            # burn transport retries or hide QUEUE_FULL from the outer handler.
            if exc.code == 429 and "QUEUE_FULL" in err_text:
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            retry_after = _retry_after_seconds(exc, fallback=_transport_backoff_delay(attempt))
            if exc.code == 429:
                pool = key_pool()
                if pool is not None and key_index is not None:
                    pool.mark_rate_limited(key_index, ttl_sec=min(60.0, float(retry_after)))
            if attempt >= limit:
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            transport_retries += 1
            # Cooldown above makes the next acquire prefer other healthy keys.
            time.sleep(_transport_backoff_delay(attempt, retry_after=retry_after))
            continue
        except urllib.error.URLError as exc:
            last_exc = exc
            if not isinstance(exc.reason, connection_failures):
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            if base:
                endpoint_pool().mark_unhealthy(base)
            if attempt >= limit:
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            transport_retries += 1
            time.sleep(_transport_backoff_delay(attempt))
        except connection_failures as exc:
            last_exc = exc
            if base:
                endpoint_pool().mark_unhealthy(base)
            if attempt >= limit:
                if transport_retries:
                    usage_stats().record_transport_retry(transport_retries)
                raise
            transport_retries += 1
            time.sleep(_transport_backoff_delay(attempt))
    if last_exc:
        raise last_exc
    raise RuntimeError("H3 request failed without an exception")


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


def active_task_guard(tasks_dir: Path, taskf: Path | None = None, *,
                      max_active: int | None = None) -> Path | None:
    """Return a blocking peer task when active count would exceed max_active (default 1)."""
    if max_active is None:
        max_active = getattr(_h3_active_limit, "value", None)
    limit = 1 if max_active is None else max(1, int(max_active))
    inactive = SUCCESS_STATES | FAILURE_STATES | {"DOWNLOADED", "ASR_SCREENED", "NEEDS_ACCEPTANCE"}
    subclip_tasks = (tasks_dir.parent / "shots/candidates").glob("*/subclips/part-*/*/take-*/take.task.json")
    active: list[Path] = []
    for other in chain(tasks_dir.glob("*.task.json"), subclip_tasks):
        if other == taskf:
            continue
        state = read_strict_json(other)
        status = str(state.get("state", "")).upper()
        if status in {"SUBMITTING", "UNCERTAIN_SUBMIT"} or (state.get("task_id") and status not in inactive):
            active.append(other)
    if len(active) >= limit:
        return active[0]
    return None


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


def _direction_revision_path(film: Path, row: dict, revision: str) -> Path:
    original = _direction_path(film, row)
    return original.with_name(f"{original.stem}-revision-{revision}.json")


def _write_direction_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        write_json(pending, record)
        try:
            path.hardlink_to(pending)
        except FileExistsError:
            pass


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
            _write_direction_record(path, {"provider": used, "raw": raw})
            _english_directions(film, row)
            return
        prompt += " Correct the result and return only the English visual directions field."
    raise ShotStopped(f"{row['id']}: could not prepare English H3 directions")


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


def _prompt_spoken(film: Path, row: dict) -> str:
    """Compiled spoken line with polyphone/safety rewrite for H3 dialogue tags."""
    try:
        from .spoken_normalize import planned_spoken
    except ImportError:
        from spoken_normalize import planned_spoken
    return planned_spoken(row, film=film)


def _beat_prompt(film: Path, row: dict, image_count: int, *, version: int, subclip: bool = False,
                 legacy_back_noun: bool = False, generic_carry: bool = False) -> str:
    spoken = _prompt_spoken(film, row)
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
    is_backpack = not generic_carry and not subclip and version >= BEAT_PROMPT_VERSION and beats.product_is_backpack(film=film)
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
        elif version >= BEAT_PROMPT_VERSION and not generic_carry:
            lines.append(beats.carry_direction(row, film=film, is_backpack=is_backpack,
                                               legacy_back_noun=legacy_back_noun))
    if generic_carry:
        lines.append(_kit_carry_direction(film, row))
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
    if version == BEAT_OPENING_HOLD_VERSION and generic_carry:
        lines.append("Begin in <Picture 1>'s exact pose with the product fully inside the frame and its full outline "
                     "and structure visible. Maintain the opening pose without staging a separate entrance.")
    elif version == BEAT_OPENING_HOLD_VERSION:
        lines.append("Begin already in <Picture 1>'s pose, with the product held up and fully inside the frame and "
                     f"its full outline and {structure} visible. Keep that pose. Do not start with the product on a surface, "
                     "cropped by the frame, or outside it, and do not play a lift into view.")
    lines.append("Keep the frame clean and unlettered throughout. No on-screen text, subtitles, watermarks or price tags.")
    if spoken:
        lines.extend(_beat_dialogue_directions(row, version=version))
        lines.append(f"(S1) <d>{spoken}</d>")
    lines.extend(["overall_soundscape", _beat_soundscape(spoken), "non_diegetic_music", "None."])
    return _require_english_outside_dialogue("\n".join(lines))


def _i2v_subclip_prompt(film: Path, row: dict, *, version: int, legacy_completion: bool = False,
                        whole_shot: bool = False, generic_carry: bool = False) -> str:
    spoken = _prompt_spoken(film, row)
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
    if generic_carry:
        description.append(_kit_carry_direction(film, row))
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
    return _require_english_outside_dialogue("\n\n".join([
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
        " ".join(description),
        f"overall_soundscape: {_beat_soundscape(spoken)}",
        "non_diegetic_music: None.",
    ]))


def _beat_retry_version(row: dict, candidates: list[dict], prompt_sha256: str, *,
                        version: int = BEAT_PROMPT_VERSION, alternate_prompt_sha256: str | None = None,
                        historical_hashes: frozenset[str] = frozenset()) -> int:
    if "beat" not in row or version not in (
        BEAT_PROMPT_VERSION, BEAT_RETRY_VERSION, BEAT_OPENING_VERSION, BEAT_SYLLABLE_VERSION,
    ):
        return version
    spoken = compile_shot_text(row.get("spoken") or "")["spoken"]
    single_syllable = row.get("sec", 1) < 1 and re.fullmatch(CJK, spoken)
    if version == BEAT_SYLLABLE_VERSION and not single_syllable:
        return version
    matching_takes = [item for item in candidates if item.get("task_id") and item.get("video_sha256")
                      and ((item.get("speech_prompt_sha256") or item.get("prompt_sha256"))
                           in ({prompt_sha256} | historical_hashes)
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


def _kit_carry_direction(film: Path, row: dict) -> str:
    lock = film / "qa/SIZE-LOCK.json"
    return beats.kit_carry_direction(row, read_strict_json(lock) if lock.is_file() else {})


def _require_english_outside_dialogue(prompt: str) -> str:
    """Fail closed when Chinese leaks into silent H3 directions (outside <d>…</d>)."""
    leaked = non_dialogue_cjk(prompt)
    if leaked:
        sample = "、".join(leaked[:6])
        raise ValueError(f"H3 prompt has Chinese outside <d>...</d> dialogue tags: {sample}")
    return prompt


def shot_prompt(film: Path, row: dict, mode: str, image_count: int, *, beat_version: int | None = None,
                legacy_back_noun: bool = False, generic_carry: bool = False) -> str:
    if mode == "beat":
        if beat_version is None:
            if not CJK_TEXT.search(_beat_direction_source(row)) or _direction_path(film, row).is_file():
                beat_version = BEAT_PROMPT_VERSION
        if beat_version in BEAT_PROMPT_VERSIONS:
            return _beat_prompt(film, row, image_count, version=beat_version,
                                legacy_back_noun=legacy_back_noun, generic_carry=generic_carry)
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    if mode == "beat":
        spoken = _prompt_spoken(film, row)
        refs = ", ".join(f"<Picture {i}>" for i in range(2, image_count + 1))
        directions = _beat_direction_source(row)
        if CJK_TEXT.search(directions):
            directions = "Follow the locked opening frame and beat action."
        lines = [
            "<Picture 1> is the opening frame and determines the presenter, clothing, setting and product proportions. "
            "Keep its exact setting throughout the shot. Apply visual directions to framing and action.",
            f"{refs} are visual-only product references." if refs else "Keep the product shown in the opening frame.",
            f"Use {row['beat']['shot_size']} shot size on the main subject.",
            f"Visual directions only: {directions}",
            "Use one continuous shot. No on-screen text, subtitles, watermarks or price tags.",
        ]
        if generic_carry:
            lines.append(beats.kit_carry_direction(row, size))
        elif beat_version is None:
            lines.append(beats.carry_direction(row, film=film, legacy_back_noun=legacy_back_noun))
        if motion_config(film).get("beat_motion_guide"):
            lines.append("<Video 1> is blurred, silent motion guidance. Use only its general pace. "
                         "Obey the opening image and visual directions for all composition and details.")
        hook = row["beat"].get("visual_hook_type")
        if isinstance(hook, str) and hook.strip() and not CJK_TEXT.search(hook):
            lines.append(f"Opening visual hook: {hook}.")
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
        return _require_english_outside_dialogue("\n".join(lines))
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
            english = beats._english_kit_spec(value)
            if english:
                size_bits.append(english)
    lines.extend([
        f"{pictures} define the target product's visual identity only.",
        # ASCII-escape traits so Mandarin casting notes never become speakable silent direction.
        f"Presenter traits: {json.dumps(_load_person_traits(film), ensure_ascii=True)}.",
        "Product size and proportions: "
        + ("; ".join(size_bits) if size_bits else "match the locked still and clean product references."),
    ])
    conflict = bool((row.get("product_conflict_note") or "").strip())
    if conflict and not adaptations:
        raise ValueError(f"{row['id']}: unresolved product_conflict")
    job = "" if conflict else (row.get("job") or "")
    spoken = _prompt_spoken(film, row)
    silent_directive = "No dialogue, no voice, no speech; ambient sound only."
    if not spoken:
        job = re.sub(re.escape(silent_directive), "", job, flags=re.IGNORECASE)
        job = re.sub(r"\bNo (?:dialogue|voice|speech)(?: at all)?[.!]?", "", job, flags=re.IGNORECASE).strip()
    # Motion/first-frame silent direction must stay English; keep Chinese jobs out of the speakable prompt.
    if job and CJK_TEXT.search(job):
        job = ""
    if mode == "motion":
        lines.append("Action: Follow <Video 1> except for the declared replacements below." if adaptations
                     else "Action: Follow <Video 1>.")
        if job:
            lines.append(f"Product-specific content focus: {job}")
        speed = row.get("ref_speed", 1)
        for item in adaptations:
            replacement = item["replacement_action"]
            source_action = item["source_action"]
            if CJK_TEXT.search(str(replacement)) or (not conflict and CJK_TEXT.search(str(source_action))):
                continue
            start, end = item["t0"] / speed, item["t1"] / speed
            contrast = "" if conflict else f" instead of {source_action}"
            lines.append(f"From {start:g}–{end:g} s follow <Video 1>'s timing and camera but perform: "
                         f"{replacement}{contrast}.")
    else:
        if job:
            lines.append(f"Action: {job}")
        for item in adaptations:
            replacement = item["replacement_action"]
            if CJK_TEXT.search(str(replacement)):
                continue
            scale = row["sec"] / (row["t1"] - row["t0"])
            lines.append(f"From {item['t0'] * scale:g}–{item['t1'] * scale:g} s perform: {replacement}.")
    if generic_carry:
        lines.append(beats.kit_carry_direction(row, size))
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
    return _require_english_outside_dialogue("\n".join(lines))


VISUAL_RETRY_CATEGORIES = {
    "beat_action", "beat_intent", "beat_duration", "gross_framing", "framing", "size_out_of_tolerance", "worn_rule",
    "identity", "person", "captions", "product_not_visible", "action_match", "carry_pose", "shot_size",
    "hook_composition", "impossible_contact", "low_motion_loop", "structure_hallucination",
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


def _lint_with_corrections(prompt: str, corrections: list[str] | None,
                           options: dict) -> tuple[dict, list[str] | None]:
    if not corrections:
        return lint_prompt(prompt, **options), corrections
    base_prompt = prompt.removesuffix(_corrected_prompt("", corrections))
    lint = lint_prompt(base_prompt, **options)
    if not lint["ok"]:
        return lint, corrections
    corrected_lint = lint_prompt(prompt, **options)
    if corrected_lint["ok"]:
        return corrected_lint, corrections
    remaining = corrections[:-1]
    if remaining:
        lint = lint_prompt(_corrected_prompt(base_prompt, remaining), **options)
    return lint, remaining or None


def _fit_prompt_dialogue_to_sayable(prompt: str, shot_sec: float) -> str | None:
    """Trim trailing <d> dialogue clauses so fast estimate fits sayable; None if unchanged/unfittable."""
    try:
        from .script_lint import DIALOGUE_RE, fit_spoken_to_sayable
    except ImportError:
        from script_lint import DIALOGUE_RE, fit_spoken_to_sayable  # type: ignore
    matches = list(DIALOGUE_RE.finditer(prompt or ""))
    if not matches or shot_sec is None:
        return None
    # Fit the last dialogue segment (usually the overcrowded subclip clause).
    last = matches[-1]
    original = last.group(1)
    fitted = fit_spoken_to_sayable(original, float(shot_sec))
    if fitted is None or fitted == original.strip():
        return None
    return prompt[: last.start(1)] + fitted + prompt[last.end(1) :]


def _lint_prompt_with_sayable_fit(prompt: str, corrections: list[str] | None,
                                  options: dict) -> tuple[dict, list[str] | None, str]:
    """Lint; on sayable overflow try one auto-trim of trailing dialogue before failing."""
    lint, remaining = _lint_with_corrections(prompt, corrections, options)
    if lint["ok"]:
        return lint, remaining, prompt
    sayable_errs = [e for e in (lint.get("errors") or []) if "sayable" in e or "clipped final syllable" in e]
    other_errs = [e for e in (lint.get("errors") or []) if e not in sayable_errs]
    if not sayable_errs or other_errs:
        return lint, remaining, prompt
    shot_sec = options.get("shot_sec")
    if shot_sec is None:
        return lint, remaining, prompt
    fitted_prompt = _fit_prompt_dialogue_to_sayable(prompt, float(shot_sec))
    if not fitted_prompt or fitted_prompt == prompt:
        return lint, remaining, prompt
    fitted_lint, fitted_remaining = _lint_with_corrections(fitted_prompt, remaining, options)
    if fitted_lint["ok"]:
        warnings = list(fitted_lint.get("warnings") or [])
        warnings.append(f"{options.get('shot_id')}: auto-trimmed dialogue to fit sayable budget")
        fitted_lint = {**fitted_lint, "warnings": warnings}
        return fitted_lint, fitted_remaining, fitted_prompt
    return lint, remaining, prompt


def _direction_revision_record(meta: dict, prior_prompt: str, error: str) -> dict:
    return {"direction_sha256": meta.get("direction_sha256"),
            "prior_prompt_sha256": hashlib.sha256(prior_prompt.encode()).hexdigest(),
            "sentence": _corrected_prompt("", [error]).lstrip("\n")}


def _receipt_voice_candidates(film: Path, state: dict) -> list[Path]:
    """Paths that may still hold the bootstrap submission-time timbre bytes."""
    sha = state.get("voice_sha256")
    shot = state.get("shot") or "S01"
    refs: list[Path] = []
    ref = state.get("voice_ref")
    if isinstance(ref, str) and ref:
        refs.extend([Path(ref), film / ref])
    if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha):
        refs.append(voice_lock_dir(film) / f"{shot}-submission-{sha[:12]}.wav")
    lock_dir = voice_lock_dir(film)
    if lock_dir.is_dir():
        refs.extend(sorted(lock_dir.glob("*.wav")))
    autorun = film / "qa/AUTORUN.json"
    if autorun.is_file():
        try:
            bank = ((read_strict_json(autorun).get("presenter_bootstrap") or {}).get("master_voice_bank"))
        except (OSError, ValueError, KeyError, TypeError):
            bank = None
        if bank:
            root = Path(bank)
            refs.append(root / "S01-voice.wav")
            if root.is_dir():
                refs.extend(sorted(root.glob("*.wav")))
    env_bank = os.environ.get("REPLICA_MASTER_VOICE_BANK", "").strip()
    if env_bank:
        root = Path(env_bank).expanduser()
        refs.append(root / "S01-voice.wav")
        if root.is_dir():
            refs.extend(sorted(root.glob("*.wav")))
    try:
        from .presenter_bootstrap import resolve_master_voice_bank
    except ImportError:
        from presenter_bootstrap import resolve_master_voice_bank
    try:
        resolved_bank = resolve_master_voice_bank()
    except (OSError, ValueError, TypeError):
        resolved_bank = None
    if resolved_bank is not None:
        refs.append(Path(resolved_bank) / "S01-voice.wav")
        if Path(resolved_bank).is_dir():
            refs.extend(sorted(Path(resolved_bank).glob("*.wav")))
    # Night-batch layouts keep a sibling e2e master bank next to film folders.
    for sibling in (film.parent / "e2e-master-voice-bank", film.parent.parent / "e2e-master-voice-bank"):
        if sibling.is_dir():
            refs.append(sibling / "S01-voice.wav")
            refs.extend(sorted(sibling.glob("*.wav")))
    # Preserve order while dropping duplicates.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in refs:
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _resolve_receipt_voice_wav(film: Path, state: dict) -> Path | None:
    """Locate immutable submission timbre bytes for a bootstrap receipt."""
    sha = state.get("voice_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        return None
    for path in _receipt_voice_candidates(film, state):
        try:
            if path.is_file() and file_sha256(path) == sha:
                return path
        except OSError:
            continue
    return None


def _preserve_bootstrap_submission_voice(film: Path, shot: str, state: dict) -> dict:
    """Freeze submission timbre before ensure_voice_lock overwrites the film bank path."""
    sha = state.get("voice_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        return state
    src = _resolve_receipt_voice_wav(film, state)
    if src is None:
        return state
    dest_dir = voice_lock_dir(film)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{shot}-submission-{sha[:12]}.wav"
    if not dest.is_file() or file_sha256(dest) != sha:
        shutil.copy2(src, dest)
    new_ref = str(dest)
    if state.get("voice_ref") == new_ref and isinstance(state.get("beat_input_binding"), dict):
        return state
    updated = {**state, "voice_ref": new_ref}
    binding = updated.get("beat_input_binding")
    if isinstance(binding, dict) and binding.get("input_mode") == "voice_bank":
        row = shot_row(film, shot)
        updated["beat_input_binding"] = {
            **binding,
            "sha256": subclip_plan.digest({
                "spoken": row.get("spoken"),
                "reference": updated.get("speech_reference"),
                "i2v": updated.get("speech_i2v"),
                "voice_ref": new_ref,
                "voice_sha256": sha,
                "source": None,
            }),
        }
    return updated


def _generation_inputs(film: Path, row: dict, *, beat_version: int = BEAT_PROMPT_VERSION,
                       provider: str | None = "auto",
                       legacy_back_noun: bool = False, new_request: bool = False,
                       generic_carry: bool | None = None,
                       speech_reference: dict | None = None,
                       speech_i2v: dict | None = None, replay_binding: bool = False,
                       retry_corrections: list[str] | None = None,
                       direction_revision: str | None = None,
                       mixed_visual_retry: bool = False, unverified_voice: bool = False,
                       submission_voice: Path | None = None) -> tuple[str, list[Path], Path | None, dict]:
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
    if generic_carry is None:
        generic_carry = new_request
    if speech_i2v is not None:
        prompt = _i2v_subclip_prompt(film, row, version=beat_version, whole_shot=True, generic_carry=generic_carry)
    else:
        prompt = shot_prompt(film, row, mode, len(images), beat_version=beat_version,
                             legacy_back_noun=legacy_back_noun, generic_carry=generic_carry)
    options = {"verify_bank": False} if mode == "beat" and (new_request or unverified_voice) and (
        speech_i2v is None and beat_version != BEAT_SYLLABLE_NOVOICE_VERSION) else {}
    role, bootstrap, voice = voice_requirements(film, sid, strict=speech_i2v is not None, **options)
    bank = voice
    if speech_i2v is not None:
        if not role:
            raise ValueError(f"{sid}: whole-shot speech i2v needs a speaking role")
        voice = None
    seeded_bootstrap = False
    if sid == bootstrap and voice is not None:
        meta_path = film / "qa/VOICE-LOCK.json"
        meta = read_strict_json(meta_path) if meta_path.is_file() else {}
        entry = (meta.get("roles") or {}).get(role) or meta
        seeded_bootstrap = bool(
            isinstance(entry, dict)
            and (entry.get("seeded_master") or entry.get("master") or meta.get("seeded_master"))
        )
    # Replay of an already-submitted bootstrap receipt must keep the submission-time timbre
    # even after ensure_voice_lock replaces the film bank with audio extracted from this take.
    if submission_voice is not None and sid == bootstrap and not new_request:
        voice = submission_voice
        seeded_bootstrap = True
    # Bootstrap normally has no bank yet; a seeded master/template bank may stay as timbre lock.
    # Only clear voice on *new* bootstrap requests once the seeded master is gone — never while
    # replaying a receipt that already recorded submission voice inputs.
    elif unverified_voice or (sid == bootstrap and not seeded_bootstrap and new_request) or (
            mode == "beat" and beat_version == BEAT_SYLLABLE_NOVOICE_VERSION):
        voice = None
    elif sid == bootstrap and not seeded_bootstrap and not new_request and submission_voice is None:
        # Replay without a recoverable receipt voice: do not invent the extracted bank as input.
        voice = None
    if (mode == "beat" and role and voice is not None
            and compile_shot_text(row.get("spoken") or "")["spoken"]):
        if speech_reference is not None:
            voice = bound_speech_reference(film, role, bootstrap, voice, speech_reference)
        elif new_request and seeded_bootstrap:
            # Whole seeded master/template bank is the timbre lock; do not crop or mark unverified.
            speech_reference = None
        elif new_request:
            voice, speech_reference = crop_speech_reference(film, role, bootstrap, voice, row["spoken"])
            if voice is None and speech_reference is None:
                unverified_voice = True
            if voice == bank and speech_reference is not None and speech_reference["sample_range"] is None:
                speech_reference = None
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
    if unverified_voice:
        inputs["unverified_voice"] = True
    if generic_carry:
        inputs["generic_carry"] = True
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
            wav_sha = file_sha256(bank)
            source = {"shot": bootstrap, "video_sha256": voice_bank_source_sha(film, role, bootstrap, wav_sha),
                      "wav_sha256": wav_sha}
        inputs["beat_input_binding"] = {
            "version": BEAT_INPUT_BINDING_VERSION, "input_mode": input_mode,
            "prompt_version": beat_version,
            "sha256": subclip_plan.digest({
                "spoken": row.get("spoken"), "reference": speech_reference, "i2v": speech_i2v,
                "voice_ref": inputs["voice_ref"], "voice_sha256": inputs["voice_sha256"], "source": source,
            }),
        }
    if direction_revision is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", direction_revision):
            raise ValueError(f"{sid}: invalid English direction revision")
        if not retry_corrections:
            raise ValueError(f"{sid}: English direction revision has no correction")
        revision = read_strict_json(_direction_revision_path(film, row, direction_revision))
        prior = _corrected_prompt(prompt, retry_corrections[:-1]) if len(retry_corrections) > 1 else prompt
        expected = _direction_revision_record(inputs, prior, retry_corrections[-1])
        if revision != expected or subclip_plan.digest(expected) != direction_revision:
            raise ValueError(f"{sid}: English direction revision changed")
        inputs["direction_revision"] = direction_revision
    if mixed_visual_retry:
        inputs["mixed_visual_retry"] = True
    if mixed_visual_retry or direction_revision is not None:
        inputs["speech_prompt_sha256"] = inputs["prompt_sha256"]
    if retry_corrections is not None:
        prompt, inputs = _with_corrections(prompt, inputs, retry_corrections)
    return prompt, images, voice, inputs


def _alternate_audio_prompt_sha(film: Path, row: dict, version: int, meta: dict) -> str | None:
    if "speech_reference" not in meta:
        return None
    # Adding or dropping the audio tag changes the digest without replenishing retry slots.
    no_sample = {**meta["speech_reference"], "sample_range": None} if meta["voice_ref"] else None
    return _generation_inputs(film, row, beat_version=version, provider=None,
                              speech_reference=no_sample, generic_carry=meta.get("generic_carry", False),
                              retry_corrections=meta.get("retry_corrections"))[3]["prompt_sha256"]


def _historical_prompt_hashes(film: Path, row: dict, version: int, meta: dict) -> frozenset[str]:
    """Keep prior prompt wording in the same retry budget as the kit-based wording."""
    if not meta.get("generic_carry"):
        return frozenset()
    _, _, _, prior = _generation_inputs(
        film, row, beat_version=version, provider=None, speech_reference=meta.get("speech_reference"),
        speech_i2v=meta.get("speech_i2v"), retry_corrections=meta.get("retry_corrections"),
        mixed_visual_retry=bool(meta.get("speech_prompt_sha256")),
        unverified_voice=meta.get("unverified_voice", False),
    )
    return frozenset({prior["prompt_sha256"], prior.get("speech_prompt_sha256"),
                      _alternate_audio_prompt_sha(film, row, version, prior)} - {None})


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
    report: dict = {"shots": {}}
    _merge_failure_shot(path, report, shot, stop.attempts)
    repeated = isinstance(stop, RepeatedSpeechFailure)
    if repeated:
        with _failures_ledger_lock(path):
            fresh = read_strict_json(path) if path.is_file() else {"shots": {}}
            fresh["repeated_speech_shot"] = shot
            write_json(path, fresh)
            report.clear()
            report.update(fresh)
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
        hashes.update(_historical_prompt_hashes(film, row, version, meta))
        failed = next((index for index in range(first, len(items)) if items[index].get("issues")
                       and (items[index].get("speech_prompt_sha256") or items[index].get("prompt_sha256")) in hashes
                       and items[index].get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]), None)
        return (version, prompt, meta), failed

    def low_coverage_only(attempt):
        return (set(attempt["failure_categories"]) - VISUAL_RETRY_CATEGORIES == {"asr_meaning"}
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
                replay_binding=True, generic_carry=_saved_generic_carry(task),
                retry_corrections=task.get("retry_corrections"),
                direction_revision=task.get("direction_revision"),
                unverified_voice=task.get("unverified_voice", False))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (task.get("task_id") != item["task_id"] or task.get("prompt_sha256") != item["prompt_sha256"]
                or any(task.get(key) != old_meta[key] for key in ("prompt_sha256", "image_sha256", "voice_sha256"))):
            continue
        error = task.get("acceptance_error") or "\n".join(item.get("issues", []))
        if error:
            if meta.get("generic_carry") and not old_meta.get("generic_carry"):
                old_prompt, _, _, old_meta = _generation_inputs(
                    film, row, beat_version=saved_version, provider=None, generic_carry=True,
                    speech_reference=task.get("speech_reference"), replay_binding=True,
                    retry_corrections=task.get("retry_corrections"),
                    unverified_voice=task.get("unverified_voice", False))
            try:
                from . import runtime_opts
            except ImportError:
                import runtime_opts  # type: ignore
            cats = set(item.get("failure_categories") or task.get("failure_categories") or [])
            prior_corrections = list(old_meta.get("retry_corrections") or [])
            is_bag = subclip_plan.product_structure_profile(film=film, row=row).get("kind") in {
                "dual_backpack", "single_shoulder"}
            # After the first soft micro-action miss, degrade to a stable single-step showcase.
            if runtime_opts.only_soft_action_failures(cats) and not prior_corrections:
                if is_bag and runtime_opts.dark_cavity_visual_failure(cats, task.get("visual_issues"), error):
                    error = runtime_opts.with_dark_cavity_lighting_tip(error)
                    log(row["id"], "DARK_CAVITY_RETRY", runtime_opts.DARK_CAVITY_LIGHTING_TIP[:120])
                elif not is_bag and runtime_opts.generic_dark_read(error):
                    error = runtime_opts.with_generic_subject_lighting_tip(error)
                    log(row["id"], "GENERIC_LIGHTING_RETRY", runtime_opts.GENERIC_SUBJECT_LIGHTING_TIP[:120])
                else:
                    simplified = runtime_opts.simplify_action_job(row.get("job") or error)
                    error = (
                        f"Simplify to one stable showcase action (no multi-step milestones): {simplified}"
                    )
                    log(row["id"], "ACTION_DEGRADE", error[:120])
            elif is_bag and runtime_opts.dark_cavity_evidence(error):
                error = runtime_opts.with_dark_cavity_lighting_tip(error)
            elif (not is_bag and runtime_opts.generic_dark_read(error)
                    and runtime_opts.GENERIC_SUBJECT_LIGHTING_TIP not in error):
                error = runtime_opts.with_generic_subject_lighting_tip(error)
            revised, renewed = _with_corrections(old_prompt, old_meta, [error])
            renewed["retry_corrections"] = [*prior_corrections, error]
            if "beat" in row:
                revision = _direction_revision_record(old_meta, old_prompt, error)
                revision_id = subclip_plan.digest(revision)
                revision_path = _direction_revision_path(film, row, revision_id)
                if not revision_path.is_file():
                    _write_direction_record(revision_path, revision)
                renewed["direction_revision"] = revision_id
                base = old_prompt
                if old_meta.get("retry_corrections"):
                    base = base.removesuffix(_corrected_prompt("", old_meta["retry_corrections"]))
                renewed["speech_prompt_sha256"] = hashlib.sha256(base.encode()).hexdigest()
            return saved_version, revised, renewed
    return version, prompt, meta


def _mixed_visual_correction(film: Path, items: list[dict], base_seed: int | None,
                             submission: tuple[int, str, dict]) -> tuple[int, str, dict]:
    version, prompt, meta = submission
    if not items or meta["generation_mode"]["mode"] != "beat":
        return submission
    item = items[-1]
    categories = set(item.get("failure_categories", []))
    if (not item.get("task") or not categories.intersection({"asr_meaning", "audio"})
            or not categories.intersection(VISUAL_RETRY_CATEGORIES)
            or (base_seed is not None and _attempt_base_seed(item) != base_seed)
            or item.get("frame_sha256") != meta["frame_sha256"]
            or item.get("h3_size", IMPLICIT_TASK_H3_SIZE) != meta["h3_size"]):
        return submission
    task = read_strict_json(film / item["task"])
    issues = task.get("visual_issues")
    if (not issues or task.get("acceptance") != "FAIL" or task.get("task_id") != item.get("task_id")
            or task.get("prompt_sha256") != item.get("prompt_sha256")):
        return submission
    correction = "VLM video review failed: " + ", ".join(issues)
    prompt, meta = _with_corrections(prompt, {**meta, "mixed_visual_retry": True,
                                            "speech_prompt_sha256": meta["prompt_sha256"]}, [correction])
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
            return _mixed_visual_correction(film, items, base_seed, (version, prompt, meta))
        if version == BEAT_PROMPT_VERSION:
            short_retry = _short_speech_retry(film, row, items, provider, meta["voice_sha256"] or "")
            if short_retry is not None:
                return _mixed_visual_correction(film, items, base_seed, short_retry)
        ladder_items = [item for item in items if not _visual_only_failure(item)] if base_seed is not None else items
        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
        retry = _beat_retry_version(row, ladder_items, meta["prompt_sha256"], version=version,
                                    alternate_prompt_sha256=alternate_sha,
                                    historical_hashes=_historical_prompt_hashes(film, row, version, meta))
        if retry != version:
            version = retry
            continue
        mixed = _mixed_visual_correction(film, items, base_seed, (version, prompt, meta))
        if base_seed is None or mixed[2].get("mixed_visual_retry"):
            return mixed
        version, prompt, meta = _visual_retry_prompt(film, row, items, base_seed, version, prompt, meta)
        if "retry_corrections" not in meta:
            return version, prompt, meta
        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
        retry = _beat_retry_version(row, ladder_items, meta["prompt_sha256"], version=version,
                                    alternate_prompt_sha256=alternate_sha,
                                    historical_hashes=_historical_prompt_hashes(film, row, version, meta))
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
    """Atomic task.json write (temp → integrity → os.replace)."""
    try:
        artifact_io.atomic_write_json(path, state)
    except Exception:
        # Fall back to legacy write_json if adjacent .tmp publish fails on exotic FS.
        write_json(path, state)


def _saved_generic_carry(state: dict) -> bool:
    if "generic_carry" in state and state["generic_carry"] is not True:
        raise ValueError("Invalid generic_carry binding")
    return "generic_carry" in state


def _validate_task_inputs(film: Path, shot: str, state: dict, *, candidate: bool = False,
                          provider: str | None = None) -> dict:
    row = shot_row(film, shot)
    generic_carry = _saved_generic_carry(state)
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
    submission_voice = _resolve_receipt_voice_wav(film, state)
    meta = _generation_inputs(film, row, beat_version=version, provider=provider,
                              speech_reference=speech_reference, speech_i2v=speech_i2v,
                              replay_binding=bound, generic_carry=generic_carry, retry_corrections=state.get("retry_corrections"),
                              direction_revision=state.get("direction_revision"),
                              mixed_visual_retry=state.get("mixed_visual_retry", False),
                              unverified_voice=state.get("unverified_voice", False),
                              submission_voice=submission_voice)[3]
    # Receipt may still point at the film bank path that extract later overwrote; once we
    # relocate to an immutable submission copy, keep comparing against that relocated ref.
    if submission_voice is not None and state.get("voice_sha256") == file_sha256(submission_voice):
        if state.get("voice_ref") != str(submission_voice):
            meta = {
                **meta,
                "voice_ref": state.get("voice_ref"),
                "voice_sha256": state.get("voice_sha256"),
            }
            if isinstance(state.get("beat_input_binding"), dict):
                meta["beat_input_binding"] = state["beat_input_binding"]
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
    if (not generic_carry and not bound and not candidate and state.get("acceptance") == "PASS" and not duration_changed
            and meta["generation_mode"]["mode"] == "beat" and changed == {"prompt_sha256"}):
        legacy_meta = _generation_inputs(film, row, beat_version=version, provider=provider, legacy_back_noun=True,
                                         speech_reference=speech_reference)[3]
        if legacy_meta["prompt_sha256"] == state.get("prompt_sha256"):
            changed.discard("prompt_sha256")
    if changed or duration_changed:
        message = f"{shot}: generation inputs changed since submission; archive before reroll"
        # VO-repair / beat replan often shifts audio_source_sec; treat like a prompt
        # change so generate archives and rerolls instead of aborting the film.
        if duration_changed:
            raise BeatPromptOrFrameChanged(message)
        if meta["generation_mode"]["mode"] == "beat":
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
        # Soft / best-effort keeps may drift from ACTION_DEGRADE prompt text; sha + PASS is enough.
        soft_keep = bool(
            task.get("soft_action_accepted")
            or task.get("silent_voice_strip")
            or task.get("audio_source") == "h3_best_effort"
            or meaning.get("silent_voice_strip")
            or (_visual_lock(film).get("shots") or {}).get(sid, {}).get("soft_action_accepted")
        )
        if not soft_keep:
            _validate_task_inputs(film, sid, task)
        elif task.get("sha256") != file_sha256(video):
            raise ValueError("missing or stale acceptance; run accept-shot")
        if (task.get("state") != "DOWNLOADED" or task.get("acceptance") != "PASS"
                or task.get("technical_decode") != "PASS" or task.get("sha256") != file_sha256(video)
                or task.get("role") != role or task.get("acceptance_asr_sha256") != meaning["asr_sha256"]):
            raise ValueError("missing or stale acceptance; run accept-shot")
        needs_voice_ref = sid != bootstrap and task.get("generation_version") != BEAT_SYLLABLE_NOVOICE_VERSION
        no_sample = "speech_reference" in task and task["speech_reference"]["sample_range"] is None
        # Only non-bootstrap shots may recurse into the bootstrap acceptance check.
        if (role and sid != bootstrap and (no_sample or task.get("unverified_voice"))
                and accepted_shot_errors(film, shot_row(film, bootstrap))):
            raise ValueError(f"{bootstrap}: accept {role} bootstrap shot first")
        if role and (bank is None or (
                needs_voice_ref and not task.get("voice_ref") and not (no_sample or task.get("speech_i2v") or task.get("unverified_voice")))):
            raise ValueError(f"{role} voice lock missing or shot did not use its voice bank")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{sid}: {exc}")
    return errors


def _duration_matches(video: Path, actual: float, planned: float) -> bool:
    if not math.isfinite(actual) or actual <= 0:
        return False
    if abs(actual - planned) <= 0.5 or beats.stage6_trimable(planned, actual, slack=0.5):
        return True
    return _at_h3_grid(video, actual, planned)


def _try_accept_duration_grid_take(film: Path, shot: str, *, provider: str) -> bool:
    """Re-accept a duration-only FAIL when the take now matches H3-grid / trim slack."""
    video = film / "shots" / f"{shot}.mp4"
    task_path = film / "tasks" / f"{shot}.task.json"
    if not video.is_file() or not task_path.is_file():
        # Fall back to latest duration-failed candidate.
        try:
            items = list(load_candidates(film).get("shots", {}).get(shot, {}).get("items") or [])
        except (OSError, ValueError, KeyError, TypeError):
            items = []
        pick = None
        for item in reversed(items):
            cats = set(item.get("failure_categories") or [])
            if cats != {"duration"} or not item.get("video"):
                continue
            cand = film / item["video"]
            if cand.is_file():
                pick = (cand, film / item["task"] if item.get("task") else None)
                break
        if pick is None:
            return False
        video, prior_task = pick
        if prior_task is not None and prior_task.is_file():
            task_path = prior_task
    try:
        state = read_strict_json(task_path)
    except (OSError, ValueError):
        return False
    cats = set(state.get("failure_categories") or [])
    if cats and cats != {"duration"}:
        return False
    try:
        actual = ffprobe_duration(video)
        planned = _planned_shot_sec(film, shot)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not _duration_matches(video, actual, planned) and not _subclip_duration_ok(
            video, actual, planned, spoken=True):
        return False
    active = film / "shots" / f"{shot}.mp4"
    active.parent.mkdir(parents=True, exist_ok=True)
    if video.resolve() != active.resolve():
        shutil.copy2(video, active)
    digest = file_sha256(active)
    role, bootstrap, _ = voice_requirements(film, shot, verify_bank=False)
    try:
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except (AttemptFailed, ShotStopped, PollPending, ReviewSchemaError, OSError, ValueError,
            KeyError, TypeError, subprocess.SubprocessError):
        # If acceptance still fails for non-duration reasons, leave FAIL.
        return False
    task = read_strict_json(film / "tasks" / f"{shot}.task.json")
    if task.get("acceptance") != "PASS":
        return False
    if role and shot == bootstrap:
        ensure_voice_lock(film, role=role, shot=shot)
    mark_audio_source(film, shot, audio_source=task.get("audio_source") or "h3")
    return True


def _subclip_duration_ok(video: Path, actual: float, planned: float, *, spoken: bool) -> bool:
    """Subclip duration gate: abs<=0.75 or H3 grid (Stage 6 trims); else keep 1.25x spoken cap."""
    if not math.isfinite(actual) or actual <= 0:
        return False
    if abs(actual - planned) <= 0.75 or _duration_matches(video, actual, planned):
        return True
    return not (spoken and actual > planned * 1.25)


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
    spoken = row.get("silent") is False or (row.get("silent") is not True and bool(_speech_line(row)))
    if (beats.duration_matches(row["beat"], row["closeness"], actual) or actual <= planned
            or not _at_h3_grid(part, actual, planned)):
        return {}
    if spoken and round(actual * FPS) / FPS > planned * 1.25:
        return {}
    frames = max(1, round(planned * FPS))
    speed_limit = 1.8 if row.get("silent") is True else 1.25
    if spoken:
        source_sec = row["beat"]["t1"] - row["beat"]["t0"]
        longest = math.floor(source_sec * (1 + beats.tolerance(row["closeness"])) * FPS + 1e-6)
        needed_for_mild_retime = math.ceil(actual * FPS / speed_limit - 1e-6)
        frames = min(longest, max(frames, needed_for_mild_retime))
    target = frames / FPS
    if (not beats.duration_matches(row["beat"], row["closeness"], target)
            or (spoken and actual / target > speed_limit + 1e-6)):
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
        retime = (spoken or row.get("silent") is True) and actual / target <= speed_limit + 1e-6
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
    spoken = row.get("silent") is False or (row.get("silent") is not True and bool(role))
    # Allow abs<=0.5s or exact H3 frame-grid overrun (Stage 6 / beat normalize trims these).
    # Script spoken used to hard-fail at 1.25x even when duration was the H3 grid for short beats
    # (e.g. planned 0.958s → grid 1.625s), burning retries that Stage 6 could have trimmed.
    if not _duration_matches(video, duration, planned):
        if (spoken and duration > planned * 1.25) or not script:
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
    reviewed, schema_error = None, None
    if script:
        try:
            reviewed = visual_review()
        except ReviewSchemaError as exc:
            schema_error = exc
    # Once HOST bootstrap used TTS fallback, later HOST takes keep that speaker after visual PASS.
    if (role and reviewed is not None and reviewed.get("status") == "PASS"):
        try:
            _, bootstrap_shot, _ = voice_requirements(film, shot, verify_bank=False)
        except (OSError, ValueError, KeyError, TypeError):
            bootstrap_shot = shot
        forced = maybe_force_host_tts(
            film, shot, video, state, role, bootstrap_shot, provider=provider,
        )
        if forced:
            digest = state.get("sha256") or file_sha256(video)
            if asr_path is not None and Path(asr_path).is_file():
                Path(asr_path).unlink(missing_ok=True)
            elif not candidate:
                (film / "qa/asr" / f"{shot}.json").unlink(missing_ok=True)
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
    silent_planned = bool(row.get("silent")) or not speech_chars(row.get("spoken") or "")
    if meaning["verdict"] != "PASS":
        try:
            from . import runtime_opts
        except ImportError:
            import runtime_opts  # type: ignore
        issues = meaning.get("issues") or []
        # Silent / no-VO shots: H3 may leak ambient chatter; do not burn retries.
        if silent_planned and not role and runtime_opts.unexpected_speech_only(issues):
            meaning = {
                **meaning,
                "verdict": "PASS",
                "issues": [],
                "blocking_issues": [],
                "silent_voice_strip": True,
                "advisory_issues": list(issues),
            }
            asr_verify.write_meaning(film, shot, meaning)
            state["silent_voice_strip"] = True
            log(shot, "SILENT_STRIP", "unexpected speech on silent shot → strip voice, keep visual")
        else:
            errors += ["ASR meaning failed: " + ", ".join(issues)]
            checks += [item["check"] for item in meaning["blocking_issues"]]
    if not errors and role:
        # Glitch scan is only enforced for HOST/role takes; skip for silent/B-roll to avoid
        # burning CPU (and to keep mocked H3 unit tests from needing real PCM decode).
        glitches = scan_audio_glitches(video) if audio else {}
        leading_glitch = glitches.get("leading_glitch")
        speech_pauses = (
            pause for pause in glitches.get("long_pauses", [])
            if not (leading_glitch and pause["start"] == leading_glitch["end"]
                    and pause["duration"] == leading_glitch["gap_after"])
        )
        if (not glitches.get("segments") or glitches.get("mid_speech_glitches") or
                any(pause["duration"] >= 1.5 for pause in speech_pauses)):
            errors += ["missing audio or unrecoverable mid-speech glitches"]
            checks += ["audio"]
    if not script and errors:
        raise AttemptFailed(f"{shot}: " + "; ".join(errors), *checks)
    if not script:
        reviewed = visual_review()
    elif schema_error is not None and not errors:
        raise schema_error
    if reviewed is not None and reviewed["status"] != "PASS":
        try:
            from . import runtime_opts
        except ImportError:
            import runtime_opts  # type: ignore
        cats = reviewed.get("failure_categories") or ["gate_error"]
        issue_text = "; ".join(str(x) for x in (reviewed.get("issues") or []))
        blocking = reviewed.get("blocking_issues") or []
        # Bag open-cavity reads retry with a cavity lighting tip. Other products that are
        # merely dark or unreadable get a generic brighten hint, once.
        is_bag = subclip_plan.product_structure_profile(film=film, row=row).get("kind") in {
            "dual_backpack", "single_shoulder"}
        prior_cavity = bool(
            state.get("dark_cavity_lighting_retried")
            or any(
                runtime_opts.DARK_CAVITY_LIGHTING_TIP in str(item)
                or runtime_opts.GENERIC_SUBJECT_LIGHTING_TIP in str(item)
                for item in (state.get("retry_corrections") or [])
            )
        )
        hard_visual = bool(set(cats) & runtime_opts.HARD_VISUAL_CATEGORIES)
        if (is_bag
                and runtime_opts.dark_cavity_visual_failure(cats, reviewed.get("issues"), issue_text)
                and not prior_cavity
                and not hard_visual):
            tip = runtime_opts.DARK_CAVITY_LIGHTING_TIP
            state["dark_cavity_lighting_retried"] = True
            state["visual_issues"] = list(reviewed.get("issues") or [])
            message = runtime_opts.with_dark_cavity_lighting_tip(
                "VLM video review failed: " + (issue_text or "dark open cavity")
            )
            errors += [message]
            checks += list(cats)
            log(shot, "DARK_CAVITY_RETRY", tip[:120])
        elif (not is_bag
                and runtime_opts.only_soft_action_failures(cats)
                and runtime_opts.generic_dark_read(issue_text)
                and not prior_cavity
                and not hard_visual):
            tip = runtime_opts.GENERIC_SUBJECT_LIGHTING_TIP
            state["dark_cavity_lighting_retried"] = True
            state["visual_issues"] = list(reviewed.get("issues") or [])
            message = runtime_opts.with_generic_subject_lighting_tip(
                "VLM video review failed: " + (issue_text or "subject is hard to read")
            )
            errors += [message]
            checks += list(cats)
            log(shot, "GENERIC_LIGHTING_RETRY", tip[:120])
        # Soft micro-action milestones: keep take when hard structure/loop gates are clean.
        elif runtime_opts.only_soft_action_failures(cats) and not (
                set(cats) & runtime_opts.HARD_VISUAL_CATEGORIES):
            reviewed = {
                **reviewed,
                "status": "PASS",
                "verdict": "PASS",
                "soft_action_accepted": True,
                "advisory_issues": list(reviewed.get("issues") or []),
                "issues": [],
                "blocking_issues": [],
                "failure_categories": [],
                "minor_issues": list(reviewed.get("minor_issues") or []) + [
                    {"check": c, "severity": "minor",
                     "evidence": "soft micro-action milestone demoted",
                     "fix": "Accept natural motion when structure stays intact."}
                    for c in cats if c in runtime_opts.SOFT_ACTION_CATEGORIES
                ],
            }
            if runtime_opts.dark_cavity_visual_failure(cats, blocking, issue_text) or prior_cavity:
                reviewed["dark_cavity_accepted"] = True
                state["dark_cavity_accepted"] = True
            state["soft_action_accepted"] = True
            state["soft_action_categories"] = list(cats)
            log(shot, "SOFT_ACTION", ",".join(cats))
        else:
            state["visual_issues"] = reviewed["issues"]
            message = "VLM video review failed: " + ", ".join(reviewed["issues"])
            if is_bag and runtime_opts.dark_cavity_evidence(issue_text):
                message = runtime_opts.with_dark_cavity_lighting_tip(message)
            elif not is_bag and runtime_opts.generic_dark_read(issue_text):
                message = runtime_opts.with_generic_subject_lighting_tip(message)
            errors += [message]
            checks += cats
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
    if state.get("silent_voice_strip") and not candidate:
        strip_silent_shot_voice(film, shot, video)
        digest = file_sha256(video)
        state.update(sha256=digest, download_sha256=digest)
        meaning = {**meaning, "video_sha256": digest, "silent_voice_strip": True}
        asr_verify.write_meaning(film, shot, meaning)
    return meaning, reviewed


def strip_silent_shot_voice(film: Path, shot: str, video: Path | None = None) -> Path:
    """Replace leaked speech on a planned-silent take with true silence (keep video)."""
    film = Path(film).resolve()
    target = Path(video) if video is not None else film / "shots" / f"{shot}.mp4"
    if not target.is_file():
        raise FileNotFoundError(target)
    temporary = target.with_suffix(".silent-strip.mp4")
    # Mute audio while preserving A/V container expectations for Stage 6.
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(target),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            "-movflags", "+faststart", str(temporary),
        ],
        check=True,
    )
    temporary.replace(target)
    return target


def _finish_acceptance(film: Path, shot: str, state: dict, role: str, bootstrap: str) -> dict | None:
    if role and shot == bootstrap and state.get("voice_sha256"):
        # Freeze submission timbre before extract overwrites qa/voice-lock/S01-voice.wav.
        state = _preserve_bootstrap_submission_voice(film, shot, state)
        _save_task(film / "tasks" / f"{shot}.task.json", state)
    voice = ensure_voice_lock(film, role=role, shot=shot) if role and shot == bootstrap else None
    if state.get("audio_source") == "tts_fallback" and state.get("tts_speaker") and role:
        try:
            from .tts_fallback import annotate_voice_lock_tts
        except ImportError:
            from tts_fallback import annotate_voice_lock_tts
        annotate_voice_lock_tts(film, role, state["tts_speaker"])
    elif role and shot == bootstrap and (state.get("audio_source") or "h3") == "h3":
        try:
            from .presenter_bootstrap import promote_master_voice_bank
        except ImportError:
            from presenter_bootstrap import promote_master_voice_bank
        try:
            promote_master_voice_bank(film, role=role)
        except Exception:
            pass
    state.pop("track_speech_failure", None)
    state.pop("review_schema_failures", None)
    state.update(state="DOWNLOADED", acceptance="PASS", file=str(film / "shots" / f"{shot}.mp4"))
    if not state.get("audio_source"):
        state["audio_source"] = "h3"
    clear_inflight_job(state)
    _save_task(film / "tasks" / f"{shot}.task.json", state)
    try:
        from .automation import mark_shot_passed
    except ImportError:
        from automation import mark_shot_passed
    mark_shot_passed(
        film, shot, stage="h3_video",
        audio_source=state.get("audio_source") or "h3",
        tts_speaker=state.get("tts_speaker"),
        tts_cache_key=state.get("tts_cache_key"),
    )
    if role and shot == bootstrap:
        errors = accepted_shot_errors(film, shot_row(film, shot))
        if errors:
            try:
                from .automation import StageFailure
            except ImportError:
                from automation import StageFailure
            raise StageFailure(
                f"{shot}: bootstrap acceptance incomplete: " + "; ".join(errors),
                "gate_error",
                evidence={"bootstrap": shot, "errors": list(errors)},
            )
    return voice


def _reset_acceptance(state: dict, shot: str) -> None:
    state.update(state="NEEDS_ACCEPTANCE", shot=shot)
    for key in ("acceptance", "acceptance_error", "acceptance_asr_sha256", "technical_decode", "visual_issues",
                "candidate_visual_review", "failure_categories", "review_observations", "speech_failure"):
        state.pop(key, None)


def _save_schema_failure(task: Path, state: dict, exc: ReviewSchemaError) -> None:
    state["acceptance_error"] = str(exc)
    state["review_schema_failures"] = state.get("review_schema_failures", 0) + 1
    if state["review_schema_failures"] >= 2:
        state.update(acceptance="FAIL", failure_categories=["tool_error"])
    _save_task(task, state)


# Whole-shot VLM / strict ASR categories that are non-blocking after every subclip part
# already passed its own visual + ASR / mild / h3_best_effort gates.
_STITCHED_SECONDARY_REVIEW_CATS = frozenset({
    "asr_meaning", "beat_intent", "beat_action", "identity", "hook_composition", "hook_strength",
    "size_out_of_tolerance", "framing", "gross_framing", "product_not_visible", "visual",
    "gate_error", "subclip_visual", "impossible_contact", "low_motion_loop", "structure_hallucination",
    "job_achieved",
})


def _chain_parts_trustworthy(film: Path, row: dict, chain: dict) -> bool:
    """True when every subclip part receipt still binds an accepted take on disk."""
    parts = chain.get("parts")
    if not isinstance(parts, list) or not parts:
        return False
    entry = subclip_plan.current(film, row)
    if entry is None or len(entry.get("parts") or []) != len(parts):
        return False
    plan_sha = chain.get("plan_sha256") or subclip_plan.digest(entry)
    base_seed = chain.get("base_seed")
    if type(base_seed) is not int:
        return False
    try:
        _, images, voice, meta = _generation_inputs(film, row, provider=None, generic_carry=True)
        for index, (part, receipt) in enumerate(zip(entry["parts"], parts, strict=True), 1):
            part_mode = subclip_plan.part_mode(entry, index, meta["mode"])
            video, last = _part_artifacts(film, row, part, index, plan_sha, images, voice, meta,
                                          base_seed, receipt, part_mode=part_mode)
            take_task = video.with_name("take.task.json")
            if not take_task.is_file() or read_strict_json(take_task).get("acceptance") != "PASS":
                return False
            images[0] = last
    except (OSError, ValueError, KeyError, TypeError, AttemptFailed):
        return False
    return True


def _accept_stitched_subclip_shot(film: Path, shot: str, *, vlm_provider: str = "auto") -> dict:
    """Trust part-level gates: technical integrity + safety only (no secondary VLM/ASR hard fail)."""
    film = Path(film).resolve()
    pipeline_require(film, "h3_submit", shot=shot)
    role, bootstrap, _ = voice_requirements(film, shot)
    video = film / "shots" / f"{shot}.mp4"
    task_path = film / "tasks" / f"{shot}.task.json"
    state = read_strict_json(task_path) if task_path.is_file() else {}
    chain = state.get("subclip_chain") or {}
    row = shot_row(film, shot)
    if not _chain_parts_trustworthy(film, row, chain):
        raise AttemptFailed(f"{shot}: stitched subclip parts are no longer trustworthy", "tool_error")
    _reset_acceptance(state, shot)
    _save_task(task_path, state)
    digest = file_sha256(video)
    if state.get("download_sha256", digest) != digest:
        raise ValueError(f"{shot}: stitched video changed before part-trusted accept")
    duration = ffprobe_duration(video)
    planned = _planned_shot_sec(film, shot)
    if not _duration_matches(video, duration, planned) and not _subclip_duration_ok(
            video, duration, planned, spoken=bool(role or _speech_line(row))):
        raise AttemptFailed(f"{shot}: decoded duration {duration}s disagrees with {planned}s", "duration")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"],
        check=True,
    )
    audio = has_audio_stream(video)
    if role and not audio:
        raise AttemptFailed(f"{shot}: missing audio stream on stitched subclip", "audio")
    # Ledger-only ASR: record meaning, never hard-fail on mild / residual part-trusted noise.
    meaning = verify_shot_meaning(film, shot)
    advisory = []
    mild_parts = False
    try:
        entry = subclip_plan.current(film, row)
        _, images, voice, meta = _generation_inputs(film, row, provider=None, generic_carry=True)
        for index, (part, receipt) in enumerate(zip(entry["parts"], chain["parts"], strict=True), 1):
            part_mode = subclip_plan.part_mode(entry, index, meta["mode"])
            part_video, last = _part_artifacts(
                film, row, part, index, chain["plan_sha256"], images, voice, meta,
                chain["base_seed"], receipt, part_mode=part_mode)
            take = read_strict_json(part_video.with_name("take.task.json"))
            if take.get("mild_asr_accepted") or take.get("audio_source") == "h3_best_effort":
                mild_parts = True
            images[0] = last
    except (OSError, ValueError, KeyError, TypeError, AttemptFailed):
        mild_parts = True  # chain already validated; keep best-effort marking
    if meaning.get("verdict") != "PASS":
        issues = meaning.get("issues") or []
        if any("违禁" in str(issue) or "banned" in str(issue).casefold() for issue in issues):
            raise AttemptFailed(f"{shot}: ASR meaning failed: " + ", ".join(issues), "asr_meaning")
        if asr_verify.is_garble_speech_failure(meaning):
            raise AttemptFailed(f"{shot}: ASR meaning failed: " + ", ".join(issues), "asr_meaning")
        advisory = list(issues)
        meaning = {
            **meaning,
            "verdict": "PASS",
            "mild_asr_accepted": True,
            "audio_source": "h3_best_effort",
            "advisory_issues": advisory,
            "blocking_issues": [],
            "issues": [],
        }
        asr_verify.write_meaning(film, shot, meaning)
        log(shot, "SUBCLIP", "stitched ASR advisory only: " + "; ".join(advisory[:4]))
    if advisory or mild_parts or meaning.get("mild_asr_accepted"):
        state["mild_asr_accepted"] = True
        state["audio_source"] = "h3_best_effort"
    else:
        state["audio_source"] = state.get("audio_source") or "h3"
    if advisory:
        state["stitch_asr_advisory"] = advisory
    state.update(
        technical_decode="PASS", acceptance_asr_sha256=meaning.get("asr_sha256"),
        sha256=digest, duration=duration, role=role, part_trusted_stitch=True,
        review_observations=[{"advisory_asr": advisory, "part_trusted_stitch": True}],
    )
    # Replace any prior secondary-review FAIL lock with a sha-bound part-trusted PASS.
    from uuid import uuid4
    try:
        from .shot_review import REVIEW_VERSION, record_shot_review
    except ImportError:
        from shot_review import REVIEW_VERSION, record_shot_review
    record_shot_review(film, shot, {
        "status": "PASS", "verdict": "PASS", "issues": [], "failure_categories": [],
        "blocking_issues": [], "minor_issues": [], "unknown_checks": [],
        "part_trusted_stitch": True, "shot_sha256": digest, "review_kind": "h3-beat",
        "review_version": REVIEW_VERSION, "review_id": uuid4().hex, "provider": "part-trusted",
        "advisory_asr": advisory,
    })
    voice = _finish_acceptance(film, shot, state, role, bootstrap)
    mark_audio_source(film, shot, audio_source=state.get("audio_source") or "h3")
    path = film / FAILURES_NAME
    if path.is_file():
        report = read_strict_json(path)
        _clear_shot_failure(path, report, shot)
    return {"ok": True, "shot": shot, "meaning": meaning, "voice": voice, "part_trusted": True}

def accept_downloaded_shot(film: Path, shot: str, *, vlm_provider: str = "auto", asr_path=None) -> dict:
    if vlm_provider not in {"auto", "codex", "openai"}:
        raise ValueError("video VLM review is required")
    film = Path(film).resolve()
    pipeline_require(film, "h3_submit", shot=shot)
    task = film / "tasks" / f"{shot}.task.json"
    state = read_strict_json(task) if task.is_file() else {}
    # Subclip chains whose parts still bind PASS takes skip secondary whole-shot VLM/ASR.
    chain = state.get("subclip_chain") if isinstance(state.get("subclip_chain"), dict) else None
    if chain and chain.get("parts"):
        try:
            row = shot_row(film, shot)
        except (OSError, ValueError, KeyError, TypeError):
            row = None
        if row is not None and _chain_parts_trustworthy(film, row, chain):
            return _accept_stitched_subclip_shot(film, shot, vlm_provider=vlm_provider)
    role, bootstrap, _ = voice_requirements(film, shot)
    video = film / "shots" / f"{shot}.mp4"
    if state.get("review_schema_failures", 0) >= 2:
        raise ReviewSchemaError(state["acceptance_error"])
    # Preserve cavity-lighting retry marker across _reset_acceptance.
    cavity_retried = bool(state.get("dark_cavity_lighting_retried"))
    prior_corrections = list(state.get("retry_corrections") or [])
    _reset_acceptance(state, shot)
    if cavity_retried:
        state["dark_cavity_lighting_retried"] = True
    if prior_corrections:
        state["retry_corrections"] = prior_corrections
    _save_task(task, state)
    try:
        from .automation import StageFailure
    except ImportError:
        from automation import StageFailure
    try:
        meaning, reviewed = _check_downloaded_shot(
            film, shot, video, state, role, vlm_provider, asr_path=asr_path)
        # Critical: soft-demoted / PASS reviews must land in VISUAL-LOCK before task PASS.
        # review_shot(record=True) may have written a pre-demotion FAIL; overwrite it here.
        if isinstance(reviewed, dict) and reviewed.get("status") == "PASS":
            if state.get("soft_action_accepted"):
                reviewed = {**reviewed, "soft_action_accepted": True, "status": "PASS", "verdict": "PASS"}
            if state.get("dark_cavity_accepted"):
                reviewed = {**reviewed, "dark_cavity_accepted": True}
            if "shot_sha256" not in reviewed and video.is_file():
                reviewed = {**reviewed, "shot_sha256": file_sha256(video)}
            record_shot_review(film, shot, reviewed)
        voice = _finish_acceptance(film, shot, state, role, bootstrap)
        # Unified ledger: never leave task PASS while Stage-5 visual gate still fails.
        gate_errors = accepted_shot_errors(film, shot_row(film, shot))
        if gate_errors:
            state.update(
                state="NEEDS_ACCEPTANCE",
                acceptance="FAIL",
                acceptance_error="; ".join(gate_errors),
                failure_categories=["gate_error"],
            )
            _save_task(task, state)
            raise AttemptFailed(
                f"{shot}: acceptance/visual ledger split: " + "; ".join(gate_errors),
                "gate_error",
            )
        return {"ok": True, "shot": shot, "meaning": meaning, "voice": voice, "reviewed": reviewed}
    except ReviewSchemaError as exc:
        _save_schema_failure(task, state, exc)
        raise
    except StageFailure:
        # Bootstrap durability check runs after PASS is written; do not roll it back.
        raise
    except Exception as exc:
        state.pop("track_speech_failure", None)
        state.pop("review_schema_failures", None)
        state.update(state="NEEDS_ACCEPTANCE", acceptance="FAIL", acceptance_error=str(exc),
                     failure_categories=exc.categories if isinstance(exc, AttemptFailed) else ["tool_error"])
        _save_task(task, state)
        raise

def _planned_shot_sec(film: Path, shot: str) -> float:
    row = shot_row(film, shot)
    return row.get("audio_source_sec", row["sec"])


def _accept_attempt(film: Path, shot: str, provider: str) -> None:
    try:
        from .automation import StageFailure
    except ImportError:
        from automation import StageFailure
    try:
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except (ASRToolError, AttemptFailed, ReviewSchemaError, StageFailure):
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise AttemptFailed(str(exc)) from exc
    # Clear reclaimable inflight marker after final acceptance.
    taskf = film / "tasks" / f"{shot}.task.json"
    if taskf.is_file():
        try:
            state = read_strict_json(taskf)
        except (OSError, ValueError, TypeError):
            return
        if state.get("acceptance") == "PASS":
            clear_inflight_job(state)
            _save_task(taskf, state)


def _submit_and_download(film: Path, row: dict, taskf: Path, video: Path, state: dict,
                         payload: dict | None, *, normalize: bool = True,
                         max_active: int | None = None) -> dict:
    shot = row["id"]
    if not state.get("task_id") and (other := active_task_guard(film / "tasks", taskf, max_active=max_active)):
        raise PollPending(f"Active task exists: {other.name}")
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    mode = runtime_opts.h3_mode()
    state["h3_mode"] = mode
    # Ensure request_hash is present for inflight reclaim matching.
    if not state.get("request_hash"):
        state["request_hash"] = compute_request_hash(state)
    # Reclaim a previously submitted job before spending another submit.
    if state.get("acceptance") != "PASS" and (
            state.get("inflight_job_id") or (state.get("task_id") and payload is None)
    ):
        outcome = reclaim_inflight_job(state, current_hash=state.get("request_hash"))
        _save_task(taskf, state)
        if outcome == "resubmit":
            # Cleared; fall through to fresh submit when payload is provided.
            pass
        elif outcome in {"reattach", "completed"}:
            # Force poll/download path; do not POST again.
            payload = None
            log(shot, "INFLIGHT_RECLAIM", outcome, state.get("task_id"), state.get("h3_endpoint"))
    key_index: int | None = None
    if mode == "online":
        key_index, key, h3_base = acquire_online_credentials()
        # Prefer original endpoint recorded for reclaim when present.
        if isinstance(state.get("h3_endpoint"), str) and state["h3_endpoint"].strip():
            h3_base = state["h3_endpoint"]
        state["h3_endpoint"] = h3_base
        state["key_index"] = key_index  # redacted index only — never the secret
        persist_usage_to_task(state, extra={"key_index": key_index, "h3_mode": mode})
        _save_task(taskf, state)
        try:
            return _submit_and_download_on_base(
                film, row, taskf, video, state, payload, key, h3_base,
                normalize=normalize, key_index=key_index,
            )
        finally:
            release_online_credentials(key_index)
    key = api_key()
    pool = endpoint_pool()
    existing = state.get("h3_endpoint") or state.get("inflight_endpoint")
    if isinstance(existing, str) and existing.strip():
        h3_base = pool.acquire_existing(existing)
    else:
        h3_base = pool.acquire()
        state["h3_endpoint"] = h3_base
        persist_usage_to_task(state, extra={"h3_mode": mode})
        _save_task(taskf, state)
    try:
        return _submit_and_download_on_base(
            film, row, taskf, video, state, payload, key, h3_base,
            normalize=normalize, key_index=None,
        )
    finally:
        pool.release(h3_base)


def _submit_and_download_on_base(film: Path, row: dict, taskf: Path, video: Path, state: dict,
                                 payload: dict | None, key: str, h3_base: str, *,
                                 normalize: bool = True, key_index: int | None = None) -> dict:
    shot = row["id"]
    if payload is None and not state.get("task_id") and state.get("state") in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        found = _lookup_recent_task(key, state, base=h3_base,
                                    **({"key_index": key_index} if key_index is not None else {}))
        _save_task(taskf, state)
        if not found:
            raise SubmitMissingTaskId(f"{shot}: submission has no task_id")
        state.update(state="SUBMITTED", task_id=found)
        _save_task(taskf, state)
    if not state.get("task_id"):
        state.setdefault("request_id", uuid4().hex)
        state["h3_endpoint"] = h3_base
        if key_index is not None:
            state["key_index"] = key_index
        _save_task(taskf, state)
        # QUEUE_FULL is capacity pressure, not a bad payload — wait and retry without
        # burning a shot attempt (REJECTED 429 previously exhausted the ladder).
        # Start the wait clock only after the first QUEUE_FULL so normal submits keep
        # the same time.time() call pattern as the poll wall-clock.
        queue_wait_started = None
        tid = None
        while True:
            try:
                req_kwargs = {"timeout": 180, "base": h3_base, "count_submit": True}
                if key_index is not None:
                    req_kwargs["key_index"] = key_index
                response = json.loads(req(key, "/v1/videos", "POST", payload, **req_kwargs))
                obj = response.get("data") or response
                tid = obj.get("taskId") or obj.get("task_id") or obj.get("id")
                if tid is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(tid)):
                    raise ValueError("Submission response missing a valid task ID")
                break
            except urllib.error.HTTPError as exc:
                # Body may already be drained by req()'s transport loop; prefer stashed text.
                err = getattr(exc, "_replica_body", None)
                if not isinstance(err, str):
                    try:
                        err = exc.read(2000).decode("utf-8", "replace")
                    except Exception:
                        err = str(exc)
                err = redact_secrets(err)
                if exc.code == 429 and "QUEUE_FULL" in err:
                    if queue_wait_started is None:
                        queue_wait_started = time.time()
                    if time.time() - queue_wait_started >= poll_timeout_sec():
                        message = f"{shot}: H3 queue stayed full for {poll_timeout_sec():g}s"
                        state.update(state="ERROR", error=message, failure_categories=["infra_poll_timeout"])
                        _save_task(taskf, state)
                        raise PollTimeout(message) from exc
                    log(shot, "QUEUE_FULL", "waiting for H3 capacity", h3_base)
                    state.update(state="SUBMITTING", error=f"HTTP {exc.code}: {err[:500]}")
                    _save_task(taskf, state)
                    time.sleep(30)
                    continue
                # Transport retries inside req() already exhausted 429/5xx — remaining
                # 4xx are business rejects; 5xx after transport budget stay uncertain.
                state.update(state="REJECTED" if 400 <= exc.code < 500 else "UNCERTAIN_SUBMIT",
                             error=f"HTTP {exc.code}: {err[:500]}")
                persist_usage_to_task(state)
                _save_task(taskf, state)
                if state["state"] == "REJECTED":
                    raise AttemptFailed(state["error"]) from exc
                raise
            except Exception as exc:
                state.update(state="UNCERTAIN_SUBMIT",
                             error=redact_secrets(f"{type(exc).__name__}: {exc}"))
                found = _lookup_recent_task(
                    key, state, base=h3_base,
                    **({"key_index": key_index} if key_index is not None else {}),
                )
                persist_usage_to_task(state)
                _save_task(taskf, state)
                if not found:
                    raise SubmitMissingTaskId(f"{shot}: submission has no task_id") from exc
                state.update(state="SUBMITTED", task_id=found)
                tid = found
                break
        state.update(state="SUBMITTED", task_id=str(state.get("task_id") or tid), h3_endpoint=h3_base)
        if key_index is not None:
            state["key_index"] = key_index
        persist_usage_to_task(state)
        # Persist reclaimable inflight_job_id BEFORE polling (save compute/API $ on resume).
        persist_inflight_job(
            state,
            job_id=str(state["task_id"]),
            endpoint=h3_base,
            key_index=key_index,
            request_hash=state.get("request_hash") or compute_request_hash(state),
        )
        _save_task(taskf, state)
        log(shot, "SUBMITTED", state["task_id"], state.get("generation_mode", {}).get("mode"), h3_base,
            f"key_index={key_index}" if key_index is not None else "")

    if not isinstance(state.get("poll_started_epoch"), (int, float)):
        state["poll_started_epoch"] = time.time()
        _save_task(taskf, state)
    started = float(state["poll_started_epoch"])
    requested = state.get("duration_requested")
    if type(requested) not in (int, float):
        requested = row.get("sec")
    if type(requested) not in (int, float):
        requested = None
    # This task's own poll_started_epoch. Not a film-level wall clock.
    timeout = poll_timeout_sec(None if requested is None else float(requested))
    status = state["state"]
    endpoint = "/v1/videos/" + state["task_id"]
    poll_kwargs = {"timeout": 40, "base": h3_base}
    file_kwargs = {"timeout": 300, "base": h3_base}
    if key_index is not None:
        poll_kwargs["key_index"] = key_index
        file_kwargs["key_index"] = key_index
    while True:
        if poll_elapsed_sec(started) >= timeout:
            message = f"{shot}: task {state['task_id']} exceeded the {timeout:g}s poll wall clock"
            state.update(state="ERROR", error=message, failure_categories=["infra_poll_timeout"])
            _save_task(taskf, state)
            raise PollTimeout(message)
        try:
            raw = json.loads(req(key, endpoint, **poll_kwargs))
            obj = raw.get("data") or raw
            next_status = str(obj.get("status", "")).upper()
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            log(shot, "POLL_ERROR", type(exc).__name__, redact_secrets(str(exc)[:120]))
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
            content = recovered or req(key, endpoint + "/file", **file_kwargs)
            # Atomic publish: .tmp → ffprobe integrity → os.replace (no half-corrupt .mp4).
            tmp = Path(str(video) + ".tmp")
            try:
                with open(tmp, "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                trim = _normalize_beat_download(film, row, tmp, state["task_id"]) if normalize else {}
                artifact_io.validate_video_file(tmp)
                os.replace(tmp, video)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            if recovered:
                state["recovered_from_comfy"] = True
            duration = float(state.get("duration_requested") or row.get("sec") or 0)
            usage_stats().record_generated_sec(duration)
            state.update(state="NEEDS_ACCEPTANCE", file=str(video), download_sha256=file_sha256(video), **trim)
            persist_usage_to_task(state)
            _save_task(taskf, state)
            if recovered:
                log(shot, f"recovered {state['task_id']} from ComfyUI")
            break
        time.sleep(12)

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
    try:
        from . import runtime_opts as _ro
    except ImportError:
        import runtime_opts as _ro  # type: ignore
    if (not reroll and _ro.h3_mode() == "online" and video.is_file()
            and should_skip_online_submit(state, seed=seed, duration=duration)
            and not accepted_shot_errors(film, row)):
        log(shot, "ONLINE_SKIP", "accepted clip matches params")
        return 0
    if (not state.get("task_id") or reroll) and (other := active_task_guard(taskf.parent, taskf)):
        raise PollPending(f"Active task exists: {other.name}")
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
        if state.get("speech_i2v") or state.get("review_schema_failures") == 1:
            archive_current_shot(film, shot, note="h3 completed download")
        return 0

    # Stage 5 resume: reclaim inflight_job_id before building a new submit payload.
    if (not reroll and state.get("acceptance") != "PASS" and state.get("inflight_job_id")
            and not video.is_file()):
        if not state.get("request_hash"):
            state["request_hash"] = compute_request_hash(state)
        outcome = reclaim_inflight_job(state, current_hash=state.get("request_hash"))
        _save_task(taskf, state)
        log(shot, "INFLIGHT_RECLAIM", outcome, state.get("task_id") or state.get("inflight_job_id"))
        if outcome == "resubmit":
            # Job gone — drop active ids so payload rebuild + fresh submit below can run.
            for key in ("task_id", "state", "poll_started_epoch", "error", "terminal_error"):
                state.pop(key, None)
            _save_task(taskf, state)

    payload = None
    if not state.get("task_id") and state.get("state") not in {"SUBMITTING", "UNCERTAIN_SUBMIT"}:
        if submission is None:
            submission = _submission_inputs(film, row, prior, provider, base_seed=seed)
        beat_version, prompt, meta = submission
        if generation is None and "retry_corrections" in meta:
            if video_attempts_used(film, shot, prior) >= video_attempt_cap(film, shot):
                raise ValueError(f"{shot}: visual generation attempts exhausted")
        voice_options = {"verify_bank": False} if meta.get("unverified_voice") else {}
        role, bootstrap, _ = voice_requirements(film, shot, **voice_options)
        lint_options = dict(shot_id=shot, shot_sec=duration, is_first_shot=shot == bootstrap,
                            rules=load_brief_rules(film), silent=not role, mode=meta["generation_mode"]["mode"],
                            allow_reference_video="beat_motion_guide" in meta,
                            expect_audio_tag=bool(meta["voice_ref"]) if "beat_input_binding" in meta
                            else beat_version != BEAT_SYLLABLE_NOVOICE_VERSION,
                            action_adaptations=validate_action_adaptations(row))
        corrections = meta.get("retry_corrections")
        lint, remaining = _lint_with_corrections(prompt, corrections, lint_options)
        for warning in lint["warnings"]:
            log(shot, "PROMPT_WARN", warning)
        if not lint["ok"]:
            raise ShotStopped("PROMPT LINT FAIL:\n  - " + "\n  - ".join(lint["errors"]), "prompt_lint")
        inputs = _generation_inputs(
            film, row, beat_version=beat_version, provider=provider,
            speech_reference=meta.get("speech_reference"), speech_i2v=meta.get("speech_i2v"),
            replay_binding="beat_input_binding" in meta, generic_carry=_saved_generic_carry(meta),
            retry_corrections=remaining,
            direction_revision=meta.get("direction_revision") if remaining == corrections else None,
            mixed_visual_retry=bool(remaining and meta.get("mixed_visual_retry")),
            unverified_voice=meta.get("unverified_voice", False),
        )
        if remaining != corrections:
            if inputs[0] != prompt.removesuffix(_corrected_prompt("", corrections[-1:])):
                raise ValueError(f"{shot}: generation prompt changed during lint fallback")
            meta = inputs[3]
        payload, submitted_meta = _payload_from_inputs(film, row, inputs, duration, seed)
        if submitted_meta != meta:
            raise ValueError(f"{shot}: generation inputs changed during payload construction")
        try:
            from . import runtime_opts as _runtime_opts
        except ImportError:
            import runtime_opts as _runtime_opts  # type: ignore
        if _runtime_opts.h3_mode() == "online":
            stills = list(inputs[1] or [])
            if not stills:
                raise AttemptFailed("online preflight: still image path missing", "gate_error")
            online_preflight_inputs(still_path=stills[0], prompt=prompt)
        # Business QC retry: prior failed takes already archived into `prior`.
        if prior:
            usage_stats().record_business_qc_retry(1)
        state = {**meta, "state": "SUBMITTING", "shot": shot, "duration_requested": duration, "seed": seed,
                 "generation": generation, "task_id": None, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state["request_hash"] = compute_request_hash(state)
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
        except ShotStopped:
            raise
        except (PollTimeout, SubmitMissingTaskId):
            raise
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
    if (state.get("review_schema_failures") == 1 and "subclip_chain" not in state
            and (film / "shots" / f"{shot}.mp4").is_file()):
        return True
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
            if only_candidate is None and item.get("visual_status") in {"PASS", "FAIL"}:
                if item["visual_status"] == "FAIL" and item.get("issues"):
                    result["failures"][candidate_id] = item["issues"]
                elif (item["visual_status"] == "PASS" and item.get("issues")
                      and set(item.get("failure_categories") or []) & {"asr_meaning", "audio"}):
                    # Visual-pass + speech-fail takes stay eligible for TTS fallback / speech ladder,
                    # but must not be treated as fully accepted during recheck.
                    result["failures"][candidate_id] = item["issues"]
                continue
            if item.get("recheck_schema_video_sha256") == digest and item.get("recheck_schema_failures", 0) >= 2:
                return {**result, "schema_stopped": item["recheck_schema_error"]}
            if not item.get("task"):
                raise ValueError("archived candidate has no task record")
            state = read_strict_json(film / item["task"])
            if (only_candidate is None and state.get("acceptance") in {"PASS", "FAIL"}
                    and state.get("download_sha256", state.get("sha256")) == digest
                    and "tool_error" not in state.get("failure_categories", [])):
                if state["acceptance"] == "FAIL" and item.get("issues"):
                    result["failures"][candidate_id] = item["issues"]
                continue
            if not state.get("task_id") or any(state.get(key) != item.get(key) for key in
                                               ("task_id", "prompt_sha256", "frame_sha256", "mode", "h3_size",
                                                "beat_input_binding", "speech_prompt_sha256")):
                raise ValueError("archived candidate task record mismatch")
            if "silent_speech_repair" in row and state.get("role") != "":
                continue
            if "placement_repair" in row and state.get("generation_version") in BEAT_PROMPT_VERSIONS:
                _, _, _, inputs = _generation_inputs(film, row, beat_version=state["generation_version"],
                                                     provider=provider, speech_reference=state.get("speech_reference"),
                                                     generic_carry=_saved_generic_carry(state),
                                                     speech_i2v=state.get("speech_i2v"),
                                                     retry_corrections=state.get("retry_corrections"),
                                                     direction_revision=state.get("direction_revision"),
                                                     mixed_visual_retry=state.get("mixed_visual_retry", False))
                if state["prompt_sha256"] != inputs["prompt_sha256"]:
                    continue
            _reset_acceptance(state, shot)
            asr = video.with_name("asr.json")
            meaning, reviewed = _check_downloaded_shot(
                film, shot, video, state, role, provider, asr_path=asr, candidate=True,
            )
            checked_review(film, row, reviewed, video=video)
        except ReviewSchemaError as exc:
            prior = item.get("recheck_schema_failures", 0) if item.get("recheck_schema_video_sha256") == digest else 0
            item.update(recheck_schema_failures=prior + 1, recheck_schema_video_sha256=digest,
                        recheck_schema_error=str(exc))
            save_candidates(film, data)
            return {**result, "pending" if prior == 0 else "schema_stopped": str(exc)}
        except BeatPromptOrFrameChanged as exc:
            result["failures"][candidate_id] = [str(exc)]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
            failure = str(exc)
            issues = state.get("visual_issues") or [failure]
            if "beat" in row and isinstance(exc, AttemptFailed) and (
                    ADDED_SPEECH_CUE in failure or {"asr_meaning", "audio"}.intersection(exc.categories)):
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


def _failures_ledger_lock(path: Path):
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    return runtime_opts.locked_ledger(path.parent.parent if path.name.endswith(".json") else path)


def _merge_failure_shot(path: Path, report: dict, shot: str, attempts: list | None) -> dict:
    """Thread-safe SHOT-FAILURES update for one shot (attempts=None clears)."""
    with _failures_ledger_lock(path):
        fresh = read_strict_json(path) if path.is_file() else {"shots": {}}
        fresh.setdefault("shots", {})
        if attempts is None:
            fresh["shots"].pop(shot, None)
            if fresh.get("repeated_speech_shot") == shot:
                fresh.pop("repeated_speech_shot", None)
            if fresh.get("speech_i2v_shot") == shot:
                fresh.pop("speech_i2v_shot", None)
        else:
            fresh["shots"][shot] = attempts
            fresh.pop("repeated_speech_shot", None)
            fresh.pop("speech_i2v_shot", None)
        write_json(path, fresh)
        report.clear()
        report.update(fresh)
        return fresh


def _clear_shot_failure(path: Path, report: dict, shot: str) -> None:
    if shot in report.get("shots", {}) or (path.is_file() and shot in (read_strict_json(path).get("shots") or {})):
        _merge_failure_shot(path, report, shot, None)


def recheck_candidates(film: Path, *, shots: list[str] | None = None, provider: str = "auto",
                       candidate: str | None = None) -> dict:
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
                results[shot] = _recheck_shot(film, row, provider, only_candidate=candidate)
                if results[shot].get("schema_stopped"):
                    _stopped_generation(path, report, shot, {}, results[shot]["schema_stopped"], ["tool_error"])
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
    expected_spoken = evidence.get("expected_spoken")
    # Meaning lock stores normalize_spoken form (可调节/日常); compare via planned_spoken.
    planned = _prompt_spoken(film, row)
    if (task.get("acceptance") != "PASS" or evidence.get("verdict") not in ("PASS", "FAIL")
            or video_sha != task.get("sha256") or video_sha != evidence.get("video_sha256")
            or asr_sha != task.get("acceptance_asr_sha256") or asr_sha != evidence.get("asr_sha256")
            or planned != expected_spoken):
        # Part-trusted stitch already locked video/ASR; do not fail on advisory normalize drift.
        if not (task.get("part_trusted_stitch") and task.get("acceptance") == "PASS"
                and video_sha == task.get("sha256") == evidence.get("video_sha256")
                and asr_sha == task.get("acceptance_asr_sha256") == evidence.get("asr_sha256")):
            raise ValueError(f"{sid}: accepted video, dialogue or ASR changed during repair")
    entry = (_visual_lock(film).get("shots") or {}).get(sid)
    part_trusted = bool(task.get("part_trusted_stitch") or (entry or {}).get("part_trusted_stitch"))
    if "beat" in row and entry is not None and not part_trusted:
        rebind_beat_review(film, row, entry)
    errors = validate_visual_lock_data(_visual_lock(film), film, [row])
    if errors:
        raise ValueError("; ".join(errors))
    if not part_trusted:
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
    generic_carry = _saved_generic_carry(meta)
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
        prompt = _i2v_subclip_prompt(film, part_row, version=version, generic_carry=generic_carry)
    else:
        part_meta = meta
        prompt = _beat_prompt(film, part_row, len(images), version=version, subclip=True, generic_carry=generic_carry)
        if voice:
            prompt = inject_audio_tag(prompt, role=meta["role"]).replace(
                "keep the same speaker identity and room tone.",
                "match the timbre only. Do not repeat any words from the reference audio.",
            )
    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    # Saved i2v completion takes can replay their original prompt binding.
    if (not generic_carry and part_meta["mode"] == "i2v" and version == BEAT_COMPLETION_VERSION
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
    normalized = dict(response)
    for key, default in SUBCLIP_VISUAL_FLAGS.items():
        if key not in normalized and default is False:
            normalized[key] = False
    if not row["beat"]["product_visible"] and type(normalized["product_visible"]) is bool:
        expected["product_visible"] = normalized["product_visible"]
    beat = row.get("beat") if isinstance(row.get("beat"), dict) else {}
    if beat.get("presenter_visible") is False and type(normalized.get("person_consistent")) is bool:
        expected["person_consistent"] = normalized["person_consistent"]
    return [name for name, value in expected.items() if normalized[name] is not value]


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
        "Original product print (SPF, volume such as ml, or port marks such as Type-C on the bottle or device) "
        "is not a caption. Captions means added subtitles, watermarks, price stickers, or hangtags. "
        "Check for impossible contact such as intersection with hands or props, or unsupported objects "
        "floating, levitating, or sliding on their own without visible hand grip or physical support. "
        "Set low_motion_loop true when this non-freeze part lasts over about 3 seconds and the subject stands "
        "still with nearly zero hand or product displacement while only the head repeats a mechanical micro-nod "
        "(talking-head loop). Intentional brief holds after a completed action are fine. "
        "Set structure_hallucination true when the product's physical structure is altered versus OPENING ANCHOR "
        "and PRODUCT REF: invented or relocated straps/hardware, changed strap count or attachment points, "
        "a dual-shoulder backpack growing a new single-shoulder strap from a side D-ring, or a handle that "
        "disappears or shifts. Do not invent convertible carry modes absent from the references. "
        "Do not set structure_hallucination merely for a legitimate rear/side view of the original dual straps, "
        "buckles, or adjusters already present on PRODUCT REF — only flag net-new or relocated hardware. "
        f"Set size_out_of_tolerance when product scale visibly falls outside the {tolerance:.0%} tolerance for "
        f"the locked product size {json.dumps(size, ensure_ascii=False)} and the opening anchor. "
        "For size_evidence, name the numbered GEN frame showing the mismatch and the anthropometric cue "
        "used to judge it. Use an empty string when size_out_of_tolerance is false. "
        "Set person_consistent true for a product-only part when no person is expected. "
        "Absence of a face or presenter is correct on a product-only or hands-only part; "
        "do not set person_consistent false just because no face is in frame. "
        f"{PRODUCT_IDENTITY_RULE} {OUTFIT_RULE}"
    )
    prompt += (
        " For job_gap, return an empty string if job_achieved is true. If job_achieved is false, "
        "write one non-empty English sentence naming the required end state that is missing and what the frames show instead."
    )
    try:
        response, used = invoke_vlm([take / "review.jpg"], prompt, SUBCLIP_REVIEW_SCHEMA, provider=provider)
    except json.JSONDecodeError as exc:
        raise ReviewSchemaError(str(exc)) from exc
    inputs = subclip_plan.review_inputs(take, state, part)
    raw = save_raw(film, row["id"], uuid4().hex, "subclip-review", response, used, inputs)
    state["review"] = {"provider": used, "raw": raw}
    failures = _subclip_visual_failures(row, response, require_gap=True)
    if failures == ["invalid structured response"]:
        raise ReviewSchemaError(f"{row['id']}: invalid structured subclip review response")
    if "job_achieved" in failures:
        failures[failures.index("job_achieved")] = f"job_achieved: {response['job_gap'].strip()}"
    if "size_out_of_tolerance" in failures:
        detail = response.get("size_evidence", "").strip()
        if detail:
            failures[failures.index("size_out_of_tolerance")] = f"size_out_of_tolerance: {detail}"
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}",
                            "subclip_visual", "size_out_of_tolerance")
    if "low_motion_loop" in failures:
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}",
                            "subclip_visual", "low_motion_loop")
    if "structure_hallucination" in failures:
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}",
                            "subclip_visual", "structure_hallucination")
    if failures:
        raise AttemptFailed(f"subclip visual review failed: {', '.join(failures)}", "subclip_visual")


_subclip_asr = subclip_plan.compare_part_asr


def _checked_subclip_take(film: Path, row: dict, part: dict, take: Path, state: dict, inputs: dict) -> Path:
    video = take / "video.mp4"
    last = take / f"part-{inputs['part']}-last.jpg"
    asr = take / "asr.json"
    meaning = _subclip_asr(part, asr, row["id"], state["download_sha256"])
    mild_ok = bool(state.get("mild_asr_accepted")) and (
        meaning.get("verdict") == "PASS"
        or asr_verify.is_mild_single_char_asr_issues(meaning.get("issues"))
    )
    asr_ok = meaning.get("verdict") == "PASS" or mild_ok
    if (state.get("state") != "DOWNLOADED" or state.get("acceptance") != "PASS"
            or state.get("technical_decode") != "PASS"
            or any(state.get(key) != value for key, value in inputs.items())
            or ("incoming_frame_sha256" in state and state["incoming_frame_sha256"] != inputs["frame_sha256"])
            or file_sha256(video) != state.get("download_sha256")
            or file_sha256(last) != state.get("last_frame_sha256")
            or file_sha256(asr) != state.get("asr_sha256")
            or not asr_ok):
        raise ValueError(f"{row['id']}: accepted subclip take or its input binding changed")
    review = read_strict_json(bound_raw_path(film, state["review"]))
    if (review.get("inputs") != subclip_plan.review_inputs(take, state, part)
            or _subclip_visual_failures(row, review.get("response"))):
        raise ValueError(f"{row['id']}: accepted subclip visual evidence changed")
    return last


def _subclip_folder(film: Path, shot: str, index: int, inputs: dict) -> Path:
    scope = subclip_plan.digest(inputs)
    return film / "shots/candidates" / shot / "subclips" / f"part-{index}" / scope


def _subclip_scopes(film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
                    voice: Path | None, meta: dict, base_seed: int, part_mode: str | None) -> list[tuple[Path, dict]]:
    variants = [meta]
    if meta.get("generic_carry"):
        variants.append(_generation_inputs(film, row, provider=None)[3])
    scopes = []
    for variant in variants:
        _, first = _subclip_take_inputs(film, row, part, index, 0, plan_sha, images, voice, variant, base_seed,
                                       part_mode=part_mode)
        scopes.append((_subclip_folder(film, row["id"], index, first), variant))
    return scopes


def _try_accept_subclip_best_effort(
    film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
    voice: Path | None, meta: dict, base_seed: int, provider: str, *,
    part_mode: str | None, scopes: list, attempts: list,
) -> tuple[dict | None, list]:
    """After part retries exhaust, keep the best visual-PASS mild-ASR native take."""
    ranked: list[tuple[float, float, int, Path, Path, dict, dict]] = []
    for attempt in range(MAX_ATTEMPTS):
        name = f"take-{attempt + 1:02d}"
        folder, take_meta = next(
            ((folder, variant) for folder, variant in scopes if (folder / name / "take.task.json").is_file()),
            scopes[0],
        )
        take = folder / name
        taskf, video, asr = take / "take.task.json", take / "video.mp4", take / "asr.json"
        if not taskf.is_file() or not video.is_file() or not asr.is_file():
            continue
        state = read_strict_json(taskf)
        cats = set(state.get("failure_categories") or [])
        if state.get("acceptance") == "PASS":
            return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts
        if cats != {"asr_meaning"}:
            continue
        try:
            video_sha = file_sha256(video)
            meaning = _subclip_asr(part, asr, row["id"], video_sha)
            if meaning["verdict"] == "PASS":
                actual = ffprobe_duration(video)
                _review_subclip(film, row, part, take, images, state, actual, provider)
                state.update(
                    state="DOWNLOADED", acceptance="PASS", technical_decode="PASS",
                    asr_sha256=file_sha256(asr), download_sha256=video_sha, sha256=video_sha,
                    mild_asr_accepted=True, audio_source="h3_best_effort",
                )
                state.pop("acceptance_error", None)
                state.pop("failure_categories", None)
                state.pop("review_schema_failures", None)
                _save_task(taskf, state)
                log(row["id"], "H3_BEST_EFFORT", f"subclip part {index} take {attempt + 1} ASR now PASS")
                return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts
            if asr_verify.is_garble_speech_failure(meaning):
                continue
            if not asr_verify.is_mild_single_char_asr_issues(meaning.get("issues")):
                continue
            actual = ffprobe_duration(video)
            _review_subclip(film, row, part, take, images, state, actual, provider)
            ranked.append((
                float(meaning.get("coverage") or 0), -float(meaning.get("cer") or 1),
                attempt, take, taskf, state, meaning,
            ))
        except (AttemptFailed, ReviewSchemaError, OSError, ValueError, KeyError, TypeError):
            continue
    if not ranked:
        return None, attempts
    ranked.sort(reverse=True)
    _, _, attempt, take, taskf, state, meaning = ranked[0]
    video = take / "video.mp4"
    asr = take / "asr.json"
    video_sha = file_sha256(video)
    best_issues = list(meaning.get("issues") or [])
    state.update(
        state="DOWNLOADED", acceptance="PASS", technical_decode="PASS",
        asr_sha256=file_sha256(asr), download_sha256=video_sha, sha256=video_sha,
        mild_asr_accepted=True, audio_source="h3_best_effort",
        best_effort_issues=best_issues,
    )
    state.pop("acceptance_error", None)
    state.pop("failure_categories", None)
    state.pop("review_schema_failures", None)
    _save_task(taskf, state)
    log(row["id"], "H3_BEST_EFFORT",
        f"subclip part {index} mild ASR keep coverage={meaning.get('coverage')} cer={meaning.get('cer')}")
    return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts


def _generate_subclip_part(film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
                           voice: Path | None, meta: dict, base_seed: int, provider: str, *,
                           part_mode: str | None = None, require_incoming: bool = False) -> tuple[dict | None, list]:
    scopes = _subclip_scopes(film, row, part, index, plan_sha, images, voice, meta, base_seed, part_mode)
    pace = _subclip_speech_pace(row, part)
    attempts = []
    previous = {}
    incoming = file_sha256(images[0]) if index > 1 else None
    part_digest = subclip_plan.digest(part)
    root = scopes[0][0].parent
    # Prefer any prior PASS (incl. mild_asr / prior i2v ASR-mode) for this part before new H3.
    # Scope digests drift when part_modes clear or prompt version changes; visual-first keep wins.
    for path in sorted(root.glob("*/take-*/take.task.json"), reverse=True):
        prior = read_strict_json(path)
        if (prior.get("acceptance") != "PASS" or prior.get("part") != index
                or prior.get("part_sha256") != part_digest
                or prior.get("h3_size") != meta["h3_size"]
                or type(prior.get("attempt")) is not int or not 0 <= prior["attempt"] < MAX_ATTEMPTS
                or path.with_name("stitch-rejection.json").is_file()):
            continue
        if index > 1 and prior.get("incoming_frame_sha256") not in (None, incoming):
            continue
        try:
            expected = {
                key: prior[key] for key in (
                    "mode", "generation_version", "prompt_sha256", "seed", "base_seed", "part",
                    "part_sha256", "frame_sha256", "h3_size", "image_sha256", "voice_sha256",
                    "speech_pace", "duration_requested", "generation_mode", "generic_carry",
                ) if key in prior
            }
            if "incoming_frame_sha256" in prior:
                expected["incoming_frame_sha256"] = prior["incoming_frame_sha256"]
            _checked_subclip_take(film, row, part, path.parent, prior, expected)
            log(row["id"], "SUBCLIP", f"reuse PASS part {index} take {prior['attempt'] + 1} "
                f"({path.parent.relative_to(film)})")
            return {"attempt": prior["attempt"], "task_sha256": file_sha256(path),
                    "take_path": str(path.relative_to(film))}, attempts
        except (OSError, ValueError, KeyError, TypeError):
            continue
    old_attempts = {}
    if incoming is not None:
        for path in sorted(root.glob("*/take-*/take.task.json")):
            state = read_strict_json(path)
            if (state.get("base_seed") == base_seed and state.get("part") == index
                    and state.get("part_sha256") == part_digest
                    and state.get("h3_size") == meta["h3_size"] and "incoming_frame_sha256" in state
                    and type(state.get("attempt")) is int and 0 <= state["attempt"] < MAX_ATTEMPTS):
                old_attempts.setdefault(state["attempt"], []).append((path, state))
    for attempt in range(MAX_ATTEMPTS):
        name = f"take-{attempt + 1:02d}"
        folder, take_meta = next(
            ((folder, variant) for folder, variant in scopes if (folder / name / "take.task.json").is_file()),
            scopes[0],
        )
        take = folder / name
        taskf, video, asr = take / "take.task.json", take / "video.mp4", take / "asr.json"
        state = read_strict_json(taskf) if taskf.is_file() else {}
        if not state and attempt in old_attempts:
            for prior_path, prior in old_attempts[attempt]:
                if prior.get("acceptance") != "PASS" or prior["incoming_frame_sha256"] != incoming:
                    continue
                for _, variant in scopes:
                    _, expected = _subclip_take_inputs(
                        film, row, part, index, attempt, plan_sha, images, voice, variant, base_seed,
                        part_mode=part_mode, saved_prompt_sha256=prior.get("prompt_sha256"),
                        saved_version=prior.get("generation_version"), corrections=prior.get("retry_corrections"))
                    if (all(prior.get(key) == value for key, value in expected.items())
                            and not prior_path.with_name("stitch-rejection.json").is_file()):
                        _checked_subclip_take(film, row, part, prior_path.parent, prior, expected)
                        return {"attempt": attempt, "task_sha256": file_sha256(prior_path),
                                "take_path": str(prior_path.relative_to(film))}, attempts
            prior_path, prior = old_attempts[attempt][-1]
            attempts.append({"part": index, "seed": prior["seed"], "task_id": prior.get("task_id"),
                             "candidate": str(prior_path.parent.relative_to(film)),
                             "issues": ["Previous subclip take has different generation inputs"],
                             "failure_categories": ["duration"]})
            continue
        if state.get("review_schema_failures", 0) >= 2:
            raise ShotStopped(state["acceptance_error"])
        corrections = state.get("retry_corrections")
        version = state.get("generation_version")
        if not state and previous:
            version = previous["generation_version"]
            corrections = [*previous.get("retry_corrections", []), previous["acceptance_error"]]
        prompt, inputs = _subclip_take_inputs(film, row, part, index, attempt, plan_sha, images, voice, take_meta, base_seed,
                                              part_mode=part_mode, saved_prompt_sha256=state.get("prompt_sha256"),
                                              saved_version=version, corrections=corrections)
        if state and any(state.get(key) != value for key, value in inputs.items()):
            raise ValueError(f"{row['id']}: saved subclip submission inputs changed")
        if state.get("acceptance") == "PASS":
            _checked_subclip_take(film, row, part, take, state, inputs)
            if require_incoming and state.get("incoming_frame_sha256") != incoming:
                attempts.append({"part": index, "seed": inputs["seed"], "task_id": state.get("task_id"),
                                 "candidate": str(take.relative_to(film)), "issues": ["Unbound subclip handoff"],
                                 "failure_categories": ["duration"]})
                continue
            rejection = take / "stitch-rejection.json"
            if rejection.is_file():
                failed = read_strict_json(rejection)
                if failed["task_sha256"] != file_sha256(taskf):
                    raise ValueError(f"{row['id']}: stitch rejection task hash changed")
                state = {**state, "acceptance": "FAIL", "acceptance_error": failed["issue"],
                         "failure_categories": failed["failure_categories"]}
        elif state.get("acceptance") != "FAIL":
            take.mkdir(parents=True, exist_ok=True)
            try:
                if not state.get("download_sha256"):
                    payload = None
                    if not state:
                        lint_options = dict(shot_id=row["id"], shot_sec=part["sec"], mode="beat", pace=pace,
                                            is_first_shot=voice is None or inputs["mode"] == "i2v",
                                            expect_audio_tag=inputs["mode"] != "i2v",
                                            silent=not part["spoken"], rules=load_brief_rules(film))
                        lint, remaining, prompt = _lint_prompt_with_sayable_fit(
                            prompt, corrections, lint_options
                        )
                        for warning in lint.get("warnings") or []:
                            log(row["id"], "PROMPT_WARN", warning)
                        if not lint["ok"]:
                            raise ShotStopped("subclip prompt lint failed: " + "; ".join(lint["errors"]), "prompt_lint")
                        if remaining != corrections:
                            prompt, inputs = _subclip_take_inputs(
                                film, row, part, index, attempt, plan_sha, images, voice, take_meta, base_seed,
                                part_mode=part_mode, saved_version=version, corrections=remaining)
                            lint, remaining, prompt = _lint_prompt_with_sayable_fit(
                                prompt, remaining, lint_options
                            )
                            if not lint["ok"]:
                                raise ShotStopped(
                                    "subclip prompt lint failed: " + "; ".join(lint["errors"]), "prompt_lint"
                                )
                        payload = _ref2v_payload(prompt, images, voice, inputs, part["sec"], inputs["seed"])
                        state = {**inputs, "state": "SUBMITTING", "task_id": None}
                        if incoming is not None:
                            state["incoming_frame_sha256"] = incoming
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
                if not _subclip_duration_ok(video, actual, part["sec"], spoken=bool(part["spoken"])):
                    raise AttemptFailed(f"subclip duration {actual}s differs from {part['sec']}s", "duration")
                asr_verify._transcribe(film, row["id"], video, asr, "zh")
                meaning = _subclip_asr(part, asr, row["id"], video_sha)
                state["asr_sha256"] = file_sha256(asr)
                if meaning["verdict"] != "PASS":
                    raise AttemptFailed("subclip ASR failed: " + ", ".join(meaning["issues"]), "asr_meaning")
                _review_subclip(film, row, part, take, images, state, actual, provider)
                state.pop("review_schema_failures", None)
                state.pop("acceptance_error", None)
                state.update(state="DOWNLOADED", acceptance="PASS", technical_decode="PASS")
                _save_task(taskf, state)
            except ReviewSchemaError as exc:
                _save_schema_failure(taskf, state, exc)
                if state["review_schema_failures"] == 1:
                    raise PollPending(str(exc)) from exc
                raise ShotStopped(str(exc)) from exc
            except ShotStopped:
                raise
            except AttemptFailed as exc:
                state.update(acceptance="FAIL", acceptance_error=str(exc), failure_categories=exc.categories)
                _save_task(taskf, state)

        if state["acceptance"] == "PASS":
            return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts
        # Re-evaluate prior asr_meaning FAIL with current mild-ASR rules before spending a new take.
        if (state.get("acceptance") == "FAIL"
                and set(state.get("failure_categories") or []) <= {"asr_meaning"}
                and video.is_file() and asr.is_file()):
            try:
                video_sha = file_sha256(video)
                meaning = _subclip_asr(part, asr, row["id"], video_sha)
                if meaning["verdict"] == "PASS":
                    actual = ffprobe_duration(video)
                    if _subclip_duration_ok(video, actual, part["sec"], spoken=bool(part["spoken"])):
                        _review_subclip(film, row, part, take, images, state, actual, provider)
                        state.update(
                            state="DOWNLOADED", acceptance="PASS", technical_decode="PASS",
                            asr_sha256=file_sha256(asr), download_sha256=video_sha, sha256=video_sha,
                            mild_asr_accepted=True, audio_source="h3_best_effort",
                        )
                        state.pop("acceptance_error", None)
                        state.pop("failure_categories", None)
                        _save_task(taskf, state)
                        log(row["id"], "H3_BEST_EFFORT",
                            f"subclip part {index} take {attempt + 1} revalidated PASS")
                        return {"attempt": attempt, "task_sha256": file_sha256(taskf)}, attempts
            except (AttemptFailed, ReviewSchemaError, OSError, ValueError, KeyError, TypeError):
                pass
        previous = state
        attempts.append({"part": index, "seed": inputs["seed"], "task_id": state.get("task_id"),
                         "candidate": str(take.relative_to(film)), "issues": [state["acceptance_error"]],
                         "failure_categories": state["failure_categories"]})
        try:
            from . import progress as _progress
        except ImportError:
            try:
                import progress as _progress  # type: ignore
            except ImportError:
                _progress = None
        if _progress is not None:
            try:
                _progress.note_retry(
                    row["id"], state.get("failure_categories") or [],
                    attempt=attempt + 1, max_attempts=MAX_ATTEMPTS,
                )
            except Exception:
                pass
    return _try_accept_subclip_best_effort(
        film, row, part, index, plan_sha, images, voice, meta, base_seed, provider,
        part_mode=part_mode, scopes=scopes, attempts=attempts,
    )


def _part_artifacts(film: Path, row: dict, part: dict, index: int, plan_sha: str, images: list[Path],
                    voice: Path | None, meta: dict, base_seed: int, receipt: dict, *,
                    part_mode: str | None = None) -> tuple[Path, Path]:
    if (not isinstance(receipt, dict) or type(receipt.get("attempt")) is not int
            or not 0 <= receipt["attempt"] < MAX_ATTEMPTS):
        raise ValueError(f"{row['id']}: invalid subclip attempt")
    scopes = _subclip_scopes(film, row, part, index, plan_sha, images, voice, meta, base_seed, part_mode)
    name = f"take-{receipt['attempt'] + 1:02d}"
    prior_path = film / receipt["take_path"] if "take_path" in receipt else None
    if prior_path is not None and (
            prior_path.name != "take.task.json" or prior_path.parent.name != name
            or not prior_path.resolve().is_relative_to(scopes[0][0].parent.resolve())):
        raise ValueError(f"{row['id']}: invalid reused subclip path")
    take_meta = scopes[0][1]
    for folder, take_meta in scopes:
        take = prior_path.parent if prior_path is not None else folder / name
        task = take / "take.task.json"
        if task.is_file() and file_sha256(task) == receipt.get("task_sha256"):
            if prior_path is None:
                break
            state = read_strict_json(task)
            # Cross-scope PASS (mild / prior seed / mode): bind against the take's own saved inputs.
            if state.get("acceptance") == "PASS" and (
                    state.get("mild_asr_accepted") or state.get("audio_source") == "h3_best_effort"
                    or state.get("mode") != meta.get("mode")
                    or state.get("base_seed") != base_seed
                    or prior_path is not None):
                expected = {
                    key: state[key] for key in (
                        "mode", "generation_version", "prompt_sha256", "seed", "base_seed", "part",
                        "part_sha256", "frame_sha256", "h3_size", "image_sha256", "voice_sha256",
                        "speech_pace", "duration_requested", "generation_mode", "generic_carry",
                    ) if key in state
                }
                if "incoming_frame_sha256" in state:
                    expected["incoming_frame_sha256"] = state["incoming_frame_sha256"]
                try:
                    last = _checked_subclip_take(film, row, part, take, state, expected)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                return take / "video.mp4", last
            _, expected = _subclip_take_inputs(
                film, row, part, index, receipt["attempt"], plan_sha, images, voice, take_meta, base_seed,
                part_mode=part_mode, saved_prompt_sha256=state.get("prompt_sha256"),
                saved_version=state.get("generation_version"), corrections=state.get("retry_corrections"))
            if ((index <= 1 or state.get("incoming_frame_sha256") == file_sha256(images[0]))
                    and all(state.get(key) == value for key, value in expected.items())):
                break
    else:
        raise ValueError(f"{row['id']}: subclip task hash changed")
    state = read_strict_json(task)
    _, inputs = _subclip_take_inputs(
        film, row, part, index, receipt["attempt"], plan_sha, images, voice, take_meta,
        base_seed, part_mode=part_mode, saved_prompt_sha256=state.get("prompt_sha256"),
        saved_version=state.get("generation_version"), corrections=state.get("retry_corrections"))
    last = _checked_subclip_take(film, row, part, take, state, inputs)
    return take / "video.mp4", last


def _validate_subclip_task(film: Path, row: dict, state: dict, *, candidate: bool = False) -> None:
    entry = subclip_plan.current(film, row)
    chain = state.get("subclip_chain") or {}
    if (entry is None or not isinstance(chain, dict) or chain.get("plan_sha256") != subclip_plan.digest(entry)
            or type(chain.get("base_seed")) is not int or not isinstance(chain.get("parts"), list)
            or len(chain["parts"]) != len(entry["parts"])):
        raise ValueError(f"{row['id']}: missing or changed subclip plan binding")
    _, images, voice, meta = _generation_inputs(film, row, provider=None,
                                                generic_carry=_saved_generic_carry(state))
    expected = {**meta, "generation_version": SUBCLIP_CHAIN_VERSION, "duration_requested": row["sec"],
                "task_id": f"subclip-{subclip_plan.digest(chain)}"}
    changed = {key for key, value in expected.items() if state.get(key) != value}
    # The stitched task also records the parent beat prompt, even though each part binds its own prompt.
    if not state.get("generic_carry") and not candidate and state.get("acceptance") == "PASS" and changed == {"prompt_sha256"}:
        legacy_meta = _generation_inputs(film, row, provider=None, legacy_back_noun=True)[3]
        if legacy_meta["prompt_sha256"] == state.get("prompt_sha256"):
            changed.discard("prompt_sha256")
    if changed or state["download_sha256"] != state["sha256"]:
        raise ValueError(f"{row['id']}: subclip shot generation inputs changed")
    for index, (part, receipt) in enumerate(zip(entry["parts"], chain["parts"]), 1):
        _, last = _part_artifacts(film, row, part, index, chain["plan_sha256"], images, voice, meta,
                                  chain["base_seed"], receipt, part_mode=subclip_plan.part_mode(entry, index, meta["mode"]))
        images[0] = last


def _stitch_subclips(videos: list[Path], output: Path, sec: float, size: dict, *,
                     planned_parts: list[float] | None = None, asr_passed: set[int] | None = None,
                     retryable: set[int] | None = None) -> list[float]:
    target = round(sec * FPS)
    if planned_parts is None:
        planned_parts = [sec / len(videos)] * len(videos)
    counts = [math.ceil(ffprobe_duration(video) * FPS - .001) for video in videos]
    planned = [round(end * FPS) for end in accumulate(planned_parts)]
    expected = [end - start for start, end in zip([0, *planned], planned)]
    ordered = sorted(range(len(counts)), key=lambda i: abs(counts[i] - expected[i]), reverse=True)
    repair = next((i for i in ordered if retryable is None or i + 1 in retryable), ordered[0])
    delta = target - sum(counts)
    total_tempo = sum(counts) / target
    if not .85 <= total_tempo <= 1.15:
        raise StitchDurationError(f"subclip chain requires excessive retiming ({total_tempo:.3f}x)", repair + 1)
    fitted = counts.copy()
    adjusted = next((i for i in ordered if i + 1 not in (asr_passed or set())), None)
    speeds = [1.0] * len(counts)
    if delta:
        if adjusted is None:
            # Every part has locked ASR PASS; share a mild chain-wide tempo so H3 grid
            # overruns still land on the planned shot duration.
            chain_tempo = sum(counts) / target
            if not .85 <= chain_tempo <= 1.15:
                raise StitchDurationError("subclip retiming would change passed ASR audio", repair + 1)
            fitted = [max(1, int(round(count / chain_tempo))) for count in counts]
            fitted[ordered[0]] += target - sum(fitted)
            speeds = [counts[i] / fitted[i] for i in range(len(counts))]
        else:
            fitted[adjusted] += delta
            tempo = counts[adjusted] / fitted[adjusted] if fitted[adjusted] > 0 else math.inf
            if not .85 <= tempo <= 1.15:
                raise StitchDurationError(
                    f"subclip part {adjusted + 1} requires excessive retiming ({tempo:.3f}x)", repair + 1)
            speeds[adjusted] = tempo
    width, height = size["width"], size["height"]
    args, filters, streams = [], [], []
    for i, (video, count) in enumerate(zip(videos, fitted)):
        duration = count / FPS
        speed = speeds[i]
        audio_tempo = f"atempo={speed}," if speed != 1 else ""
        args.extend(["-i", str(video)])
        filters.extend([
            f"[{i}:v:0]setpts=(PTS-STARTPTS)/{speed},fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration={duration},trim=end_frame={count}[v{i}]",
            f"[{i}:a:0]aresample=48000:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"{audio_tempo}apad,atrim=duration={duration},asetpts=PTS-STARTPTS[a{i}]",
        ])
        streams.append(f"[v{i}][a{i}]")
    filters.append(f"{''.join(streams)}concat=n={len(videos)}:v=1:a=1[outv][outa]")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", *args,
                    "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
                    "-map", "[outv]", "-map", "[outa]", "-c:v", "libx264", "-c:a", "aac", "-ar", "48000",
                    "-movflags", "+faststart", str(output)], check=True)
    finished_sec = ffprobe_duration(output)
    if not math.isfinite(finished_sec) or abs(finished_sec - sec) > .1:
        raise StitchDurationError("stitched subclip duration differs from planned shot duration", repair + 1)
    return [count / FPS for count in fitted]


def _stitched_timestamp_part(durations: list[float], evidence: list[str]) -> int | None:
    timestamps = []
    for detail in evidence:
        for match in STITCHED_TIMESTAMP.finditer(detail):
            if clock := match["clock"]:
                timestamp = sum(float(unit) * 60 ** power for power, unit in enumerate(reversed(clock.split(":"))))
            else:
                timestamp = float(match["at"] or match["seconds"])
            if math.isfinite(timestamp):
                timestamps.append(timestamp)
    earliest = min(timestamps, default=None)
    if earliest is None:
        return None
    return next((index for index, end in enumerate(accumulate(durations), 1) if earliest < end), len(durations))


def _stitched_subclip_failure_part(entry: dict, task: dict, issue: str) -> int:
    evidence = [issue]
    visual_issues = task.get("visual_issues")
    if isinstance(visual_issues, list):
        evidence.extend(item["evidence"] for item in visual_issues
                        if isinstance(item, dict) and isinstance(item.get("evidence"), str))
    part_count = len(entry["parts"])
    timed_part = _stitched_timestamp_part([float(part["sec"]) for part in entry["parts"]], evidence)
    if timed_part is not None:
        return timed_part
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
              "failure_categories": list(dict.fromkeys(exc.categories))}
    if isinstance(exc, StitchDurationError):
        record.update(part=exc.part, candidate=str(videos[exc.part - 1].parent.relative_to(film)))
        return record
    non_visual = STITCHED_NON_VISUAL_CATEGORIES.issuperset(exc.categories)
    speech_issue = str(exc).partition("; VLM video review failed:")[0]
    if "asr_meaning" in exc.categories and (non_visual or "ASR meaning failed" in speech_issue):
        durations = task.get("subclip_chain", {}).get("part_durations") or [
            float(part["sec"]) for part in entry["parts"]]
        part = _stitched_timestamp_part(durations, [speech_issue])
        if part is not None:
            record["part"] = part
            record["failure_categories"] = [check for check in record["failure_categories"] if check != "subclip_visual"]
            return record
        return record
    if non_visual or ("asr_meaning" in exc.categories and not _stitched_timestamp_part(
            [float(part["sec"]) for part in entry["parts"]], evidence=[str(exc)])):
        return record

    part_index = _stitched_subclip_failure_part(entry, task, str(exc))
    record.update(part=part_index, stitched_candidate=stitched,
                  failure_categories=list(dict.fromkeys([*exc.categories, "subclip_visual"])))
    try:
        part_take = videos[part_index - 1].parent if len(videos) >= part_index else None
        if part_take is None:
            saved_chain = task["subclip_chain"]
            _, images, voice, meta = _generation_inputs(film, row, provider=None,
                                                        generic_carry=_saved_generic_carry(task))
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
    retry_part = task.get("subclip_retry_part")
    if task or video.is_file():
        if not chain or (_pending_task(film, shot, task) and video.is_file()):
            raise ValueError(f"{shot}: archive the active H3 shot before generating its subclips")
        if (task.get("subclip_retry_part")
                or (chain.get("plan_sha256"), chain.get("base_seed")) != (plan_sha, base_seed)):
            archive_current_shot(film, shot, note="archived before subclip reroll", clear_active=True)
            chain = {}
            task = {}

    videos = []
    try:
        if not chain or not video.is_file():
            _, images, voice, meta = _generation_inputs(
                film, row, provider=provider, generic_carry=True)
            receipts = []
            for index, part in enumerate(entry["parts"], 1):
                part_mode = subclip_plan.part_mode(entry, index, meta["mode"])
                options = {"require_incoming": True} if retry_part is not None and index > retry_part else {}
                receipt, failures = _generate_subclip_part(film, row, part, index, plan_sha, images, voice, meta,
                                                           base_seed, provider, part_mode=part_mode, **options)
                if receipt is None:
                    return failures
                part_video, last = _part_artifacts(film, row, part, index, plan_sha, images, voice, meta,
                                                   base_seed, receipt, part_mode=part_mode)
                receipts.append(receipt)
                videos.append(part_video)
                images[0] = last
            chain = {"plan_sha256": plan_sha, "base_seed": base_seed, "parts": receipts}
            # Lock strict ASR PASS parts against retiming; mild_asr / h3_best_effort may still
            # be tempo-fitted so the chain can land on the planned shot duration.
            passed = set()
            for i, part_video in enumerate(videos, 1):
                if not part_video.with_name("asr.json").is_file():
                    continue
                task_path = part_video.with_name("take.task.json")
                mild = False
                if task_path.is_file():
                    try:
                        take_state = read_strict_json(task_path)
                        mild = bool(take_state.get("mild_asr_accepted")
                                    or take_state.get("audio_source") == "h3_best_effort")
                    except (OSError, ValueError, KeyError, TypeError):
                        mild = False
                if not mild:
                    passed.add(i)
            retryable = {i for i, receipt in enumerate(receipts, 1) if receipt["attempt"] + 1 < MAX_ATTEMPTS}
            video.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".subclip-stitch-", dir=video.parent) as directory:
                output = Path(directory) / "stitched.mp4"
                durations = _stitch_subclips(videos, output, row["sec"], meta["h3_size"],
                                             planned_parts=[part["sec"] for part in entry["parts"]],
                                             asr_passed=passed, retryable=retryable)
                if durations is not None:
                    chain["part_durations"] = durations
                digest = file_sha256(output)
                task = {**meta, "generation_version": SUBCLIP_CHAIN_VERSION, "state": "DOWNLOADED", "shot": shot,
                        "file": str(video), "task_id": f"subclip-{subclip_plan.digest(chain)}",
                        "duration_requested": row["sec"], "download_sha256": digest, "sha256": digest,
                        "subclip_chain": chain}
                _validate_subclip_task(film, row, task)
                _save_task(taskf, task)
                output.replace(video)
        if task.get("acceptance") == "FAIL":
            cats = set(task.get("failure_categories") or [])
            # Hard technical failures stay blocked; secondary whole-shot VLM/ASR after part PASS
            # is re-accepted via the part-trusted stitch path inside accept_downloaded_shot.
            if cats and cats <= {"tool_error", "technical_decode", "duration"}:
                raise AttemptFailed(task["acceptance_error"], *task["failure_categories"])
            if (cats & _STITCHED_SECONDARY_REVIEW_CATS) and _chain_parts_trustworthy(film, row, chain):
                log(shot, "SUBCLIP", "re-accepting stitched shot; part gates already passed")
            else:
                raise AttemptFailed(
                    task.get("acceptance_error") or f"{shot}: subclip acceptance failed",
                    *(task.get("failure_categories") or ["tool_error"]))
        accept_downloaded_shot(film, shot, vlm_provider=provider)
    except ShotStopped:
        raise
    except (PollTimeout, SubmitMissingTaskId):
        raise
    except AttemptFailed as exc:
        # Acceptance persists its evidence to disk in a separate task object.
        if taskf.is_file():
            task = read_strict_json(taskf)
        record = _stitched_subclip_failure_record(film, row, entry, task, video, videos, exc)
        part_index = record.get("part")
        if part_index is not None and "subclip_visual" not in record["failure_categories"]:
            receipt = chain["parts"][part_index - 1]
            if receipt["attempt"] + 1 < MAX_ATTEMPTS:
                if not videos:
                    _, images, voice, meta = _generation_inputs(film, row, provider=None,
                                                                generic_carry=_saved_generic_carry(task))
                    for index, (part, prior) in enumerate(zip(entry["parts"], chain["parts"]), 1):
                        part_video, last = _part_artifacts(
                            film, row, part, index, plan_sha, images, voice, meta, base_seed, prior,
                            part_mode=subclip_plan.part_mode(entry, index, meta["mode"]))
                        videos.append(part_video)
                        if index == part_index:
                            break
                        images[0] = last
                write_json(videos[part_index - 1].with_name("stitch-rejection.json"), {
                    "task_sha256": receipt["task_sha256"], "issue": str(exc), "failure_categories": exc.categories,
                })
                if taskf.is_file():
                    task["subclip_retry_part"] = part_index
                    _save_task(taskf, task)
                record["part_retry_pending"] = True
        return [record]
    archive_current_shot(film, shot, note="accepted H3 subclip chain", clear_active=False)
    return []


def _subclip_stage_failure(shot: str, exc: BaseException):
    try:
        from .automation import StageFailure
    except ImportError:
        from automation import StageFailure
    return StageFailure(
        f"{shot}: {exc}",
        "tool_error",
        evidence={"h3_exhaustion": {
            "ok": False, "shot": shot, "subclip_chain": True,
            "attempts": [{"issues": [str(exc)], "failure_categories": ["tool_error"]}],
        }},
    )


def _current_subclip_plan(film: Path, row: dict) -> dict | None:
    """Load the active subclip plan, clearing stale Part 1 ASR bindings when needed."""
    sid = row["id"]
    try:
        return subclip_plan.current(film, row)
    except ValueError as exc:
        message = str(exc)
        if "Part 1 ASR" in message or "invalid subclip split evidence" in message:
            if subclip_plan.clear_stale_part1_asr_mode(film, row):
                log(sid, "SUBCLIP", "cleared stale Part 1 ASR mode binding")
                try:
                    return subclip_plan.current(film, row)
                except ValueError as retry:
                    raise _subclip_stage_failure(sid, retry) from retry
        raise _subclip_stage_failure(sid, exc) from exc


def _stopped_generation(path: Path, report: dict, shot: str, task: dict, issue: str,
                        categories: list[str]) -> dict:
    attempts = [{"seed": task.get("seed"), "task_id": task.get("task_id"), "issues": [issue],
                 "shot_stopped": True,
                 "failure_categories": categories}]
    _merge_failure_shot(path, report, shot, attempts)
    return {"ok": False, "shot": shot, "failures": str(path), "attempts": attempts, "shot_stopped": True}


def generate(film: Path, *, shots: list[str] | None = None, base_seed: int = 83, provider: str = "auto",
             concurrency: int | None = None, _owned_lock: bool = False) -> dict:
    film = Path(film).resolve()
    try:
        from . import runtime_opts
    except ImportError:
        import runtime_opts  # type: ignore
    workers = runtime_opts.h3_concurrency(concurrency)
    usage_stats().h3_mode = runtime_opts.h3_mode()
    # Parallel fan-out: S01 (bootstrap) serial, then S02–SN under one film lock.
    if (not _owned_lock and workers > 1 and (shots is None or len(shots) > 1)):
        rows = _plan_rows(film, shots)
        if len(rows) > 1:
            bootstrap = next((row["id"] for row in rows if row["id"] == "S01"), rows[0]["id"])
            with _submission_lock(film):
                first = generate(film, shots=[bootstrap], base_seed=base_seed, provider=provider,
                                 concurrency=1, _owned_lock=True)
                if not first.get("ok") or first.get("pending") or first.get("shot_stopped"):
                    return first
                rest = [row["id"] for row in rows if row["id"] != bootstrap]
                if not rest:
                    return first
                from concurrent.futures import ThreadPoolExecutor, as_completed
                from contextlib import nullcontext

                def _one(sid: str) -> dict:
                    _h3_active_limit.value = workers
                    try:
                        return generate(film, shots=[sid], base_seed=base_seed, provider=provider,
                                        concurrency=1, _owned_lock=True)
                    finally:
                        _h3_active_limit.value = 1

                # Temporarily allow up to `workers` in-flight remote tasks.
                merged = {
                    "ok": True, "complete": True, "shots": list(first.get("shots") or [bootstrap]),
                    "skipped": list(first.get("skipped") or []), "reused": dict(first.get("reused") or {}),
                }
                with ThreadPoolExecutor(max_workers=min(workers, len(rest))) as pool:
                    futures = {pool.submit(_one, sid): sid for sid in rest}
                    for fut in as_completed(futures):
                        sid = futures[fut]
                        try:
                            result = fut.result()
                        except Exception as exc:
                            return {"ok": False, "shot": sid, "reason": str(exc)}
                        if result.get("pending"):
                            return result
                        if not result.get("ok") or result.get("shot_stopped"):
                            return result
                        merged["shots"] = list(dict.fromkeys([*merged["shots"], *(result.get("shots") or [sid])]))
                        merged["skipped"] = list(dict.fromkeys([*merged["skipped"], *(result.get("skipped") or [])]))
                        merged["reused"].update(result.get("reused") or {})
                merged["complete"] = all(not accepted_shot_errors(film, row) for row in rows)
                if not _owned_lock:
                    try:
                        merged["h3_usage"] = write_film_usage_report(film)
                    except Exception:
                        pass
                return merged
    selected, skipped, reused = [], [], {}
    path = film / FAILURES_NAME
    lock_cm = contextlib.nullcontext() if _owned_lock else _submission_lock(film)
    with lock_cm:
        pipeline_require(film, "h3_submit")
        rows = _plan_rows(film, shots)
        active_path = active_task_guard(film / "tasks")
        active_shot = None
        if active_path:
            active_shot = (active_path.name.split(".")[0] if active_path.parent == film / "tasks"
                           else active_path.parents[4].name)
            if not any(row["id"] == active_shot for row in rows):
                return {"ok": False, "shot": active_shot, "pending": True,
                        "reason": f"Active task exists outside the current plan: {active_path.name}"}
            rows.sort(key=lambda row: row["id"] != active_shot)
        h3_size = motion_config(film)["h3_size"]
        report = read_strict_json(path) if path.is_file() else {"shots": {}}
        if active_path and active_path.name == "take.task.json":
            task = read_strict_json(active_path)
            try:
                _submit_and_download(film, rows[0], active_path, active_path.with_name("video.mp4"),
                                     task, None, normalize=False)
            except PollPending as exc:
                return {"ok": False, "shot": active_shot, "pending": True, "reason": str(exc)}
            except (PollTimeout, SubmitMissingTaskId) as exc:
                return _stopped_generation(path, report, active_shot, task, str(exc), exc.categories)
            except ShotStopped as exc:
                return _stopped_generation(path, report, active_shot, task, str(exc), exc.categories)
            except AttemptFailed as exc:
                task.update(acceptance="FAIL", acceptance_error=str(exc), failure_categories=exc.categories)
                _save_task(active_path, task)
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
            if shots and sid not in shots and sid != active_shot:
                continue
            selected.append(sid)
            if _autorun_shot_record(film, sid).get("status") == "failed":
                # Stale autorun isolates must not hide an already-accepted take
                # (bootstrap gate / VO-repair resume), but intentional failures stay skipped.
                if not accepted_shot_errors(film, row):
                    skipped.append(sid)
                    _clear_shot_failure(path, report, sid)
                    try:
                        from .automation import mark_shot_passed
                    except ImportError:
                        from automation import mark_shot_passed
                    mark_shot_passed(film, sid, stage="h3_video")
                    continue
                # Hard-cap isolates: still try duration-grid keep / mild native keep / subclip
                # best-effort so a gate relaxation can recover without reburning H3 quota.
                try:
                    if _try_accept_duration_grid_take(film, sid, provider=provider):
                        log(sid, "DURATION_KEEP", f"H3-grid/trimable overrun accepted for {sid}")
                        _clear_shot_failure(path, report, sid)
                        try:
                            from .automation import mark_shot_passed
                        except ImportError:
                            from automation import mark_shot_passed
                        mark_shot_passed(film, sid, stage="h3_video")
                        continue
                except (AttemptFailed, ShotStopped, PollPending, ReviewSchemaError, OSError, ValueError,
                        KeyError, TypeError, subprocess.SubprocessError) as keep_exc:
                    log(sid, "DURATION_KEEP", f"failed-isolate keep skipped: {keep_exc}")
                try:
                    best = apply_h3_best_effort(film, sid, provider=provider)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                        subprocess.SubprocessError) as best_exc:
                    log(sid, "H3_BEST_EFFORT", f"failed-isolate keep failed: {best_exc}")
                    best = None
                if best and best.get("ok"):
                    log(sid, "H3_BEST_EFFORT",
                        f"coverage={best.get('coverage')} cer={best.get('cer')}")
                    _clear_shot_failure(path, report, sid)
                    continue
                # Subclip plans: re-enter the chain so mild ASR keep / stitch can finish.
                task_probe = film / "tasks" / f"{sid}.task.json"
                probe = read_strict_json(task_probe) if task_probe.is_file() else {}
                if _pending_task(film, sid, probe):
                    continue
                # Fall through into the normal generation path for both subclip and whole-shot
                # isolates so soft-accept / capped regenerations can still run.

            if not accepted_shot_errors(film, row):
                skipped.append(sid)
                _clear_shot_failure(path, report, sid)
                try:
                    from .automation import mark_shot_passed
                except ImportError:
                    from automation import mark_shot_passed
                mark_shot_passed(film, sid, stage="h3_video")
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
                            try:
                                from .automation import mark_shot_passed
                            except ImportError:
                                from automation import mark_shot_passed
                            mark_shot_passed(film, sid, stage="h3_video")
                            continue
                if sid in outcome_locked:
                    raise ValueError(f"{sid}: protected accepted take is unavailable during visible outcome repair")
                if sid in locked:
                    raise ValueError(f"{sid}: protected accepted take is unavailable during VO repair")
                taskf = film / "tasks" / f"{sid}.task.json"
                active = read_strict_json(taskf) if taskf.is_file() else {}
                items = load_candidates(film)["shots"].get(sid, {}).get("items", [])
                if active.get("poll_deadlines", 0) >= 2 or active.get("review_schema_failures", 0) >= 2:
                    return _stopped_generation(path, report, sid, active,
                                               active.get("acceptance_error") or active["error"], ["tool_error"])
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
                    if rechecked.get("pending"):
                        return {"ok": False, "shot": sid, "pending": True, "reason": rechecked["pending"]}
                    if rechecked.get("schema_stopped"):
                        return _stopped_generation(path, report, sid, used, rechecked["schema_stopped"], ["tool_error"])
                    if not rechecked["candidate_id"]:
                        raise ValueError(f"{sid}: saved whole-shot speech i2v could not be reused")
                    reused[sid] = rechecked["candidate_id"]
                    _clear_shot_failure(path, report, sid)
                    continue
                split = None
                if not (resume_i2v or _pending_task(film, sid, active)):
                    split = _current_subclip_plan(film, row)
                if split is not None:
                    try:
                        attempts = _generate_subclip_chain(film, row, split, base_seed, provider)
                    except PollPending as exc:
                        return {"ok": False, "shot": sid, "pending": True, "reason": str(exc)}
                    except (PollTimeout, SubmitMissingTaskId) as exc:
                        return _stopped_generation(path, report, sid, active, str(exc), exc.categories)
                    except ReviewSchemaError as exc:
                        active = read_strict_json(taskf)
                        if active["review_schema_failures"] == 1:
                            return {"ok": False, "shot": sid, "pending": True, "reason": str(exc)}
                        return _stopped_generation(path, report, sid, active, str(exc), ["tool_error"])
                    except ShotStopped as exc:
                        return _stopped_generation(path, report, sid, active, str(exc), exc.categories)
                    if attempts:
                        if attempts[-1].get("part_retry_pending"):
                            return {"ok": False, "shot": sid, "pending": True, "reason": attempts[-1]["issues"][0],
                                    "attempts": attempts, "subclip_chain": True}
                        # Subclip parts exhausted: still try whole-shot mild native keep before FAIL.
                        try:
                            best = apply_h3_best_effort(film, sid, provider=provider)
                        except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                                subprocess.SubprocessError) as best_exc:
                            log(sid, "H3_BEST_EFFORT", f"subclip-exhausted keep failed: {best_exc}")
                            best = None
                        if best and best.get("ok"):
                            log(sid, "H3_BEST_EFFORT",
                                f"coverage={best.get('coverage')} cer={best.get('cer')}")
                            _clear_shot_failure(path, report, sid)
                            continue
                        _merge_failure_shot(path, report, sid, attempts)
                        return {"ok": False, "shot": sid, "failures": str(path), "attempts": attempts,
                                "subclip_chain": True}
                    _clear_shot_failure(path, report, sid)
                    continue
                rechecked = ({"candidate_id": None, "tool_errors": []}
                             if resume_i2v or _pending_task(film, sid, active) else
                             _recheck_shot(film, row, provider, h3_size=h3_size))
                if rechecked.get("pending"):
                    return {"ok": False, "shot": sid, "pending": True, "reason": rechecked["pending"]}
                if rechecked.get("schema_stopped"):
                    return _stopped_generation(path, report, sid, active, rechecked["schema_stopped"], ["tool_error"])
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
                        # If prior visual-pass takes already exhausted the mild ASR budget,
                        # cut to Doubao TTS before spending another H3 generation. Also prefer
                        # TTS over burning the final hard-cap slot when at least one mild take exists.
                        prior_task = next(
                            (
                                read_strict_json(film / item["task"])
                                for item in reversed(items)
                                if item.get("task") and (film / item["task"]).is_file()
                                and set(item.get("failure_categories") or []) <= {"asr_meaning", "audio"}
                                and item.get("visual_status") == "PASS"
                            ),
                            {},
                        )
                        cap = video_attempt_cap(film, sid)
                        used = video_attempts_used(film, sid, items, active)
                        prefer_tts = bool(prior_task) and tts_fallback_enabled() and (
                            should_trigger_tts_fallback(
                                film, sid, prior_task, categories=prior_task.get("failure_categories"))
                            or should_trigger_tts_before_hard_cap(film, sid, used=used, cap=cap)
                        )
                        if prefer_tts:
                            try:
                                tts_result = apply_tts_fallback(film, sid, provider=provider)
                            except (DoubaoTTSError, OSError, ValueError, KeyError, TypeError, RuntimeError,
                                    subprocess.SubprocessError) as tts_exc:
                                log(sid, "TTS_FALLBACK", f"pre-submit TTS failed: {tts_exc}")
                            else:
                                if tts_result.get("ok"):
                                    log(sid, "TTS_FALLBACK",
                                        f"speaker={tts_result.get('tts_speaker')} "
                                        f"cache={tts_result.get('tts_cache_key')}")
                                    _clear_shot_failure(path, report, sid)
                                    break
                        try:
                            submission = _submission_inputs(film, row, items, provider, base_seed=base_seed)
                        except SpeechRetryStopped as stop:
                            if tts_fallback_enabled():
                                try:
                                    tts_result = apply_tts_fallback(film, sid, provider=provider)
                                except (DoubaoTTSError, OSError, ValueError, KeyError, TypeError, RuntimeError,
                                        subprocess.SubprocessError) as tts_exc:
                                    log(sid, "TTS_FALLBACK", f"speech-ladder exhausted; TTS failed: {tts_exc}")
                                    tts_result = None
                                if tts_result and tts_result.get("ok"):
                                    log(sid, "TTS_FALLBACK",
                                        f"speaker={tts_result.get('tts_speaker')} "
                                        f"cache={tts_result.get('tts_cache_key')}")
                                    _clear_shot_failure(path, report, sid)
                                    break
                            try:
                                best = apply_h3_best_effort(film, sid, provider=provider)
                            except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                                    subprocess.SubprocessError) as best_exc:
                                log(sid, "H3_BEST_EFFORT", f"speech-ladder exhausted; native keep failed: {best_exc}")
                                return _write_speech_retry_report(film, sid, stop)
                            if best.get("ok"):
                                log(sid, "H3_BEST_EFFORT",
                                    f"coverage={best.get('coverage')} cer={best.get('cer')}")
                                _clear_shot_failure(path, report, sid)
                                break
                            return _write_speech_retry_report(film, sid, stop)
                        except ShotStopped as exc:
                            return _stopped_generation(path, report, sid, active, str(exc), exc.categories)
                        version, _, meta = submission
                        prompt_hashes = {meta["prompt_sha256"]} | _historical_prompt_hashes(film, row, version, meta)
                        alternate_sha = _alternate_audio_prompt_sha(film, row, version, meta)
                        if alternate_sha is not None:
                            prompt_hashes.add(alternate_sha)
                        if meta.get("mixed_visual_retry"):
                            prompt_hashes.add(meta["speech_prompt_sha256"])
                        visual_retry = "retry_corrections" in meta and not meta.get("mixed_visual_retry")
                        failed = [item for item in items if item.get("issues")
                                  and (item.get("prompt_sha256") in prompt_hashes or
                                       item.get("speech_prompt_sha256") in prompt_hashes or
                                       visual_retry and item.get("frame_sha256") == meta["frame_sha256"])
                                  and item.get("h3_size", IMPLICIT_TASK_H3_SIZE) == meta["h3_size"]
                                  and (_attempt_base_seed(item) == base_seed if visual_retry else
                                       (item.get("generation") or {}).get("base_seed") == base_seed)]
                        attempt = 1 + max(((item.get("generation") or {}).get("attempt", 0) for item in failed),
                                          default=-1)
                        if visual_retry:
                            attempt = max(attempt, len({(item["prompt_sha256"], item.get("task_id"), item["seed"])
                                                        for item in failed}))
                        # Speech-ladder versions keep a per-prompt counter, but the shot-level
                        # video_attempts ledger still hard-caps total H3 submits (4, or 5 after the
                        # single vo_words / visual rollback). Visual and motion retries share that
                        # same shot quota — a new seed, frame, size, or prompt version cannot reopen it.
                        speech_ladder = (not visual_retry
                                         and meta.get("generation_version") in BEAT_PROMPT_VERSIONS)
                        cap = video_attempt_cap(film, sid)
                        used = video_attempts_used(film, sid, items, active)
                        per_prompt_exhausted = attempt >= (MAX_ATTEMPTS if speech_ladder else cap)
                        shot_cap_exhausted = used >= cap
                        if per_prompt_exhausted or shot_cap_exhausted:
                            # Duration false-positive: short beats often land on H3 frame-grid
                            # (e.g. 0.958→1.625). Re-accept when the new gate would pass.
                            recovered = _try_accept_duration_grid_take(film, sid, provider=provider)
                            if recovered:
                                log(sid, "DURATION_KEEP", f"H3-grid/trimable overrun accepted for {sid}")
                                _clear_shot_failure(path, report, sid)
                                break
                            # Native-H3 first: keep the mildest visual-PASS take instead of TTS / VO rollback.
                            try:
                                best = apply_h3_best_effort(film, sid, provider=provider)
                            except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                                    subprocess.SubprocessError) as best_exc:
                                log(sid, "H3_BEST_EFFORT", f"hard-cap keep failed: {best_exc}")
                                best = None
                            if best and best.get("ok"):
                                log(sid, "H3_BEST_EFFORT",
                                    f"coverage={best.get('coverage')} cer={best.get('cer')}")
                                _clear_shot_failure(path, report, sid)
                                break
                            if tts_fallback_enabled():
                                try:
                                    tts_result = apply_tts_fallback(film, sid, provider=provider)
                                except (DoubaoTTSError, OSError, ValueError, KeyError, TypeError, RuntimeError,
                                        subprocess.SubprocessError) as tts_exc:
                                    log(sid, "TTS_FALLBACK", f"hard-cap TTS failed: {tts_exc}")
                                    tts_result = None
                                if tts_result and tts_result.get("ok"):
                                    log(sid, "TTS_FALLBACK",
                                        f"speaker={tts_result.get('tts_speaker')} "
                                        f"cache={tts_result.get('tts_cache_key')}")
                                    _clear_shot_failure(path, report, sid)
                                    break
                            pool = failed or [item for item in items if item.get("issues")] or [{
                                "seed": base_seed, "video": "", "task": "", "issues": ["video attempt cap reached"],
                                "failure_categories": ["tool_error"],
                            }]
                            exhausted_sha = pool[-1].get("prompt_sha256") if visual_retry else meta["prompt_sha256"]
                            attempts = [
                                {"seed": item.get("seed"), "candidate": item.get("video") or item.get("task"),
                                 "issues": item.get("issues") or ["video attempt cap reached"],
                                 "task_id": item.get("task_id"),
                                 "failure_categories": item.get("failure_categories", ["tool_error"])}
                                for item in pool
                            ]
                            _merge_failure_shot(path, report, sid, attempts)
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
                    except (PollTimeout, SubmitMissingTaskId) as exc:
                        failed_task = read_strict_json(taskf) if taskf.is_file() else {}
                        return _stopped_generation(path, report, sid, failed_task, str(exc), exc.categories)
                    except PollPending as exc:
                        return {"ok": False, "shot": sid, "pending": True, "reason": str(exc)}
                    except ReviewSchemaError as exc:
                        failed_task = read_strict_json(taskf)
                        if failed_task["review_schema_failures"] == 1:
                            return {"ok": False, "shot": sid, "pending": True, "reason": str(exc)}
                        return _stopped_generation(path, report, sid, failed_task, str(exc), ["tool_error"])
                    except ShotStopped as exc:
                        failed_task = read_strict_json(taskf) if taskf.is_file() else {}
                        return _stopped_generation(path, report, sid, failed_task, str(exc), exc.categories)
                    except AttemptFailed as exc:
                        failed_task = read_strict_json(taskf)
                        if failed_task.get("speech_i2v"):
                            item = archive_current_shot(film, sid, note="failed H3 attempt", issues=[str(exc)],
                                                        clear_active=True)
                            return _write_speech_i2v_failure(film, sid, failed_task, item)
                        if should_trigger_tts_fallback(film, sid, failed_task, categories=exc.categories):
                            # Keep the visual-pass take on disk for remux, then accept via TTS.
                            issues = ([str(exc)] if "beat" in row else failed_task.get("visual_issues") or [str(exc)])
                            visual_status = "PASS" if not failed_task.get("visual_issues") else None
                            if failed_task.get("candidate_visual_review", {}).get("status") == "PASS":
                                visual_status = "PASS"
                            archive_current_shot(
                                film, sid, note="failed H3 attempt before TTS fallback", issues=issues,
                                clear_active=False, visual_status=visual_status,
                            )
                            try:
                                tts_result = apply_tts_fallback(film, sid, provider=provider)
                            except (DoubaoTTSError, OSError, ValueError, KeyError, TypeError, RuntimeError,
                                    subprocess.SubprocessError) as tts_exc:
                                log(sid, "TTS_FALLBACK", f"trigger failed: {tts_exc}")
                                items = load_candidates(film)["shots"][sid]["items"]
                            else:
                                if tts_result.get("ok"):
                                    log(sid, "TTS_FALLBACK",
                                        f"speaker={tts_result.get('tts_speaker')} "
                                        f"cache={tts_result.get('tts_cache_key')}")
                                    _clear_shot_failure(path, report, sid)
                                    break
                                items = load_candidates(film)["shots"][sid]["items"]
                        else:
                            issues = ([str(exc)] if "beat" in row else failed_task.get("visual_issues") or [str(exc)])
                            visual_status = None
                            if not failed_task.get("visual_issues") and set(exc.categories) <= {"asr_meaning", "audio"}:
                                visual_status = "PASS"
                            archive_current_shot(film, sid, note="failed H3 attempt", issues=issues,
                                                 clear_active=attempt + 1 < MAX_ATTEMPTS,
                                                 visual_status=visual_status)
                            items = load_candidates(film)["shots"][sid]["items"]
                    else:
                        break
            _clear_shot_failure(path, report, sid)
        complete = all(not accepted_shot_errors(film, row) for row in rows)
    result = {"ok": True, "shots": selected, "skipped": skipped, "reused": reused, "complete": complete}
    if not _owned_lock:
        try:
            result["h3_usage"] = write_film_usage_report(film)
        except Exception:
            pass
    return result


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
