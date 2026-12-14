"""Stage-4 still image API usage ledger (mirrors H3-USAGE, no secrets)."""
from __future__ import annotations

import json
import math
import os
import threading
from contextlib import contextmanager
from pathlib import Path

try:
    from . import artifact_io
except ImportError:
    import artifact_io  # type: ignore

USAGE_NAME = "qa/STILL-USAGE.json"


class StillUsageStats:
    """Thread-safe still-image call counters; never stores API key material."""

    __slots__ = ("_lock", "provider_calls", "calls", "failed_calls", "retry_calls")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.provider_calls: dict[str, int] = {}
        self.calls = 0
        self.failed_calls = 0
        self.retry_calls = 0

    def record_call(self, *, provider: str, ok: bool, retry: bool = False) -> None:
        name = str(provider or "unknown").strip() or "unknown"
        with self._lock:
            self.calls += 1
            if not ok:
                self.failed_calls += 1
            if retry:
                self.retry_calls += 1
            self.provider_calls[name] = int(self.provider_calls.get(name) or 0) + 1

    def merge(self, other: "StillUsageStats | dict | None") -> None:
        if other is None:
            return
        data = other.as_dict() if isinstance(other, StillUsageStats) else other
        if not isinstance(data, dict):
            return
        with self._lock:
            self.calls += int(data.get("calls") or 0)
            self.failed_calls += int(data.get("failed_calls") or 0)
            self.retry_calls += int(data.get("retry_calls") or 0)
            providers = data.get("provider_calls") or data.get("providers") or {}
            if isinstance(providers, dict):
                for key, value in providers.items():
                    name = str(key or "unknown")
                    self.provider_calls[name] = int(self.provider_calls.get(name) or 0) + int(value or 0)

    def as_dict(self) -> dict:
        with self._lock:
            providers = dict(sorted(self.provider_calls.items()))
            # Prefer a single primary provider label for report headers.
            primary = next(iter(providers), "")
            return {
                "provider": primary,
                "providers": providers,
                "provider_calls": providers,
                "calls": self.calls,
                "failed_calls": self.failed_calls,
                "retry_calls": self.retry_calls,
                "estimated_cost_yuan": estimate_still_cost(calls=self.calls),
                "unit_price": _unit_price_raw(),
                "unit_price_per": "call",
            }


_usage_guard = threading.Lock()
_usage_stats = StillUsageStats()


def _unit_price_raw() -> float | None:
    raw = os.environ.get("REPLICA_STILL_UNIT_PRICE", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def estimate_still_cost(*, calls: int) -> float | str:
    """Estimated yuan from REPLICA_STILL_UNIT_PRICE (yuan per successful+failed API call)."""
    price = _unit_price_raw()
    if price is None:
        return "N/A"
    return round(price * int(calls or 0), 4)


def usage_stats() -> StillUsageStats:
    with _usage_guard:
        return _usage_stats


def reset_usage_stats() -> StillUsageStats:
    global _usage_stats
    with _usage_guard:
        _usage_stats = StillUsageStats()
        return _usage_stats


_retry_local = threading.local()


@contextmanager
def retrying(active: bool = True):
    """Mark edit_image calls inside this block as redraw retries."""
    previous = bool(getattr(_retry_local, "on", False))
    _retry_local.on = bool(active)
    try:
        yield
    finally:
        _retry_local.on = previous


def record_call(*, provider: str, ok: bool, retry: bool | None = None) -> None:
    if retry is None:
        retry = bool(getattr(_retry_local, "on", False))
    usage_stats().record_call(provider=provider, ok=ok, retry=bool(retry))



def write_film_usage_report(film: Path, stats: dict | None = None) -> dict:
    blob = stats if isinstance(stats, dict) else usage_stats().as_dict()
    path = Path(film) / USAGE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact_io.atomic_write_text(path, json.dumps(blob, ensure_ascii=False, indent=2) + "\n")
    return blob


def load_film_usage(film: Path) -> dict:
    path = Path(film) / USAGE_NAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
