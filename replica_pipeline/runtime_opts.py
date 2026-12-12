"""Runtime knobs for Stage 4/5 speedups (concurrency + soft-accept helpers)."""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# After S01 PERSON-LOCK, fan out remaining stills; 4 covers a typical 5-shot film in one wave.
DEFAULT_STILLS_CONCURRENCY = 4
# Keep 2 as a local-H3 prequeue buffer: while shot A is downloaded/WhisperX/VLM'd, shot B stays on GPU.
DEFAULT_H3_CONCURRENCY_LOCAL = 2
DEFAULT_H3_CONCURRENCY_ONLINE = 5
# Backward-compatible alias: local profile default.
DEFAULT_H3_CONCURRENCY = DEFAULT_H3_CONCURRENCY_LOCAL
# night_batch Stage 5 concurrent films: exclusive locally; modest fan-out online.
DEFAULT_H3_BATCH_SLOTS_LOCAL = 1
DEFAULT_H3_BATCH_SLOTS_ONLINE = 2
DEFAULT_H3_BATCH_SLOTS = DEFAULT_H3_BATCH_SLOTS_LOCAL
DEFAULT_H3_MODE = "local"
VALID_H3_MODES = frozenset({"local", "online"})

# Process-wide CLI override (set by pipeline entry points). Env H3_MODE is the fallback.
_cli_h3_mode: str | None = None
_cli_h3_mode_guard = threading.Lock()

# Visual categories that may be demoted after the first failed take / at exhaustion.
SOFT_ACTION_CATEGORIES = frozenset({
    "job_achieved", "action_match", "beat_action", "completed_pose", "beat_intent",
})
# Never soft-pass these during normal acceptance.
HARD_VISUAL_CATEGORIES = frozenset({
    "structure_hallucination", "low_motion_loop", "impossible_contact",
    "identity", "person", "product_not_visible", "captions", "size_out_of_tolerance",
})
# size_out_of_tolerance stays hard for real scale breaks (bags, worn goods).
# Small products and finger-occluded measurements emit not_measurable instead,
# so they never enter this set and are not best-effort-hard failures.
# At H3_BEST_EFFORT exhaustion only: mild hold/loop / composition amplitude may soft-pass
# when product structure and person identity stay intact (no true hard 穿帮).
BEST_EFFORT_SOFTENABLE_HARD = frozenset({
    "low_motion_loop",
})
# True hard failures that must never soft-pass even at best-effort.
BEST_EFFORT_HARD_VISUAL = HARD_VISUAL_CATEGORIES - BEST_EFFORT_SOFTENABLE_HARD

_ledger_locks: dict[str, threading.RLock] = {}
_ledger_guard = threading.Lock()


def stills_concurrency(value: int | None = None) -> int:
    if value is not None:
        return max(1, int(value))
    env = os.environ.get("REPLICA_STILLS_CONCURRENCY", "").strip()
    if env.isdigit():
        return max(1, int(env))
    return DEFAULT_STILLS_CONCURRENCY


def normalize_h3_mode(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if not raw:
        return DEFAULT_H3_MODE
    if raw not in VALID_H3_MODES:
        raise ValueError(f"Invalid H3 mode {value!r}; expected local|online")
    return raw


def set_h3_mode(mode: str | None) -> str:
    """Install CLI/process override for H3 mode (None clears back to env/default)."""
    global _cli_h3_mode
    resolved = None if mode is None else normalize_h3_mode(mode)
    with _cli_h3_mode_guard:
        _cli_h3_mode = resolved
    return h3_mode()


def h3_mode(value: str | None = None) -> str:
    """Resolve H3 mode: explicit arg > CLI override > env H3_MODE > local."""
    if value is not None:
        return normalize_h3_mode(value)
    with _cli_h3_mode_guard:
        if _cli_h3_mode is not None:
            return _cli_h3_mode
    return normalize_h3_mode(os.environ.get("H3_MODE"))


def h3_concurrency(value: int | None = None, *, mode: str | None = None) -> int:
    """Per-film H3 workers. Explicit/CLI/env beat mode profile defaults (local=2, online=5)."""
    if value is not None:
        return max(1, int(value))
    env = os.environ.get("REPLICA_H3_CONCURRENCY", "").strip()
    if env.isdigit():
        return max(1, int(env))
    resolved = h3_mode(mode)
    if resolved == "online":
        return DEFAULT_H3_CONCURRENCY_ONLINE
    return DEFAULT_H3_CONCURRENCY_LOCAL


def h3_batch_slots(value: int | None = None, *, mode: str | None = None) -> int:
    """night_batch concurrent Stage 5 films. Explicit/env beat profile (local=1, online=2)."""
    if value is not None:
        return max(1, int(value))
    env = os.environ.get("REPLICA_H3_BATCH_SLOTS", "").strip()
    if env.isdigit():
        return max(1, int(env))
    resolved = h3_mode(mode)
    if resolved == "online":
        return DEFAULT_H3_BATCH_SLOTS_ONLINE
    return DEFAULT_H3_BATCH_SLOTS_LOCAL


def apply_h3_mode_profile(mode: str | None = None, *,
                          h3_concurrency_cli: int | None = None,
                          h3_batch_slots_cli: int | None = None) -> dict:
    """Resolve mode + linked defaults; CLI knobs still override individual profile values."""
    resolved = set_h3_mode(mode) if mode is not None else h3_mode()
    return {
        "h3_mode": resolved,
        "h3_concurrency": h3_concurrency(h3_concurrency_cli, mode=resolved),
        "h3_batch_slots": h3_batch_slots(h3_batch_slots_cli, mode=resolved),
    }


def ledger_lock(film: Path) -> threading.RLock:
    key = str(Path(film).resolve())
    with _ledger_guard:
        lock = _ledger_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _ledger_locks[key] = lock
        return lock


@contextmanager
def locked_ledger(film: Path) -> Iterator[threading.RLock]:
    lock = ledger_lock(film)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


def only_soft_action_failures(categories) -> bool:
    cats = {str(c) for c in (categories or []) if c}
    if not cats or cats & HARD_VISUAL_CATEGORIES:
        return False
    # Allow soft action flags plus harmless wrappers from stitch/review plumbing.
    allowed = SOFT_ACTION_CATEGORIES | {"gate_error", "subclip_visual"}
    return bool(cats & SOFT_ACTION_CATEGORIES) and cats <= allowed


def best_effort_visual_acceptable(categories) -> bool:
    """Whether exhausted H3_BEST_EFFORT may soft-pass these visual categories.

    Keeps structure/person/product hard fails blocking. Allows soft micro-action
    misses and mild low_motion_loop (static hold on a showcase cut) without a
    true 穿帮.
    """
    cats = {str(c) for c in (categories or []) if c}
    if not cats:
        return True
    if cats & BEST_EFFORT_HARD_VISUAL:
        return False
    benign = (
        SOFT_ACTION_CATEGORIES
        | BEST_EFFORT_SOFTENABLE_HARD
        | {"gate_error", "subclip_visual", "asr_meaning", "audio"}
    )
    return cats <= benign


def unexpected_speech_only(issues) -> bool:
    items = [str(i) for i in (issues or [])]
    if not items:
        return False
    return all(
        "unexpected speech on silent shot" in item
        or item.strip() == "unexpected speech on silent shot"
        for item in items
    )


def simplify_action_job(job: str) -> str:
    """Collapse multi-step handling into a single stable showcase action."""
    text = (job or "").strip()
    if not text:
        return (
            "Hold the product steady in clear view and keep its appearance and structure unchanged."
        )
    # Prefer a short hold/show directive when the prior job was a multi-step sequence.
    return (
        "Keep a single clear product showcase: hold or present the item so its physical "
        "structure stays fully visible and unchanged; finish with a steady readable pose. "
        f"Original intent (simplified): {text[:180]}"
    )


# Dark / purple / black drawstring bags often fail beat_intent solely because the open
# cavity reads as a black void under indoor light — not a structure break.
DARK_CAVITY_LIGHTING_TIP = (
    "Tilt the open mouth slightly toward indoor natural light / a bright window while "
    "keeping it facing the lens, then hold once the light reveals the inner walls and floor "
    "of the storage cavity (do not invent new straps or hardware)."
)

# Explicit open-mouth / interior-cavity wording only. Broad "dark" or "unreadable"
# cues (看不清, 阴影, interior, storage space, too dark) must not fire this path.
_DARK_CAVITY_CUES = (
    "cavity", "compartment floor", "inner walls", "open mouth",
    "内腔", "腔体", "开口内部",
)
GENERIC_SUBJECT_LIGHTING_TIP = (
    "Brighten the subject so its outline and front surface read clearly under even indoor light."
)
_GENERIC_DARK_CUES = (
    "看不清", "阴影", "偏暗", "too dark", "unreadable", "hard to read", "hard to see",
)


def dark_cavity_evidence(text: str | None) -> bool:
    blob = str(text or "").lower()
    if not blob.strip():
        return False
    return any(cue in blob for cue in _DARK_CAVITY_CUES)


def dark_cavity_visual_failure(categories, issues=None, evidence: str | None = None) -> bool:
    """True when the only soft visual miss is a dark/underlit open-cavity read."""
    if not only_soft_action_failures(categories):
        return False
    parts: list[str] = []
    if evidence:
        parts.append(str(evidence))
    for item in issues or []:
        if isinstance(item, dict):
            parts.append(str(item.get("evidence") or item.get("fix") or item.get("check") or ""))
        else:
            parts.append(str(item))
    return dark_cavity_evidence(" ".join(parts))


def with_dark_cavity_lighting_tip(message: str) -> str:
    text = (message or "").strip()
    tip = DARK_CAVITY_LIGHTING_TIP
    if tip in text:
        return text
    if not text:
        return tip
    return f"{text} Retry fix: {tip}"


def generic_dark_read(text: str | None) -> bool:
    """Dark or unreadable subject without an explicit open-cavity cue."""
    blob = str(text or "").lower()
    if not blob.strip():
        return False
    return any(cue in blob for cue in _GENERIC_DARK_CUES)


def with_generic_subject_lighting_tip(message: str) -> str:
    text = (message or "").strip()
    tip = GENERIC_SUBJECT_LIGHTING_TIP
    if tip in text:
        return text
    if not text:
        return tip
    return f"{text} Retry fix: {tip}"
