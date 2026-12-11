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
DEFAULT_H3_CONCURRENCY = 2

# Visual categories that may be demoted after the first failed take / at exhaustion.
SOFT_ACTION_CATEGORIES = frozenset({
    "job_achieved", "action_match", "beat_action", "completed_pose", "beat_intent",
})
# Never soft-pass these.
HARD_VISUAL_CATEGORIES = frozenset({
    "structure_hallucination", "low_motion_loop", "impossible_contact",
    "identity", "person", "product_not_visible", "captions", "size_out_of_tolerance",
})

_ledger_locks: dict[str, threading.RLock] = {}
_ledger_guard = threading.Lock()


def stills_concurrency(value: int | None = None) -> int:
    if value is not None:
        return max(1, int(value))
    env = os.environ.get("REPLICA_STILLS_CONCURRENCY", "").strip()
    if env.isdigit():
        return max(1, int(env))
    return DEFAULT_STILLS_CONCURRENCY


def h3_concurrency(value: int | None = None) -> int:
    if value is not None:
        return max(1, int(value))
    env = os.environ.get("REPLICA_H3_CONCURRENCY", "").strip()
    if env.isdigit():
        return max(1, int(env))
    return DEFAULT_H3_CONCURRENCY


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
            "Hold the product steady in clear view; show the dual backpack structure "
            "(top handle, two shoulder straps, hardware) without inventing new straps."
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

_DARK_CAVITY_CUES = (
    "cavity", "nearly black", "compartment floor", "inner walls", "interior",
    "storage space", "empty storage", "too dark", "pitch black", "black void",
    "偏暗", "内腔", "腔体", "看不清", "阴影", "内部空间", "收纳",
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
