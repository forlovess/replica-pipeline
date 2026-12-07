"""Failure signatures and a per-film ledger of recovery actions."""

from __future__ import annotations

import hashlib
from pathlib import Path

try:
    from .script_lint import read_strict_json, speech_chars
    from .vlm_review import write_json
except ImportError:
    from script_lint import read_strict_json, speech_chars
    from vlm_review import write_json

RECOVERY_NAME = "qa/RECOVERY.json"


def failure_signature(stage: str, shot: str, plan_identity: str, categories: list[str]) -> dict:
    return {
        "stage": stage,
        "shot": shot or "",
        "plan_identity": plan_identity,
        "categories": sorted(set(categories)),
    }


def plan_identity(frame_sha256: str, spoken: str) -> str:
    return hashlib.sha256(f"{frame_sha256}\n{speech_chars(spoken)}".encode("utf-8")).hexdigest()


def already_used(ledger: dict, signature: dict, action: str) -> bool:
    return any(
        use["signature"] == signature and use["action"] == action
        for use in ledger["uses"]
    )


def record_use(ledger: dict, signature: dict, action: str, *, verdict: str) -> dict:
    if verdict not in ("pass", "fail"):
        raise ValueError("verdict must be pass or fail")
    ledger["uses"].append({"signature": signature, "action": action, "verdict": verdict})
    return ledger


def circuit_open(ledger: dict, signature: dict) -> bool:
    matching = [use for use in ledger["uses"] if use["signature"] == signature]
    return len(matching) >= 2 or any(use["verdict"] == "fail" for use in matching)


def load_ledger(film: Path) -> dict:
    """Read the film's ledger, falling back to empty for unreadable or invalid data."""
    try:
        ledger = read_strict_json(film / RECOVERY_NAME)
    except ValueError:
        return {"uses": []}
    uses = ledger.get("uses")
    if not isinstance(uses, list) or not all(
        isinstance(use, dict)
        and isinstance(use.get("signature"), dict)
        and isinstance(use.get("action"), str)
        and use.get("verdict") in ("pass", "fail")
        for use in uses
    ):
        return {"uses": []}
    return ledger


def save_ledger(film: Path, ledger: dict) -> None:
    write_json(film / RECOVERY_NAME, ledger)
