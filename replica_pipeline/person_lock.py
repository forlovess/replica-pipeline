"""Film-level presenter consistency (same remake person across shots).

Do not freely reinvent the presenter each cut. Once the remake person is
set (usually the accepted S01 still), later shots must stay that person:
same gender / age band / hair / outfit / recognizable likeness.

- Initial cast still follows source notes in `presenter-place.md`
  (do not invent a new beauty type / place).
- Continuity authority for S02+ is the **remake canon still**, not
  pixel-matching the source face, and not a fresh improvisation.

Degree: same remake person continuity — not source face-ID, not free casting.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

REQUIRED_TRAITS = ("gender", "apparent_age", "hair", "outfit")
TRAIT_NOT_VISIBLE = "not visible"
HANDS_ONLY_MODE = "hands_only"
_HANDS_ONLY_MODES = frozenset({
    "hands_only", "tabletop_hands", "no_presenter", "product_only",
})


def _mode_token(value: object) -> str:
    return str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")


def is_hands_only_lock(data: object) -> bool:
    """True when a lock or kit payload explicitly marks no presenter / hands-only."""
    if not isinstance(data, dict):
        return False
    if _mode_token(data.get("presenter_mode")) in _HANDS_ONLY_MODES:
        return True
    if data.get("presenter_required") is False or data.get("hands_only") is True or data.get("no_presenter") is True:
        return True
    presenter = data.get("presenter")
    if isinstance(presenter, dict) and presenter is not data:
        return is_hands_only_lock(presenter)
    return False


def payload_marks_hands_only(payload: object) -> bool:
    return is_hands_only_lock(payload)


def all_shots_presenter_hidden(rows: object) -> bool:
    """Every shot beat has presenter_visible False. Empty or mixed rows are not hands-only."""
    if not isinstance(rows, list) or not rows:
        return False
    for row in rows:
        beat = row.get("beat") if isinstance(row, dict) else None
        if not isinstance(beat, dict) or beat.get("presenter_visible") is not False:
            return False
    return True


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_person_lock(
    *,
    canon_still: str,
    traits: dict[str, str],
    shots: dict[str, str],
    place: str | None = None,
    presenter_place_md: str = "qa/presenter-place.md",
    note: str = "",
    hands_only: bool = False,
) -> dict[str, Any]:
    supplied = traits if isinstance(traits, dict) else {}
    if hands_only:
        cleaned = {}
        for key in REQUIRED_TRAITS:
            raw = supplied.get(key)
            text = raw.strip() if isinstance(raw, str) else ""
            cleaned[key] = text or TRAIT_NOT_VISIBLE
    else:
        missing = [k for k in REQUIRED_TRAITS if not (supplied.get(k) or "").strip()]
        if missing:
            raise ValueError(f"PERSON-LOCK traits missing: {missing}")
        cleaned = {k: supplied[k].strip() for k in REQUIRED_TRAITS}
    data: dict[str, Any] = {
        "canon_still": canon_still,
        "presenter_place_md": presenter_place_md,
        "traits": cleaned,
        "shots": shots,
        "rule": (
            "Stay consistent with the remake person locked in canon_still (usually S01). "
            "No free casting: do not invent a new adult / hair / outfit per shot."
        ),
        "degree": (
            "Match the remake canon person (recognizable + wardrobe continuity). "
            "Not source face-ID; not free improvisation. "
            "Fail if a later shot looks like a different adult or new outfit."
        ),
        "authority": (
            "Remake canon_still wins for continuity. presenter-place.md only set the "
            "initial cast from source; do not wander away from the locked remake person."
        ),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if place:
        data["place"] = place.strip()
    if hands_only:
        data["presenter_mode"] = HANDS_ONLY_MODE
        data["presenter_required"] = False
        data["rule"] = (
            "Hands-only / product-only film: no presenter face is required. "
            "Do not invent a face, gender, age, hair, or outfit."
        )
    if note:
        data["note"] = note
    return data


def write_person_lock(film: Path, data: dict[str, Any]) -> Path:
    film = Path(film)
    path = film / "qa" / "PERSON-LOCK.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return path


def validate_person_lock_data(data: dict, film: Path, shots: list) -> list[str]:
    errs: list[str] = []
    canon = data.get("canon_still") or data.get("canon")
    if not canon:
        errs.append("PERSON-LOCK.json: missing canon_still (usually S01 still)")
    else:
        canon_path = film / canon if not Path(canon).is_absolute() else Path(canon)
        if not canon_path.is_file():
            alt = film.parent / canon
            if not alt.is_file():
                errs.append(f"PERSON-LOCK.json: canon_still missing on disk: {canon}")

    pp = data.get("presenter_place_md") or "qa/presenter-place.md"
    if not (film / pp).is_file():
        errs.append(f"PERSON-LOCK.json: missing {pp}")

    hands_only = is_hands_only_lock(data)
    traits = data.get("traits") or {}
    if not hands_only:
        for k in REQUIRED_TRAITS:
            if not str(traits.get(k) or "").strip():
                errs.append(f"PERSON-LOCK.json: traits.{k} required")

    shot_map = data.get("shots") or {}
    for s in shots:
        sid = s["id"]
        entry = shot_map.get(sid)
        if not isinstance(entry, dict):
            errs.append(
                f"PERSON-LOCK.json: {sid} must be a structured object "
                "(bare PASS forbidden; run person-review)"
            )
            continue
        st = entry.get("person") or entry.get("status")
        if str(st).upper() != "PASS":
            errs.append(f"PERSON-LOCK.json: {sid} person not PASS")
            continue
        flags = () if hands_only or "policy_sha256" in entry.get("evidence", {}) else ("same_person", "same_outfit", "same_place")
        for flag in flags:
            if entry.get(flag) is not True:
                errs.append(f"PERSON-LOCK.json: {sid} {flag} must be true")
        rec_hash = entry.get("still_sha256")
        still = film / "first-frames" / "h3" / f"{sid}-first.jpg"
        if not rec_hash:
            errs.append(f"PERSON-LOCK.json: {sid} missing still_sha256")
        elif still.is_file() and _file_sha256(still) != rec_hash:
            errs.append(
                f"PERSON-LOCK.json: {sid} still_sha256 mismatch — still changed since person-review"
            )
    return errs


def apply_person_review(
    data: dict[str, Any],
    shot: str,
    *,
    same_person: bool = True,
    same_outfit: bool = True,
    same_place: bool = True,
    note: str = "",
    status: str = "PASS",
    film: Path | None = None,
) -> dict[str, Any]:
    """Write structured presenter-continuity review for one shot."""
    final_status = status.upper()
    # Hands-only films can record PASS without a face. Face locks stay strict.
    if (final_status == "PASS" and not is_hands_only_lock(data)
            and not (same_person and same_outfit and same_place)):
        raise ValueError("Cannot mark PASS when same_person/same_outfit/same_place is false")

    shots = dict(data.get("shots") or {})
    entry: dict[str, Any] = {
        "status": final_status,
        "same_person": bool(same_person),
        "same_outfit": bool(same_outfit),
        "same_place": bool(same_place),
    }
    if film is not None:
        still = Path(film) / "first-frames" / "h3" / f"{shot}-first.jpg"
        if still.is_file():
            entry["still_sha256"] = _file_sha256(still)
    if note:
        entry["note"] = note
    shots[shot] = entry
    out = dict(data)
    out["shots"] = shots
    out["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return out
