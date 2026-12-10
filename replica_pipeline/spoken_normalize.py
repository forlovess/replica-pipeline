"""Pre-Stage-5 / Stage-6 spoken-line normalization (polyphone + soft safety).

Runs as rewrite-only prevention before H3 prompts and captions — not a new gate.
Default rules stay small; films may override via qa/SPOKEN-NORMALIZE.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

try:
    from .script_lint import compile_shot_text, read_strict_json
    from .vlm_review import write_json
except ImportError:
    from script_lint import compile_shot_text, read_strict_json
    from vlm_review import write_json

FILM_RULES_NAME = "qa/SPOKEN-NORMALIZE.json"
PLAN_NAME = "qa/REBEAT-PLAN.json"
VO_REMAKE_NAME = "qa/VO-REMAKE.md"

# Longer phrases first. Keep the table tight — only ecommerce 调 / 学 ambiguity.
DEFAULT_POLYPHONE_RULES: tuple[tuple[str, str], ...] = (
    ("肩带能调", "肩带可调节"),
    ("肩带可调", "肩带可调节"),
    ("长短能调", "可调节"),
    ("长短可调", "可调节"),
    ("好调", "好调节"),  # applied with 低调 / 调节 guards below
    ("能调", "可调节"),
    ("可调", "可调节"),  # guard skips already-normalized 可调节
)

# Soft compliance rewrites (default on). Not a hard ban list.
DEFAULT_SAFETY_RULES: tuple[tuple[str, str], ...] = (
    ("上学", "日常"),
)


def _load_film_rules(film: Path | None) -> dict:
    if film is None:
        return {}
    path = Path(film) / FILM_RULES_NAME
    if not path.is_file():
        return {}
    try:
        payload = read_strict_json(path)
    except (OSError, ValueError, TypeError, KeyError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _pairs(raw: object, fallback: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    if raw is None:
        return list(fallback)
    if not isinstance(raw, list):
        return list(fallback)
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            src, dst = item
            if isinstance(src, str) and isinstance(dst, str) and src:
                pairs.append((src, dst))
        elif isinstance(item, dict) and isinstance(item.get("from"), str) and isinstance(item.get("to"), str):
            if item["from"]:
                pairs.append((item["from"], item["to"]))
    return pairs or list(fallback)


def load_normalize_rules(film: Path | None = None) -> dict:
    """Merge built-in defaults with optional film override."""
    override = _load_film_rules(film)
    safety_enabled = override.get("safety_enabled")
    if safety_enabled is None:
        safety_enabled = True
    return {
        "polyphone": _pairs(override.get("polyphone"), DEFAULT_POLYPHONE_RULES),
        "safety": _pairs(override.get("safety"), DEFAULT_SAFETY_RULES),
        "safety_enabled": bool(safety_enabled),
    }


def _apply_polyphone(text: str, rules: list[tuple[str, str]]) -> str:
    result = text
    for src, dst in rules:
        if src == "好调":
            # Do not touch 低调 / already-normalized 好调节.
            result = re.sub(r"(?<!低)好调(?!节)", dst, result)
            continue
        if src == "能调":
            result = re.sub(r"能调(?!节)", dst, result)
            continue
        if src == "可调":
            result = re.sub(r"可调(?!节)", dst, result)
            continue
        # Phrase rules like 肩带可调 must not rematch inside 肩带可调节.
        if src.endswith("调") and not src.endswith("调节"):
            result = re.sub(re.escape(src) + r"(?!节)", dst, result)
            continue
        if src in result:
            result = result.replace(src, dst)
    return result


def _apply_safety(text: str, rules: list[tuple[str, str]]) -> str:
    result = text
    for src, dst in rules:
        if src and src in result:
            result = result.replace(src, dst)
    return result


def normalize_spoken(text: str, *, film: Path | None = None, rules: dict | None = None) -> str:
    """Rewrite spoken copy for unambiguous H3 delivery + soft compliance."""
    if not isinstance(text, str) or not text:
        return text
    active = rules if rules is not None else load_normalize_rules(film)
    rewritten = _apply_polyphone(text, list(active["polyphone"]))
    if active.get("safety_enabled", True):
        rewritten = _apply_safety(rewritten, list(active["safety"]))
    return rewritten


def normalize_shot_row(row: dict, *, film: Path | None = None, rules: dict | None = None) -> bool:
    """Normalize row spoken/vo in place. Returns True when text changed."""
    changed = False
    for key in ("spoken", "vo"):
        raw = row.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        updated = normalize_spoken(raw, film=film, rules=rules)
        if updated != raw:
            row[key] = updated
            changed = True
    mapping = row.get("clause_mapping")
    if isinstance(mapping, list):
        for entry in mapping:
            if not isinstance(entry, dict):
                continue
            remake = entry.get("remake_clause")
            if isinstance(remake, str) and remake.strip():
                new_remake = normalize_spoken(remake, film=film, rules=rules)
                if new_remake != remake:
                    entry["remake_clause"] = new_remake
                    changed = True
    return changed


def _rewrite_vo_remake(text: str, *, film: Path | None = None, rules: dict | None = None) -> str:
    lines = []
    for line in text.splitlines():
        if ":" in line and not line.startswith("#"):
            sid, _, body = line.partition(":")
            if re.fullmatch(r"S\d+", sid.strip()):
                lines.append(f"{sid.strip()}: {normalize_spoken(body.strip(), film=film, rules=rules)}")
                continue
        lines.append(line)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def normalize_film_spoken(film: Path) -> dict:
    """Normalize plan + VO-REMAKE after Stage 2 lock, before Stage 3 prompts.

    Call only once VO has already PASSED — never mid-VO review, or remake/clause
    binding will desync. Keeps REBEAT-PLAN, VO-REMAKE, and prompt `<d>` aligned.
    """
    film = Path(film).resolve()
    rules = load_normalize_rules(film)
    changed_shots: list[str] = []
    plan_path = film / PLAN_NAME
    if plan_path.is_file():
        plan = read_strict_json(plan_path)
        for row in plan.get("shots") or []:
            if not isinstance(row, dict):
                continue
            mutated = normalize_shot_row(row, film=film, rules=rules)
            spoken = compile_shot_text(row.get("spoken") or row.get("vo") or "")["spoken"]
            if spoken and ("speech_pace" in row or "clause_mapping" in row):
                timing = None
                try:
                    from .script_lint import vo_speech_timing
                except ImportError:
                    from script_lint import vo_speech_timing
                timing = vo_speech_timing(row, spoken)
                if row.get("speech_pace") != timing["pace"]:
                    row["speech_pace"] = timing["pace"]
                    mutated = True
            if mutated:
                changed_shots.append(row.get("id") or "")
        if changed_shots:
            write_json(plan_path, plan)
    remake_path = film / VO_REMAKE_NAME
    if remake_path.is_file():
        original = remake_path.read_text(encoding="utf-8")
        rewritten = _rewrite_vo_remake(original, film=film, rules=rules)
        if rewritten != original:
            remake_path.write_text(rewritten, encoding="utf-8")
    # Keep vo-density adaptation response spoken aligned with the plan when present.
    density_path = film / "qa/vo-density.json"
    if density_path.is_file() and changed_shots:
        try:
            density = read_strict_json(density_path)
            raw = density.get("raw") or {}
            rel = raw.get("path")
            if isinstance(rel, str) and rel:
                adapt_path = film / rel
                if adapt_path.is_file():
                    adapt = read_strict_json(adapt_path)
                    response = adapt.get("response") or {}
                    shots = response.get("shots")
                    mutated = False
                    if isinstance(shots, list):
                        for item in shots:
                            if isinstance(item, dict) and normalize_shot_row(item, film=film, rules=rules):
                                mutated = True
                    if mutated:
                        write_json(adapt_path, adapt)
                        from .video_qa import file_sha256
                        density["raw"] = {**raw, "sha256": file_sha256(adapt_path)}
                        attempts = density.get("attempts")
                        if isinstance(attempts, list) and attempts:
                            last = attempts[-1]
                            if isinstance(last, dict) and isinstance(last.get("adaptation"), dict):
                                last["adaptation"] = {
                                    "provider": density.get("provider") or last["adaptation"].get("provider"),
                                    "raw": density["raw"],
                                }
                        review = density.get("review")
                        if isinstance(review, dict) and isinstance(review.get("raw"), dict):
                            review_path = film / review["raw"]["path"]
                            if review_path.is_file():
                                reviewed = read_strict_json(review_path)
                                inputs = reviewed.get("inputs")
                                if isinstance(inputs, dict) and "adaptation_sha256" in inputs:
                                    inputs["adaptation_sha256"] = density["raw"]["sha256"]
                                    write_json(review_path, reviewed)
                                    density["review"] = {
                                        **review,
                                        "raw": {**review["raw"], "sha256": file_sha256(review_path)},
                                    }
                                    if isinstance(attempts, list) and attempts and isinstance(attempts[-1], dict):
                                        attempts[-1]["review"] = density["review"]
                        write_json(density_path, density)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return {"changed_shots": [sid for sid in changed_shots if sid], "rules": {
        "polyphone": list(rules["polyphone"]),
        "safety": list(rules["safety"]),
        "safety_enabled": rules["safety_enabled"],
    }}


def planned_spoken(row: dict, *, film: Path | None = None) -> str:
    """Compiled + normalized spoken line for prompts / captions."""
    raw = row.get("spoken") or row.get("vo") or ""
    compiled = compile_shot_text(raw)["spoken"] if isinstance(raw, str) else ""
    return normalize_spoken(compiled, film=film)
