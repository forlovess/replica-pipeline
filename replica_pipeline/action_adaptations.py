"""Propose and verify physical action adaptations for the beat plan."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

try:
    from .reference_clip import NUMBER_SCHEMA, PLAN_NAME, object_schema, shot_interval, source_info
    from .script_lint import ACTION_TEXT_FIELDS, SHOT_RE, beat_plan_digest, lint_claims, load_brief_rules, read_strict_json, validate_action_adaptations
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import file_sha256
    from .vlm_review import PRODUCT_REFS_NAME, invoke_vlm, product_refs, read_raw, require_provider, save_raw, write_json
except ImportError:
    from reference_clip import NUMBER_SCHEMA, PLAN_NAME, object_schema, shot_interval, source_info
    from script_lint import ACTION_TEXT_FIELDS, SHOT_RE, beat_plan_digest, lint_claims, load_brief_rules, read_strict_json, validate_action_adaptations
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import file_sha256
    from vlm_review import PRODUCT_REFS_NAME, invoke_vlm, product_refs, read_raw, require_provider, save_raw, write_json

PROPOSAL = "action_adaptation_proposal"
RAW_KIND = "action-adaptations"
SCHEMA = object_schema(action_adaptations={"type": "array", "items": object_schema(
    t0=NUMBER_SCHEMA, t1=NUMBER_SCHEMA, **dict.fromkeys(ACTION_TEXT_FIELDS, {"type": "string"}),
)})


def _context(film: Path, plan: dict) -> tuple[Path, float, list[Path], dict]:
    source, duration = source_info(film)
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    clean, diagram = product_refs(film, size)
    images = clean + ([diagram] if diagram else [])
    inputs = {
        "plan_sha256": beat_plan_digest(plan, proposal_input=True),
        "source_sha256": file_sha256(source),
        "product_refs_sha256": file_sha256(film / PRODUCT_REFS_NAME),
        "image_sha256": [file_sha256(path) for path in images],
        "brief": load_brief_rules(film),
        "size_spec": {key: size[key] for key in ("source", "physical_cm", "phrase", "worn_rule", "user_spec_text")
                      if key in size},
    }
    return source, duration, images, inputs


def _shot_inputs(inputs: dict, row: dict, duration: float) -> dict:
    start, end = shot_interval(row, duration)
    span = end - start
    count = math.ceil(span * 2)
    return {**inputs, "source_span": [start, end], "sample_offsets": [i * span / count for i in range(count)]}


def _raw_key(response: dict, provider: str, inputs: dict) -> str:
    data = json.dumps([response, provider, inputs], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def propose_adaptations(film: Path, *, shots: list[str] | None = None, provider: str = "auto") -> dict:
    path = film / PLAN_NAME
    plan = read_strict_json(path)
    rows = plan["shots"]
    ids = [row["id"] for row in rows]
    if not ids or not all(isinstance(sid, str) and SHOT_RE.fullmatch(sid) for sid in ids) or len(ids) != len(set(ids)):
        raise ValueError("REBEAT-PLAN.json requires nonempty unique valid shot IDs")
    unknown = set(shots or ()) - set(ids)
    if unknown:
        raise ValueError("Unknown shots: " + ", ".join(sorted(unknown)))
    source, duration, refs, shared = _context(film, plan)
    updates = {}
    changed = False
    for row in rows:
        sid = row["id"]
        if shots and sid not in shots:
            continue
        inputs = _shot_inputs(shared, row, duration)
        if isinstance(row.get(PROPOSAL), dict) and "action_adaptations" in row:
            try:
                _validate_proposal(film, row, inputs)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            else:
                updates[sid] = {key: row[key] for key in ("action_adaptations", PROPOSAL)}
                continue
        start, end = inputs["source_span"]
        with tempfile.TemporaryDirectory(prefix="replica-adaptations-") as directory:
            work = Path(directory)
            frames = [(f"{at:.2f} SEC", extract_review_frame(source, start + at, work / f"src-{i}.jpg"))
                      for i, at in enumerate(inputs["sample_offsets"])]
            sheets = [build_review_sheet(frames[i:i + 12], work / f"sheet-{i}.jpg", cols=6, work=work)
                      for i in range(0, len(frames), 12)]
            response, provider_id = invoke_vlm(
                [*sheets, *refs],
                "The contact sheets show the original source action. Labels give seconds from the start of this shot. "
                "The remaining images show the target product and any size diagram. "
                f"SIZE-LOCK product specs: {json.dumps(shared['size_spec'], ensure_ascii=False)}. "
                f"Product conflict note: {json.dumps(row.get('product_conflict_note'), ensure_ascii=False)}. "
                f"Product kit facts and restrictions: {json.dumps(shared['brief'], ensure_ascii=False)}. "
                "Use both the pictures and allowed kit facts as evidence for target construction. A documented "
                "compartment may be used even when its opening, depth or the exact source prop fit is unverified. "
                "When the original action physically conflicts with the target or its fit is unverified, find the "
                "closest physically plausible equivalent using this product. If the exact source prop is too large "
                "or its fit is unknown, choose a visibly smaller prop plausible for the target dimensions and "
                "feature, such as a compact phone for a device holder or a smaller accessory for a storage compartment. "
                "Keep the same interaction, preserve the hand path, and preserve timing, framing and the action beat. "
                "Drop unsupported incidental features such as source-only cords. Explain the changes, the documented "
                "feature used and the physical reason. Never invent an essential feature, claim exact capacity from "
                "the images, or use banned claims. For a conflict, return an empty list only when no physically "
                "plausible equivalent preserves the core action. Leave supported actions alone. "
                f"Use the smallest applicable shot-relative ranges within this {end - start:g}s source span. "
                "Ranges must not overlap or cover more than 40% in total. Return an empty list if none qualify.",
                SCHEMA, provider=provider,
            )
        raw = save_raw(film, sid, _raw_key(response, provider_id, inputs), RAW_KIND, response, provider_id, inputs)
        if not isinstance(response, dict) or set(response) != {"action_adaptations"}:
            raise ValueError(f"{sid}: missing structured action_adaptations response")
        adaptations = validate_action_adaptations({**row, **response})
        for item in adaptations:
            errors = lint_claims(item["replacement_action"], shared["brief"])
            if errors:
                raise ValueError(f"{sid}: invalid replacement_action: " + "; ".join(errors))
        updates[sid] = {"action_adaptations": adaptations,
                        PROPOSAL: {"proposed_by": provider_id, "raw": raw}}
        if read_strict_json(path) != plan or _context(film, plan) != (source, duration, refs, shared):
            raise ValueError("Action adaptation inputs changed during review")
        row.update(updates[sid])
        write_json(path, plan)
        changed = True
    return {"shots": updates, "changed": changed}


def validate_proposals(film: Path, plan: dict) -> None:
    rows = plan["shots"]
    if any(not isinstance(row.get(PROPOSAL), dict) or "action_adaptations" not in row for row in rows):
        raise ValueError("Run propose-adaptations for every shot in the current REBEAT-PLAN")
    _, duration, _, shared = _context(film, plan)
    for row in rows:
        sid = row["id"]
        try:
            _validate_proposal(film, row, _shot_inputs(shared, row, duration))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{sid}: {exc}; rerun propose-adaptations for the current plan") from exc


def _validate_proposal(film: Path, row: dict, inputs: dict) -> None:
    evidence = row[PROPOSAL]
    provider = evidence.get("proposed_by")
    require_provider(provider)
    expected = {"action_adaptations": validate_action_adaptations(row)}
    actual = read_raw(film, evidence.get("raw"), row["id"], _raw_key(expected, provider, inputs),
                      RAW_KIND, provider, inputs)
    if actual != expected:
        raise ValueError("action_adaptations differ from the raw response")


def adaptation_report(shots: list[dict]) -> dict:
    return {row["id"]: row["action_adaptations"] for row in shots if row.get("action_adaptations")}
