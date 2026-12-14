"""Map reviewer observations to reproducible gate decisions."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

try:
    from .script_lint import SHOT_RE, read_strict_json
except ImportError:
    from script_lint import SHOT_RE, read_strict_json

POLICY_PATH = Path(__file__).with_suffix(".json")
SHOT_REFERENCE_RE = re.compile(r"(?<![A-Za-z0-9_])(S[0-9]+)(?:\s*[-–→]\s*(S[0-9]+))?")
VO_STRUCTURE_CHECKS = ("structure", "beat_structure")
VISUAL_REVIEW_SCHEMA_VERSION = 3
LEGACY_SCALE_SCHEMA_VERSION = 2
ISSUES_SCHEMA = {"type": "array", "items": {
    "type": "object", "additionalProperties": False,
    "required": ["check", "severity", "evidence", "fix"],
    "properties": {"check": {"type": "string"}, "severity": {"type": "string", "enum": ["blocking", "minor"]},
                   "evidence": {"type": "string"}, "fix": {"type": "string"}},
}}
CARRY_MODES = ("both_shoulders", "in_hands", "unnatural", "not_worn")
SCALE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["mode", "carry", "measurements", "bottom_above_waist"],
    "properties": {
        "mode": {"type": "string", "enum": ["held", "worn", "desk", "detail", "other"]},
        "carry": {"type": "string", "enum": list(CARRY_MODES)},
        "measurements": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["dimension", "cue", "ratio"],
            "properties": {"dimension": {"type": "string", "enum": ["height", "width", "depth"]},
                           "cue": {"type": "string", "enum": ["head_height", "torso_width", "hand_width"]},
                           "ratio": {"type": "number"}},
        }},
        "bottom_above_waist": {"type": ["boolean", "null"]},
    },
}
_SCALE_MEASUREMENT_PROMPT = (
    "Report each visibly measurable target product height, width, or depth as a pixel ratio to a visible head_height, "
    "torso_width or hand_width at comparable depth, choosing the clearest cue for each dimension. "
    "Use the extent marked on the size diagram when supplied, excluding loose straps, carry loops or detachable "
    "accessories from product body dimensions when applicable. "
)
_SCALE_VISIBILITY_PROMPT = (
    "When the product is held forward, do not use a head or torso behind it for scale. Use a hand at the product's depth "
    "only when its width is clearly visible without foreshortening. "
    "Do not substitute the outline of a hood or bulky outerwear for a head or torso measurement. "
    "Measure only fully visible dimensions with little foreshortening. Use [] "
    "when no cue is visible. Report bottom_above_waist as null unless the product is worn and its bottom and the "
    "waist are both visible."
)
LEGACY_SCALE_PROMPT = (
    "Return scale with mode (held, worn, desk, detail, other), carry, measurements and bottom_above_waist. "
    "For carry, use both_shoulders when the target product is worn properly per spec, for example a backpack "
    "on the back with both straps over the shoulders. Use in_hands when held by hand, and not_worn for tabletop "
    "or detail views or when no body is visible. Use unnatural for an unnatural carry or wear, for example "
    "a backpack slung by one strap, hanging in front of the torso or at the hip, with a strap across the chest "
    "or twisted or detached, or held upside down. "
    + _SCALE_MEASUREMENT_PROMPT
    + "For a bag body, for example, exclude loose straps and the carry loop. "
    + _SCALE_VISIBILITY_PROMPT
)
SCALE_PROMPT = (
    "Return scale with mode (held, worn, desk, detail, other), carry, measurements and bottom_above_waist. "
    "Use the carry value both_shoulders for any product worn properly per its specified fit and position. "
    "Use in_hands when held by hand, and not_worn for tabletop or detail views or when no body is visible. "
    "Use unnatural for an unnatural carry or wear, for example a wearable product worn off its specified "
    "position or a product held upside down. "
    + _SCALE_MEASUREMENT_PROMPT
    + _SCALE_VISIBILITY_PROMPT
)
SHOT_SIZE_SCHEMA = {"type": "integer", "minimum": 0}
SHOT_SIZE_PROMPT = (
    "Return shot_size_delta for the main subject on this ordered scale: close_up < medium < medium_wide < full. "
    "Read extreme_close_up as close_up, medium_close_up as medium, and wide as full. "
    "Use 0 for a match, 1 for a one-step difference, and 2 or more for a difference of two or more steps "
    "or when the product is no longer the subject in a product-focused beat. "
    "Judge categorical framing rather than pixel coverage or exact camera position. "
    "For a nonzero delta, give visible evidence and a concrete framing fix under shot_size. "
)
STILL_ISSUES = (
    "Report issues with check, severity, visible evidence and a concrete fix. "
    "Use identity for wrong pattern, colour, appliqué, fixed trims, shape or pocket layout; person for different "
    "face, hair or build when visible; captions for added subtitles, watermarks, price stickers, or hangtags. "
    "Original product print (SPF, ml, Type-C, or other marks printed on the bottle, pack, or device) is not captions. "
    "impossible_contact, product_not_visible (when required by the source), or added_presenter (in a product-only shot). "
    "Use movable_part, lace_finish, outfit_logo, angle, framing, outfit, or place for those minor observations. "
    "Keep those minor observations out of the identity and person flags. "
)


def load_policy() -> dict:
    return read_strict_json(POLICY_PATH)


def policy_stamp(policy: dict | None = None) -> dict:
    policy = load_policy() if policy is None else policy
    canonical = json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return {"policy_version": policy["version"], "policy_sha256": hashlib.sha256(canonical).hexdigest()}


def legacy_visual_review(inputs: dict) -> bool:
    if "visual_review_schema" not in inputs:
        return True
    version = inputs["visual_review_schema"]
    if type(version) is not int or version not in (LEGACY_SCALE_SCHEMA_VERSION, VISUAL_REVIEW_SCHEMA_VERSION):
        raise ValueError("Unsupported visual_review_schema")
    return False


def uses_legacy_scale(inputs: dict) -> bool:
    return inputs.get("visual_review_schema") != VISUAL_REVIEW_SCHEMA_VERSION


def issue(check: str, evidence: str, fix: str, severity: str = "minor") -> dict:
    return {"check": check, "severity": severity, "evidence": evidence, "fix": fix}


def evaluate(reported: object, computed: list[dict] = (), *, policy: dict | None = None,
             advisory_reported: tuple[str, ...] = ()) -> dict:
    policy = load_policy() if policy is None else policy
    if not isinstance(reported, list):
        raise ValueError("Missing structured review issues")
    checks = policy["checks"]
    blocking, minor, unknown = [], [], set()
    for raw, deterministic in [*((item, False) for item in reported), *((item, True) for item in computed)]:
        if (not isinstance(raw, dict) or set(raw) != {"check", "severity", "evidence", "fix"}
                or any(not isinstance(value, str) or not value.strip() for value in raw.values())
                or raw["severity"] not in {"blocking", "minor"}):
            raise ValueError("Malformed review issue")
        check = raw["check"]
        rule = checks.get(check, {})
        if check not in checks:
            unknown.add(check)
        structured_only = rule.get("structured_only")
        if structured_only and not deterministic:
            continue
        severity = rule.get("severity", "minor")
        if severity == "computed":
            severity = raw["severity"]
        if rule.get("deterministic_only") and not deterministic:
            severity = "minor"
        if rule.get("model_may_escalate") and raw["severity"] == "blocking":
            severity = "blocking"
        if not deterministic and check in advisory_reported:
            severity = "minor"
        if check == "captions" and printed_packaging_caption(str(raw.get("evidence") or "")):
            severity = "minor"
        target = blocking if severity == "blocking" else minor
        item = {**raw, "severity": severity}
        if (item not in target and
                (not deterministic or structured_only or rule.get("deterministic_only")
                 or not any(found["check"] == check for found in target))):
            target.append(item)
    return {**policy_stamp(policy), "verdict": "FAIL" if blocking else "PASS",
            "blocking_issues": blocking, "minor_issues": minor, "unknown_checks": sorted(unknown)}


def scope_hook_decision(decision: dict, *, visual_hook: bool, strict_hook: bool) -> dict:
    excluded = set()
    if not visual_hook:
        excluded.add("hook_strength")
    if not strict_hook:
        excluded.add("hook_composition")
    for field in ("blocking_issues", "minor_issues"):
        decision[field] = [item for item in decision[field] if item["check"] not in excluded]
    decision["verdict"] = "FAIL" if decision["blocking_issues"] else "PASS"
    return decision


def flag_issues(response: dict, flags: dict) -> list[dict]:
    computed = []
    for flag, check in flags.items():
        if type(response.get(flag)) is not bool:
            raise ValueError(f"Missing boolean review flag {flag}")
        if not response[flag]:
            computed.append(issue(check, f"{flag}=false", f"Correct {check}."))
    return computed


def size_context(size: dict) -> dict:
    ctx = {key: size.get(key) for key in ("physical_cm", "worn_rule")}
    for key in ("phrase", "product_category", "category", "product_name"):
        value = size.get(key)
        if isinstance(value, str) and value.strip():
            ctx[key] = value.strip()
    return ctx


_WEARABLE_PRODUCT = re.compile(
    r"bag|backpack|handbag|tote|purse|wearable|apparel|clothing|jacket|dress|shirt|garment"
    r"|包|背包|双肩|手提包|穿戴|上衣|外套|裙",
    re.I,
)
_DESK_BEAUTY_PRODUCT = re.compile(
    r"beauty|bottle|serum|cosmetic|skincare|lotion|perfume|desk|tabletop"
    r"|美妆|护肤|精华|香水|桌面|瓶",
    re.I,
)
_FINGER_OCCLUSION = re.compile(r"finger", re.I)
_PRINT_PACKAGING = re.compile(
    r"\bSPF\b|\b\d+(?:\.\d+)?\s*ml\b|\bType-C\b|\bUSB-C\b|"
    r"printed on (?:the )?(?:bottle|pack(?:aging)?|package|device)|"
    r"on the bottle|on the pack(?:aging)?|瓶身|包装印刷",
    re.I,
)
_REAL_CAPTION = re.compile(
    r"subtitle|watermark|overlay|caption|烧录|字幕|价格|price sticker|hangtag|sticker",
    re.I,
)


def printed_packaging_caption(evidence: str) -> bool:
    """True when caption evidence is only original product print, not a subtitle overlay."""
    text = evidence or ""
    if _REAL_CAPTION.search(text):
        return False
    return _PRINT_PACKAGING.search(text) is not None


def _product_blob(size: dict) -> str:
    return " ".join(str(size.get(key) or "") for key in (
        "worn_rule", "phrase", "product_category", "category", "product_name", "user_spec_text",
    ))


def _worn_waist_applies(scale: dict, size: dict, policy: dict) -> bool:
    """Above-waist / bag-bottom checks apply only to a worn bag or wearable."""
    if scale.get("mode") != "worn":
        return False
    rule = (size.get("worn_rule") or "").casefold()
    if not any(str(pattern).casefold() in rule for pattern in policy.get("above_waist_rules") or ()):
        return False
    blob = _product_blob(size)
    if _DESK_BEAUTY_PRODUCT.search(blob) and not _WEARABLE_PRODUCT.search(blob):
        return False
    return True


def _small_product_limit_cm(policy: dict) -> float:
    cues = policy.get("anthropometric_cm") or {}
    hand = cues.get("hand_width", 8)
    fraction = policy.get("small_product_hand_fraction", 0.25)
    try:
        return float(hand) * float(fraction)
    except (TypeError, ValueError):
        return 2.0


def _finger_occluded(item: dict, scale: dict) -> bool:
    if item.get("finger_occluded") is True or item.get("occluded_by_fingers") is True:
        return True
    if scale.get("finger_occluded") is True or scale.get("occluded_by_fingers") is True:
        return True
    text = " ".join(str(item.get(key) or "") for key in ("occlusion", "note", "evidence"))
    return _FINGER_OCCLUSION.search(text) is not None


def size_issues(scale: dict, size: dict, *, policy: dict | None = None) -> list[dict]:
    policy = load_policy() if policy is None else policy
    if (not isinstance(scale, dict) or scale.get("mode") not in SCALE_SCHEMA["properties"]["mode"]["enum"]
            or not isinstance(scale.get("measurements"), list) or "bottom_above_waist" not in scale
            or (scale["bottom_above_waist"] is not None and type(scale["bottom_above_waist"]) is not bool)):
        raise ValueError("Malformed scale measurements")
    cm = size.get("physical_cm") or {}
    cues = policy["anthropometric_cm"]
    tolerance = policy["size_tolerance"]
    block_tolerance = policy["size_block_tolerance"]
    issues = []
    measured = False
    for item in scale["measurements"]:
        if not isinstance(item, dict):
            raise ValueError("Malformed scale ratio")
        dimension, cue, ratio = (item.get(key) for key in ("dimension", "cue", "ratio"))
        if (dimension not in ("height", "width", "depth") or cue not in cues or type(ratio) not in (int, float)
                or not math.isfinite(ratio) or ratio <= 0):
            raise ValueError("Invalid scale ratio")
        physical = cm.get(dimension, cm.get(dimension[0]))
        if physical is None:
            continue
        if type(physical) not in (int, float) or not math.isfinite(physical) or physical <= 0:
            raise ValueError(f"Invalid SIZE-LOCK physical_cm {dimension}")
        measured = True
        expected = physical / cues[cue]
        if expected * (1 - tolerance) <= ratio <= expected * (1 + tolerance):
            continue
        within_block_tolerance = expected * (1 - block_tolerance) <= ratio <= expected * (1 + block_tolerance)
        evidence = f"{dimension}/{cue}: observed {ratio:g}, expected {expected:.3f} ±{tolerance:.0%}"
        # A product under ~1/4 of hand width, or a finger-occluded measurement, is not a hard scale break.
        if (not within_block_tolerance and (
                physical <= _small_product_limit_cm(policy) or _finger_occluded(item, scale))):
            issues.append(issue(
                "not_measurable",
                evidence + "; small product or finger-occluded measurement",
                "Do not hard-fail scale. Review a frame where the product extent is clear of the fingers.",
            ))
            continue
        check = "size_off" if within_block_tolerance else "size_out_of_tolerance"
        issues.append(issue(check, evidence,
                            f"Adjust the product {dimension} to about {expected / ratio:.0%} of its current value "
                            "to match the physical size in SIZE-LOCK."))
    if not measured:
        issues.append(issue("not_measurable", "No usable scale cue and known physical dimension.", "Review a frame with a clear scale cue."))
    if _worn_waist_applies(scale, size, policy):
        if scale["bottom_above_waist"] is False:
            issues.append(issue("worn_rule", "The worn bag bottom is at or below the waist.", "Raise the bag bottom above the waist."))
        elif scale["bottom_above_waist"] is None:
            issues.append(issue("not_measurable", "Bag bottom or waist is obscured.", "Review a frame showing the bag bottom and waist."))
    return issues


def scale_issues(scale: dict, size: dict, *, policy: dict | None = None, legacy: bool = False,
                 legacy_carry: bool = False) -> list[dict]:
    issues = size_issues(scale, size, policy=policy)
    if legacy and "carry" not in scale:
        return issues
    carry = scale.get("carry")
    if carry not in CARRY_MODES:
        raise ValueError("Missing or invalid scale carry")
    if carry == "unnatural":
        issues.append(issue("carry_pose", "scale.carry=unnatural",
                            ("Wear the backpack on the back with both straps over the shoulders, "
                             "or hold it in the hands as the action calls for.") if legacy_carry else
                            "Follow the kit worn rule and the beat's intended handling."))
    return issues


LOCK_FLAGS = {"features_intact": "identity", "no_wrong_variant": "identity", "no_hallucinated_tags": "identity",
              "same_person": "person", "same_outfit": "outfit", "same_place": "place",
              "no_captions": "captions"}
STILL_FLAGS = {"identity_match": "identity", "person_match": "person", "no_extra_tags": "identity", "no_captions": "captions"}


def shot_size_issues(response: dict, beat: dict, *, legacy_flag: str | None = None) -> list[dict]:
    if legacy_flag and "shot_size_delta" not in response:
        delta = 2 if flag_issues(response, {legacy_flag: "shot_size"}) else 0
    else:
        delta = response.get("shot_size_delta")
        if type(delta) is not int or delta < 0:
            raise ValueError("Missing or invalid shot_size_delta")
    if delta == 0:
        return []
    severity = "minor" if delta == 1 else "blocking"
    reports = response.get("issues")
    detail = next((r for r in reports if isinstance(r, dict) and r.get("check") in {"framing", "shot_size"}
                   and isinstance(r.get("evidence"), str) and isinstance(r.get("fix"), str)), None) if isinstance(reports, list) else None
    if detail is not None:
        return [issue("shot_size", detail["evidence"], detail["fix"], severity)]
    return [issue("shot_size", f"shot_size_delta={delta}", f"Frame the main subject at {beat['shot_size']} "
                  "using camera distance or crop while keeping real product scale.", severity)]


# Soft-pass may demote only these borderline checks; quality red lines stay hard.
STILL_BOUNDARY_SOFT_CHECKS = frozenset({"size_out_of_tolerance", "shot_size"})
STILL_SOFT_PASS_MIN_ATTEMPT = 2
# Beyond size_block_tolerance, only this extra fraction may soft-pass on retry.
STILL_SIZE_SOFT_BAND = 0.10
_SIZE_EVIDENCE_RE = re.compile(
    r"(?P<dimension>height|width|depth)/(?P<cue>[a-z_]+):\s*observed\s+(?P<observed>[-+]?\d+(?:\.\d+)?)"
    r".*?expected\s+(?P<expected>[-+]?\d+(?:\.\d+)?)",
    re.I,
)
_SHOT_DELTA_RE = re.compile(r"shot_size_delta\s*=\s*(?P<delta>\d+)", re.I)


def _size_ratio_within_soft_band(evidence: str, *, policy: dict | None = None) -> bool:
    """True when a size_out_of_tolerance finding is only slightly past the hard block band."""
    policy = load_policy() if policy is None else policy
    match = _SIZE_EVIDENCE_RE.search(str(evidence or ""))
    if not match:
        return False
    try:
        observed = float(match.group("observed"))
        expected = float(match.group("expected"))
    except ValueError:
        return False
    if expected <= 0 or not math.isfinite(observed) or not math.isfinite(expected):
        return False
    block = float(policy["size_block_tolerance"])
    band = float(STILL_SIZE_SOFT_BAND)
    # Outside hard block, but inside block + soft band.
    hard_lo, hard_hi = expected * (1 - block), expected * (1 + block)
    soft_lo, soft_hi = expected * (1 - block - band), expected * (1 + block + band)
    if hard_lo <= observed <= hard_hi:
        return True
    return soft_lo <= observed <= soft_hi and not (hard_lo <= observed <= hard_hi)


def _shot_size_delta_from_issue(item: dict) -> int | None:
    evidence = str(item.get("evidence") or "")
    match = _SHOT_DELTA_RE.search(evidence)
    if match:
        return int(match.group("delta"))
    # Model-authored shot_size evidence without an explicit delta stays hard.
    return None


def apply_still_boundary_soft_pass(decision: dict, *, attempt: int,
                                   policy: dict | None = None) -> dict:
    """Demote narrow size/shot_size edge misses on retry when every red-line check already passes.

    attempt 1 always stays strict. Severe scale breaks and wrong shot-size steps (≥2) stay blocking.
    """
    if not isinstance(decision, dict) or int(attempt or 0) < STILL_SOFT_PASS_MIN_ATTEMPT:
        return decision
    blocking = list(decision.get("blocking_issues") or [])
    if not blocking:
        return decision
    if any(item.get("check") not in STILL_BOUNDARY_SOFT_CHECKS for item in blocking if isinstance(item, dict)):
        return decision
    policy = load_policy() if policy is None else policy
    kept, demoted = [], []
    for item in blocking:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        check = item.get("check")
        if check == "size_out_of_tolerance" and _size_ratio_within_soft_band(item.get("evidence") or "", policy=policy):
            demoted.append({**item, "severity": "minor",
                            "fix": (item.get("fix") or "") + " Soft-pass: borderline scale after retry."})
            continue
        if check == "shot_size":
            delta = _shot_size_delta_from_issue(item)
            # delta 1 is already minor upstream; only demote an accidental blocking delta<=1.
            if delta is not None and delta <= 1:
                demoted.append({**item, "severity": "minor",
                                "fix": (item.get("fix") or "") + " Soft-pass: one-step framing after retry."})
                continue
        kept.append(item)
    if not demoted:
        return decision
    minor = list(decision.get("minor_issues") or [])
    for item in demoted:
        if item not in minor:
            minor.append(item)
    updated = {**decision, "blocking_issues": kept, "minor_issues": minor,
               "verdict": "FAIL" if kept else "PASS", "still_boundary_soft_pass": True}
    return updated


def _still_hands_only(context: dict) -> bool:
    """Demote same_person only when the still's person lock is explicitly hands-only."""
    target = context.get("target_person")
    if not isinstance(target, dict):
        return False
    try:
        from .person_lock import is_hands_only_lock
    except ImportError:
        from person_lock import is_hands_only_lock
    return is_hands_only_lock(target)


def still_review(response: dict, context: dict, *, policy: dict | None = None, legacy: bool = False) -> dict:
    policy = load_policy() if policy is None else policy
    locks = context["review_kind"] == "still-locks"
    if locks:
        flags = LOCK_FLAGS if "beat" in context else {**LOCK_FLAGS, "framing_match": "framing"}
        if _still_hands_only(context):
            if type(response.get("same_person")) is not bool:
                raise ValueError("Missing boolean review flag same_person")
            flags = {key: value for key, value in flags.items() if key != "same_person"}
        computed = flag_issues(response, flags)
        if _still_hands_only(context) and response.get("same_person") is False:
            computed.append(issue(
                "person_unseen", "same_person=false",
                "No presenter face is required for a hands-only film.",
            ))
    else:
        try:
            from .reference_clip import PRODUCT_BOX_FIX, normalize_product_box, valid_box
        except ImportError:
            from reference_clip import PRODUCT_BOX_FIX, normalize_product_box, valid_box
        end = context["review_kind"] == "still-end"
        computed = []
        if "product_box" not in response:
            computed.append(issue(
                "product_box", "missing product_box", PRODUCT_BOX_FIX, "blocking",
            ))
        else:
            raw_box = response.get("product_box")
            normalized = normalize_product_box(raw_box)
            if raw_box is not None and normalized is None:
                # Do not raise: invalid VLM geometry is a retryable review miss, not infra.
                computed.append(issue(
                    "product_box",
                    f"invalid product_box={raw_box!r}",
                    PRODUCT_BOX_FIX,
                    "blocking",
                ))
                response["product_box"] = None
            else:
                if normalized is not None and normalized != raw_box:
                    response["product_box"] = normalized
                elif normalized is None:
                    response["product_box"] = None
                if response.get("product_box") is not None and not valid_box(response["product_box"]):
                    computed.append(issue(
                        "product_box",
                        f"invalid product_box={response.get('product_box')!r}",
                        PRODUCT_BOX_FIX,
                        "blocking",
                    ))
                    response["product_box"] = None
        if response.get("product_box") is None and context["product_required"]:
            if not any(item["check"] == "product_box" for item in computed):
                computed.append(issue(
                    "product_not_visible", "No product box for a required product.", "Show the target product.",
                ))
        computed.extend(flag_issues(response, {**STILL_FLAGS, **({"completed_action_match": "completed_pose"} if end else {})}))
        clean = response.get("clean_refs_ok")
        if not isinstance(clean, list) or len(clean) != context["clean_count"] or any(type(value) is not bool for value in clean):
            raise ValueError("Missing per-image clean reference results")
        computed.extend(issue("clean_reference", f"clean reference {i} contains labels or prices.", "Use clean product references.")
                        for i, value in enumerate(clean, 1) if not value)
    if "beat" in context:
        legacy_flag = ("framing_match" if locks else "shot_size_match") if legacy else None
        computed.extend(shot_size_issues(response, context["beat"], legacy_flag=legacy_flag))
        if not locks and context["strict_hook"]:
            computed.extend(flag_issues(response, {"opening_composition_match": "hook_composition"}))
    computed.extend(scale_issues(response.get("scale"), context["size"], policy=policy, legacy=legacy,
                                 legacy_carry=uses_legacy_scale(context)))
    decision = evaluate(response.get("issues"), computed, policy=policy)
    if "beat" in context:
        try:
            from .beats import visual_hook_required
        except ImportError:
            from beats import visual_hook_required
        return scope_hook_decision(decision, visual_hook=visual_hook_required(context["beat"]),
                                   strict_hook=context["strict_hook"])
    return decision


def _vo_structure_references_only_locked_shots(response: dict, locked_shot_ids: list[str] | tuple[str, ...]) -> bool:
    if (not isinstance(locked_shot_ids, (list, tuple))
            or any(not isinstance(sid, str) or not SHOT_RE.fullmatch(sid) for sid in locked_shot_ids)):
        raise ValueError("Invalid VO review locked_shot_ids")
    reports = response.get("issues")
    if not isinstance(reports, list):
        return False
    evidence = [item[field] for item in reports
                if isinstance(item, dict) and item.get("check") in VO_STRUCTURE_CHECKS
                for field in ("evidence", "fix") if isinstance(item.get(field), str)]
    if response["structure_match"] is False:
        reason = response.get("reason", "")
        if not isinstance(reason, str):
            return False
        evidence.append(reason)
    references = SHOT_REFERENCE_RE.findall("\n".join(evidence))
    locked = set(locked_shot_ids)
    locked_numbers = {int(sid[1:]) for sid in locked}
    for start, end in references:
        if start not in locked or (end and end not in locked):
            return False
        if end:
            low, high = sorted((int(start[1:]), int(end[1:])))
            # Every shot number in the range must be locked, including the interior.
            if sum(low <= number <= high for number in locked_numbers) != high - low + 1:
                return False
    return bool(references)


def _named_vo_blocker(issue: dict) -> bool:
    return (isinstance(issue, dict) and issue.get("severity") == "blocking"
            and any(isinstance(issue.get(field), str) and SHOT_REFERENCE_RE.search(issue[field])
                    for field in ("evidence", "fix")))


def vo_review(response: dict, *, computed: list[dict] = (), locked_shot_ids: list[str] | tuple[str, ...] = (),
              policy: dict | None = None) -> dict:
    flags = {"facts_supported": "unsupported_claim"}
    flags.update({"structure_match": "structure", "rhythm_match": "cadence"})
    if "hook_kept" in response:
        flags.update({"structure_match": "beat_structure", "hook_kept": "hook_strength",
                      "cta_kept": "cta_type", "own_changes_necessary": "own_verbatim"})
    findings = flag_issues(response, flags)
    reported = response.get("issues")
    if isinstance(reported, list) and not any(_named_vo_blocker(item) for item in reported):
        findings = [item for item in findings if item["check"] not in
                    {*VO_STRUCTURE_CHECKS, "hook_strength", "cta_type"}]
    advisory = ()
    if locked_shot_ids and _vo_structure_references_only_locked_shots(response, locked_shot_ids):
        findings = [item for item in findings if item["check"] != flags["structure_match"]]
        advisory = VO_STRUCTURE_CHECKS
    return evaluate(reported, [*computed, *findings], policy=policy, advisory_reported=advisory)


def silent_speech(text: str, language: str, speech: float, confidence: float | None,
                  *, policy: dict | None = None) -> bool:
    thresholds = (load_policy() if policy is None else policy)["silent"]
    letters = [char for char in text if char.isalpha()]
    lang = language.casefold().split("-")[0]
    if lang in {"zh", "yue"}:
        matching = sum("\u3400" <= char <= "\u9fff" for char in letters)
    elif lang == "en":
        matching = sum(char.isascii() for char in letters)
    else:
        raise ValueError(f"Unsupported silent-shot ASR language {language!r}")
    return bool(confidence is not None and confidence >= thresholds["asr_confidence_min"]
                and speech >= thresholds["speech_min"] and matching >= thresholds["min_language_chars"]
                and matching / len(letters) >= thresholds["language_fraction_min"])


def replay_review(raw: dict, *, policy: dict | None = None) -> dict:
    context, response = raw["inputs"], raw["response"]
    kind = context.get("review_kind")
    if kind == "vo":
        try:
            from .automation import vo_requirements
        except ImportError:
            from automation import vo_requirements
        computed = vo_requirements(context["rows"], context["brief"], context.get("source_lines")) if "rows" in context else []
        result = vo_review(response, computed=computed, locked_shot_ids=context.get("locked_shot_ids", ()),
                           policy=policy)
    elif kind == "vo-adapt":
        try:
            from .automation import replay_vo_draft
        except ImportError:
            from automation import replay_vo_draft
        result = replay_vo_draft(response, context, policy=policy)
    elif kind == "h3-beat":
        try:
            from .shot_review import beat_decision
        except ImportError:
            from shot_review import beat_decision
        result = beat_decision(response, context, policy=policy, legacy=legacy_visual_review(context))
    elif kind in {"still-locks", "still-first", "still-end"}:
        result = still_review(response, context, policy=policy, legacy=legacy_visual_review(context))
    else:
        raise ValueError("Raw review has no replayable review kind")
    return result


def calibrate(labels: Path, *, policy: dict | None = None) -> dict:
    policy = load_policy() if policy is None else policy
    rows = json.loads(labels.read_text())
    if not isinstance(rows, list):
        raise ValueError("Expected an array of calibration labels")
    results = []
    for label in rows:
        if type(label.get("usable")) is not bool:
            raise ValueError("Calibration labels require a boolean usable field")
        raw_path = labels.parent / label["raw"]
        try:
            raw = read_strict_json(raw_path)
            result = replay_review(raw, policy=policy)
        except (ValueError, KeyError, TypeError) as exc:
            results.append({**label, "error": str(exc)})
        else:
            results.append({**label, **result, "agrees": (result["verdict"] == "PASS") == label["usable"]})
    scored = [item for item in results if "agrees" in item]
    return {**policy_stamp(policy), "labeled": len(rows), "scored": len(scored),
            "agreement": sum(item["agrees"] for item in scored) / len(scored) if scored else None, "reviews": results}
