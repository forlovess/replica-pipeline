"""Validation and evidence binding for per-shot H3 split plans."""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

try:
    from .asr_verify import CJK, _read_transcript, compare_meaning, meaning_transcript
    from .reference_clip import object_schema
    from .script_lint import compile_shot_text, read_strict_json, spoken_signature, vo_speech_timing
    from .video_qa import file_sha256
    from .vlm_review import bound_raw_path
except ImportError:
    from asr_verify import CJK, _read_transcript, compare_meaning, meaning_transcript
    from reference_clip import object_schema
    from script_lint import compile_shot_text, read_strict_json, spoken_signature, vo_speech_timing
    from video_qa import file_sha256
    from vlm_review import bound_raw_path

SUBCLIP_PLANS_NAME = "qa/SUBCLIP-PLANS.json"
SUBCLIP_PLAN_VERSION = 4
SUBCLIP_SPLIT_SCHEMA = object_schema(parts={"type": "array", "items": object_schema(
    sec={"type": "number"}, spoken={"type": "string"}, job={"type": "string"},
)})
MAX_VISUAL_REPAIRS = 3
MAX_I2V_VISUAL_REPAIRS = 2
# i2v parts longer than this tend to collapse into talking-head micro-nod loops.
MAX_I2V_PART_SEC = 4.0
MIN_PART_SEC = 2.5
SUBCLIP_VISUAL_FLAGS = {"identity_ok": True, "person_consistent": True, "no_baked_captions": True,
                       "no_hallucinated_tags": True, "product_visible": True, "job_achieved": True,
                       "opening_continuity": True, "impossible_contact": False, "size_out_of_tolerance": False,
                       "low_motion_loop": False, "structure_hallucination": False}

# Generic spoken→interaction buckets (cross-category: apparel, bags, beauty, electronics, housewares).
# Prefer coarse hand/upper-body outcomes; never product-SKU keywords.
_JOB_TOUCH_DETAIL = (
    "Raise the free hand to lightly touch or point at the front surface detail so that feature reads clearly.")
_JOB_OPEN_COMPARTMENT = (
    "Open or part the near compartment with one hand and hold the interior briefly visible to camera.")
_JOB_ADJUST_CONTROL = (
    "Use one hand to adjust the near fit control (strap, dial, or buckle) until a clear change is visible.")
_JOB_TILT_TURN = (
    "Tilt or turn the product with both hands so a new face catches the light, then settle into a brief front hold.")
_JOB_SINGLE_SHOULDER = (
    "Slip one strap or the near wear point onto the body and lightly settle it so the worn/carry pose reads clearly.")
_JOB_DUAL_HANDLE_LIFT = (
    "Raise and lower the bag by its top handle with both hands so both original straps keep hanging unchanged.")
_JOB_DUAL_STRAP_WEAR = (
    "Place both original shoulder straps over the shoulders and wear the bag on the back briefly, "
    "without adding or relocating strap hardware.")
_JOB_DUAL_STRAP_ADJUST = (
    "Use one hand to adjust a rear dual-strap buckle or slider until a clear change is visible, "
    "keeping both original straps attached at their factory points.")
# Category-safe showcase actions. Subclip jobs must stay plain English (no CJK).
_JOB_LIFT_PRESENT = (
    "Lift and present the product steadily so its outline stays visible.")
_JOB_SLOW_TURN = (
    "Slowly turn the product to show another surface or detail, then settle into a brief front hold.")
_JOB_POINT_SELLING = (
    "Lightly point at the front surface selling point with a fingertip.")

_INTERACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(
        r"搭|背|穿|戴|肩|出门|日常|外出|怎么用|上身|佩戴|"
        r"\b(?:wear|worn|carry|shoulder|outfit|daily|go[- ]?out|put\s+on|slip\s+on)\b", re.I),
     _JOB_SINGLE_SHOULDER),
    (re.compile(
        r"细节|装饰|点缀|俏皮|特写|指|摸|轻触|看清|纹理|缝线|"
        r"\b(?:detail|accent|feature|texture|stitch|point|touch|tap|highlight)\b", re.I),
     _JOB_TOUCH_DETAIL),
    (re.compile(
        r"打开|拉开|里面|口袋|分层|分区|内里|拉链|"
        r"\b(?:open|unzip|reveal|inside|interior|pocket|compartment|zip)\b", re.I),
     _JOB_OPEN_COMPARTMENT),
    (re.compile(
        r"调|调节|长短|松紧|扣|旋钮|开关|"
        r"\b(?:adjust|tune|loosen|tighten|dial|switch|buckle|slider)\b", re.I),
     _JOB_ADJUST_CONTROL),
    (re.compile(
        r"颜色|外观|整体|样子|提着|正面|转|侧|"
        r"\b(?:color|look|style|front|angle|turn|tilt|display|show)\b", re.I),
     _JOB_TILT_TURN),
)
_GENERIC_INTERACTIONS = (_JOB_LIFT_PRESENT, _JOB_SLOW_TURN, _JOB_POINT_SELLING)
_DEFAULT_INTERACTIONS = _GENERIC_INTERACTIONS
_APPAREL_INTERACTIONS = (
    _JOB_SINGLE_SHOULDER, _JOB_ADJUST_CONTROL, _JOB_TOUCH_DETAIL, _JOB_TILT_TURN,
)
_DUAL_BACKPACK_INTERACTIONS = (
    _JOB_DUAL_HANDLE_LIFT, _JOB_DUAL_STRAP_WEAR, _JOB_DUAL_STRAP_ADJUST, _JOB_TOUCH_DETAIL, _JOB_TILT_TURN,
)
_STATIC_HOLD_JOB = re.compile(
    r"\b(?:hold(?:s|ing)?|held|keep(?:s|ing)?|kept|remain(?:s|ing)?|stay(?:s|ing)?|steady|static)\b"
    r"[^.]{0,80}\b(?:chest|torso|handle|grip|pose|camera|still|level)\b"
    r"|\b(?:both\s+straps?\s+hang|straps?\s+hang(?:ing)?\s+naturally)\b"
    r"|\b(?:no\s+(?:hand|arm|body)\s+(?:move|motion|change)|stands?\s+still|talking[- ]?head)\b",
    re.I,
)
_DUAL_BACKPACK_CUE = re.compile(
    r"双肩包|双肩背|两根肩带|两条肩带|\b(?:backpacks?|rucksacks?|knapsacks?|both\s+straps?)\b", re.I)
_SINGLE_SHOULDER_PRODUCT = re.compile(
    r"斜挎|单肩包|单肩斜挎|腋下包|\b(?:cross[- ]?body|shoulder\s+bags?|sling\s+bags?|messenger\s+bags?)\b", re.I)
# Garment words only. A lone 穿 or the word 日常 must not classify a product as apparel.
_APPAREL_PRODUCT = re.compile(
    r"连衣裙|半身裙|上衣|外套|衣服|羽绒服|卫衣|衬衫|T恤|针织衫|风衣|大衣|长裤|短裤|"
    r"\b(?:dresses?|garments?|apparel|jackets?|shirts?|blouses?|coats?|sweaters?|hoodies?|"
    r"clothing|skirts?|trousers|jeans|t-shirts?)\b",
    re.I,
)
_GENERIC_FORBIDDEN_ACTION = re.compile(
    r"\b(?:straps?|shoulders?|cavit(?:y|ies)|compartments?|zippers?|buckles?|"
    r"interiors?|wear(?:ing)?|worn)\b|"
    r"肩带|内腔|腔体|隔层|拉链",
    re.I,
)
_DUAL_STRAP_JOB = re.compile(
    r"\bboth (?:original )?(?:shoulder )?straps\b|\bdual-strap\b|\btwo shoulder straps\b|\bsecond strap\b",
    re.I,
)
_SINGLE_SHOULDER_ACTION = re.compile(
    r"\b(?:slip one strap|one strap|single[- ]shoulder|one[- ]shoulder|sling(?:s|ing|ed)?|"
    r"cross[- ]?body|over one shoulder)\b|单肩|斜挎", re.I)
_STRUCTURE_MUTATION = re.compile(
    r"\b(?:add(?:s|ing)?|invent(?:s|ing)?|grow(?:s|ing)?|new)\b[^.]{0,40}\b(?:strap|hardware|fitting|ring|buckle)\b|"
    r"\b(?:relocat(?:e|es|ing)|move(?:s|ing)?|shift(?:s|ing)?)\b[^.]{0,40}\b(?:strap|attachment|hardware|D[- ]?ring)\b",
    re.I,
)


def _structure_context_text(*, film: Path | None = None, row: dict | None = None) -> str:
    chunks: list[str] = []
    if isinstance(row, dict):
        beat = row.get("beat") if isinstance(row.get("beat"), dict) else {}
        for key in ("job", "spoken"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                chunks.append(value)
        for key in ("subject", "action_category", "copy_visual_sync", "opening_composition", "intent"):
            value = beat.get(key)
            if isinstance(value, str) and value.strip():
                chunks.append(value)
    if film is not None:
        try:
            from .beats import product_is_backpack
        except ImportError:
            from beats import product_is_backpack
        for name in ("BRIEF-RULES", "SIZE-LOCK", "PRODUCT-KIT"):
            path = Path(film) / "qa" / f"{name}.json"
            if not path.is_file():
                continue
            try:
                payload = read_strict_json(path)
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            for key in ("product_name", "product_category", "category", "phrase", "worn_rule",
                        "user_spec_text", "rules"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    chunks.append(value)
                elif isinstance(value, dict):
                    chunks.extend(str(item) for item in value.values() if isinstance(item, str))
            claims = payload.get("allowed_claims")
            if isinstance(claims, list):
                chunks.extend(claim for claim in claims if isinstance(claim, str))
        if product_is_backpack(film=Path(film)):
            chunks.append("backpack dual shoulder")
    return "\n".join(chunks)


def product_structure_profile(*, film: Path | None = None, row: dict | None = None) -> dict:
    """Infer cross-category physical carry/use structure for interaction compatibility."""
    text = _structure_context_text(film=film, row=row)
    single = bool(_SINGLE_SHOULDER_PRODUCT.search(text))
    dual = bool(_DUAL_BACKPACK_CUE.search(text))
    if dual and not single:
        return {
            "kind": "dual_backpack",
            "allows_single_shoulder_action": False,
            "allows_dual_wear": True,
        }
    if single and not dual:
        return {
            "kind": "single_shoulder",
            "allows_single_shoulder_action": True,
            "allows_dual_wear": False,
        }
    if dual and single:
        # Explicit dual + convertible: still forbid inventing a one-shoulder sling by default.
        return {
            "kind": "dual_backpack",
            "allows_single_shoulder_action": False,
            "allows_dual_wear": True,
            "allows_open_cavity": True,
            "allows_strap_adjust": True,
        }
    if _APPAREL_PRODUCT.search(text):
        # Wear and fit-adjust are allowed. Open-cavity is not a default action.
        return {
            "kind": "apparel",
            "allows_single_shoulder_action": True,
            "allows_dual_wear": False,
            "allows_open_cavity": True,
            "allows_strap_adjust": True,
        }
    return _generic_structure()


def _generic_structure() -> dict:
    return {
        "kind": "generic",
        "allows_single_shoulder_action": False,
        "allows_dual_wear": False,
        "allows_open_cavity": False,
        "allows_strap_adjust": False,
    }


def job_conflicts_structure(job: str, structure: dict | None = None) -> bool:
    """True when a derived action would alter strap count/hardware or invent a conflicting carry mode."""
    if not isinstance(job, str) or not job.strip():
        return False
    structure = structure or _generic_structure()
    if _STRUCTURE_MUTATION.search(job):
        return True
    kind = structure.get("kind") or "generic"
    if kind == "generic" and _GENERIC_FORBIDDEN_ACTION.search(job):
        return True
    if not structure.get("allows_single_shoulder_action", False) and _SINGLE_SHOULDER_ACTION.search(job):
        return True
    allows_dual = structure.get("allows_dual_wear", kind == "dual_backpack")
    if not allows_dual and _DUAL_STRAP_JOB.search(job):
        return True
    return False


def _structure_safe_defaults(structure: dict) -> tuple[str, ...]:
    kind = structure.get("kind")
    if kind == "dual_backpack":
        return _DUAL_BACKPACK_INTERACTIONS
    if kind == "single_shoulder":
        return (_JOB_SINGLE_SHOULDER, _JOB_TOUCH_DETAIL, _JOB_OPEN_COMPARTMENT, _JOB_TILT_TURN)
    if kind == "apparel":
        return _APPAREL_INTERACTIONS
    return _GENERIC_INTERACTIONS


def _map_job_for_structure(job: str, structure: dict) -> str:
    if not job_conflicts_structure(job, structure):
        return job
    if structure.get("kind") == "dual_backpack":
        if job == _JOB_SINGLE_SHOULDER or _SINGLE_SHOULDER_ACTION.search(job):
            return _JOB_DUAL_STRAP_WEAR
        if job == _JOB_ADJUST_CONTROL:
            return _JOB_DUAL_STRAP_ADJUST
    defaults = _structure_safe_defaults(structure)
    for item in defaults:
        if not job_conflicts_structure(item, structure):
            return item
    return defaults[0]


def allowed_action_prompt(structure: dict) -> str:
    """Stage 5 subclip action list for this product structure. Plain English only."""
    kind = (structure or {}).get("kind")
    if kind == "dual_backpack":
        return (
            "Part 2 and later MUST each introduce a distinct hand or upper-body interaction derived from that "
            "part's spoken meaning (dual-strap wear, top-handle lift, dual-strap adjust, touch/point a front detail, "
            "open/reveal a compartment, or tilt/turn for a new face). "
            "Do not let later parts inherit Part 1's vague hold/display/static pose or a talking-head standstill. "
            "Respect the product's physical structure: never invent straps, relocate hardware, change strap count, "
            "or force a one-shoulder/sling carry; prefer dual-strap wear, top-handle lift, dual-strap adjust, "
            "or front detail touch. "
        )
    if kind == "single_shoulder":
        return (
            "Part 2 and later MUST each introduce a distinct hand or upper-body interaction derived from that "
            "part's spoken meaning (one-strap wear/carry, touch/point a surface detail, open/reveal a compartment, "
            "adjust a strap, or tilt/turn for a new face). "
            "Do not let later parts inherit Part 1's vague hold/display/static pose or a talking-head standstill. "
            "Never invent a second strap. "
        )
    if kind == "apparel":
        return (
            "Part 2 and later MUST each introduce a distinct hand or upper-body interaction derived from that "
            "part's spoken meaning (wear or settle the garment, adjust a fit control, touch/point a surface detail, "
            "or tilt/turn for a new face). "
            "Do not let later parts inherit Part 1's vague hold/display/static pose or a talking-head standstill. "
            "Do not force an open storage cavity. "
        )
    return (
        "Part 2 and later MUST each introduce a distinct hand or upper-body interaction derived from that "
        "part's spoken meaning, chosen only from: lift and present the product so its outline stays visible; "
        "slowly turn the product to show another surface or detail, then settle into a brief front hold; "
        "lightly point at the front surface selling point with a fingertip. "
        "Do not let later parts inherit Part 1's vague hold/display/static pose or a talking-head standstill. "
        "Never invent straps or open a storage cavity. "
    )


def valid_visual_response(response: object, *, require_gap: bool = False) -> bool:
    if not isinstance(response, dict):
        return False
    # Legacy receipts may omit newly added negative flags; default them to the expected PASS value.
    normalized = dict(response)
    for key, expected in SUBCLIP_VISUAL_FLAGS.items():
        if key not in normalized and expected is False:
            normalized[key] = False
    flags = SUBCLIP_VISUAL_FLAGS.keys()
    if (not flags <= normalized.keys() <= flags | {"job_gap", "size_evidence"}
            or any(type(normalized[key]) is not bool for key in flags)):
        return False
    if "size_evidence" in normalized:
        evidence = normalized["size_evidence"]
        if not isinstance(evidence, str) or bool(evidence.strip()) != normalized["size_out_of_tolerance"]:
            return False
    if "job_gap" not in normalized:
        return not require_gap
    gap = normalized["job_gap"]
    return isinstance(gap, str) and (gap == "" if normalized["job_achieved"] else bool(gap.strip()))


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def eligible(row: dict) -> bool:
    sec = row.get("sec")
    return ("beat" in row and not row.get("silent") and type(sec) in (int, float)
            and 8 <= sec < math.inf and bool(row.get("spoken")))


def part_count(row: dict) -> int:
    # Cap each planned part near MAX_I2V_PART_SEC so i2v tails do not hard-hold 6s+ loops.
    return min(4, max(2, math.ceil(float(row["sec"]) / MAX_I2V_PART_SEC)))


def interaction_job_for_spoken(
    spoken: str,
    *,
    part_index: int,
    prior_jobs: list[str] | None = None,
    film: Path | None = None,
    row: dict | None = None,
    structure: dict | None = None,
) -> str:
    """Map part spoken semantics to a structure-compatible hand/upper-body interaction."""
    text = spoken or ""
    profile = structure or product_structure_profile(film=film, row=row)
    prior = [job.strip().casefold() for job in (prior_jobs or []) if isinstance(job, str)]
    defaults = _structure_safe_defaults(profile)
    candidates: list[str] = []
    for pattern, job in _INTERACTION_RULES:
        if pattern.search(text):
            candidates.append(_map_job_for_structure(job, profile))
    if not candidates:
        candidates.append(defaults[(max(part_index, 1) - 1) % len(defaults)])
    # Drop any residual structure-conflicting candidates.
    candidates = [job for job in candidates if not job_conflicts_structure(job, profile)] or list(defaults)
    for job in candidates:
        if job.strip().casefold() not in prior:
            return job
    for offset in range(len(defaults)):
        job = defaults[(max(part_index, 1) - 1 + offset) % len(defaults)]
        if job.strip().casefold() not in prior and not job_conflicts_structure(job, profile):
            return job
    return candidates[0]


def job_is_static_hold(job: str) -> bool:
    return bool(isinstance(job, str) and _STATIC_HOLD_JOB.search(job))


def ensure_interaction_jobs(
    parts: list[dict],
    *,
    film: Path | None = None,
    row: dict | None = None,
    structure: dict | None = None,
) -> list[dict]:
    """Force part2+ distinct interactions; rewrite structure-conflicting or static hold clones."""
    if not isinstance(parts, list) or not parts:
        return parts
    profile = structure or product_structure_profile(film=film, row=row)
    updated: list[dict] = []
    for index, part in enumerate(parts, 1):
        if not isinstance(part, dict):
            updated.append(part)
            continue
        job = part.get("job")
        prior = [item.get("job", "") for item in updated if isinstance(item, dict)]
        conflicts = job_conflicts_structure(str(job or ""), profile)
        needs = conflicts or (
            index > 1 and (
                job_is_static_hold(str(job or ""))
                or (isinstance(job, str) and any(
                    job.strip().casefold() == str(prev or "").strip().casefold() for prev in prior))
            )
        )
        if needs:
            replacement = interaction_job_for_spoken(
                str(part.get("spoken") or ""),
                part_index=index,
                prior_jobs=prior,
                structure=profile,
            )
            # If spoken mapping still conflicts (should not), fall back to structure-safe default.
            if job_conflicts_structure(replacement, profile):
                replacement = _structure_safe_defaults(profile)[(max(index, 1) - 1)
                                                               % len(_structure_safe_defaults(profile))]
            updated.append({**part, "job": replacement})
        else:
            updated.append(part)
    return updated


def opening(film: Path, row: dict) -> Path:
    return film / "first-frames/h3" / f"{row['id']}-first.jpg"


def shot_binding(film: Path, row: dict) -> dict:
    still = opening(film, row)
    return {"plan_version": SUBCLIP_PLAN_VERSION, "spoken": row["spoken"], "sec": row["sec"], "job": row["job"],
            "frame_sha256": file_sha256(still) if still.is_file() else None}


def evidence_inputs(row: dict, binding: dict, plan_sha: str) -> dict:
    return {**binding, "beat_plan_sha256": plan_sha, "shot": row["id"],
            "beat": row["beat"], "part_count": part_count(row)}


def validate_parts(row: dict, parts: object) -> list[dict]:
    if not isinstance(parts, list) or len(parts) != part_count(row):
        raise ValueError("subclip split has the wrong part count")
    prior_jobs: list[str] = []
    for i, part in enumerate(parts, 1):
        if not isinstance(part, dict) or part.keys() != {"sec", "spoken", "job"}:
            raise ValueError("subclip part requires sec, spoken and job")
        sec, spoken, job = part["sec"], part["spoken"], part["job"]
        if type(sec) not in (int, float) or not MIN_PART_SEC <= sec <= MAX_I2V_PART_SEC:
            raise ValueError(f"subclip part duration must be in [{MIN_PART_SEC}, {MAX_I2V_PART_SEC}]")
        if not isinstance(spoken, str) or not spoken_signature(spoken) or any(c in spoken for c in "<>"):
            raise ValueError("subclip part requires plain spoken text")
        if (not isinstance(job, str) or not re.search(r"[A-Za-z]", job)
                or re.search(rf"\bcut(?:s|ting|aways?)?\b|[<>]|{CJK}", job, re.I)
                or any(unicodedata.name(char, "").startswith(
                    ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO", "HALFWIDTH KATAKANA")) for char in job)):
            raise ValueError("subclip part requires plain English job directions without cuts")
        if i > 1 and (job_is_static_hold(job) or job.strip().casefold() in prior_jobs):
            raise ValueError("subclip part2+ requires a distinct interaction job, not a static hold/display")
        if job_conflicts_structure(job, product_structure_profile(row=row)):
            raise ValueError("subclip job conflicts with product physical structure")
        prior_jobs.append(job.strip().casefold())
        spoken = compile_shot_text(spoken)["spoken"]
        # Same sayable budget as Stage 5 subclip prompt lint — do not allow a looser
        # sec*1.05 escape that Stage 5 later rejects as prompt_lint.
        vo_speech_timing({"id": f"{row['id']}-P{i}", "sec": sec, "beat": row["beat"]}, spoken)
    if abs(sum(p["sec"] for p in parts) - row["sec"]) > .35 + 1e-9:
        raise ValueError("subclip durations disagree with the shot duration")
    expected = spoken_signature(compile_shot_text(row["spoken"])["spoken"])
    if (spoken_signature("".join(p["spoken"] for p in parts)) != expected
            or [token for p in parts for token in spoken_signature(p["spoken"])] != expected):
        raise ValueError("subclip dialogue differs from the locked line")
    return parts


def load(film: Path) -> dict:
    path = film / SUBCLIP_PLANS_NAME
    plans = read_strict_json(path) if path.is_file() else {"shots": {}}
    if not isinstance(plans.get("shots"), dict):
        raise ValueError("SUBCLIP-PLANS.json: expected shot entries")
    return plans


def matches(entry: dict, binding: dict) -> bool:
    return isinstance(entry, dict) and all(key in entry and entry[key] == expected
                                           for key, expected in binding.items())


def visual_repair_inputs(row: dict, entry: dict, repair: dict, part: dict) -> dict:
    inputs = {"shot": row["id"], "split_sha256": entry["raw"]["raw"]["sha256"],
              "part": repair["part"], "original_part": part, "review_sheet": repair["review_sheet"]}
    if "mode" in repair:
        inputs["mode"] = repair["mode"]
    return inputs


def visual_repair_limit(mode: str | None) -> int:
    return MAX_I2V_VISUAL_REPAIRS if mode == "i2v" else MAX_VISUAL_REPAIRS


def _replay_visual_repairs(film: Path, row: dict, entry: dict, parts: list[dict]) -> list[dict]:
    repairs = entry.get("visual_repairs", [])
    part_modes = entry.get("part_modes", {})
    max_repairs = sum(
        MAX_VISUAL_REPAIRS + (MAX_I2V_VISUAL_REPAIRS if part_modes.get(str(index), {}).get("mode") == "i2v" else 0)
        for index in range(1, len(parts) + 1)
    )
    if not isinstance(repairs, list) or len(repairs) > max_repairs:
        raise ValueError("invalid subclip visual repair history")
    handoffs = entry.get("handoff_repairs", [])
    if not isinstance(handoffs, list) or len(handoffs) > 1:
        raise ValueError("invalid subclip handoff repair history")
    if not repairs and not handoffs:
        return parts
    parts = validate_parts(row, parts).copy()
    repair_counts: dict[tuple[int, str | None], int] = {}
    repair_keys = {"part", "review_sheet", "raw"}
    history = repairs.copy()
    if handoffs:
        handoff = handoffs[0]
        if (not isinstance(handoff, dict) or handoff.keys() !=
                {"part", "review_sheet", "previous_last_frame", "after_visual_repairs", "raw"}):
            raise ValueError("invalid subclip handoff repair")
        boundary = handoff["after_visual_repairs"]
        if type(boundary) is not int or not 0 <= boundary <= len(repairs):
            raise ValueError("invalid subclip handoff repair order")
        # A revised preceding part can still use any visual repairs it had left.
        history.insert(boundary, handoff)
    for repair in history:
        if handoffs and repair is handoff:
            if (type(repair["part"]) is not int
                    or repair_counts.get((repair["part"], None)) != MAX_VISUAL_REPAIRS):
                raise ValueError("subclip handoff repair requires exhausted visual repairs")
            parts = _replay_handoff_repair(film, row, entry, parts, repair)
            continue
        if not isinstance(repair, dict) or repair.keys() not in (repair_keys, repair_keys | {"mode"}):
            raise ValueError("invalid subclip visual repair history")
        index = repair["part"]
        if type(index) is not int or not 1 <= index <= len(parts):
            raise ValueError("invalid subclip visual repair part")
        mode = repair.get("mode")
        if "mode" in repair and (mode != "i2v" or part_modes.get(str(index), {}).get("mode") != "i2v"):
            raise ValueError("invalid subclip visual repair mode")
        key = (index, mode)
        repair_counts[key] = repair_counts.get(key, 0) + 1
        if repair_counts[key] > visual_repair_limit(mode):
            raise ValueError("invalid subclip visual repair history")
        sheet = film / repair["review_sheet"]
        raw_path = bound_raw_path(film, repair["raw"])
        evidence = read_strict_json(raw_path)
        inputs = evidence["inputs"]
        part = parts[index - 1]
        expected = visual_repair_inputs(row, entry, repair, part)
        response = evidence["response"]
        if (sheet.name != "review.jpg" or not sheet.resolve().is_relative_to(film.resolve())
                or not re.fullmatch(rf"{row['id']}-[a-f0-9]{{12}}-subclip-visual-repair\.json", raw_path.name)
                or not re.fullmatch(r"[a-f0-9]{64}", inputs.get("prompt_sha256", ""))
                or ("mode" in inputs) != ("mode" in expected)
                or any(inputs.get(key) != value for key, value in expected.items())
                or inputs.get("image_sha256") != [file_sha256(sheet)]
                or not isinstance(response, dict) or response.keys() != {"job"}):
            raise ValueError("subclip visual repair evidence differs from the original part or review sheet")
        parts[index - 1] = {**part, "job": response["job"]}
    return parts


def review_inputs(take: Path, state: dict, part: dict) -> dict:
    return {"video_sha256": state["download_sha256"], "image_sha256": state["image_sha256"],
            "last_frame_sha256": state["last_frame_sha256"], "job": part["job"],
            "sheet_sha256": file_sha256(take / "review.jpg")}


def handoff_repair_evidence(film: Path, row: dict, entry: dict, parts: list[dict], repair: dict
                            ) -> tuple[str, dict, list[Path]]:
    index = repair["part"]
    if row["closeness"] != "other" or type(index) is not int or not 2 <= index <= len(parts):
        raise ValueError("invalid subclip handoff repair part")
    previous, failed = parts[index - 2:index]
    sheet, frame = (film / repair[key] for key in ("review_sheet", "previous_last_frame"))
    root = film.resolve()
    if (sheet.name != "review.jpg" or frame.name != f"part-{index - 1}-last.jpg"
            or any(not path.resolve().is_relative_to(root) for path in (sheet, frame))):
        raise ValueError("invalid subclip handoff images")
    sheet_sha, frame_sha = file_sha256(sheet), file_sha256(frame)
    previous_take = read_strict_json(frame.with_name("take.task.json"))
    failed_take = read_strict_json(sheet.with_name("take.task.json"))
    for take, part, number in ((previous_take, previous, index - 1), (failed_take, failed, index)):
        if (take.get("shot") != row["id"] or type(take.get("part")) is not int or take["part"] != number
                or take.get("part_sha256") != digest(part)):
            raise ValueError("subclip handoff take differs from the current part")
    if (previous_take.get("acceptance") != "PASS" or previous_take.get("last_frame_sha256") != frame_sha
            or failed_take.get("acceptance") != "FAIL" or failed_take.get("mode") != "i2v"
            or failed_take.get("frame_sha256") != frame_sha
            or failed_take.get("image_sha256", [])[:1] != [frame_sha]):
        raise ValueError("subclip handoff requires the accepted previous frame and its failed continuation")
    review = read_strict_json(bound_raw_path(film, failed_take["review"]))
    flags = review["response"]
    if (review["inputs"] != review_inputs(sheet.parent, failed_take, failed)
            or not valid_visual_response(flags) or not flags["opening_continuity"] or flags["job_achieved"]):
        raise ValueError("subclip handoff requires a faithful opening with an incomplete job")
    details = {"previous_part": previous, "failed_part": failed, "parent_job": row["job"],
               "job_gap": flags.get("job_gap", "")}
    prompt = (
        f"Repair the handoff from subclip part {index - 1} to part {index}. Image 1 is the failed part's review sheet "
        "with OPENING ANCHOR, GEN 1 through GEN 6, and GEN LAST. Image 2 is the previous part's actual last frame. "
        f"Keep the {row['beat']['shot_size']} framing, presenter, product, scene, opening still, spoken lines, "
        "durations, part count, and all other parts fixed. Return previous_job and failed_job in plain English. "
        "Change only the jobs that need revision. End the previous part with the feature named by the failed "
        "part's spoken line clearly visible and ready to demonstrate. The failed part is locked in i2v to "
        "that last frame. Give it one coarse visible outcome that can be judged from six sampled frames "
        "within its duration. Avoid fingertip choreography. Do not close, reverse, or replace the product action "
        "unless that part's spoken line asks for it. Use continuous action without cuts or media tags. "
        + json.dumps(details, ensure_ascii=False)
    )
    inputs = {"shot": row["id"], "split_sha256": entry["raw"]["raw"]["sha256"],
              "part": index, "after_visual_repairs": repair["after_visual_repairs"],
              "previous_part": previous, "failed_part": failed, "review_sheet": repair["review_sheet"],
              "previous_last_frame": repair["previous_last_frame"], "review": failed_take["review"],
              "image_sha256": [sheet_sha, frame_sha], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    return prompt, inputs, [sheet, frame]


def handoff_parts(row: dict, parts: list[dict], index: int, response: dict) -> list[dict]:
    if (not isinstance(response, dict) or response.keys() != {"previous_job", "failed_job"}
            or any(not isinstance(job, str) for job in response.values())):
        raise ValueError("invalid subclip handoff jobs")
    updated = parts.copy()
    for offset, key in ((index - 2, "previous_job"), (index - 1, "failed_job")):
        job = response[key].strip()
        if job != parts[offset]["job"].strip():
            updated[offset] = {**parts[offset], "job": job}
    return validate_parts(row, updated)


def _replay_handoff_repair(film: Path, row: dict, entry: dict, parts: list[dict], repair: dict) -> list[dict]:
    _, expected, _ = handoff_repair_evidence(film, row, entry, parts, repair)
    raw = bound_raw_path(film, repair["raw"])
    evidence = read_strict_json(raw)
    if (not re.fullmatch(rf"{re.escape(row['id'])}-[a-f0-9]{{12}}-subclip-handoff-repair\.json", raw.name)
            or evidence["inputs"] != expected):
        raise ValueError("subclip handoff repair evidence changed")
    updated = handoff_parts(row, parts, repair["part"], evidence["response"])
    if updated == parts:
        raise ValueError("subclip handoff repair must change a job")
    return updated


def compare_part_asr(part: dict, asr: Path, shot: str, video_sha: str) -> dict:
    expected = compile_shot_text(part["spoken"])["spoken"]
    try:
        from .spoken_normalize import normalize_spoken
    except ImportError:
        from spoken_normalize import normalize_spoken
    expected = normalize_spoken(expected)
    recognized = _read_transcript(asr, shot, video_sha=video_sha)
    compared = meaning_transcript(read_strict_json(asr), recognized, expected=expected)
    return compare_meaning(expected, compared, strict_additions=True)


def _validate_asr_part_mode(film: Path, row: dict, entry: dict, mode: dict) -> None:
    task_rel = Path(mode["take_task"])
    task = film / task_rel
    video, asr = task.with_name("video.mp4"), task.with_name("asr.json")
    root = film.resolve()
    if (task_rel.is_absolute() or task.name != "take.task.json"
            or any(not path.resolve().is_relative_to(root) for path in (task, video, asr))
            or file_sha256(task) != mode["take_sha256"]):
        raise ValueError("subclip Part 1 ASR mode take binding changed")
    take = read_strict_json(task)
    part = entry["parts"][0]
    video_sha = file_sha256(video)
    if (take.get("shot") != row["id"] or type(take.get("part")) is not int or take["part"] != 1
            or take.get("mode") != "ref2v" or take.get("acceptance") != "FAIL"
            or take.get("failure_categories") != ["asr_meaning"]
            or take.get("frame_sha256") != entry["frame_sha256"]
            or take.get("part_sha256") != digest(part) or take.get("download_sha256") != video_sha
            or take.get("asr_sha256") != mode["asr_sha256"] or file_sha256(asr) != mode["asr_sha256"]):
        raise ValueError("subclip Part 1 ASR mode requires a failed ref2v take and its bound transcript")
    meaning = compare_part_asr(part, asr, row["id"], video_sha)
    if (meaning["verdict"] != "FAIL"
            or take.get("acceptance_error") != "subclip ASR failed: " + ", ".join(meaning["issues"])):
        raise ValueError("subclip Part 1 ASR mode requires a failed ASR meaning comparison")


def _validate_part_modes(film: Path, row: dict, entry: dict) -> None:
    modes = entry.get("part_modes", {})
    if not isinstance(modes, dict) or modes.keys() - {"1"}:
        raise ValueError("invalid subclip part modes")
    if "1" not in modes:
        return
    mode = modes["1"]
    if isinstance(mode, dict) and mode.keys() == {"mode", "take_task", "take_sha256", "asr_sha256"}:
        if mode["mode"] != "i2v":
            raise ValueError("invalid subclip Part 1 ASR mode")
        _validate_asr_part_mode(film, row, entry, mode)
        return
    if (not isinstance(mode, dict) or mode.keys() !=
            {"mode", "take_task", "take_sha256", "review_raw", "review_sheet"} or mode["mode"] != "i2v"):
        raise ValueError("invalid subclip Part 1 mode")
    task_rel, sheet_rel = Path(mode["take_task"]), Path(mode["review_sheet"])
    task, sheet = film / task_rel, film / sheet_rel
    root = film.resolve()
    if (task_rel.is_absolute() or sheet_rel.is_absolute() or task.name != "take.task.json"
            or sheet != task.with_name("review.jpg") or not task.resolve().is_relative_to(root)
            or not sheet.resolve().is_relative_to(root) or not sheet.is_file()
            or file_sha256(task) != mode["take_sha256"]):
        raise ValueError("subclip Part 1 mode take or review sheet binding changed")
    take = read_strict_json(task)
    sid = row["id"]
    if (take.get("shot") != sid or type(take.get("part")) is not int or take["part"] != 1
            or take.get("mode") != "ref2v" or take.get("acceptance") != "FAIL"
            or take.get("frame_sha256") != entry["frame_sha256"] or take.get("review") != mode["review_raw"]):
        raise ValueError("subclip Part 1 mode requires a failed ref2v take and its bound review receipt")
    raw = bound_raw_path(film, mode["review_raw"])
    if (not raw.resolve().is_relative_to(root)
            or not re.fullmatch(rf"{re.escape(sid)}-[a-f0-9]{{12}}-subclip-review\.json", raw.name)):
        raise ValueError("invalid subclip Part 1 mode review path")
    evidence = read_strict_json(raw)
    response = evidence["response"]
    if not valid_visual_response(response) or response["opening_continuity"] is not False:
        raise ValueError("subclip Part 1 mode requires a failed opening continuity review")
    # Bind the reviewed job to the failed take even if later repairs revise the job.
    part = {**entry["parts"][0], "job": evidence["inputs"]["job"]}
    if take.get("part_sha256") != digest(part) or evidence["inputs"] != review_inputs(task.parent, take, part):
        raise ValueError("subclip Part 1 mode review inputs changed")


def part_mode(entry: dict | None, index: int, default: str) -> str:
    if index > 1:
        return "i2v"
    if index == 1 and entry is not None:
        return entry.get("part_modes", {}).get("1", {}).get("mode", default)
    return default


def clear_stale_part1_asr_mode(film: Path, row: dict) -> bool:
    """Drop a Part 1 ASR-i2v binding whose take/transcript evidence no longer validates.

    Returns True when the binding was removed so callers can replan without the stale mode.
    """
    path = film / SUBCLIP_PLANS_NAME
    plans = load(film)
    sid = row["id"]
    entry = plans["shots"].get(sid)
    if not isinstance(entry, dict):
        return False
    modes = dict(entry.get("part_modes") or {})
    mode = modes.get("1")
    if not (isinstance(mode, dict) and mode.keys() == {"mode", "take_task", "take_sha256", "asr_sha256"}
            and mode.get("mode") == "i2v"):
        return False
    try:
        _validate_asr_part_mode(film, row, entry, mode)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    else:
        return False
    modes.pop("1", None)
    updated = {**entry}
    if modes:
        updated["part_modes"] = modes
    else:
        updated.pop("part_modes", None)
    plans["shots"][sid] = updated
    path.write_text(json.dumps(plans, ensure_ascii=False, indent=2) + "\n")
    return True


def current(film: Path, row: dict) -> dict | None:
    if not eligible(row):
        return None
    entry = load(film)["shots"].get(row["id"])
    if entry is None:
        return None
    binding = shot_binding(film, row)
    # Existing entries bind the job through their raw split receipt. Keep
    # replaying those entries without changing the digest on accepted chains.
    legacy = isinstance(entry, dict) and "job" not in entry
    if legacy:
        binding.pop("job")
    if not matches(entry, binding):
        return None
    try:
        plan_sha = entry["beat_plan_sha256"]
        receipt = entry["raw"]
        raw_path = bound_raw_path(film, receipt)
        evidence = read_strict_json(raw_path)
        inputs = evidence["inputs"]
        expected = evidence_inputs(row, binding, plan_sha)
        response = evidence["response"]
        # The full-plan hash records provenance. Replay the shot-specific inputs
        # against the current plan so edits to other shots do not rewrite this evidence.
        if (not re.fullmatch(r"[a-f0-9]{64}", plan_sha)
                or not re.fullmatch(r"[a-f0-9]{64}", inputs.get("prompt_sha256", ""))
                or not re.fullmatch(rf"{row['id']}-[a-f0-9]{{12}}-subclip-split\.json", raw_path.name)
                or any(inputs.get(key) != value for key, value in expected.items())
                or inputs.get("image_sha256") != ([binding["frame_sha256"]] if binding["frame_sha256"] else [])
                or not isinstance(response, dict) or response.keys() != {"parts"}):
            raise ValueError("subclip split evidence differs from the current shot or saved parts")
        if legacy:
            if not isinstance(inputs["job"], str):
                raise ValueError("subclip split evidence requires the original job")
            if inputs["job"] != row["job"]:
                return None
        replayed = ensure_interaction_jobs(
            _replay_visual_repairs(film, row, entry, response["parts"]), film=film, row=row)
        if replayed != entry["parts"]:
            raise ValueError("subclip split evidence differs from the current shot or saved parts")
        validate_parts(row, entry["parts"])
        _validate_part_modes(film, row, entry)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{row['id']}: invalid subclip split evidence: {exc}") from exc
    return entry
