"""Hash-bound visual review for H3 shots."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from bisect import bisect_right
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

try:
    from . import beats, review_policy
    from .config import MAX_SHOT_SEC
    from .reference_clip import object_schema, shot_interval, shot_row, source_info
    from .script_lint import SHOT_RE, read_strict_json, validate_action_adaptations
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256
    from .vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _gather_still_refs, _load_person_lock,
                             invoke_vlm, placement_result_prompt, read_raw, require_provider, save_raw,
                             source_product_rule, write_json)
except ImportError:
    import beats
    import review_policy
    from config import MAX_SHOT_SEC
    from reference_clip import object_schema, shot_interval, shot_row, source_info
    from script_lint import SHOT_RE, read_strict_json, validate_action_adaptations
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256
    from vlm_review import (BOOL, OUTFIT_RULE, PRODUCT_IDENTITY_RULE, _gather_still_refs, _load_person_lock,
                            invoke_vlm, placement_result_prompt, read_raw, require_provider, save_raw,
                            source_product_rule, write_json)

REVIEW_VERSION = 4
PRODUCT_FLAGS = ("person_consistent", "no_baked_captions", "no_hallucinated_tags")
FRAME_NUMBERS = {"type": "array", "items": {"type": "integer"}}
ACTION_SAMPLES = ("earlier", "aligned", "later")
PAIR_REVIEW_ATTEMPTS = 3
class ReviewSchemaError(ValueError):
    """The reviewer returned invalid structured output."""


def _invoke_shot_review(*args, **kwargs):
    try:
        return invoke_vlm(*args, **kwargs)
    except json.JSONDecodeError as exc:
        raise ReviewSchemaError(str(exc)) from exc


PAIR_SCHEMA = object_schema(
    action_match={"type": "array", "items": object_schema(
        **dict.fromkeys(ACTION_SAMPLES, BOOL), reason={"type": "string"},
    )},
    framing_match=BOOL, source_product_frames=FRAME_NUMBERS, source_text_frames=FRAME_NUMBERS,
    issues=review_policy.ISSUES_SCHEMA,
)
PRODUCT_SCHEMA = object_schema(
    identity_ok={"type": "array", "items": BOOL},
    scale={"type": "array", "items": review_policy.SCALE_SCHEMA}, issues=review_policy.ISSUES_SCHEMA,
    **dict.fromkeys(PRODUCT_FLAGS, BOOL),
)


BEAT_FLAGS = {
    "beat_intent_shown": "beat_intent",
    "action_category_present": "beat_action", "visual_hook_match": "hook_strength",
    "no_low_motion_loop": "low_motion_loop",
    "no_structure_hallucination": "structure_hallucination",
}
BEAT_SCHEMA = object_schema(
    **PRODUCT_SCHEMA["properties"], **dict.fromkeys(BEAT_FLAGS, BOOL), opening_composition_match=BOOL,
    shot_size_delta=review_policy.SHOT_SIZE_SCHEMA,
    product_visible={"type": "array", "items": BOOL},
)

OUTDOOR_LOCATION = (r"\b(?:outdoors?|open[- ]air|(?:mountain )?trails?|mountain (?:roads?|paths?)|"
                    r"woods|woodlands?|forests?)\b|户外|室外|野外|山路|山径|林地|树林|森林")
OUTDOOR_CUE = re.compile(OUTDOOR_LOCATION, re.I)
OUTDOOR_RESULT = (
    rf"(?:(?:the|any|an?) )?(?:original |source(?:[- ]beat)? )?(?:{OUTDOOR_LOCATION})"
    r"(?: (?:use|usage|setting|scene|context|scenario|environment|backdrop|location|sequence))*"
    r"(?: (?:(?:described|mentioned|called for|stated|required) )?(?:from|in|by) "
    r"(?:the )?(?:original |source )?(?:beat(?: intent)?|intent))?"
)
OUTDOOR_ONLY_GAP = re.compile(
    r"(?:only )?(?:(?:no|missing|without|(?:it |the (?:shot|clip|video) )?"
    rf"(?:does(?: not|n't)|never|fails? to) (?:show|depict|include|convey|present)s?) {OUTDOOR_RESULT}"
    rf"(?: (?:is )?(?:shown|visible|present))?"
    rf"|{OUTDOOR_RESULT} (?:is |was )?(?:missing|absent|not (?:shown|visible|present)))"
    rf"|(?:只|仅)?(?:缺(?:少)?|没有|未(?:能)?)(?:展示|呈现|体现|出现|看到)?"
    rf"(?:(?:源片|源节拍|源意图|原片|原节拍)(?:(?:要求|描述|提到)的|的)?)?"
    rf"(?:{OUTDOOR_LOCATION})(?:的?(?:使用|应用))?(?:场景|环境|语境|背景)?",
    re.I,
)
TARGET_PLAN_CUE = re.compile(r"\bstudio\b|\btarget (?:visual )?(?:plan|job)\b|影棚|目标(?:画面)?(?:计划|方案|设定)", re.I)
VISIBLE_RESULT_CUE = re.compile(
    r"\b(?:follow(?:s|ed)?|match(?:es|ed)?|achieved|shown|shows?|visible|met|captured|delivered)\b|做到|符合|可见|呈现|拍到",
    re.I,
)
OTHER_GAP_CUE = re.compile(
    r"\b(?:no|not|never|missing|absent|unclear|obscured|hidden|cropped|fails?|off (?:her |the )?shoulders?)\b"
    r"|没(?:有)?|未|缺|看不清|遮挡|裁切",
    re.I,
)


def _target_job_defines_intent(inputs: dict) -> bool:
    return inputs["closeness"] == "other" and "placement_repair" not in inputs


def _source_outdoor_only(evidence: str) -> bool:
    # Require an affirmative target observation and an explicit, location-only gap.
    clauses = [part.strip(" ,.，。；;") for part in re.split(
        r"\b(?:but|however)\b|但是?|[。;；]|\.(?!\d)|(?=\bonly\b|[只仅](?:缺|没|未))", evidence, flags=re.I,
    ) if part.strip(" ,.，。；;")]
    observations = [clause for clause in clauses if not OUTDOOR_ONLY_GAP.fullmatch(clause)]
    observed = " ".join(observations)
    return bool(len(observations) < len(clauses) and TARGET_PLAN_CUE.search(observed) and VISIBLE_RESULT_CUE.search(observed)
                and not OTHER_GAP_CUE.search(observed))


def _only_replaced_source_location(response: dict, inputs: dict) -> bool:
    if not _target_job_defines_intent(inputs):
        return False
    job = inputs.get("job")
    if (not job or OUTDOOR_CUE.search(job) or not OUTDOOR_CUE.search(inputs["beat"].get("intent", ""))
            or not isinstance(response["issues"], list)):
        return False
    findings = [item for item in response["issues"] if isinstance(item, dict) and item.get("check") == "beat_intent"]
    return bool(findings and all(isinstance(item.get("evidence"), str) and _source_outdoor_only(item["evidence"])
                                 for item in findings))


def beat_decision(response: dict, inputs: dict, *, policy: dict | None = None, legacy: bool = False,
                  scope_source_location: bool = True) -> dict:
    if not isinstance(response, dict):
        raise ValueError("Missing structured beat review fields")
    # Legacy beat receipts predate newer negative flags; default to PASS (true).
    response = dict(response)
    if "no_low_motion_loop" not in response:
        response["no_low_motion_loop"] = True
    if "no_structure_hallucination" not in response:
        response["no_structure_hallucination"] = True
    fields = BEAT_SCHEMA["properties"].keys()
    legacy_flag = "shot_size_match" if legacy and "shot_size_delta" not in response else None
    if legacy_flag:
        fields = (fields - {"shot_size_delta"}) | {legacy_flag}
    if response.keys() != fields:
        raise ValueError("Missing structured beat review fields")
    if any(type(response[k]) is not bool for k in (*BEAT_FLAGS, "opening_composition_match")):
        raise ValueError("Missing boolean beat review flags")
    count = len(inputs["generated_times"])
    visible = response["product_visible"]
    if not isinstance(visible, list) or len(visible) != count or any(type(flag) is not bool for flag in visible):
        raise ValueError("Missing per-frame product visibility")
    flags = dict(BEAT_FLAGS)
    hook = beats.visual_hook_required(inputs["beat"])
    if not hook:
        flags.pop("visual_hook_match")
    if inputs["strict_hook"]:
        flags["opening_composition_match"] = "hook_composition"
    advisory = ()
    if scope_source_location and _only_replaced_source_location(response, inputs):
        flags.pop("beat_intent_shown")
        advisory = ("beat_intent",)
    computed = review_policy.flag_issues(response, flags)
    computed.extend(review_policy.shot_size_issues(response, inputs["beat"], legacy_flag=legacy_flag))
    if inputs["beat"]["product_visible"] and not any(visible):
        computed.append(review_policy.issue("product_not_visible", "Required target product is absent throughout.",
                                            "Show the target product clearly during the beat."))
    planned = inputs["beat"]["t1"] - inputs["beat"]["t0"]
    # Short beats often land on the H3 frame grid (e.g. 0.958→1.625). Stage 6 trims these;
    # do not hard-fail visual review solely on that mild overrun.
    if (not beats.duration_matches(inputs["beat"], inputs["closeness"], inputs["actual_sec"])
            and not beats.stage6_trimable(planned, inputs["actual_sec"])):
        computed.append(review_policy.issue("beat_duration", f"Decoded duration {inputs['actual_sec']:.3f}s "
                                            f"exceeds the {beats.tolerance(inputs['closeness']):.0%} beat tolerance.",
                                            "Generate at the bound beat duration."))
    beat = inputs.get("beat") if isinstance(inputs.get("beat"), dict) else {}
    computed.extend(_product_checks(response, count, inputs["size"], policy=policy, legacy=legacy,
                                    legacy_carry=review_policy.uses_legacy_scale(inputs),
                                    presenter_visible=beat.get("presenter_visible")))
    decision = review_policy.evaluate(response["issues"], computed, policy=policy, advisory_reported=advisory)
    decision = review_policy.scope_hook_decision(decision, visual_hook=hook, strict_hook=inputs["strict_hook"])
    if beat.get("presenter_visible") is False:
        decision = demote_hands_only_limb_presenter(decision)
    return _review_result(decision, [{"product_visible": seen} for seen in visible])


_FACE_PRESENTER = re.compile(
    r"(?i)\b(?:face|faces|head|heads|torso|upper\s+body|portrait|chin|cheek|forehead)\b|"
    r"(?:脸|面部|正脸|侧脸|头|头部|上半身|胸口|肩膀以上)"
)
_LIMB_PRESENTER = re.compile(
    r"(?i)\b(?:hand|hands|forearm|forearms|wrist|wrists|arm|arms|finger|fingers|"
    r"leg|legs|trouser|trousers|shoe|shoes|foot|feet|ankle|ankles)\b|"
    r"(?:手|手臂|小臂|前臂|手腕|手指|腿|裤腿|裤管|鞋|脚|脚踝)"
)


def demote_hands_only_limb_presenter(decision: dict) -> dict:
    """In product-only / hands-only beats, limbs may appear; only a face is blocking.

    H3 often keeps a grip or lower body in frame on hands-only films. Treat
    limb-only ``added_presenter`` reports as advisory so soft action acceptance
    can still clear mild composition misses without inventing a face.
    """
    if not isinstance(decision, dict):
        return decision
    blocking = list(decision.get("blocking_issues") or [])
    minor = list(decision.get("minor_issues") or [])
    kept = []
    changed = False
    for item in blocking:
        if not isinstance(item, dict) or item.get("check") != "added_presenter":
            kept.append(item)
            continue
        evidence = str(item.get("evidence") or "")
        if _FACE_PRESENTER.search(evidence) or not _LIMB_PRESENTER.search(evidence):
            kept.append(item)
            continue
        minor.append({**item, "severity": "minor"})
        changed = True
    if not changed:
        return decision
    next_decision = {
        **decision,
        "blocking_issues": kept,
        "minor_issues": minor,
        "verdict": "FAIL" if kept else "PASS",
    }
    return next_decision


def _review_result(result: dict, frames: list[dict]) -> dict:
    return {**result, "status": result["verdict"], "frames": frames,
            "issues": [item["evidence"] for item in result["blocking_issues"]],
            "failure_categories": list(dict.fromkeys(item["check"] for item in result["blocking_issues"]))}


def frame_times(row: dict, source_duration: float) -> list[dict]:
    start, end = shot_interval(row, source_duration)
    sec = row["sec"]
    # Non-script shots under 2s are reviewed on their real duration. Beat reviews use _beat_inputs.
    if type(sec) not in (int, float) or not math.isfinite(sec) or sec <= 0 or sec > MAX_SHOT_SEC:
        raise ValueError(f"{row['id']}: review requires 0 < sec <= {MAX_SHOT_SEC}")
    count = max(2, max(6, math.ceil(sec)))
    margin = min(0.1, sec / 4)
    times = [margin + i * (sec - 2 * margin) / (count - 1) for i in range(count)]
    return [{"generated": at, "source": start + at / sec * (end - start)} for at in times]


def action_windows(row: dict, times: list[dict]) -> list[dict]:
    tolerance = review_policy.load_policy()["action_tolerance_sec"]
    offsets = dict(zip(ACTION_SAMPLES, (-tolerance, 0, tolerance)))
    adaptations = validate_action_adaptations(row)
    start, end = row["t0"], row["t1"]
    replacements = {
        (float(Decimal(str(start)) + Decimal(str(item["t0"]))),
         float(Decimal(str(start)) + Decimal(str(item["t1"])))): item["replacement_action"]
        for item in adaptations
    }
    boundaries = sorted({start, end, *(at for span in replacements for at in span)})
    windows = []
    for at in times:
        center = at["source"]
        index = bisect_right(boundaries, center)
        left, right = boundaries[index - 1], boundaries[index]
        replacement = replacements.get((left, right))
        windows.append({
            **{key: center + offset if offset == 0 or (replacement is None and left <= center + offset < right) else None
               for key, offset in offsets.items()},
            "replacement_action": replacement,
        })
    return windows


def _action_matches(pair: dict, windows: list[dict]) -> list[dict]:
    actions = pair.get("action_match") if isinstance(pair, dict) else None
    if not isinstance(actions, list) or len(actions) != len(windows):
        raise ValueError(f"missing per-frame action_match: need {len(windows)} entries")
    for i, (frame, window) in enumerate(zip(actions, windows), 1):
        reason = frame.get("reason") if isinstance(frame, dict) else None
        if (not isinstance(reason, str) or not reason.strip()
                or any(type(frame.get(key)) is not bool for key in ACTION_SAMPLES)):
            raise ValueError(f"frame {i}: invalid per-frame action_match; give three booleans and a reason")
        skipped = [key for key in ACTION_SAMPLES if frame[key] and window[key] is None]
        if skipped:
            raise ValueError(f"frame {i}: invalid per-frame action_match; return false for SKIP: {', '.join(skipped)}")
    return actions


def shot_decision(pair: dict, product: dict, windows: list[dict], size: dict, *, legacy: bool = False,
                  legacy_carry: bool = False) -> dict:
    frames = [{"adapted": window["replacement_action"] is not None, "matched_source": None} for window in windows]
    count = len(windows)
    computed = []
    actions = _action_matches(pair, windows)
    previous = -math.inf
    for i, (frame, window) in enumerate(zip(actions, windows), 1):
        matches = [window[key] for key in ACTION_SAMPLES if frame[key]]
        match = next((at for at in matches if at >= previous), None)
        if match is None:
            evidence = "action_match out of source order" if matches else "action_match failed"
            computed.append(review_policy.issue("action_match", f"frame {i}: {evidence} ({frame['reason']})",
                                                "Match the source action or declared adaptation in this window."))
            continue
        frames[i - 1]["matched_source"] = previous = match
    computed.extend(review_policy.flag_issues(pair, {"framing_match": "gross_framing"}))
    for key, check in (("source_product_frames", "identity"), ("source_text_frames", "captions")):
        flagged = pair.get(key)
        if not isinstance(flagged, list) or any(type(i) is not int or not 1 <= i <= count for i in flagged):
            raise ValueError(f"invalid {key}")
        if flagged:
            computed.append(review_policy.issue(check, f"{key}: {flagged}", f"Remove residual source {check}."))
    computed.extend(_product_checks(product, count, size, legacy=legacy, legacy_carry=legacy_carry))
    for response in (pair, product):
        if not isinstance(response.get("issues"), list):
            raise ValueError("missing structured shot review issues")
    return _review_result(review_policy.evaluate(pair["issues"] + product["issues"], computed), frames)


def _product_checks(product: dict, count: int, size: dict, *, policy: dict | None = None, legacy: bool = False,
                    legacy_carry: bool = False, presenter_visible: bool | None = None) -> list[dict]:
    computed = []
    if not isinstance(product, dict):
        raise ValueError("missing structured product review fields")
    identities, scales = product.get("identity_ok"), product.get("scale")
    if not isinstance(identities, list) or len(identities) != count or any(type(value) is not bool for value in identities):
        raise ValueError("missing per-frame identity_ok")
    if not isinstance(scales, list) or len(scales) != count:
        raise ValueError("missing per-frame scale")
    for i, (identity, scale) in enumerate(zip(identities, scales), 1):
        if not identity:
            computed.append(review_policy.issue("identity", f"frame {i}: identity_ok = false", "Match the target product."))
        computed.extend({**item, "evidence": f"frame {i}: {item['evidence']}"}
                        for item in review_policy.scale_issues(scale, size, policy=policy, legacy=legacy, legacy_carry=legacy_carry))
    computed.extend(review_policy.flag_issues(product, {
        "person_consistent": person_consistency_check(presenter_visible),
        "no_baked_captions": "captions",
        "no_hallucinated_tags": "identity",
    }))
    return computed


def person_consistency_check(presenter_visible: object) -> str:
    """Blocking ``person`` when a face is required; minor ``person_unseen`` when it is not."""
    return "person_unseen" if presenter_visible is False else "person"


def _review_inputs(film: Path, row: dict, *, video: Path | None = None,
                   legacy: bool = False,
                      legacy_scale: bool = False) -> tuple[dict, Path, list[tuple[str, Path]], dict]:
    shot = row["id"]
    source, duration = source_info(film)
    refs, size = _gather_still_refs(film, shot)
    if not (size.get("physical_cm") or size.get("canon_still") or any(label in ("size_diagram", "worn_scale_ref") for label, _ in refs)):
        raise ValueError("SIZE-LOCK.json: visual review requires physical_cm or a scale reference")
    refs.append(("SHOT STILL", film / "first-frames/h3" / f"{shot}-first.jpg"))
    times = frame_times(row, duration)
    inputs = {
        "review_version": REVIEW_VERSION,
        "shot_sha256": file_sha256(video if video is not None else film / "shots" / f"{shot}.mp4"),
        "source_sha256": file_sha256(source),
        "frame_times": times,
        "action_adaptations": validate_action_adaptations(row),
        "action_windows": action_windows(row, times),
        "size_lock_sha256": file_sha256(film / "qa/SIZE-LOCK.json"),
        "size": review_policy.size_context(size),
        "refs_sha256": {label: file_sha256(path) for label, path in refs},
    }
    if not legacy:
        inputs["visual_review_schema"] = (review_policy.LEGACY_SCALE_SCHEMA_VERSION if legacy_scale
                                          else review_policy.VISUAL_REVIEW_SCHEMA_VERSION)
    person = film / "qa/PERSON-LOCK.json"
    if person.is_file():
        inputs["person_lock_sha256"] = file_sha256(person)
    return inputs, source, refs, size


def _sheet_path(film: Path, shot: str, review_id: str, kind: str) -> Path:
    return film / CONTACT_DIR_NAME / f"{shot}-{review_id}-{kind}.jpg"


def _beat_inputs(film: Path, row: dict, video: Path, refs: list, size: dict, *, legacy: bool = False,
                      legacy_scale: bool = False) -> dict:
    digest = file_sha256(video)
    try:
        actual = ffprobe_duration(video)
    except subprocess.SubprocessError as exc:
        raise ValueError(f"{row['id']}: cannot read generated duration") from exc
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError(f"{row['id']}: invalid generated duration")
    count = max(6, math.ceil(actual))
    # Start at frame zero and stop on a decodable frame before the stream ends.
    times = [round(i * (actual - min(.075, actual / 4)) / (count - 1), 6) for i in range(count)]
    person = film / "qa/PERSON-LOCK.json"
    inputs = {**beats.review_context(row), "job": row["job"], "adaptation_reason": row["adaptation_reason"],
              "review_version": REVIEW_VERSION, "review_kind": "h3-beat", "actual_sec": actual,
              "shot_sha256": digest, "generated_times": times,
              "size": review_policy.size_context(size), "size_lock_sha256": file_sha256(film / "qa/SIZE-LOCK.json"),
              "refs_sha256": {label: file_sha256(path) for label, path in refs}}
    if not legacy:
        inputs["visual_review_schema"] = (review_policy.LEGACY_SCALE_SCHEMA_VERSION if legacy_scale
                                          else review_policy.VISUAL_REVIEW_SCHEMA_VERSION)
    if person.is_file():
        inputs["person_lock_sha256"] = file_sha256(person)
    if "placement_repair" in row:
        inputs["placement_repair"] = row["placement_repair"]
    if "subclip_job_repair" in row:
        inputs["subclip_job_repair"] = row["subclip_job_repair"]
    if "subclip_job_repair_history" in row:
        inputs["subclip_job_repair_history"] = row["subclip_job_repair_history"]
    return inputs


def _beat_refs(film: Path, shot: str) -> tuple[list, dict]:
    refs, size = _gather_still_refs(film, shot)
    refs.append(("SHOT STILL", film / "first-frames/h3" / f"{shot}-first.jpg"))
    return refs, size


def _review_beat(film: Path, row: dict, video: Path, provider: str, *, record: bool) -> dict:
    shot = row["id"]
    refs, size = _beat_refs(film, shot)
    inputs = _beat_inputs(film, row, video, refs, size)
    review_id = uuid4().hex
    dest = _sheet_path(film, shot, review_id, "beat")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="replica-beat-review-") as directory:
        work = Path(directory)
        frames = [(f"{i} GEN {at:.3f} SEC", extract_review_frame(video, at, work / f"gen-{i}.jpg"))
                  for i, at in enumerate(inputs["generated_times"], 1)]
        # Keep close-up evidence legible for longer shots by making several rows.
        sheet = build_review_sheet(refs + frames, work / "beat.jpg", cols=6, work=work)
        shutil.copyfile(sheet, dest)
    inputs["beat_sheet_sha256"] = file_sha256(dest)
    person = _load_person_lock(film)
    target_job_intent = _target_job_defines_intent(inputs)
    intent_rule = (
        "Judge beat_intent against the target job and require every visible result it calls for. "
        "Use the source beat intent as background. Where the job replaces the source location, lighting or clothing, "
        "evaluate the target setting and appearance. Do not require the original outdoors, mountain road, woodland, "
        "lighting or clothing unless the job calls for it. "
        if target_job_intent else ""
    )
    prompt = (
        f"First {len(refs)} images are our target references ({', '.join(label for label, _ in refs)}). "
        f"The next {len(frames)} numbered images are generated frames in time order, including its first frame. "
        f"Judge this shot's storytelling outcome as a whole. {review_policy.SHOT_SIZE_PROMPT}"
        "Set beat_intent_shown when the required visible result is shown sufficiently and set "
        "action_category_present when the broad action is visible across the sequence. The target visual plan gives "
        "one way to deliver the beat. Accept a different gesture or handling sequence that visibly delivers the same "
        "outcome and broad action. Require the observable result, such as showing a feature in use or revealing "
        "the interior of a compartment, "
        "without requiring the planned finger placement, sequence of small motions, or a particular material reaction. "
        "Accept documented product-trait substitutions when the analogous result is visible. "
        f"Visual hook type review required: {beats.visual_hook_required(row['beat'])}. For false, return visual_hook_match true. "
        "For a required hook, judge the broad visual device within the first three seconds, such as a quick "
        "product reveal, an action, or an attention-grabbing first image. Motion blur, exact hand position, "
        "lighting and precise object placement are stylistic details, not hook types. A product entering the frame "
        "promptly and becoming obvious can satisfy an action-based product reveal. "
        f"Tight opening composition required: {inputs['strict_hook']}. When false, return opening_composition_match true "
        "and do not report hook_composition. "
        "Use the check names beat_intent, beat_action, hook_strength, hook_composition, low_motion_loop "
        "and structure_hallucination with visible evidence for any failed corresponding flag. "
        "Check opening_composition_match by spatial relationships for an own hook or true otherwise. "
        "Set no_low_motion_loop false (check low_motion_loop) when a non-freeze shot lasting over about "
        "3 seconds shows a standing-still talking-head loop: hands and product stay nearly motionless while "
        "only the head repeats a mechanical micro-nod. Freeze/detail holds that intentionally keep still are fine. "
        "Set no_structure_hallucination false (check structure_hallucination) when the product gains, loses, or "
        "relocates straps/hardware versus PRODUCT REF / OPENING ANCHOR — for example a dual-shoulder backpack "
        "growing a new single-shoulder strap from a side D-ring, or a handle disappearing or shifting. "
        "Legitimate rear/side views of original dual straps, buckles, or adjusters already on PRODUCT REF are fine. "
        f"{beats.visual_directions(row, source_intent_context=target_job_intent)} Target visual plan: {row['job']}. "
        f"{intent_rule}"
        f"Documented feature substitution: {row['adaptation_reason'] or 'none'}. "
        f"{placement_result_prompt(row)}"
        "Distinguish visible outcomes from selling claims carried by dialogue. Do not demand extra props, "
        "scenes or graphics just to illustrate a spoken sales context. "
        f"The planned line is {json.dumps(row.get('spoken', ''), ensure_ascii=False)}. Audio is reviewed separately. "
        "Give one identity_ok, product_visible and scale entry per generated frame. When product is unseen, "
        "set product_visible false and identity_ok true unless a visibly wrong product appears. "
        f"{PRODUCT_IDENTITY_RULE} {review_policy.SCALE_PROMPT} {OUTFIT_RULE} "
        f"Apply the kit's worn fit where applicable: {json.dumps(size.get('worn_rule'), ensure_ascii=False)}. "
        f"Presenter casting: {json.dumps(person.get('traits', {}), ensure_ascii=False)}. "
        f"Presenter visible: {inputs['beat'].get('presenter_visible')}. "
        "Use the generated still and target presenter canon to judge continuity. "
        "When the presenter is not visible, absence of a face or presenter is correct: "
        "set person_consistent true for that product-only part. "
        "No presenter face is expected in a product-only or hands-only beat. "
        "Hands, wrists, forearms, lower legs, or shoes may remain in frame while handling "
        "the product; do not report added_presenter for limbs alone. Report added_presenter "
        "only when a face or full upper body enters a product-only beat. "
        "Accept mild grip or placement motion when the opening frame matches the planned still "
        "and the target product identity stays correct. "
        "Report any baked captions, watermarks and hallucinated attached tags. "
        + review_policy.STILL_ISSUES
    )
    invalid = []
    for attempt in range(PAIR_REVIEW_ATTEMPTS):
        try:
            response, used = _invoke_shot_review([dest], prompt, BEAT_SCHEMA, provider=provider)
        except ReviewSchemaError as exc:
            if attempt + 1 == PAIR_REVIEW_ATTEMPTS:
                raise
            prompt += f" Correct the previous response: {exc}."
            continue
        raw = save_raw(film, shot, review_id, f"beat-attempt-{attempt + 1}", response, used, inputs)
        try:
            decision = beat_decision(response, inputs)
        except ValueError as exc:
            invalid.append(raw)
            if attempt + 1 == PAIR_REVIEW_ATTEMPTS:
                raise ReviewSchemaError(str(exc)) from exc
            prompt += f" Correct the previous response: {exc}."
        else:
            break
    if _beat_inputs(film, shot_row(film, shot), video, *_beat_refs(film, shot)) != {
            k: v for k, v in inputs.items() if k != "beat_sheet_sha256"}:
        raise ValueError(f"{shot}: beat review inputs changed during review")
    raw = save_raw(film, shot, review_id, "beat", response, used, inputs)
    entry = {**inputs, **decision, "provider": used, "review_id": review_id, "raw": {"beat": raw}}
    if invalid:
        entry["invalid_attempts"] = invalid
    if record:
        record_shot_review(film, shot, entry)
    return entry


def review_shot(film: Path, shot: str, *, provider: str = "auto", candidate_video: Path | None = None) -> dict:
    film = Path(film)
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    row = shot_row(film, shot)
    vid = candidate_video if candidate_video is not None else film / "shots" / f"{shot}.mp4"
    if "beat" in row:
        return _review_beat(film, row, vid, provider, record=candidate_video is None)
    inputs, source, refs, size = _review_inputs(film, row, video=vid)
    person = _load_person_lock(film)
    source_product = person.get("source_product")
    leakage_note = (f"Original product to check for visible leftovers only: "
                    f"{json.dumps(source_product, ensure_ascii=False)}. " if source_product else "")
    times = inputs["frame_times"]
    count = len(times)
    windows = inputs["action_windows"]
    review_id = uuid4().hex
    duration = ffprobe_duration(vid)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{shot}: invalid generated duration")
    sheets = {kind: _sheet_path(film, shot, review_id, kind) for kind in ("pair", "product")}
    invalid_pair_attempts = []
    with tempfile.TemporaryDirectory(prefix="replica-shot-") as directory:
        work = Path(directory)
        source_frames = {key: [] for key in ACTION_SAMPLES}
        generated_frames = []
        for i, (at, window) in enumerate(zip(times, windows), 1):
            aligned = extract_review_frame(source, window["aligned"], work / f"src-{i}.jpg")
            for key, items in source_frames.items():
                timestamp = window[key]
                if timestamp is None:
                    items.append((f"{i} SKIP", aligned))
                else:
                    frame = aligned if key == "aligned" else extract_review_frame(source, timestamp, work / f"{key}-{i}.jpg")
                    items.append((f"{i} {key.upper()} {timestamp:.3f} SEC", frame))
            generated_at = at["generated"] * duration / row["sec"]
            generated_frames.append((f"{i} GEN {generated_at:.3f} SEC",
                                     extract_review_frame(vid, generated_at, work / f"gen-{i}.jpg")))
        if duration != row["sec"]:
            inputs["decoded_sample_times"] = [at["generated"] * duration / row["sec"] for at in times]
        pair_sheet = build_review_sheet([item for items in source_frames.values() for item in items] + generated_frames,
                                        work / "pair.jpg", cols=count, work=work)
        cols = max(count, len(refs))
        product_sheet = build_review_sheet(refs, work / "product.jpg", cols=cols, work=work,
                                           bottom_row=generated_frames)

        replacements = {i: window["replacement_action"] for i, window in enumerate(windows, 1)
                        if window["replacement_action"] is not None}
        skips = {i: [sample for sample in ACTION_SAMPLES if window[sample] is None]
                 for i, window in enumerate(windows, 1) if any(window[k] is None for k in ACTION_SAMPLES)}
        pair_prompt = (
            f"Compare {count} numbered generated frames in the bottom row. In each column the first three rows "
            "show the earlier, aligned and later source samples. For each generated frame in order, return "
            "action_match with one independent boolean per source sample (earlier, aligned, later) and a "
            "one-sentence reason about the action and hand positions. Always return false for samples marked SKIP. "
            f"Required false SKIP fields by generated frame number: {json.dumps(skips)}. "
            f"Replacement actions by generated frame number: {json.dumps(replacements, ensure_ascii=False)}. "
            "For those frames only, judge the aligned action and hand positions against the declared replacement. "
            "Set framing_match false only for a gross mismatch in camera angle, shot scale, zoom or distance. "
            "List all 1-based generated frame numbers with the source product or original text. "
            f"{leakage_note}"
            "Report structured issues with check, severity, evidence and fix. Use gross_framing only for large "
            "changes and framing or angle for minor ones."
        )
        feedback = ""
        for attempt in range(1, PAIR_REVIEW_ATTEMPTS + 1):
            try:
                pair, pair_provider = _invoke_shot_review(
                    [pair_sheet], pair_prompt + feedback, PAIR_SCHEMA, provider=provider)
            except ReviewSchemaError as exc:
                if attempt == PAIR_REVIEW_ATTEMPTS:
                    raise
                feedback = f" Previous response was invalid: {exc}. Review the same sheet and return a complete response."
                continue
            require_provider(pair_provider)
            try:
                _action_matches(pair, windows)
            except ValueError as exc:
                sheets["pair"].parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pair_sheet, sheets["pair"])
                invalid_inputs = {**inputs, "pair_sheet_sha256": file_sha256(sheets["pair"]),
                                  "validation_error": str(exc)}
                invalid_pair_attempts.append(
                    save_raw(film, shot, review_id, f"pair-invalid-{attempt}", pair, pair_provider, invalid_inputs)
                )
                if attempt == PAIR_REVIEW_ATTEMPTS:
                    raise ReviewSchemaError(str(exc)) from exc
                feedback = f" Previous response was invalid: {exc}. Review the same sheet and return a complete response."
            else:
                break
        product, product_provider = _invoke_shot_review(
            [product_sheet],
            f"Top row starts with these references in order: {', '.join(label for label, _ in refs)}. "
            f"Inspect all {count} numbered generated frames in the bottom row. For each in order, give identity_ok "
            "and a scale record. Judge target identity only against the labeled target references and report "
            "identity issues only for visible differences in the generated frames. "
            f"{review_policy.SCALE_PROMPT} {PRODUCT_IDENTITY_RULE} "
            f"Judge body and hand scale using SIZE-LOCK physical_cm {json.dumps(size.get('physical_cm'))} and "
            f"the size and body-scale references. Apply the worn fit rule wherever applicable: "
            f"{json.dumps(size.get('worn_rule'), ensure_ascii=False)}. "
            f"Locked presenter traits: {json.dumps(person.get('traits') or {}, ensure_ascii=False)}. "
            f"{OUTFIT_RULE} {source_product_rule({})} "
            "Return person_consistent, no_baked_captions and no_hallucinated_tags for the full shot. "
            + review_policy.STILL_ISSUES,
            PRODUCT_SCHEMA, provider=provider,
        )
        if product_provider != pair_provider:
            raise ValueError("VLM provider changed between shot reviews")
        if _review_inputs(film, shot_row(film, shot), video=vid)[0] != {k: v for k, v in inputs.items() if k != "decoded_sample_times"}:
            raise ValueError(f"{shot}: shot review inputs changed during review")
        for kind, path in (("pair", pair_sheet), ("product", product_sheet)):
            dest = sheets[kind]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
            inputs[f"{kind}_sheet_sha256"] = file_sha256(dest)
    raw = {kind: save_raw(film, shot, review_id, kind, response, pair_provider, inputs)
           for kind, response in (("pair", pair), ("product", product))}
    try:
        decision = shot_decision(pair, product, windows, size)
    except ValueError as exc:
        raise ReviewSchemaError(str(exc)) from exc
    entry = {**inputs, **decision, "review_id": review_id, "provider": pair_provider, "raw": raw}
    if invalid_pair_attempts:
        entry["invalid_pair_attempts"] = invalid_pair_attempts
    if candidate_video is None:
        record_shot_review(film, shot, entry)
    return entry


def record_shot_review(film: Path, shot: str, entry: dict) -> None:
    path = film / VISUAL_LOCK_NAME
    data = read_strict_json(path) if path.is_file() else {"shots": {}}
    data.setdefault("shots", {})[shot] = entry
    write_json(path, data)
    if entry.get("part_trusted_stitch"):
        return
    kind = "beat" if entry.get("review_kind") == "h3-beat" else "pair"
    shutil.copyfile(_sheet_path(film, shot, entry["review_id"], kind), film / CONTACT_DIR_NAME / f"{shot}.jpg")


def _checked_review_id(entry: dict) -> str:
    if not isinstance(entry, dict):
        raise ValueError("missing structured review; run vlm-review-video")
    provider = entry.get("provider")
    require_provider(provider)
    if type(entry.get("review_version")) is not int or entry["review_version"] != REVIEW_VERSION:
        raise ValueError("review_version is stale or missing")
    review_id = entry.get("review_id")
    if not isinstance(review_id, str) or UUID(review_id).hex != review_id:
        raise ValueError("invalid review_id")
    return review_id


def _checked_beat_response(film: Path, row: dict, entry: dict, video: Path, *,
                           rebind_locks: bool = False) -> tuple[dict, dict, dict]:
    sid = row["id"]
    review_id = _checked_review_id(entry)
    legacy = review_policy.legacy_visual_review(entry)
    inputs = _beat_inputs(film, row, video, *_beat_refs(film, sid), legacy=legacy,
                          legacy_scale=review_policy.uses_legacy_scale(entry))
    inputs["beat_sheet_sha256"] = file_sha256(_sheet_path(film, sid, review_id, "beat"))
    recorded = dict(inputs)
    if rebind_locks:
        for key in ("size_lock_sha256", "person_lock_sha256"):
            if key in inputs and key in entry:
                recorded[key] = entry[key]
    if any(entry.get(key) != value for key, value in recorded.items()):
        raise ValueError("beat review inputs changed")
    response = read_raw(film, entry["raw"].get("beat"), sid, review_id, "beat", entry["provider"], recorded)
    result = beat_decision(response, recorded, legacy=legacy)
    if any(entry.get(key) != value for key, value in result.items()):
        # Verify old receipts against the same raw evidence before applying the narrowed scope.
        previous = beat_decision(response, recorded, legacy=legacy, scope_source_location=False)
        if any(entry.get(key) != value for key, value in previous.items()):
            raise ValueError("beat verdict or issues differ from raw response or current policy")
    return inputs, response, result


def rebind_beat_review(film: Path, row: dict, entry: dict) -> None:
    """Carry forward a verified PASS when only shared still-lock digests changed."""
    sid = row["id"]
    inputs, response, decision = _checked_beat_response(
        film, row, entry, film / "shots" / f"{sid}.mp4", rebind_locks=True,
    )
    if decision["status"] != "PASS":
        raise ValueError(f"{sid}: placement repair needs a passing H3 review to preserve acceptance")
    if all(entry.get(key) == value for key, value in inputs.items()):
        return
    review_id = uuid4().hex
    raw = save_raw(film, sid, review_id, "beat", response, entry["provider"], inputs)
    shutil.copyfile(_sheet_path(film, sid, entry["review_id"], "beat"), _sheet_path(film, sid, review_id, "beat"))
    record_shot_review(film, sid, {**inputs, **decision, "provider": entry["provider"], "review_id": review_id,
                                  "raw": {"beat": raw}, "previous_review_id": entry["review_id"]})


def checked_review(film: Path, row: dict, entry: dict, *, video: Path | None = None) -> tuple[str, list[str]]:
    sid = row["id"]
    if "beat" in row:
        video = video if video is not None else film / "shots" / f"{sid}.mp4"
        _, _, result = _checked_beat_response(film, row, entry, video)
        return result["status"], result["issues"]
    review_id = _checked_review_id(entry)
    provider = entry["provider"]
    legacy = review_policy.legacy_visual_review(entry)
    inputs = _review_inputs(film, row, video=video, legacy=legacy,
                            legacy_scale=review_policy.uses_legacy_scale(entry))[0]
    if inputs["shot_sha256"] != entry.get("shot_sha256"):
        raise ValueError("shot_sha256 mismatch; video changed since review")
    if "decoded_sample_times" in entry:
        inputs["decoded_sample_times"] = entry["decoded_sample_times"]
    for kind in ("pair", "product"):
        inputs[f"{kind}_sheet_sha256"] = file_sha256(_sheet_path(film, sid, review_id, kind))
    for key, val in inputs.items():
        if entry.get(key) != val:
            raise ValueError(f"{key} mismatch; review inputs changed")
    pair, product = (read_raw(film, entry["raw"].get(kind), sid, review_id, kind, provider, inputs)
                     for kind in ("pair", "product"))
    result = shot_decision(pair, product, inputs["action_windows"], inputs["size"], legacy=legacy,
                           legacy_carry=review_policy.uses_legacy_scale(inputs))
    if any(entry.get(key) != value for key, value in result.items()):
        raise ValueError("status, frame matches or issues differ from raw responses or current policy")
    return result["status"], result["issues"]


def validate_visual_lock_data(data: dict, film: Path, shots: list) -> list[str]:
    errors = []
    for row in shots:
        sid = row["id"]
        try:
            entry = (data.get("shots") or {}).get(sid)
            # Part-trusted subclip stitches skip secondary whole-shot VLM; bind by sha only.
            if isinstance(entry, dict) and entry.get("part_trusted_stitch") and entry.get("status") == "PASS":
                video = film / "shots" / f"{sid}.mp4"
                if entry.get("shot_sha256") != file_sha256(video):
                    raise ValueError("shot_sha256 mismatch; stitched video changed since part-trusted accept")
                continue
            # Soft micro-action demotion keeps advisory FAIL text in raw; bind by sha only.
            if isinstance(entry, dict) and entry.get("soft_action_accepted") and entry.get("status") == "PASS":
                video = film / "shots" / f"{sid}.mp4"
                digest = file_sha256(video)
                if entry.get("shot_sha256") not in {None, digest}:
                    raise ValueError("shot_sha256 mismatch; video changed since soft-action accept")
                continue
            status, issues = checked_review(film, row, entry)
            if status == "FAIL":
                raise ValueError("visual review failed: " + ", ".join(issues))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"H3-VISUAL-LOCK.json: {sid} {exc}")
    return errors
