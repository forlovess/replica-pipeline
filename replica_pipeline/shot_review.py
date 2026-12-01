"""Source-aligned visual review and human override evidence for H3 shots."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

try:
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC
    from .reference_clip import object_schema, shot_interval, shot_row, source_info
    from .script_lint import SHOT_RE, read_strict_json
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256
    from .vlm_review import BOOL, _gather_still_refs, _load_person_traits, invoke_vlm, read_raw, require_provider, save_raw, write_json
except ImportError:
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC
    from reference_clip import object_schema, shot_interval, shot_row, source_info
    from script_lint import SHOT_RE, read_strict_json
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import CONTACT_DIR_NAME, VISUAL_LOCK_NAME, ffprobe_duration, file_sha256
    from vlm_review import BOOL, _gather_still_refs, _load_person_traits, invoke_vlm, read_raw, require_provider, save_raw, write_json

REVIEW_VERSION = 2
OVERRIDE_NAME = "qa/HUMAN-OVERRIDE.json"
PRODUCT_FLAGS = ("person_consistent", "no_baked_captions", "no_hallucinated_tags")
SIZES = ("match", "too_big", "too_small")
FRAME_NUMBERS = {"type": "array", "items": {"type": "integer"}}
PAIR_SCHEMA = object_schema(
    action_match={"type": "array", "items": object_schema(match=BOOL, reason={"type": "string"})},
    framing_match=BOOL, source_product_frames=FRAME_NUMBERS, source_text_frames=FRAME_NUMBERS,
)
PRODUCT_SCHEMA = object_schema(
    identity_ok={"type": "array", "items": BOOL},
    size_vs_spec={"type": "array", "items": {"type": "string", "enum": list(SIZES)}},
    **dict.fromkeys(PRODUCT_FLAGS, BOOL),
)


def frame_times(row: dict, source_duration: float) -> list[dict]:
    start, end = shot_interval(row, source_duration)
    sec = row["sec"]
    if type(sec) not in (int, float) or not MIN_SHOT_SEC <= sec <= MAX_SHOT_SEC:
        raise ValueError(f"{row['id']}: review requires sec in [{MIN_SHOT_SEC}, {MAX_SHOT_SEC}]")
    count = max(6, math.ceil(sec))
    margin = min(0.1, sec / 4)
    times = [margin + i * (sec - 2 * margin) / (count - 1) for i in range(count)]
    return [{"generated": at, "source": start + at / sec * (end - start)} for at in times]


def shot_result(pair: dict, product: dict, count: int) -> tuple[str, list[str]]:
    if not isinstance(pair, dict) or not isinstance(product, dict):
        return "FAIL", ["malformed shot review"]
    issues = []
    actions = pair.get("action_match")
    if not isinstance(actions, list) or len(actions) != count:
        issues.append("missing per-frame action_match")
    else:
        for i, frame in enumerate(actions, 1):
            reason = frame.get("reason") if isinstance(frame, dict) else None
            if not isinstance(reason, str) or not reason.strip() or frame.get("match") is not True:
                issues.append(f"frame {i}: action_match failed" + (f" ({reason})" if isinstance(reason, str) and reason.strip() else ""))
    if pair.get("framing_match") is not True:
        issues.append("framing_match failed")
    for key in ("source_product_frames", "source_text_frames"):
        frames = pair.get(key)
        if not isinstance(frames, list) or any(type(i) is not int or not 1 <= i <= count for i in frames):
            issues.append(f"invalid {key}")
        elif frames:
            issues.append(f"{key}: {frames}")
    for key, expected in (("identity_ok", True), ("size_vs_spec", "match")):
        values = product.get(key)
        if not isinstance(values, list) or len(values) != count:
            issues.append(f"missing per-frame {key}")
            continue
        for i, value in enumerate(values, 1):
            if value != expected or type(value) is not type(expected):
                issues.append(f"frame {i}: {key} = {value!r}")
    issues.extend(f"{key} failed" for key in PRODUCT_FLAGS if product.get(key) is not True)
    return ("FAIL" if issues else "PASS"), issues


def _review_inputs(film: Path, row: dict) -> tuple[dict, Path, list[tuple[str, Path]], dict]:
    shot = row["id"]
    source, duration = source_info(film)
    refs, size = _gather_still_refs(film, shot)
    if not (size.get("physical_cm") or size.get("canon_still") or any(label in ("size_diagram", "worn_scale_ref") for label, _ in refs)):
        raise ValueError("SIZE-LOCK.json: visual review requires physical_cm or a scale reference")
    refs.append(("SHOT STILL", film / "first-frames/h3" / f"{shot}-first.jpg"))
    inputs = {
        "shot_sha256": file_sha256(film / "shots" / f"{shot}.mp4"),
        "source_sha256": file_sha256(source),
        "frame_times": frame_times(row, duration),
        "size_lock_sha256": file_sha256(film / "qa/SIZE-LOCK.json"),
        "refs_sha256": {label: file_sha256(path) for label, path in refs},
    }
    person = film / "qa/PERSON-LOCK.json"
    if person.is_file():
        inputs["person_lock_sha256"] = file_sha256(person)
    return inputs, source, refs, size


def _sheet_path(film: Path, shot: str, digest: str, kind: str) -> Path:
    return film / CONTACT_DIR_NAME / f"{shot}-{digest[:12]}-{kind}.jpg"


def review_shot(film: Path, shot: str, *, provider: str = "auto") -> dict:
    film = Path(film)
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    row = shot_row(film, shot)
    inputs, source, refs, size = _review_inputs(film, row)
    times = inputs["frame_times"]
    count = len(times)
    digest = inputs["shot_sha256"]
    vid = film / "shots" / f"{shot}.mp4"
    duration = ffprobe_duration(vid)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{shot}: invalid generated duration")
    sheets = {kind: _sheet_path(film, shot, digest, kind) for kind in ("pair", "product")}
    with tempfile.TemporaryDirectory(prefix="replica-shot-") as directory:
        work = Path(directory)
        source_frames, generated_frames = [], []
        for i, at in enumerate(times, 1):
            source_frames.append((f"{i} SRC {at['source']:.3f} SEC",
                                  extract_review_frame(source, at["source"], work / f"src-{i}.jpg")))
            generated_at = at["generated"] * duration / row["sec"]
            generated_frames.append((f"{i} GEN {generated_at:.3f} SEC",
                                     extract_review_frame(vid, generated_at, work / f"gen-{i}.jpg")))
        if duration != row["sec"]:
            inputs["decoded_sample_times"] = [at["generated"] * duration / row["sec"] for at in times]
        pair_sheet = build_review_sheet(source_frames + generated_frames, work / "pair.jpg", cols=count, work=work)
        cols = max(count, len(refs))
        product_sheet = build_review_sheet(refs, work / "product.jpg", cols=cols, work=work,
                                           bottom_row=generated_frames)

        pair, pair_provider = invoke_vlm(
            [pair_sheet],
            f"Compare {count} numbered frame pairs. Top row is the original, bottom row is the generated video. "
            "For each pair in order, return action_match with match and a one-sentence reason about the action "
            "and hand positions. Return framing_match for the entire shot, including camera angle, shot scale and "
            "any unintended zoom or distance change. List all 1-based generated frame numbers that retain the "
            "source product, and all those that retain original subtitles, watermarks or platform text. "
            "Only compare the original and generated frames.",
            PAIR_SCHEMA, provider=provider,
        )
        require_provider(pair_provider)
        product, product_provider = invoke_vlm(
            [product_sheet],
            f"Top row starts with these references in order: {', '.join(label for label, _ in refs)}. "
            f"Inspect all {count} numbered generated frames in the bottom row. For each in order, give identity_ok "
            "(target colors, patterns, patches and accessories) and size_vs_spec (match, too_big, or too_small). "
            f"Judge body and hand scale using SIZE-LOCK physical_cm {json.dumps(size.get('physical_cm'))} and "
            f"the size and body-scale references. Locked presenter traits: {json.dumps(_load_person_traits(film), ensure_ascii=False)}. "
            "Return person_consistent, no_baked_captions and no_hallucinated_tags for the full shot.",
            PRODUCT_SCHEMA, provider=provider,
        )
        if product_provider != pair_provider:
            raise ValueError("VLM provider changed between shot reviews")
        if _review_inputs(film, shot_row(film, shot))[0] != {k: v for k, v in inputs.items() if k != "decoded_sample_times"}:
            raise ValueError(f"{shot}: shot review inputs changed during review")
        for kind, path in (("pair", pair_sheet), ("product", product_sheet)):
            dest = sheets[kind]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
            inputs[f"{kind}_sheet_sha256"] = file_sha256(dest)
    raw = {kind: save_raw(film, shot, digest, kind, response, pair_provider, inputs)
           for kind, response in (("pair", pair), ("product", product))}
    status, issues = shot_result(pair, product, count)
    entry = {**inputs, "review_version": REVIEW_VERSION, "provider": pair_provider, "raw": raw,
             "status": status, "issues": issues}
    path = film / VISUAL_LOCK_NAME
    data = read_strict_json(path) if path.is_file() else {"shots": {}}
    data.setdefault("shots", {})[shot] = entry
    write_json(path, data)
    shutil.copyfile(sheets["pair"], film / CONTACT_DIR_NAME / f"{shot}.jpg")
    return entry


def checked_review(film: Path, row: dict, entry: dict) -> tuple[str, list[str]]:
    sid = row["id"]
    if not isinstance(entry, dict):
        raise ValueError("missing structured review; run vlm-review-video")
    provider = entry.get("provider")
    require_provider(provider)
    if type(entry.get("review_version")) is not int or entry["review_version"] != REVIEW_VERSION:
        raise ValueError("review_version is stale or missing")
    digest = entry.get("shot_sha256")
    if file_sha256(film / "shots" / f"{sid}.mp4") != digest:
        raise ValueError("shot_sha256 mismatch; video changed since review")
    inputs = _review_inputs(film, row)[0]
    if "decoded_sample_times" in entry:
        inputs["decoded_sample_times"] = entry["decoded_sample_times"]
    for kind in ("pair", "product"):
        inputs[f"{kind}_sheet_sha256"] = file_sha256(_sheet_path(film, sid, digest, kind))
    for key, val in inputs.items():
        if entry.get(key) != val:
            raise ValueError(f"{key} mismatch; review inputs changed")
    pair, product = (read_raw(film, entry["raw"].get(kind), sid, digest, kind, provider, inputs)
                     for kind in ("pair", "product"))
    status, issues = shot_result(pair, product, len(inputs["frame_times"]))
    if status != entry.get("status") or issues != entry.get("issues"):
        raise ValueError("status or issues differ from raw responses")
    return status, issues


def _raw_digest(entry: dict) -> str:
    return hashlib.sha256("".join(entry["raw"][kind]["sha256"] for kind in ("pair", "product")).encode()).hexdigest()


def _override_doc(film: Path) -> dict:
    path = film / OVERRIDE_NAME
    return read_strict_json(path) if path.is_file() else {"shots": {}}


def matching_override(film: Path, sid: str, entry: dict) -> dict | None:
    if entry.get("status") != "FAIL":
        return None
    row = _override_doc(film).get("shots", {}).get(sid)
    if (isinstance(row, dict) and row.get("shot") == sid and row.get("by") == "human"
            and isinstance(row.get("reason"), str) and row["reason"].strip()
            and isinstance(row.get("at"), str) and row["at"].strip()
            and row.get("shot_sha256") == entry["shot_sha256"] and row.get("review_raw_sha256") == _raw_digest(entry)):
        return row
    return None


def record_human_override(film: Path, sid: str, reason: str) -> dict:
    if not SHOT_RE.fullmatch(sid) or not reason.strip():
        raise ValueError("override requires a valid shot ID and reason")
    entry = read_strict_json(film / VISUAL_LOCK_NAME)["shots"][sid]
    status, _ = checked_review(film, shot_row(film, sid), entry)
    if status != "FAIL":
        raise ValueError(f"{sid}: override requires a failed visual review")
    data = _override_doc(film)
    row = {"shot": sid, "shot_sha256": entry["shot_sha256"], "review_raw_sha256": _raw_digest(entry),
           "reason": reason.strip(), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "by": "human"}
    data.setdefault("shots", {})[sid] = row
    write_json(film / OVERRIDE_NAME, data)
    return row


def validate_visual_lock_data(data: dict, film: Path, shots: list, *, overrides: list | None = None) -> list[str]:
    errors = []
    for row in shots:
        sid = row["id"]
        try:
            entry = (data.get("shots") or {}).get(sid)
            status, issues = checked_review(film, row, entry)
            if status == "FAIL":
                override = matching_override(film, sid, entry)
                if not override:
                    raise ValueError("visual review failed: " + ", ".join(issues))
                if overrides is not None:
                    overrides.append(override)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"H3-VISUAL-LOCK.json: {sid} {exc}")
    return errors



def visual_overrides(film: Path, shots: list) -> list[dict]:
    report = read_strict_json(film / VISUAL_LOCK_NAME)
    overrides: list[dict] = []
    errors = validate_visual_lock_data(report, film, shots, overrides=overrides)
    if errors:
        raise ValueError(", ".join(errors))
    return overrides
