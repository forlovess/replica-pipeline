"""Detect source regions, select shot reference mode, and render motion clips."""
from __future__ import annotations

import json
import math
from decimal import Decimal
import statistics
import subprocess
import tempfile
from uuid import uuid4
from pathlib import Path

try:
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config
    from .script_lint import read_strict_json, validate_action_adaptations
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import file_sha256
except ImportError:
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config
    from script_lint import read_strict_json, validate_action_adaptations
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import file_sha256

SOURCE_REGIONS_NAME = "qa/source-regions.json"
PLAN_NAME = "qa/REBEAT-PLAN.json"
SEGMENT_KINDS = ("product_demo", "platform_endcard", "title_card", "other")
FPS = 24
TEXT_MASK_TIME_PADDING = 0.25
REGION_BOX_TOLERANCE = Decimal("0.005")
REGION_TIME_TOLERANCE = 0.005
REGION_REVIEW_ATTEMPTS = 3


def object_schema(**fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


NUMBER_SCHEMA = {"type": "number"}
BOX_SCHEMA = {"type": "array", "items": NUMBER_SCHEMA}
REGION_SCHEMA = object_schema(t0=NUMBER_SCHEMA, t1=NUMBER_SCHEMA, box=BOX_SCHEMA)
REGIONS_SCHEMA = object_schema(
    text_regions={"type": "array", "items": REGION_SCHEMA},
    product_regions={"type": "array", "items": REGION_SCHEMA},
    segment_kinds={"type": "array", "items": {"type": "string", "enum": list(SEGMENT_KINDS)}},
)
CONTINUITY_RULE = (
    "Ignore burned-in subtitles, captions, stickers, and watermark changes. Judge camera and action continuity "
    "using background, presenter, hand motion and product state. An instantaneous physical state change can be "
    "a jump cut even against the same background. A dissolve between two takes is also a cut. "
    "Normal movement into view or gradual motion within one take is continuous. "
    "Choose uncertain if the visible evidence does not establish either conclusion."
)
CONTINUITY_SCHEMA = object_schema(
    decision={"type": "string", "enum": ["continuous", "cut", "uncertain"]}, reason={"type": "string"},
)
CUT_REVIEW_SCHEMA = object_schema(reviews={"type": "array", "items": CONTINUITY_SCHEMA})


def source_info(film: Path) -> tuple[Path, float]:
    source = read_strict_json(film / "qa/source.json")
    duration = source["duration"]
    if type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("source.json: invalid duration")
    return film / source["path"], duration


def shot_row(film: Path, sid: str) -> dict:
    for shot in read_strict_json(film / PLAN_NAME)["shots"]:
        if shot["id"] == sid:
            return shot
    raise ValueError(f"{sid}: not in REBEAT-PLAN")


def valid_box(box: object) -> bool:
    if not isinstance(box, list) or len(box) != 4 or any(type(n) not in (int, float) or not 0 <= n <= 1 for n in box):
        return False
    x, y, width, height = box
    return width > 0 and height > 0 and x + width <= 1 and y + height <= 1


PRODUCT_BOX_FIX = (
    "Return product_box as normalized [left, top, width, height] in 0–1 on the full candidate frame "
    "(equivalently corners [x1, y1, x2, y2] with x2>x1 and y2>y1), or null if the product is absent. "
    "Do not use pixel coordinates, zero-area boxes, or values outside the frame."
)


def normalize_product_box(box: object) -> list[float] | None:
    """Coerce a VLM product_box into valid xywh in [0, 1], or None if absent/unusable.

    Accepts the schema form ``[left, top, width, height]`` and common ``[x1, y1, x2, y2]``
    corner mistakes. Clamps into the unit square; returns None when the box is missing,
    malformed, or collapses to zero area after clamping.
    """
    if box is None:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        nums = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) for value in nums):
        return None
    a, b, c, d = nums
    if valid_box([a, b, c, d]):
        return [float(a), float(b), float(c), float(d)]

    def _from_xyxy(x1: float, y1: float, x2: float, y2: float) -> list[float] | None:
        left, right = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        top, bottom = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        width, height = right - left, bottom - top
        if width <= 1e-6 or height <= 1e-6:
            return None
        out = [left, top, width, height]
        return out if valid_box(out) else None

    def _from_xywh(x: float, y: float, width: float, height: float) -> list[float] | None:
        left = max(0.0, min(1.0, x))
        top = max(0.0, min(1.0, y))
        w = max(0.0, min(1.0 - left, width))
        h = max(0.0, min(1.0 - top, height))
        if w <= 1e-6 or h <= 1e-6:
            return None
        out = [left, top, w, h]
        return out if valid_box(out) else None

    # Corner form when (c,d) cannot be width/height inside the unit square.
    if c >= a and d >= b and (a + c > 1.0 + 1e-6 or b + d > 1.0 + 1e-6 or c > 1.0 or d > 1.0):
        converted = _from_xyxy(a, b, c, d)
        if converted is not None:
            return converted
    clamped = _from_xywh(a, b, c, d)
    if clamped is not None:
        return clamped
    # Last resort: only when (c,d) are clearly greater corners (not zero/negative size).
    if c > a and d > b:
        return _from_xyxy(a, b, c, d)
    return None


def source_intervals(cuts: list, duration: float) -> list[tuple[float, float]]:
    points = [0.0]
    for cut in cuts:
        at = cut.get("t", cut.get("time")) if isinstance(cut, dict) else cut
        if type(at) not in (int, float) or not points[-1] <= at <= duration:
            raise ValueError("cuts.json: invalid cut timestamp")
        if at not in (0, duration):
            if at == points[-1]:
                raise ValueError("cuts.json: duplicate cut timestamp")
            points.append(at)
    return list(zip(points, points[1:] + [duration]))


def _validate_regions(data: dict, intervals: list[tuple[float, float]], duration: float) -> None:
    segments = data.get("segments")
    if (not isinstance(segments, list) or len(segments) != len(intervals)
            or any(not isinstance(s, dict) or (s.get("t0"), s.get("t1")) != span
                   or s.get("kind") not in SEGMENT_KINDS for s, span in zip(segments, intervals))):
        raise ValueError("source-regions.json: segments must classify every source cut")
    for key in ("text_regions", "product_regions"):
        regions = data.get(key)
        if not isinstance(regions, list):
            raise ValueError(f"source-regions.json: {key} must be an array")
        for region in regions:
            if (not isinstance(region, dict) or not valid_box(region.get("box"))
                    or any(type(region.get(k)) not in (int, float) for k in ("t0", "t1"))
                    or not 0 <= region["t0"] < region["t1"] <= duration):
                raise ValueError(f"source-regions.json: invalid region in {key}")


def _normalize_region_box(box: object, label: str) -> list | None:
    if valid_box(box):
        return box
    tolerance = REGION_BOX_TOLERANCE
    if (not isinstance(box, list) or len(box) != 4
            or any(type(n) not in (int, float) or not -float(tolerance) <= n <= 1 + float(tolerance) for n in box)):
        raise ValueError(f"{label}: invalid box; expected normalized [x, y, width, height]")
    x, y, width, height = (Decimal(str(value)) for value in box)
    right, bottom = x + width, y + height
    if width < 0 or height < 0 or right > 1 + tolerance or bottom > 1 + tolerance:
        raise ValueError(f"{label}: invalid box extent; keep the box within the image")
    left, top = min(1, max(0, x)), min(1, max(0, y))
    width, height = min(1, right) - left, min(1, bottom) - top
    if width <= 0 or height <= 0:
        return None
    return [float(n) for n in (left, top, width, height)]


def _region_fields(response: object, spans: list[tuple[float, float]], duration: float) -> dict:
    if not isinstance(response, dict) or response.keys() != REGIONS_SCHEMA["properties"].keys():
        raise ValueError("expected a structured response with text_regions, product_regions and segment_kinds")
    kinds = response["segment_kinds"]
    if not isinstance(kinds, list) or len(kinds) != len(spans) or any(kind not in SEGMENT_KINDS for kind in kinds):
        raise ValueError("segment_kinds must classify every source cut")
    fields = {"segments": [{"t0": start, "t1": end, "kind": kind} for (start, end), kind in zip(spans, kinds)]}
    notes = []
    for key in ("text_regions", "product_regions"):
        regions = response[key]
        if not isinstance(regions, list):
            raise ValueError(f"{key} must be an array")
        normalized = []
        for index, region in enumerate(regions):
            label = f"{key}[{index}]"
            if not isinstance(region, dict) or region.keys() != REGION_SCHEMA["properties"].keys():
                raise ValueError(f"{label}: region must contain t0, t1 and box")
            start, end = region.get("t0"), region.get("t1")
            if (type(start) not in (int, float) or type(end) not in (int, float)
                    or not -REGION_TIME_TOLERANCE <= start < end <= duration + REGION_TIME_TOLERANCE
                    or not max(0, start) < min(duration, end)):
                raise ValueError(f"{label}: invalid time span; expected 0 <= t0 < t1 <= {duration:g}")
            box = _normalize_region_box(region.get("box"), label)
            if box is None:
                notes.append(f"{label}: dropped zero-area box")
                continue
            item = {**region, "t0": max(0, start), "t1": min(duration, end), "box": box}
            if item != region:
                notes.append(f"{label}: clamped rounding overflow")
            normalized.append(item)
        fields[key] = normalized
    if notes:
        fields["normalization_notes"] = notes
    _validate_regions(fields, spans, duration)
    return fields


def load_source_regions(film: Path, source_sha256: str | None = None) -> dict:
    source, duration = source_info(film)
    spec = read_strict_json(film / "qa/source.json")
    cuts = read_strict_json(film / (spec.get("cuts_path") or "qa/cuts.json"))["cuts"]
    data = read_strict_json(film / SOURCE_REGIONS_NAME)
    if data.get("source_sha256") != (source_sha256 or file_sha256(source)):
        raise ValueError("source-regions.json: source_sha256 mismatch; rerun source-prepare")
    spans = source_intervals(cuts, duration)
    _validate_regions(data, spans, duration)
    if "raw" in data:
        try:
            from .vlm_review import bound_raw_path
        except ImportError:
            from vlm_review import bound_raw_path
        raw = read_strict_json(bound_raw_path(film, data))
        fields = _region_fields(raw.get("response"), spans, duration)
        if (raw.get("inputs") != {"source_sha256": data["source_sha256"], "cuts": [list(span) for span in spans]}
                or any(data.get(key) != fields.get(key)
                       for key in ("segments", "text_regions", "product_regions", "normalization_notes"))):
            raise ValueError("source-regions.json differs from raw VLM response")
    return data


def detect_source_regions(film: Path, source: Path, duration: float, cuts: list, *, provider: str = "auto") -> dict:
    try:
        from .vlm_review import invoke_vlm, save_raw, write_json
    except ImportError:
        from vlm_review import invoke_vlm, save_raw, write_json

    digest = file_sha256(source)
    spans = source_intervals(cuts, duration)
    timestamps = [i / 2 for i in range(math.ceil(duration * 2))]
    with tempfile.TemporaryDirectory(prefix="replica-source-") as directory:
        work = Path(directory)
        items = [(f"{at:.2f} SEC", extract_review_frame(source, at, work / f"frame-{i}.jpg"))
                 for i, at in enumerate(timestamps)]
        # Sample the middle of any cut too short to contain a half-second sample.
        for i, (start, end) in enumerate(spans):
            if not any(start <= at < end for at in timestamps):
                at = (start + end) / 2
                items.append((f"{at:.3f} SEC", extract_review_frame(source, at, work / f"cut-{i}.jpg")))
        page_size = 12
        sheets = [build_review_sheet(items[i:i + page_size], work / f"sheet-{i}.jpg", cols=6, work=work)
                  for i in range(0, len(items), page_size)]
        prompt = (
            "Frame labels are source seconds. Return timed text regions for every caption, watermark, or platform text, "
            "and timed product regions for the source product. Boxes are [x, y, width, height] normalized to the full "
            "image excluding sheet padding and labels. Include the full text, outlines and shadows. "
            "Track moving regions with separate time spans, covering their "
            "entire visible interval without crossing source cuts unnecessarily. Return one segment kind per cut in the "
            f"listed order. A platform search or follow end card is platform_endcard. A pure-text card with no live action is title_card. Cuts [start, end]: {spans}."
        )
        inputs = {"source_sha256": digest, "cuts": [list(span) for span in spans]}
        feedback = ""
        for attempt in range(1, REGION_REVIEW_ATTEMPTS + 1):
            try:
                result, provider_id = invoke_vlm(sheets, prompt + feedback, REGIONS_SCHEMA, provider=provider)
            except json.JSONDecodeError as exc:
                error = f"invalid JSON ({exc.msg})"
            else:
                raw = save_raw(film, "SOURCE", uuid4().hex, "regions", result, provider_id, inputs)
                try:
                    fields = _region_fields(result, spans, duration)
                except ValueError as exc:
                    error = str(exc)
                else:
                    break
            if attempt == REGION_REVIEW_ATTEMPTS:
                raise ValueError(f"source-regions.json: validation failed after {attempt} attempts: {error}")
            feedback = f" Previous response failed validation: {error}. Return a complete corrected response."
    if file_sha256(source) != digest:
        raise ValueError("Source changed during region detection")
    data = {"source_sha256": digest, "provider": provider_id, **fields, "raw": raw}
    write_json(film / SOURCE_REGIONS_NAME, data)
    return data


def shot_interval(row: dict, source_duration: float) -> tuple[float, float]:
    start, end = row.get("t0"), row.get("t1")
    if any(type(n) not in (int, float) for n in (start, end)) or not 0 <= start < end <= source_duration:
        raise ValueError(f"{row['id']}: expected 0 <= t0 < t1 <= source duration")
    return start, end


def replacement_action_at(row: dict, at: float) -> str | None:
    offset = Decimal(str(at)) - Decimal(str(row["t0"]))
    return next((item["replacement_action"] for item in validate_action_adaptations(row)
                 if Decimal(str(item["t0"])) <= offset < Decimal(str(item["t1"]))), None)


def internal_cut_times(shot: str, response: dict, start: float, end: float) -> list[float]:
    times = response.get("source_internal_cut_times")
    if (not isinstance(times, list) or response.get("source_internal_cut") is not bool(times)
            or any(type(at) not in (int, float) or not start < at < end for at in times)):
        raise ValueError(f"{shot}: invalid source_internal_cut evidence")
    return times


def cut_review_inputs(film: Path, row: dict, start: float, end: float, digest: str) -> dict:
    sid = row["id"]
    claims = internal_cut_times(sid, row, start, end)
    spec = read_strict_json(film / "qa/source.json")
    configured = spec.get("cuts_path")
    path = film / (configured or "qa/cuts.json")
    cuts = read_strict_json(path) if configured or path.is_file() else {}
    detected = [item.get("t", item.get("time")) if isinstance(item, dict) else item for item in cuts.get("cuts", [])]
    found = [at for at in detected if start < at < end]
    if found:
        raise ValueError(f"{sid}: hard cut inside planned shot at {', '.join(f'{t:g}' for t in found)}s")
    local = sorted({item["t"] for item in cuts.get("candidates", [])
                    if item["decision"] == "ambiguous" and start < item["t"] < end})
    times = sorted(set(local + [at for at in claims if not any(abs(at - t) <= .04 for t in local)]))
    return {"source_sha256": digest, "span": [start, end], "beat_evidence": row.get("beat_evidence"),
            "cuts_sha256": file_sha256(path) if cuts else None, "times": times}


def continuity_decision(response: object) -> str:
    if (not isinstance(response, dict) or set(response) != {"decision", "reason"}
            or response["decision"] not in CONTINUITY_SCHEMA["properties"]["decision"]["enum"]
            or not isinstance(response["reason"], str) or not response["reason"].strip()):
        raise ValueError("invalid continuity verdict")
    return response["decision"]


def unresolved_cut_times(response: object, times: list[float]) -> list[float]:
    reviews = response["reviews"] if isinstance(response, dict) and set(response) == {"reviews"} else None
    if not isinstance(reviews, list) or len(reviews) != len(times):
        raise ValueError("cut review must give one continuity verdict per timestamp")
    return [at for at, review in zip(times, reviews) if continuity_decision(review) != "continuous"]


def motion_timing(row: dict, span: float) -> tuple[float, float]:
    speed = row.get("ref_speed", 1)
    if type(speed) not in (int, float) or not 0.75 <= speed <= 1.25:
        raise ValueError(f"{row['id']}: ref_speed must be in [0.75, 1.25]")
    if not 0.8 <= row["sec"] / span <= 1.3 and "ref_speed" not in row:
        raise ValueError(f"{row['id']}: adjust sec to match source or set ref_speed")
    if not MIN_SHOT_SEC <= span <= MAX_SHOT_SEC:
        raise ValueError(f"{row['id']}: source span {span:g}s outside 2–15s; recut in 3_beat_plan")
    length = span / speed
    if not MIN_SHOT_SEC <= length <= MAX_SHOT_SEC:
        raise ValueError(f"{row['id']}: reference length {length:g}s outside 2–15s; recut in 3_beat_plan")
    return speed, length


def overlap(start: float, end: float, region: dict) -> float:
    return max(0, min(end, region["t1"]) - max(start, region["t0"]))


def select_generation_mode(film: Path, row: dict, target_box: list | None, regions: dict | None = None) -> dict:
    _, duration = source_info(film)
    start, end = shot_interval(row, duration)
    regions = load_source_regions(film) if regions is None else regions
    heights = [r["box"][3] for r in regions["product_regions"] if overlap(start, end, r)]
    source_height = statistics.median(heights) if heights else None
    if target_box is not None and not valid_box(target_box):
        raise ValueError(f"{row['id']}: still review requires a normalized product_box")
    target_height = target_box[3] if target_box is not None else None
    ratio = source_height / target_height if source_height is not None and target_height is not None else None
    threshold = motion_config(film)["large_gap_ratio"]
    fallback = ratio is not None and not 1 / threshold <= ratio <= threshold
    return {"mode": "first_frame" if fallback else "motion", "ratio": ratio,
            "source_height": source_height, "target_height": target_height, "threshold": threshold}


def text_mask_bounds(box: list) -> tuple[float, float, float, float]:
    x, y, width, height = box
    right, bottom = x + width, y + height
    padding = 0.02
    center_y = y + height / 2
    subtitle_band = (center_y <= 1 / 3 or center_y >= 2 / 3) and (
        (width >= 2 * height and x <= 0.5 <= right)
        or (width >= 0.2 and height <= 0.08)
    )
    return (0 if subtitle_band else max(0, x - padding), max(0, y - padding),
            1 if subtitle_band else min(1, right + padding), min(1, bottom + padding))


def prepare_reference_clip(film: Path, row: dict, destination: Path, *, config: dict | None = None) -> Path:
    config = motion_config(film) if config is None else config
    size = config["h3_size"]
    width, height = size["width"], size["height"]
    source, duration = source_info(film)
    start, end = shot_interval(row, duration)
    speed, length = motion_timing(row, end - start)
    regions = load_source_regions(film)
    boxes = regions["product_regions"] if config["source_product_blur"] == "box" else []
    filters = []
    current = "[0:v]"
    for i, item in enumerate(r for r in boxes if overlap(start, end, r)):
        x, y, w, h = item["box"]
        t0, t1 = max(start, item["t0"]) - start, min(end, item["t1"]) - start
        filters.extend([
            f"{current}split[clean{i}][crop{i}]",
            f"[crop{i}]crop=max(1\\,ceil(iw*{w})):max(1\\,ceil(ih*{h})):floor(iw*{x}):floor(ih*{y}):exact=1,"
            f"boxblur=luma_radius=max(0\\,(min(w\\,h)-1)/2):luma_power=3:chroma_radius=max(0\\,(min(cw\\,ch)-1)/2):chroma_power=3[blur{i}]",
            f"[clean{i}][blur{i}]overlay=x=floor(main_w*{x}):y=floor(main_h*{y}):"
            f"enable='gte(t,{t0:.6f})*lt(t,{t1:.6f})'[v{i}]",
        ])
        current = f"[v{i}]"
    for i, item in enumerate(r for r in regions["text_regions"] if overlap(start, end, r)):
        left, top, right, bottom = text_mask_bounds(item["box"])
        t0 = max(start, item["t0"] - TEXT_MASK_TIME_PADDING) - start
        t1 = min(end, item["t1"] + TEXT_MASK_TIME_PADDING) - start
        x, y = f"floor(iw*{left:.9f})", f"floor(ih*{top:.9f})"
        filters.append(
            f"{current}drawbox=x={x}:y={y}:w=ceil(iw*{right:.9f})-{x}:h=ceil(ih*{bottom:.9f})-{y}:"
            f"color=black:t=fill:enable='gte(t,{t0:.6f})*lt(t,{t1:.6f})'[text{i}]"
        )
        current = f"[text{i}]"
    filters.append(
        f"{current}trim=duration={end - start:.9f},setpts=(PTS-STARTPTS)/{speed},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={FPS}[out]"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source), "-filter_complex_threads", "1",
         "-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-map_metadata", "-1", "-map_chapters", "-1",
         "-t", f"{length:.9f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination)],
        check=True,
    )
    return destination
