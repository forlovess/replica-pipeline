"""Detect source regions, select shot reference mode, and render motion clips."""
from __future__ import annotations

import math
import statistics
import subprocess
import tempfile
from pathlib import Path

try:
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, VIDEO_HEIGHT, VIDEO_WIDTH, motion_config
    from .script_lint import read_strict_json
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import file_sha256
except ImportError:
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, VIDEO_HEIGHT, VIDEO_WIDTH, motion_config
    from script_lint import read_strict_json
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import file_sha256

SOURCE_REGIONS_NAME = "qa/source-regions.json"
PLAN_NAME = "qa/REBEAT-PLAN.json"
SEGMENT_KINDS = ("product_demo", "platform_endcard", "title_card", "other")
FPS = 24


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


def load_source_regions(film: Path, source_sha256: str | None = None) -> dict:
    source, duration = source_info(film)
    spec = read_strict_json(film / "qa/source.json")
    cuts = read_strict_json(film / (spec.get("cuts_path") or "qa/cuts.json"))["cuts"]
    data = read_strict_json(film / SOURCE_REGIONS_NAME)
    if data.get("source_sha256") != (source_sha256 or file_sha256(source)):
        raise ValueError("source-regions.json: source_sha256 mismatch; rerun source-prepare")
    _validate_regions(data, source_intervals(cuts, duration), duration)
    return data


def detect_source_regions(film: Path, source: Path, duration: float, cuts: list, *, provider: str = "auto") -> dict:
    try:
        from .vlm_review import invoke_vlm, require_provider, write_json
    except ImportError:
        from vlm_review import invoke_vlm, require_provider, write_json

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
        result, provider_id = invoke_vlm(
            sheets,
            "Frame labels are source seconds. Return timed text regions for every caption, watermark, or platform text, "
            "and timed product regions for the source product. Boxes are [x, y, width, height] normalized to the full "
            "image excluding sheet padding and labels. Track moving regions with separate time spans, covering their "
            "entire visible interval without crossing source cuts unnecessarily. Return one segment kind per cut in the "
            f"listed order. A platform search or follow end card is platform_endcard. Cuts [start, end]: {spans}.",
            REGIONS_SCHEMA, provider=provider,
        )
    require_provider(provider_id)
    kinds = result.get("segment_kinds")
    if not isinstance(kinds, list) or len(kinds) != len(spans):
        raise ValueError("source-regions.json: missing segment classifications")
    data = {
        "source_sha256": digest, "provider": provider_id,
        "text_regions": result.get("text_regions"), "product_regions": result.get("product_regions"),
        "segments": [{"t0": start, "t1": end, "kind": kind} for (start, end), kind in zip(spans, kinds)],
    }
    _validate_regions(data, spans, duration)
    if file_sha256(source) != digest:
        raise ValueError("Source changed during region detection")
    write_json(film / SOURCE_REGIONS_NAME, data)
    return data


def shot_interval(row: dict, source_duration: float) -> tuple[float, float]:
    start, end = row.get("t0"), row.get("t1")
    if any(type(n) not in (int, float) for n in (start, end)) or not 0 <= start < end <= source_duration:
        raise ValueError(f"{row['id']}: expected 0 <= t0 < t1 <= source duration")
    return start, end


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


def select_generation_mode(film: Path, row: dict, target_box: list, regions: dict | None = None) -> dict:
    _, duration = source_info(film)
    start, end = shot_interval(row, duration)
    regions = load_source_regions(film) if regions is None else regions
    heights = [r["box"][3] for r in regions["product_regions"] if overlap(start, end, r)]
    source_height = statistics.median(heights) if heights else None
    if not valid_box(target_box):
        raise ValueError(f"{row['id']}: still review requires a normalized product_box")
    target_height = target_box[3]
    ratio = source_height / target_height if source_height is not None else None
    threshold = motion_config(film)["large_gap_ratio"]
    fallback = ratio is not None and not 1 / threshold <= ratio <= threshold
    return {"mode": "first_frame" if fallback else "motion", "ratio": ratio,
            "source_height": source_height, "target_height": target_height, "threshold": threshold}


def prepare_reference_clip(film: Path, row: dict, destination: Path) -> Path:
    source, duration = source_info(film)
    start, end = shot_interval(row, duration)
    speed, length = motion_timing(row, end - start)
    regions = load_source_regions(film)
    boxes = list(regions["text_regions"])
    if motion_config(film)["source_product_blur"] == "box":
        boxes.extend(regions["product_regions"])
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
    filters.append(
        f"{current}trim=duration={end - start:.9f},setpts=(PTS-STARTPTS)/{speed},"
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},setsar=1,fps={FPS}[out]"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source), "-filter_complex_threads", "1",
         "-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-map_metadata", "-1", "-map_chapters", "-1",
         "-t", f"{length:.9f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination)],
        check=True,
    )
    return destination
