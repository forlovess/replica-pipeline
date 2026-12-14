"""Post-H3 video visual QA, contact-sheet extraction, and audio glitch detection.

Stops H3 drift from slipping past ASR-only meaning checks:
- Extracts multi-timestamp contact sheets (10%, 35%, 65%, 90%) per shot.
- Scans 50ms PCM audio energy to flag leading isolated glitches (e.g. stray
  syllables followed by silence) and trailing silence.
- Validates structured qa/H3-VISUAL-LOCK.json bound by shot_sha256 so re-rendered
  videos cannot reuse stale PASS records.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

VISUAL_LOCK_NAME = "qa/H3-VISUAL-LOCK.json"
CONTACT_DIR_NAME = "qa/h3-contact-sheets"
FRAME_FRACTIONS = (0.10, 0.35, 0.65, 0.90)
JPEG_FULL_RANGE = "scale=out_range=full,format=yuvj420p"


class _EmptyJPEG(ValueError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jpeg(destination: Path, args: list[str], *, quality: int = 3, context: str = "",
               last_frame: bool = False) -> Path:
    with tempfile.TemporaryDirectory(prefix=".jpeg-", dir=destination.parent) as directory:
        temporary = Path(directory) / "frame.jpg"
        frames = ["-fps_mode", "passthrough", "-update", "1"] if last_frame else ["-frames:v", "1"]
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-abort_on", "empty_output", *args,
             *frames, "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-color_range", "pc",
             "-q:v", str(quality), str(temporary)], capture_output=True, text=True, timeout=120,
        )
        if result.returncode or not temporary.is_file() or not temporary.stat().st_size:
            detail = result.stderr.strip() or "no image was written"
            error = _EmptyJPEG if (
                (not temporary.is_file() or not temporary.stat().st_size) and any(text in detail for text in (
                    "Output file is empty", "Nothing was written into output file", "no image was written"))
            ) else ValueError
            raise error(f"{context or destination}: FFmpeg JPEG extraction failed: {detail}")
        temporary.replace(destination)
    return destination


def write_jpeg(destination: Path, args: list[str], *, quality: int = 3, context: str = "",
               last_frame: bool = False) -> Path:
    for attempt in range(3):
        try:
            return _write_jpeg(destination, args, quality=quality, context=context, last_frame=last_frame)
        except _EmptyJPEG:
            raise
        except (OSError, ValueError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise


def extract_video_jpeg(source: Path, destination: Path, *, at: float | None = None, filters: str = "",
                       quality: int = 3) -> Path:
    seek = [] if at is None else ["-ss", f"{at:.6f}"]
    vf = f"{filters},{JPEG_FULL_RANGE}" if filters else JPEG_FULL_RANGE
    context = str(source) if at is None else f"{source} at {at:.3f}s"
    args = ["-i", str(source), "-map", "0:v:0", "-vf", vf]
    try:
        return write_jpeg(destination, [*seek, *args], quality=quality, context=context)
    except _EmptyJPEG:
        if at is None or at <= 0 or not at <= ffprobe_duration(source) + .001:
            raise
        # Decode the tail after an empty seek, preserving the last actual video frame even with VFR or audio padding.
        tail = max(0, at - 1)
        try:
            return write_jpeg(destination, ["-ss", f"{tail:.6f}", *args], quality=quality, context=context,
                              last_frame=True)
        except _EmptyJPEG:
            if tail == 0:
                raise
            return write_jpeg(destination, args, quality=quality, context=context, last_frame=True)


def ffprobe_duration(path: Path) -> float:
    try:
        from .artifact_io import require_media
        from .observability import record_tool_failure
    except ImportError:
        from artifact_io import require_media  # type: ignore
        from observability import record_tool_failure  # type: ignore
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(path),
    ]
    require_media(path, cmd=cmd)
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE).strip()
    except subprocess.CalledProcessError as exc:
        record_tool_failure(cmd, exc.returncode, exc.stderr or exc.output, [path])
        raise
    return float(out)


def audio_db_bins(path: Path, *, bin_ms: int = 50) -> list[float]:
    """Return mono 16kHz RMS dBFS per bin_ms window for a video or audio file."""
    try:
        from .artifact_io import require_media
        from .observability import record_tool_failure
    except ImportError:
        from artifact_io import require_media  # type: ignore
        from observability import record_tool_failure  # type: ignore
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]
    require_media(path, cmd=cmd)
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        record_tool_failure(cmd, exc.returncode, exc.stderr or exc.output, [path])
        raise
    win = max(160, int(16000 * bin_ms / 1000))
    n = len(raw) // 2
    samples = struct.unpack(f"<{n}h", raw[: n * 2])
    dbs: list[float] = []
    for i in range(0, n - win + 1, win):
        chunk = samples[i : i + win]
        rms = math.sqrt(sum(x * x for x in chunk) / win) / 32768.0
        dbs.append(20.0 * math.log10(max(rms, 1e-6)))
    return dbs


def find_active_segments(
    dbs: list[float],
    *,
    bin_sec: float = 0.05,
    thresh_db: float = -34.0,
    merge_gap_sec: float = 0.25,
) -> list[tuple[float, float]]:
    """Return active (start, end) speech segments merging gaps <= merge_gap_sec."""
    gap_bins = max(1, int(round(merge_gap_sec / bin_sec)))
    active = [db > thresh_db for db in dbs]
    segs: list[tuple[float, float]] = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        start_idx = i
        last_active = i
        j = i + 1
        while j < len(active):
            if active[j]:
                last_active = j
                j += 1
            elif j - last_active <= gap_bins:
                j += 1
            else:
                break
        segs.append((round(start_idx * bin_sec, 3), round((last_active + 1) * bin_sec, 3)))
        i = last_active + 1
    return segs


def scan_audio_glitches(path: Path, *, thresh_db: float = -34.0) -> dict[str, Any]:
    """Detect leading isolated stray syllable/click and trailing silence."""
    dbs = audio_db_bins(path)
    dur = len(dbs) * 0.05
    segs = find_active_segments(dbs, thresh_db=thresh_db)
    leading_glitch = None
    recommended_start = 0.0
    if len(segs) >= 2:
        s0_start, s0_end = segs[0]
        s1_start, _ = segs[1]
        gap = round(s1_start - s0_end, 3)
        if s0_end <= 0.45 and gap >= 0.25:
            leading_glitch = {
                "start": s0_start,
                "end": s0_end,
                "gap_after": gap,
            }
            recommended_start = max(0.0, round(s1_start - 0.06, 3))
    elif segs and segs[0][0] >= 0.20:
        recommended_start = max(0.0, round(segs[0][0] - 0.06, 3))

    recommended_end = round(dur, 3)
    if segs:
        last_end = segs[-1][1]
        if dur - last_end >= 0.25:
            recommended_end = min(round(dur, 3), round(last_end + 0.14, 3))

    long_pauses = [
        {
            "start": segs[k][1],
            "end": segs[k + 1][0],
            "duration": round(segs[k + 1][0] - segs[k][1], 3),
        }
        for k in range(len(segs) - 1)
        if segs[k + 1][0] - segs[k][1] >= 0.80
    ]
    mid_speech_glitches = [
        {"start": start, "end": end}
        for index, (start, end) in enumerate(segs[1:-1], 1)
        if end - start <= 0.15 and start - segs[index - 1][1] >= 0.20
        and segs[index + 1][0] - end >= 0.20
        and max(dbs[round(start * 20):round(end * 20)] or [-100]) >= -8
    ]
    return {
        "duration": round(dur, 3),
        "segments": segs,
        "leading_glitch": leading_glitch,
        "recommended_trim": [recommended_start, recommended_end],
        "long_pauses": long_pauses,
        "mid_speech_glitches": mid_speech_glitches,
    }


def has_audio_stream(path: Path) -> bool:
    streams = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                       "-show_entries", "stream=index", "-of", "csv=p=0", str(path)], text=True)
    return bool(streams.strip())


def accept_downloaded_shot(film: Path, shot: str, *, vlm_provider: str = "auto", asr_path=None) -> dict:
    try:
        from .h3_submit import accept_downloaded_shot as accept
    except ImportError:
        from h3_submit import accept_downloaded_shot as accept
    return accept(film, shot, vlm_provider=vlm_provider, asr_path=asr_path)


def extract_shot_contact_sheet(
    film: Path,
    shot: str,
    *,
    fractions: tuple[float, ...] = FRAME_FRACTIONS,
    scale_width: int = 270,
) -> Path:
    """Extract a 4-frame horizontal contact sheet across the full shot."""
    film = Path(film)
    src = film / "shots" / f"{shot}.mp4"
    if not src.is_file():
        raise FileNotFoundError(f"missing shot video: {src}")
    dur = ffprobe_duration(src)
    if not math.isfinite(dur) or dur <= 0:
        raise ValueError(f"{src}: invalid video duration")
    margin = min(0.05, dur / 2)
    out_dir = film / CONTACT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{shot}.jpg"

    tmp_frames: list[Path] = []
    try:
        for idx, frac in enumerate(fractions):
            t = min(max(margin, dur * frac), dur - margin)
            fp = out_dir / f".tmp_{shot}_{idx}.jpg"
            extract_video_jpeg(src, fp, at=t, filters=f"scale={scale_width}:-2")
            tmp_frames.append(fp)

        cmd = []
        for fp in tmp_frames:
            cmd.extend(["-i", str(fp)])
        cmd.extend(
            [
                "-filter_complex",
                f"hstack=inputs={len(tmp_frames)},{JPEG_FULL_RANGE}[out]",
                "-map",
                "[out]",
            ]
        )
        write_jpeg(out_path, cmd)
    finally:
        for fp in tmp_frames:
            fp.unlink(missing_ok=True)
    return out_path


def inspect_film_shots(film: Path, shot_id: str | None = None) -> list[dict[str, Any]]:
    """Extract contact sheets and scan audio glitches for all (or one) shot."""
    film = Path(film)
    plan = film / "qa" / "REBEAT-PLAN.json"
    if shot_id:
        shot_ids = [shot_id]
    elif plan.is_file():
        shot_ids = [s["id"] for s in (json.loads(plan.read_text()).get("shots") or [])]
    else:
        shot_ids = sorted(p.stem for p in (film / "shots").glob("S*.mp4"))

    results = []
    for sid in shot_ids:
        vid = film / "shots" / f"{sid}.mp4"
        if not vid.is_file():
            results.append({"shot": sid, "missing": True})
            continue
        sheet = extract_shot_contact_sheet(film, sid)
        audio = scan_audio_glitches(vid)
        results.append(
            {
                "shot": sid,
                "video": str(vid.relative_to(film)),
                "shot_sha256": file_sha256(vid),
                "contact_sheet": str(sheet.relative_to(film)),
                **audio,
            }
        )
    return results


def validate_visual_lock_data(data: dict, film: Path, shots: list) -> list[str]:
    try:
        from .shot_review import validate_visual_lock_data as validate
    except ImportError:
        from shot_review import validate_visual_lock_data as validate
    return validate(data, film, shots)
