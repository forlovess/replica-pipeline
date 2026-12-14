"""Strip hallucinated non-diegetic BGM from H3 takes while keeping vocals/foley.

Prefers demusic when installed; otherwise Demucs multi-stem separation with
energy-based music-interval detection on the residual/other stem. Failures are
non-blocking: callers keep the original clip and log the skip reason.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    from .audio_stem import _demucs_command, evaluate_bgm_track
    from .video_qa import audio_db_bins, ffprobe_duration, file_sha256, find_active_segments
except ImportError:
    from audio_stem import _demucs_command, evaluate_bgm_track  # type: ignore
    from video_qa import audio_db_bins, ffprobe_duration, file_sha256, find_active_segments  # type: ignore

MUSIC_STRIP_DIR = "qa/music-strip"
MUSIC_FADE_SEC = 0.25
DEFAULT_ENABLED = True


def music_strip_enabled(value: bool | None = None) -> bool:
    if value is not None:
        return bool(value)
    env = os.environ.get("REPLICA_STRIP_H3_MUSIC", "").strip().lower()
    if env in {"0", "false", "no", "off"}:
        return False
    if env in {"1", "true", "yes", "on"}:
        return True
    return DEFAULT_ENABLED


def _demusic_command() -> list[str] | None:
    if shutil.which("demusic"):
        return ["demusic"]
    try:
        import demusic  # noqa: F401
    except ImportError:
        return None
    return [os.environ.get("PYTHON", "python3"), "-m", "demusic"]


def _run_media(cmd: list[str], inputs: list[Path], **kwargs) -> subprocess.CompletedProcess:
    try:
        from .artifact_io import require_media
        from .observability import record_tool_failure
    except ImportError:
        from artifact_io import require_media  # type: ignore
        from observability import record_tool_failure  # type: ignore
    for path in inputs:
        require_media(path, cmd=cmd)
    try:
        return subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        record_tool_failure(cmd, exc.returncode, exc.stderr, inputs)
        raise


def _extract_wav(video: Path, wav: Path, *, ar: int = 44100) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    _run_media(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(video),
            "-vn", "-ac", "2", "-ar", str(ar), "-c:a", "pcm_s16le", str(wav),
        ],
        [video],
    )


def _replace_audio(video: Path, audio: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_media(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(dest),
        ],
        [video, audio],
    )


def _music_intervals_from_other(other_wav: Path, *, hop: float = 0.25) -> list[dict[str, float]]:
    """Mark sustained residual/other energy as likely non-diegetic music."""
    dbs = audio_db_bins(other_wav)
    if not dbs:
        return []
    # Slightly stricter than source-BGM eval so zipper/foley bursts stay.
    segs = find_active_segments(dbs, thresh_db=-38.0, merge_gap_sec=0.35)
    intervals = []
    for start, end in segs:
        if end - start < 0.35:
            continue
        intervals.append({"start": round(float(start), 3), "end": round(float(end), 3)})
    # Drop ultra-sparse residuals that are unlikely real BGM.
    stats = evaluate_bgm_track(other_wav, thresh_db=-40.0, min_active_ratio=0.08, min_p90_db=-42.0)
    if not stats.get("usable_bgm") and not intervals:
        return []
    if not stats.get("usable_bgm") and sum(i["end"] - i["start"] for i in intervals) < 0.6:
        return []
    return intervals


def _envelope_volume_filter(intervals: list[dict[str, float]], *, fade: float = MUSIC_FADE_SEC) -> str:
    """Build ffmpeg volume enable expressions that duck during music intervals with fades."""
    if not intervals:
        return "volume=1"
    parts = []
    for item in intervals:
        s, e = float(item["start"]), float(item["end"])
        # Linear-ish duck via overlapping enable windows; keep expression portable.
        parts.append(f"between(t\\,{max(0.0, s):.3f}\\,{e:.3f})")
    enable = "+".join(parts)
    # Hard duck inside windows; caller applies soft crossfade via acrossfade-like afade on mix.
    return f"volume=0:enable='{enable}'"


def _mix_demucs_stems(
    stem_dir: Path,
    out_wav: Path,
    intervals: list[dict[str, float]],
) -> None:
    vocals = next(stem_dir.rglob("vocals.wav"))
    drums = next(stem_dir.rglob("drums.wav"), None)
    bass = next(stem_dir.rglob("bass.wav"), None)
    other = next(stem_dir.rglob("other.wav"), None)
    # Optional 6-stem extras (treat as music-prone residual).
    guitar = next(stem_dir.rglob("guitar.wav"), None)
    piano = next(stem_dir.rglob("piano.wav"), None)

    inputs = ["-i", str(vocals)]
    labels = ["[0:a]"]
    idx = 1
    for path in (drums, bass):
        if path and path.is_file():
            inputs.extend(["-i", str(path)])
            labels.append(f"[{idx}:a]")
            idx += 1
    music_inputs = []
    for path in (other, guitar, piano):
        if path and path.is_file():
            inputs.extend(["-i", str(path)])
            music_inputs.append(idx)
            idx += 1

    filters = []
    kept = "".join(labels) + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0,volume=1[keep]"
    filters.append(kept)
    if music_inputs and intervals:
        duck = _envelope_volume_filter(intervals)
        music_labs = "".join(f"[{i}:a]" for i in music_inputs)
        filters.append(
            f"{music_labs}amix=inputs={len(music_inputs)}:duration=longest:dropout_transition=0,{duck},"
            f"afade=t=in:st=0:d={MUSIC_FADE_SEC}[music]"
        )
        filters.append("[keep][music]amix=inputs=2:duration=longest:dropout_transition=0[aout]")
        map_out = "[aout]"
    else:
        map_out = "[keep]"

    cmd = [
        "ffmpeg", "-y", "-v", "error", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", map_out, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def _strip_with_demucs(video: Path, dest: Path, *, model: str = "htdemucs_6s") -> dict[str, Any]:
    cmd = _demucs_command()
    if not cmd:
        raise RuntimeError("demucs unavailable")
    with tempfile.TemporaryDirectory(prefix=".music-strip-") as directory:
        work = Path(directory)
        src_wav = work / "input.wav"
        _extract_wav(video, src_wav)
        sep_out = work / "sep"
        sep_out.mkdir()
        # Prefer 6-stem (piano/guitar split); fall back to 4-stem htdemucs.
        tried = []
        for name in (model, "htdemucs_6s", "htdemucs"):
            if name in tried:
                continue
            tried.append(name)
            demucs_cmd = [*cmd, "-n", name, "-o", str(sep_out), str(src_wav)]
            try:
                _run_media(demucs_cmd, [src_wav], timeout=900)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
                continue

        else:
            raise RuntimeError(f"demucs separation failed for models {tried}")

        other = next(sep_out.rglob("other.wav"), None)
        intervals = _music_intervals_from_other(other) if other else []
        if not intervals:
            # Also treat piano/guitar-only residuals as music when present.
            for name in ("piano.wav", "guitar.wav"):
                path = next(sep_out.rglob(name), None)
                if path:
                    intervals.extend(_music_intervals_from_other(path))
            # Merge overlapping
            intervals = _merge_intervals(intervals)
        if not intervals:
            shutil.copy2(video, dest)
            return {"stripped": False, "engine": "demucs", "intervals": [], "reason": "no_music_detected"}

        mixed = work / "cleaned.wav"
        _mix_demucs_stems(sep_out, mixed, intervals)
        _replace_audio(video, mixed, dest)
        return {
            "stripped": True,
            "engine": "demucs",
            "intervals": intervals,
            "reason": "other_stem_music",
        }


def _merge_intervals(items: list[dict[str, float]]) -> list[dict[str, float]]:
    ordered = sorted((float(i["start"]), float(i["end"])) for i in items if i["end"] > i["start"])
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start": round(s, 3), "end": round(e, 3)} for s, e in merged]


def _strip_with_demusic(video: Path, dest: Path) -> dict[str, Any]:
    cmd = _demusic_command()
    if not cmd:
        raise RuntimeError("demusic unavailable")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # demusic CLI variants differ; try common "strip" subcommand then plain argv.
    attempts = [
        [*cmd, "strip", "-i", str(video), "-o", str(dest)],
        [*cmd, str(video), "-o", str(dest)],
    ]
    last_exc: Exception | None = None
    for argv in attempts:
        try:
            subprocess.run(argv, check=True, timeout=900)
            if dest.is_file() and dest.stat().st_size > 0:
                return {"stripped": True, "engine": "demusic", "intervals": [], "reason": "demusic"}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
            last_exc = exc
    raise RuntimeError(f"demusic failed: {last_exc}")


def strip_h3_music(
    film: Path,
    shot: str,
    video: Path | None = None,
    *,
    enabled: bool | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Clean one shot video in-place (or copy-through). Returns a receipt for QA logs."""
    film = Path(film).resolve()
    src = Path(video) if video is not None else film / "shots" / f"{shot}.mp4"
    receipt: dict[str, Any] = {
        "shot": shot,
        "stripped": False,
        "engine": None,
        "intervals": [],
        "enabled": music_strip_enabled(enabled),
        "source": str(src),
    }
    try:
        receipt["source"] = str(src.relative_to(film))
    except ValueError:
        pass
    if not receipt["enabled"]:
        receipt["reason"] = "disabled"
        return receipt
    if not src.is_file():
        receipt["reason"] = "missing_video"
        return receipt

    digest = file_sha256(src)
    cache_dir = film / MUSIC_STRIP_DIR / shot
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / f"{digest}.json"
    cleaned = cache_dir / f"{digest}.mp4"
    if marker.is_file() and cleaned.is_file() and not force:
        prior = json.loads(marker.read_text())
        if prior.get("source_sha256") == digest:
            if prior.get("stripped"):
                shutil.copy2(cleaned, src)
            receipt.update(prior)
            receipt["cache_hit"] = True
            return receipt

    temporary = cache_dir / f".{digest}.tmp.mp4"
    temporary.unlink(missing_ok=True)
    try:
        if _demusic_command():
            result = _strip_with_demusic(src, temporary)
        else:
            result = _strip_with_demucs(src, temporary)
        if result.get("stripped") and temporary.is_file():
            shutil.copy2(temporary, cleaned)
            shutil.copy2(temporary, src)
        elif temporary.is_file():
            # no-op strip still caches the decision against this sha
            pass
        receipt.update(result)
        receipt["source_sha256"] = digest
        if result.get("stripped"):
            receipt["output_sha256"] = file_sha256(src)
        marker.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        return receipt
    except Exception as exc:  # noqa: BLE001 — non-blocking degrade
        receipt.update({"reason": f"degraded: {exc}", "engine": receipt.get("engine") or "none"})
        marker.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        return receipt
    finally:
        temporary.unlink(missing_ok=True)


def strip_film_shots(
    film: Path,
    shots: list[str] | None = None,
    *,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Run music strip across planned shots; never raises on tool failure."""
    film = Path(film).resolve()
    plan = film / "qa" / "REBEAT-PLAN.json"
    rows = json.loads(plan.read_text())["shots"] if plan.is_file() else []
    selected = shots or [row["id"] for row in rows]
    results = []
    for sid in selected:
        results.append(strip_h3_music(film, sid, enabled=enabled))
    hit = [r for r in results if r.get("stripped")]
    summary = {
        "shots": results,
        "stripped_shots": [r["shot"] for r in hit],
        "log_lines": [
            f"music_stripped: {r['shot']} " + ",".join(
                f"{i['start']:.1f}s-{i['end']:.1f}s" for i in (r.get("intervals") or [])
            ) if r.get("intervals") else f"music_stripped: {r['shot']}"
            for r in hit
        ],
    }
    (film / MUSIC_STRIP_DIR).mkdir(parents=True, exist_ok=True)
    (film / MUSIC_STRIP_DIR / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def clip_afade_filter(
    *,
    duration: float,
    fade: float = 0.02,
    fade_in: bool = True,
    fade_out: bool = True,
) -> str:
    """Deterministic 20ms micro fade-in/out filter string for Stage 6 shot audio.

    When speech runs to the clip edge (no tail pad), callers should pass
    fade_out=False so the out-ramp does not swallow the last syllable.
    """
    fade = max(0.0, float(fade))
    duration = max(fade * 2 + 1e-3, float(duration))
    parts: list[str] = []
    if fade_in and fade > 0:
        parts.append(f"afade=t=in:st=0:d={fade:.3f}")
    if fade_out and fade > 0:
        out_st = max(0.0, duration - fade)
        parts.append(f"afade=t=out:st={out_st:.3f}:d={fade:.3f}")
    return ",".join(parts) if parts else "anull"
