"""Hypit CLI & SVML project bridge (optional enhancement, zero hard runtime lock-in).

Connects replica-pipeline to installed Hypit tools:
- `prepare_source`: probes source media, extracts visual scene boundaries into
  `qa/cuts.json`, generates `qa/source-overview.jpg`, runs optional `hypit transcribe`,
  and emits `qa/source.json`. Cut detection uses FFmpeg.
- `export_hypit_project`: compiles a film's REBEAT-PLAN, dialogue, shots, captions,
  and BGM into a valid editable Hypit SVML/SVRun workspace (`production.svml` +
  `render.svrun` + `package.json`) ready for `hypit plan` / `hypit studio`.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape, quoteattr

try:
    from .audio_stem import extract_source_stems, read_cached_stems
    from .assemble_tools import build_assembly_timeline
    from .config import DEFAULT_CUT_THRESHOLD, MIN_SHOT_SEC
    from .script_lint import DIALOGUE_RE, DUAL_TEXT_RE, ROLE_RE, TAG_PREFIX_RE, speech_chars
    from .video_qa import extract_video_jpeg, ffprobe_duration, file_sha256
except ImportError:
    from audio_stem import extract_source_stems, read_cached_stems
    from assemble_tools import build_assembly_timeline
    from config import DEFAULT_CUT_THRESHOLD, MIN_SHOT_SEC
    from script_lint import DIALOGUE_RE, DUAL_TEXT_RE, ROLE_RE, TAG_PREFIX_RE, speech_chars
    from video_qa import extract_video_jpeg, ffprobe_duration, file_sha256


def has_hypit() -> bool:
    return shutil.which("hypit") is not None


def _run_json(cmd: list[str], *, timeout: int = 120) -> Any:
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=timeout)
    return json.loads(out)


def probe_source_video(source: Path, *, use_hypit: bool = False) -> dict[str, Any]:
    """Probe duration, width, height, and fps via Hypit CLI or ffprobe."""
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing source video: {source}")
    if use_hypit and has_hypit():
        try:
            raw = _run_json(["hypit", "media", "probe", str(source), "--json"], timeout=30)
            return {"engine": "hypit", "duration": float(raw.get("duration") or ffprobe_duration(source)), "raw": raw}
        except Exception:
            pass

    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,r_frame_rate",
            "-of",
            "json",
            str(source),
        ],
        text=True,
    )
    info = json.loads(out)
    vstream = next((s for s in info.get("streams") or [] if s.get("codec_type") == "video"), {})
    astream = next((s for s in info.get("streams") or [] if s.get("codec_type") == "audio"), None)
    return {
        "engine": "ffprobe",
        "duration": round(float((info.get("format") or {}).get("duration") or 0.0), 3),
        "width": int(vstream.get("width") or 0),
        "height": int(vstream.get("height") or 0),
        "has_audio": astream is not None,
    }


CUT_DETECTOR_VERSION = 3
MIN_CUT_GAP_SEC = 0.2
INITIAL_CUT_SKIP_SEC = 0.1


def cut_detection_settings(threshold: float = DEFAULT_CUT_THRESHOLD) -> dict:
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Scene threshold must be between 0 and 1")
    return {"detector": "ffmpeg", "detector_version": CUT_DETECTOR_VERSION, "threshold": threshold,
            "min_gap_seconds": MIN_CUT_GAP_SEC, "ignore_initial_seconds": INITIAL_CUT_SKIP_SEC}


def detect_source_boundaries(source: Path, *, threshold: float = DEFAULT_CUT_THRESHOLD,
                             use_hypit: bool = False, evidence: list[dict] | None = None) -> list[dict[str, Any]]:
    """Detect abrupt, widespread frame discontinuities at original presentation timestamps."""
    source = Path(source)
    cut_detection_settings(threshold)
    filters = ("select='gte(scene,0)',scale=64:96,format=yuv420p,"
               "tblend=all_mode=difference,signalstats,metadata=mode=print:file=-")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source), "-map", "0:v:0",
         "-vf", filters, "-f", "null", "-"],
        text=True, capture_output=True, timeout=300,
    )
    if proc.returncode:
        raise ValueError(f"{source.name}: FFmpeg scene detection failed: {proc.stderr.strip()}")
    keys = ("lavfi.scene_score", "lavfi.signalstats.YAVG", "lavfi.signalstats.YLOW")
    frames = []
    previous = -math.inf
    for block in re.split(r"(?m)^frame:", proc.stdout)[1:]:
        header, *lines = block.splitlines()
        timestamp = re.search(r"\bpts_time:(\S+)", header)
        meta = dict(line.split("=", 1) for line in lines if "=" in line)
        if not timestamp or any(key not in meta for key in keys):
            raise ValueError(f"{source.name}: incomplete FFmpeg scene metadata")
        at = float(timestamp[1])
        score, difference, low = (float(meta[key]) for key in keys)
        if not (math.isfinite(at) and at > previous and 0 <= score <= 1 and 0 <= low <= 255
                and 0 <= difference <= 255):
            raise ValueError(f"{source.name}: invalid FFmpeg scene metadata")
        previous = at
        frames.append((at, score, difference, low))
    if not frames:
        raise ValueError(f"{source.name}: no FFmpeg frame differences")

    candidates, accepted = [], []
    for i, (at, score, difference, low) in enumerate(frames):
        if score <= threshold:
            continue
        neighbours = [frame[2] for frame in frames[max(0, i - 2):i] + frames[i + 1:i + 3]]
        local = max(neighbours, default=0)
        candidate = {"t": at, "score": score, "luma_difference": difference, "luma_p10": low,
                     "neighbour_differences": neighbours, "decision": "motion"}
        candidates.append(candidate)
        if at <= INITIAL_CUT_SKIP_SEC:
            candidate["decision"] = "initial_skip"
        elif difference >= max(12, 2.5 * local):
            if low >= 3 or difference >= 26:
                candidate["decision"] = "cut"
                if accepted and at - accepted[-1]["t"] < MIN_CUT_GAP_SEC:
                    if score > accepted[-1]["score"]:
                        accepted[-1]["decision"] = "nearby_stronger_cut"
                        accepted[-1] = candidate
                    else:
                        candidate["decision"] = "nearby_stronger_cut"
                else:
                    accepted.append(candidate)
            elif score >= .20:
                candidate["decision"] = "ambiguous"
    if evidence is not None:
        evidence.extend(candidates)
    return [{"t": item["t"], "score": item["score"]} for item in accepted]


def build_source_overview(
    source: Path,
    out_jpg: Path,
    *,
    duration: float,
    transcript_json: Path | None = None,
    use_hypit: bool = False,
    columns: int = 4,
) -> Path:
    """Create a grid overview of the source film (using `hypit media tile` when requested)."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if use_hypit and has_hypit():
        try:
            cmd = [
                "hypit",
                "media",
                "tile",
                str(source),
                "--start",
                "0",
                "--end",
                f"{duration:.2f}",
                "--frames",
                "12",
                "--columns",
                str(columns),
                "--cell",
                "320",
                "--to",
                str(out_jpg),
            ]
            if transcript_json and transcript_json.is_file():
                cmd.extend(["--transcript", str(transcript_json)])
            with tempfile.TemporaryDirectory(prefix=".tile-", dir=out_jpg.parent) as directory:
                tile = Path(directory) / "overview.jpg"
                cmd[cmd.index("--to") + 1] = str(tile)
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if tile.is_file() and tile.stat().st_size:
                    tile.replace(out_jpg)
                    return out_jpg
        except (OSError, subprocess.SubprocessError):
            pass

    step = max(0.4, duration / 12.0)
    return extract_video_jpeg(source, out_jpg, filters=f"fps=1/{step:.3f},scale=320:-2,tile={columns}x3")


def prepare_source_excerpt(film: Path, source: Path, seconds: float) -> Path:
    """Save the requested prefix through the CLI with a source/output binding."""
    try:
        from .video_qa import file_sha256
        from .vlm_review import write_json
    except ImportError:
        from video_qa import file_sha256
        from vlm_review import write_json

    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("--first-seconds must be positive")
    original = source.resolve()
    target = film / "source-excerpt.mp4"
    receipt = film / "qa/SOURCE-EXCERPT.json"
    inputs = {"path": str(original), "sha256": file_sha256(original), "seconds": seconds}
    if target.is_file() or receipt.is_file():
        recorded = json.loads(receipt.read_text())
        if recorded != {"original": inputs, "excerpt_sha256": file_sha256(target)}:
            raise ValueError("Existing excerpt differs from requested original or duration")
        return target
    film.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-excerpt-", dir=film) as d:
        segment = Path(d) / "excerpt.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(original),
                        "-t", str(seconds), "-map", "0:v:0", "-map", "0:a:0?",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-movflags", "+faststart", str(segment)], check=True, timeout=180)
        if file_sha256(original) != inputs["sha256"]:
            raise ValueError("Original source changed during excerpt creation")
        digest = file_sha256(segment)
        segment.replace(target)
    write_json(receipt, {"original": inputs, "excerpt_sha256": digest})
    return target


def _review_ambiguous_cuts(source: Path, cuts: list, candidates: list, duration: float,
                           provider: str, *, reviews: dict | None = None, save=None) -> list:
    if __package__:
        from .reference_clip import object_schema
        from .vlm_review import invoke_vlm
    else:
        from reference_clip import object_schema
        from vlm_review import invoke_vlm

    confirmed = []
    if reviews is None:
        reviews = {}
    for candidate in candidates:
        if candidate["decision"] != "ambiguous":
            continue
        at = candidate["t"]
        key = str(at)
        if type(reviews.get(key)) is not bool:
            with tempfile.TemporaryDirectory(prefix="replica-source-cut-") as directory:
                images = [extract_video_jpeg(source, Path(directory) / f"{index}.jpg", at=sample)
                          for index, sample in enumerate((max(0, at - .08), at, min(at + .08, duration - .001)))]
                response, _ = invoke_vlm(
                    images, f"Does a hard shot cut occur at {at:.3f}s? The images are before, at, and after "
                    "that timestamp. Distinguish a shot cut from movement or exposure changes within one shot.",
                    object_schema(cut={"type": "boolean"}), provider=provider)
            if not isinstance(response, dict) or type(response.get("cut")) is not bool:
                raise ValueError(f"Invalid source cut review at {at:.3f}s")
            reviews[key] = response["cut"]
            if save is not None:
                save()
        candidate["review_cut"] = reviews[key]
        if reviews[key]:
            confirmed.append({"t": at, "score": candidate["score"]})
    result = list(cuts)
    for cut in sorted(confirmed, key=lambda candidate: -candidate["score"]):
        edges = [0, duration, *(other["t"] for other in result)]
        if all(abs(cut["t"] - edge) >= MIN_SHOT_SEC for edge in edges) and all(
                abs(cut["t"] - other["t"]) >= MIN_CUT_GAP_SEC for other in result):
            result.append(cut)
    return sorted(result, key=lambda cut: cut["t"])


def prepare_source(
    film: Path,
    source: Path,
    *,
    language: str = "zh",
    threshold: float = DEFAULT_CUT_THRESHOLD,
    use_hypit: bool = False,
    transcribe: bool = False,
    extract_bgm: bool = True,
    bgm_engine: str = "auto",
    vlm_provider: str = "auto",
    project_asr: bool = False,
    script: bool = False,
) -> dict[str, Any]:
    """Prepare source media and checkpoint each completed stage."""
    try:
        from .vlm_review import write_json
    except ImportError:
        from vlm_review import write_json

    film = Path(film)
    source = Path(source).resolve()
    qa_dir = film / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = qa_dir / "SOURCE-PREP.json"
    source_sha256 = file_sha256(source)
    try:
        steps = json.loads(checkpoint.read_text())
    except (OSError, ValueError):
        steps = {}
    if not isinstance(steps, dict):
        steps = {}

    def completed(step: str, **settings: Any) -> dict[str, Any]:
        entry = steps.get(step, {})
        if isinstance(entry, dict) and entry.get("source_sha256") == source_sha256:
            if all(entry.get(key) == value for key, value in settings.items()):
                return entry
        return {}

    def save_step(step: str, **details: Any) -> None:
        steps[step] = {"source_sha256": source_sha256, **details}
        write_json(checkpoint, steps)

    asr_path = qa_dir / "source-asr.json"
    old_cut_step = steps.get("cuts")
    old_cut_sha = old_cut_step.get("source_sha256") if isinstance(old_cut_step, dict) else None

    hypit_probe = use_hypit and not project_asr
    probe = completed("probe", use_hypit=hypit_probe).get("result")
    if not isinstance(probe, dict):
        probe = probe_source_video(source, use_hypit=hypit_probe)
        save_step("probe", use_hypit=hypit_probe, result=probe)
    dur = float(probe.get("duration") or 0.0)

    cuts_path = qa_dir / "cuts.json"
    cut_settings = cut_detection_settings(threshold)
    cuts = None
    if cuts_path.is_file():
        try:
            saved = json.loads(cuts_path.read_text())
            if (saved.get("source", str(source)) == str(source) and saved.get("duration", dur) == dur
                    and saved.get("source_sha256", old_cut_sha or source_sha256) == source_sha256
                    and all(saved.get(key, value) == value for key, value in cut_settings.items())):
                cuts = saved.get("cuts")
        except (OSError, ValueError, AttributeError):
            pass
    created_cuts = not isinstance(cuts, list)
    if created_cuts:
        candidates = []
        cuts = detect_source_boundaries(source, threshold=threshold, evidence=candidates)
        review_settings = {"duration": dur, "source": str(source), "settings": cut_settings}
        reviews = completed("ambiguous_cuts", **review_settings).get("reviews", {})
        cuts = _review_ambiguous_cuts(
            source, cuts, candidates, dur, vlm_provider, reviews=reviews,
            save=lambda: save_step("ambiguous_cuts", **review_settings, reviews=reviews))
        write_json(cuts_path, {
            "source": str(source),
            "source_sha256": source_sha256,
            "duration": dur,
            **cut_settings,
            "cuts": cuts,
            "candidates": candidates,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
    if created_cuts or not completed("cuts", settings=cut_settings):
        save_step("cuts", settings=cut_settings)

    stem_info: dict[str, Any] | None = None
    transcribe_input = source
    input_sha256 = source_sha256
    if extract_bgm:
        stem_info = read_cached_stems(film, source_sha256, bgm_engine)
        if stem_info is None:
            stem_info = extract_source_stems(film, source, engine=bgm_engine)
        if not completed("stems", engine=bgm_engine):
            save_step("stems", engine=bgm_engine)
        voc_rel = stem_info.get("vocals")
        if voc_rel and (film / voc_rel).is_file():
            transcribe_input = film / voc_rel
            input_sha256 = stem_info.get("vocals_sha256") or file_sha256(transcribe_input)

    asr_settings = {"language": language, "project_asr": project_asr, "input_sha256": input_sha256}
    asr_step = completed("asr", **asr_settings)
    reuse_asr = (
        bool(asr_step) and asr_path.is_file()
        and asr_step.get("artifact_sha256") == file_sha256(asr_path)
    )
    run_asr = transcribe and not reuse_asr and (project_asr or has_hypit())
    if run_asr:
        with tempfile.TemporaryDirectory(prefix=".source-asr-", dir=qa_dir) as directory:
            pending_asr = Path(directory) / asr_path.name
            if project_asr:
                try:
                    from .asr_verify import _transcribe
                    from .script_lint import read_strict_json
                except ImportError:
                    from asr_verify import _transcribe
                    from script_lint import read_strict_json
                if probe.get("has_audio") is False:
                    pending_asr.write_text('{"segments": []}\n')
                else:
                    _transcribe(film, "source", transcribe_input, pending_asr, language)
                transcript = read_strict_json(pending_asr)
                if not (any(isinstance(transcript.get(key), list) for key in ("passages", "segments", "word_segments", "words"))
                        or isinstance(transcript.get("text"), str)):
                    raise ValueError("Source ASR did not return a transcript")
            else:
                subprocess.run(
                    [
                        "hypit",
                        "transcribe",
                        str(transcribe_input),
                        "--language",
                        language,
                        "--to",
                        str(pending_asr),
                    ],
                    check=True,
                )
            pending_asr.replace(asr_path)
    if run_asr and asr_path.is_file():
        save_step("asr", **asr_settings, artifact_sha256=file_sha256(asr_path))

    asr_available = asr_path.is_file() and (run_asr or reuse_asr or "asr" not in steps)
    asr_chars = 0
    if asr_available:
        try:
            try:
                from .asr_verify import transcript_text
            except ImportError:
                from asr_verify import transcript_text
            body = json.loads(asr_path.read_text())
            asr_chars = len(speech_chars(transcript_text(body)))
        except Exception:
            asr_chars = 0

    overview_path = qa_dir / "source-overview.jpg"
    build_source_overview(
        source,
        overview_path,
        duration=dur,
        transcript_json=asr_path if asr_available else None,
        use_hypit=use_hypit,
    )

    src_json = qa_dir / "source.json"
    src_payload: dict[str, Any] = {
        "path": str(source),
        "duration": dur,
        "width": probe.get("width"),
        "height": probe.get("height"),
        "cuts_count": len(cuts),
        "cuts_path": "qa/cuts.json",
        "overview_path": "qa/source-overview.jpg",
        "asr_path": "qa/source-asr.json" if asr_available else "",
        "asr_chars": asr_chars,
        "engine": "hypit" if (use_hypit and has_hypit()) else "ffmpeg",
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if probe.get("has_audio") is False or (transcribe and project_asr and asr_chars == 0):
        src_payload["silent_source"] = True
    if stem_info is not None:
        src_payload["stem_split"] = {
            "path": "qa/STEM-SPLIT.json",
            "usable_bgm": stem_info.get("usable_bgm"),
            "bgm": stem_info.get("bgm"),
            "vocals": stem_info.get("vocals"),
        }
    if script:
        src_payload["beat_sheet_required"] = True
    else:
        try:
            from .reference_clip import SOURCE_REGIONS_NAME, detect_source_regions
        except ImportError:
            from reference_clip import SOURCE_REGIONS_NAME, detect_source_regions
        detect_source_regions(film, source, dur, cuts, provider=vlm_provider)
        src_payload["regions_path"] = SOURCE_REGIONS_NAME
    write_json(src_json, src_payload)
    return src_payload


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    return s or "film"


def _shot_script_body(film: Path, shot: dict[str, Any]) -> str:
    sid = shot["id"]
    if shot.get("silent") or shot.get("audio_owner", sid) != sid:
        return ""
    pfile = film / "prompts" / f"{sid}.txt"
    prompt = ROLE_RE.sub("", pfile.read_text()) if pfile.is_file() else ""
    plan = ROLE_RE.sub("", shot.get("spoken") or shot.get("vo") or "")
    raw = plan if DUAL_TEXT_RE.search(plan) else (prompt if DIALOGUE_RE.search(prompt) else plan)
    segments = DIALOGUE_RE.findall(raw) or [raw]

    def escape_segment(segment):
        segment = TAG_PREFIX_RE.sub("", segment).strip()
        parts, cursor = [], 0
        for match in DUAL_TEXT_RE.finditer(segment):
            parts.extend((xml_escape(segment[cursor:match.start()]), f"<{xml_escape(match[1])}|{xml_escape(match[2])}>"))
            cursor = match.end()
        return "".join(parts) + xml_escape(segment[cursor:])

    return " || ".join(part for segment in segments if (part := escape_segment(segment)))


def _project_asset(source: Path, project: Path, name: str) -> str:
    asset = project / "assets" / name
    asset.parent.mkdir(parents=True, exist_ok=True)
    temporary = asset.with_suffix(".part")
    shutil.copyfile(source, temporary)
    temporary.replace(asset)
    return "./" + asset.relative_to(project).as_posix()


def export_hypit_project(
    film: Path,
    *,
    out_dir: Path | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> dict[str, Any]:
    """Export the film into a valid Hypit project (`package.json`, `production.svml`, `render.svrun`)."""
    film = Path(film)
    plan_path = film / "qa" / "REBEAT-PLAN.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"REBEAT-PLAN.json required for Hypit export: {plan_path}")
    plan = json.loads(plan_path.read_text())
    shots = plan.get("shots") or []
    if not shots:
        raise ValueError("REBEAT-PLAN.json has no shots")
    spanning = any({"audio_owner", "audio_in", "audio_out", "visual_sec"} & row.keys() for row in shots)
    timeline = build_assembly_timeline(film, shots, durations={
        row["id"]: ffprobe_duration(film / "shots" / f"{row['id']}.mp4")
        if (film / "shots" / f"{row['id']}.mp4").is_file() else row.get("audio_source_sec", row["sec"])
        for row in shots}) if spanning else None
    try:
        from .voice_lock import shot_roles
    except ImportError:
        from voice_lock import shot_roles
    roles = shot_roles(film)

    dest = Path(out_dir) if out_dir else (film / "hypit-project")
    dest.mkdir(parents=True, exist_ok=True)

    pkg = {
        "name": f"replica-{_slug(film.name)}",
        "private": True,
        "hypit": {"project": True},
    }
    (dest / "package.json").write_text(json.dumps(pkg, ensure_ascii=False, indent=2) + "\n")

    script_lines: list[str] = []
    media_lines: list[str] = []
    timeline_windows: list[str] = []
    visual_clips: list[str] = []
    audio_clips: list[str] = []

    prev_anchor = "start"
    last_win = None
    for idx, s in enumerate(shots):
        sid = s["id"]
        seg_name = sid.lower()
        win_id = f"w-{seg_name}"
        body = _shot_script_body(film, s)
        if body:
            role = roles[sid] or "HOST"
            script_lines.append(f"    <{seg_name}><{role}>{body}</{seg_name}>")
        else:
            script_lines.append(f"    <{seg_name}/>")

        shot_mp4 = film / "shots" / f"{sid}.mp4"
        if shot_mp4.is_file():
            src_ref = _project_asset(shot_mp4, dest, f"{sid}.mp4")
            media_lines.append(f'  <media:Video id="raw-{seg_name}" src={quoteattr(src_ref)}/>')
            media_lines.append(
                f'  <mediaop:Normalize id="norm-{seg_name}" source={{raw-{seg_name}}} clock={{clock}} '
                f'video="primary-moving" audio="default" span-authority="video"/>'
            )
            extent_expr = f"{{norm-{seg_name}.extent}}"
        else:
            sec = s.get("sec") or 6
            extent_expr = f'"{sec}s"'
        if timeline:
            extent_expr = f'"{timeline["visuals"][idx]["duration"]:g}s"'

        from_attr = f'from="{prev_anchor}"'
        timeline_windows.append(f'    <time:Window id="{win_id}" {from_attr} for={extent_expr}/>')
        prev_anchor = f"{win_id}.end"
        last_win = win_id

        if shot_mp4.is_file():
            visual_clips.append(
                f'    <visual:Clip id="v-{seg_name}" media={{norm-{seg_name}.media}} '
                f'during={{main-timeline.{win_id}}} frame={{full}} z="10" fit="cover"/>'
            )
            if not timeline and not s.get("silent"):
                audio_clips.append(
                    f'    <audio:Clip id="a-{seg_name}" source={{norm-{seg_name}.media}} '
                    f'during={{main-timeline.{win_id}}}/>'
                )

    if timeline:
        for index, span in enumerate(timeline["audio"], 1):
            owner = span["owner"].lower()
            if span["silent"] or not (film / "shots" / f"{span['owner']}.mp4").is_file():
                continue
            anchor = span["first_shot"].lower()
            duration = span["end"] - span["start"]
            timeline_windows.append(f'    <time:Window id="audio-{index}" from="w-{anchor}.start" for="{duration:g}s"/>')
            audio_clips.append(f'    <audio:Clip id="a-{index}" source={{norm-{owner}.media}} during={{main-timeline.audio-{index}}}>\n'
                               f'      <audio:Map target-at="start" source-at="{span["audio_in"]:g}s" '
                               f'source-from="{span["audio_in"]:g}s" source-until="{span["audio_out"]:g}s" rate="1"/>\n'
                               '    </audio:Clip>')

    bgm_file = next((film / "qa").glob("bgm.*"), None) or next((film).glob("bgm.*"), None)
    if bgm_file and bgm_file.is_file() and last_win:
        bgm_ref = _project_asset(bgm_file, dest, "bgm" + bgm_file.suffix.lower())
        media_lines.append(f'  <media:Audio id="raw-bgm" src={quoteattr(bgm_ref)}/>')
        media_lines.append('  <mediaop:Normalize id="norm-bgm" source={raw-bgm} clock={clock} video="none" audio="default" span-authority="audio"/>')
        timeline_windows.append(f'    <time:Window id="bgm-window" from="start" until="{last_win}.end"/>')
        audio_clips.append('    <audio:Clip id="bgm-bed" source={norm-bgm.media} during={main-timeline.bgm-window} gain="0.2">\n'
                           '      <audio:Map rate="1" wrap-from="start" wrap-until="end"/>\n    </audio:Clip>')

    end_ref = f"{last_win}.end" if last_win else '"0s"'
    svml = "\n".join(
        [
            '<?svml using="@hypit/markup@1"?>',
            "<svml>",
            '  <import as="audio" from="@hypit/audio-track@1"/>',
            '  <import as="visual" from="@hypit/visual-track@1"/>',
            '  <import from="@hypit/script@1"/>',
            '  <import as="mediaop" from="@hypit/media-operations@1"/>',
            '  <import as="media" from="@hypit/media@1"/>',
            '  <import as="time" from="@hypit/timeline-author@1"/>',
            '  <import as="space" from="@hypit/spatial@1"/>',
            '  <import as="film" from="@hypit/film@1"/>',
            '  <import as="html" from="@hypit/html-video@1"/>',
            '  <import as="recipes" source="./recipes.svs"/>',
            "",
            '  <script id="story">',
            *script_lines,
            "  </script>",
            f'  <space:Canvas id="canvas" width="{width}" height="{height}"/>',
            f'  <time:Clock id="clock" frame-rate="{fps}"/>',
            '  <space:Frame id="full" within={canvas.bounds} left="0%" top="0%" right="100%" bottom="100%"/>',
            *media_lines,
            f'  <time:Timeline id="main-timeline" clock={{clock}} end="{end_ref}">',
            *timeline_windows,
            "  </time:Timeline>",
            '  <visual:Track id="main-visual" timeline={main-timeline.timeline}>',
            *visual_clips,
            "  </visual:Track>",
            *(['  <audio:Track id="main-audio" timeline={main-timeline.timeline}>', *audio_clips, '  </audio:Track>'] if audio_clips else []),
            '  <film:Film id="main" canvas={canvas.canvas} timeline={main-timeline.timeline} appearance={recipes.film.vertical}>',
            "    <film:Track source={main-visual.visual}/>",
            *(["    <film:Track source={main-audio.audio}/>"] if audio_clips else []),
            "  </film:Film>",
            '  <html:Video id="final" composition={main.composition} timeline={main-timeline.timeline}/>',
            "</svml>",
            "",
        ]
    )
    svrun = "\n".join(
        [
            '<?svml using="@hypit/markup/run@1"?>',
            '<svrun version="1">',
            '  <author source="./production.svml"/>',
            '  <target output="final.video"/>',
            "</svrun>",
            "",
        ]
    )
    svml_path = dest / "production.svml"
    svrun_path = dest / "render.svrun"
    svml_path.write_text(svml)
    svrun_path.write_text(svrun)
    (dest / "recipes.svs").write_text('''<?svml using="@hypit/recipe@1"?>
<sheet version="1">
  film.vertical { background: #000000; }
</sheet>
''')

    return {
        "ok": True,
        "project_dir": str(dest),
        "svml": str(svml_path),
        "svrun": str(svrun_path),
        "shots_exported": len(shots),
        "hypit_cli": has_hypit(),
    }
