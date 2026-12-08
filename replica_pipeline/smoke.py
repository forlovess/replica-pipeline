"""Sample source cuts and run one serial autorun per cut."""
from __future__ import annotations

import math
import random
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections.abc import Iterable
from pathlib import Path
import shutil
import subprocess
import tempfile
from uuid import uuid4

try:
    from .automation import CARD_KINDS, ERRORS, REPORT_NAME, StageFailure, autorun, run_lock
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, MOTION_CONFIG_NAME, parse_h3_size
    from .h3_submit import _pending_task
    from .hypit_bridge import cut_detection_settings, detect_source_boundaries, prepare_source, probe_source_video
    from .product_kit import load_product_kit
    from .reference_clip import (CONTINUITY_RULE, CONTINUITY_SCHEMA, SEGMENT_KINDS, _validate_regions,
                                 continuity_decision, object_schema, source_intervals)
    from . import beats, pipeline
    from .script_lint import read_strict_json
    from .stages import STAGE_ORDER
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import file_sha256
    from .vlm_review import invoke_vlm, require_provider, save_raw, write_json
except ImportError:
    from automation import CARD_KINDS, ERRORS, REPORT_NAME, StageFailure, autorun, run_lock
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, MOTION_CONFIG_NAME, parse_h3_size
    from h3_submit import _pending_task
    from hypit_bridge import cut_detection_settings, detect_source_boundaries, prepare_source, probe_source_video
    from product_kit import load_product_kit
    from reference_clip import (CONTINUITY_RULE, CONTINUITY_SCHEMA, SEGMENT_KINDS, _validate_regions,
                                continuity_decision, object_schema, source_intervals)
    import beats
    import pipeline
    from script_lint import read_strict_json
    from stages import STAGE_ORDER
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import file_sha256
    from vlm_review import invoke_vlm, require_provider, save_raw, write_json

BATCH_CONFIG = "SMOKE-CONFIG.json"
BATCH_PLAN = "SMOKE-PLAN.json"
BATCH_H3_PLAN = "SMOKE-H3-PLAN.json"
BATCH_ERRORS = "SMOKE-INPUT-ERRORS.json"
UNUSABLE_SOURCE = {"source_cut", "source_cut_drift", "product_conflict", "untransferable_content",
                   "no_eligible_cut", "shot_duration", "invalid_clip", "untransferable"}
MAX_DRAWS_PER_SHOT = 3
PRECHECK_FPS = 8
SMOKE_STAGES = ("1-4", "1-5", "5")
FEASIBILITY_SCHEMA = object_schema(
    feasibility={"type": "string", "enum": ["feasible", "adaptable", "infeasible", "uncertain"]},
    feasibility_evidence={"type": "string"}, adaptation={"type": "string"},
)
PRECHECK_SCHEMA = object_schema(**CONTINUITY_SCHEMA["properties"], **FEASIBILITY_SCHEMA["properties"])
POOL_CLASSIFICATION_SCHEMA = object_schema(segment_kinds={"type": "array",
    "items": {"type": "string", "enum": list(SEGMENT_KINDS)}})
POOL_CUTS_PER_REVIEW = 12
SpanKey = tuple[str, tuple[float, float]]


def _span_key(sample: dict) -> SpanKey:
    start, end = sample["span"]
    return sample["source_sha256"], (start, end)


def _previous_draws(batches: Iterable[Path]) -> set[SpanKey]:
    excluded = set()
    for batch in batches:
        path = batch / BATCH_PLAN
        plan = read_strict_json(path)
        if "candidates" in plan:
            rows, drawn = plan["candidates"], plan.get("drawn")
        else:
            rows = plan.get("samples")
            drawn = len(rows) if isinstance(rows, list) else None
        if not isinstance(rows, list) or type(drawn) is not int or not 0 <= drawn <= len(rows):
            raise ValueError(f"{path}: invalid smoke draw history")
        for row in rows[:drawn]:
            span = row.get("span") if isinstance(row, dict) else None
            if (not isinstance(span, list) or len(span) != 2
                    or any(type(at) not in (int, float) or not math.isfinite(at) for at in span)
                    or not 0 <= span[0] < span[1] or not isinstance(row.get("source_sha256"), str)
                    or not row["source_sha256"]):
                raise ValueError(f"{path}: invalid drawn sample")
            excluded.add(_span_key(row))
    return excluded


def select_samples(videos: list[dict], count: int, seed: int, *,
                   exclude: set[SpanKey] | None = None, script: bool = False) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    exclude = exclude or set()
    candidates, rejected, seen = [], [], set()
    for video in sorted(videos, key=lambda entry: entry["source"]):
        digest = video["source_sha256"]
        eligible = []
        for cut in video["segments"]:
            row = {"source": video["source"], "source_sha256": digest, "span": [cut["t0"], cut["t1"]],
                   "kind": cut["kind"]}
            duration = round(cut["t1"] - cut["t0"], 9)
            if script:
                row["beat_id"] = cut["id"]
            reason = (cut["kind"] if cut["kind"] in CARD_KINDS else
                      "duration_out_of_range" if not (beats.MIN_SEC if script else MIN_SHOT_SEC) <= duration <= MAX_SHOT_SEC else
                      "previously_drawn" if _span_key(row) in exclude else
                      "duplicate_video" if digest in seen else None)
            if video.get("cut_candidates"):
                row["cut_candidates"] = [item for item in video["cut_candidates"]
                                         if cut["t0"] < item["t"] < cut["t1"] and item["decision"] in {"cut", "ambiguous"}]
            if reason:
                rejected.append({**row, "reason": reason})
            else:
                eligible.append(row)
        if eligible:
            candidates.append(eligible)
        seen.add(digest)
    rng.shuffle(candidates)
    selected = []
    while candidates and len(selected) < count:
        for cuts in candidates[:count - len(selected)]:
            selected.append(cuts.pop(rng.randrange(len(cuts))))
        candidates = [cuts for cuts in candidates if cuts]
    return selected, rejected


def _classify_pool_spans(directory: Path, source: Path, digest: str, spans: list[tuple[float, float]],
                         provider: str) -> dict:
    segments, reviews = [], []
    with tempfile.TemporaryDirectory(prefix="replica-pool-") as temporary:
        work = Path(temporary)
        for i in range(0, len(spans), POOL_CUTS_PER_REVIEW):
            batch = spans[i:i + POOL_CUTS_PER_REVIEW]
            items = []
            for number, (start, stop) in enumerate(batch, i + 1):
                for index, fraction in enumerate((0.25, 0.75), 1):
                    at = start + (stop - start) * fraction
                    frame = extract_review_frame(source, at, work / f"cut-{number}-{index}.jpg")
                    items.append((f"CUT {number} - {at:.3f} SEC", frame))
            sheets = [build_review_sheet(items[j:j + 12], work / f"sheet-{i}-{j}.jpg", cols=6, work=work)
                      for j in range(0, len(items), 12)]
            binding = {"source_sha256": digest, "cuts": [list(span) for span in batch],
                       "sheet_sha256": [file_sha256(sheet) for sheet in sheets]}
            prompt = (
                f"Classify exactly {len(batch)} source cuts in order, from CUT {i + 1} to CUT {i + len(batch)}. "
                "Each cut has two representative frames with the same CUT number. Use platform_endcard for a "
                "standalone platform search or follow card, title_card for a standalone text-only card, "
                "product_demo for a visible product demonstration, and other for remaining or uncertain cuts. "
                "A live-action frame with captions is not a text-only card. Return only segment_kinds."
            )
            for attempt in range(3):
                response, used = invoke_vlm(sheets, prompt, POOL_CLASSIFICATION_SCHEMA, provider=provider)
                raw = save_raw(directory, "SOURCE", uuid4().hex, "pool-classification", response, used, binding)
                kinds = response.get("segment_kinds") if isinstance(response, dict) else None
                if (isinstance(kinds, list) and len(kinds) == len(batch)
                        and all(kind in SEGMENT_KINDS for kind in kinds)):
                    break
                if attempt == 2:
                    raise ValueError(f"{source.name}: pool review did not classify all {len(batch)} cuts")
                prompt += f" Previous response was invalid. Give exactly {len(batch)} valid segment kinds."
            reviews.append({"provider": used, "raw": raw})
            segments.extend({"t0": start, "t1": stop, "kind": kind} for (start, stop), kind in zip(batch, kinds))
    return {"source_sha256": digest, "segments": segments, "reviews": reviews}


def scan_video(source: Path, cache: Path, provider: str) -> dict:
    digest = file_sha256(source)
    directory = cache / digest
    path = directory / "SCAN.json"
    settings = cut_detection_settings()
    report = read_strict_json(path) if path.is_file() else {}
    stale = any(report.get(key) != value for key, value in settings.items())
    if stale:
        duration = probe_source_video(source)["duration"]
        if duration <= 0:
            raise ValueError(f"{source}: invalid video duration")
        candidates = []
        cuts = detect_source_boundaries(source, threshold=settings["threshold"], evidence=candidates)
        classification = _classify_pool_spans(directory, source, digest, source_intervals(cuts, duration), provider)
        if file_sha256(source) != digest:
            raise ValueError(f"{source}: source changed during smoke classification")
        report = {**settings, "duration": duration, "cuts": cuts, "candidates": candidates,
                  "classification": classification}
    spans = source_intervals(report["cuts"], report["duration"])
    if "classification" in report:
        classification = report["classification"]
        reviews = classification["reviews"]
        if len(reviews) != math.ceil(len(spans) / POOL_CUTS_PER_REVIEW):
            raise ValueError(f"{source}: incomplete pool classification evidence")
        for review in reviews:
            require_provider(review["provider"])
        _validate_regions({**classification, "text_regions": [], "product_regions": []}, spans, report["duration"])
    else:
        classification = report["regions"]
        require_provider(classification["provider"])
        _validate_regions(classification, spans, report["duration"])
    if classification["source_sha256"] != digest:
        raise ValueError(f"{source}: cached source hash mismatch")
    if stale:
        write_json(path, report)
    return {"source": str(source), "source_sha256": digest, "segments": classification["segments"],
            "cut_candidates": report.get("candidates", [])}


def scan_script_video(source: Path, cache: Path, provider: str) -> dict:
    directory = cache / source.name
    if not (directory / "qa/source.json").is_file():
        prepare_source(directory, source, transcribe=True, project_asr=True, script=True, vlm_provider=provider)
    if not (directory / beats.SHEET).is_file():
        beats.build(directory, provider=provider)
    sheet = beats.load(directory)
    if sheet["source_sha256"] != file_sha256(source):
        raise ValueError(f"{source}: scan source hash mismatch")
    return {"source": str(source), "source_sha256": sheet["source_sha256"], "segments": sheet["beats"]}


def _install_script_sample(batch: Path, sample: dict) -> Path:
    film = batch / sample["film"]
    source = Path(sample["source"])
    scan = batch / "source-scans" / source.name
    sheet = beats.load(scan)
    selected = next((b for b in sheet["beats"] if b["id"] == sample["beat_id"]), None)
    if (not selected or selected["kind"] in CARD_KINDS
            or sample["span"] != [selected["t0"], selected["t1"]]
            or sheet["source_sha256"] != sample["source_sha256"]):
        raise ValueError("Smoke sample differs from the reviewed beat sheet")
    names = ["qa/source.json", "qa/cuts.json", "qa/source-overview.jpg",
             beats.SHEET, beats.SHEET_MD, *beats.evidence_paths(sheet)]
    spec = read_strict_json(scan / "qa/source.json")
    if spec.get("asr_path"):
        names.append(spec["asr_path"])
    for rel in names:
        path = film / rel
        if path.is_file():
            if file_sha256(path) != file_sha256(scan / rel):
                raise ValueError(f"{film}: selected beat evidence changed: {rel}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(scan / rel, path)
    return source


def _precheck_path(batch: Path, sample: dict) -> Path:
    return batch / "prechecks" / sample["film"] / "CHECK.json"


def _precheck_decision(response: dict) -> None:
    continuity_decision({key: response[key] for key in CONTINUITY_SCHEMA["properties"]})
    feasibility, evidence, adaptation = (response[key] for key in FEASIBILITY_SCHEMA["properties"])
    if (feasibility not in FEASIBILITY_SCHEMA["properties"]["feasibility"]["enum"]
            or not isinstance(evidence, str) or not evidence.strip() or not isinstance(adaptation, str)
            or (feasibility == "adaptable" and not adaptation.strip())):
        raise ValueError("invalid product feasibility response")


def _precheck_sample(batch: Path, sample: dict, provider: str, kit: dict) -> dict:
    source = Path(sample["source"])
    if file_sha256(source) != sample["source_sha256"]:
        raise ValueError(f"Sampled source changed before continuity precheck: {source}")
    receipt = _precheck_path(batch, sample)
    if any(path.is_symlink() for path in (receipt, receipt.parent, receipt.parent.parent)):
        raise ValueError(f"Smoke precheck paths cannot be symbolic links: {receipt}")
    if receipt.is_file():
        saved = read_strict_json(receipt)
        require_provider(saved["provider"])
        _precheck_decision(saved)
        sheets = [batch / name for name in saved["sheets"]]
        if (saved["sample"] != sample or saved.get("kit_images") != kit.get("image_sha256", {}) or not sheets
                or any(path.parent != receipt.parent or path.is_symlink() for path in sheets)
                or {name: file_sha256(path) for name, path in zip(saved["sheets"], sheets)}
                != saved["sheet_sha256"]):
            raise ValueError(f"{source}: smoke precheck evidence changed")
        return saved
    start, end = sample["span"]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".precheck-", dir=receipt.parent) as directory:
        work = Path(directory)
        expected = (end - start) * PRECHECK_FPS - 1
        for attempt in range(3):
            try:
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-ss", f"{start:.6f}", "-i", str(source),
                     "-map", "0:v:0", "-t", f"{end - start:.6f}", "-vf",
                     f"fps={PRECHECK_FPS}:start_time=0:round=up,scale=240:-2", "-q:v", "3",
                     str(work / "frame-%04d.jpg")], check=True, capture_output=True, text=True, timeout=120,
                )
                frames = sorted(work.glob("frame-*.jpg"))
                if len(frames) < expected or any(frame.stat().st_size == 0 for frame in frames):
                    raise ValueError(f"{source}: sampled span decoded too few usable frames")
                break
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if attempt == 2:
                    detail = getattr(exc, "stderr", None) or str(exc)
                    if any(phrase in detail for phrase in ("Invalid data found", "Error while decoding", "matches no streams")):
                        raise StageFailure(f"{source}: invalid sampled clip: {detail}", "invalid_clip") from exc
                    raise StageFailure(f"{source}: smoke precheck frame extraction failed: {detail}", "tool_error") from exc
                for frame in work.glob("frame-*.jpg"):
                    frame.unlink()
        times = [round(start + i / PRECHECK_FPS, 6) for i in range(len(frames))]
        items = [(f"{at:.3f} SEC", frame) for at, frame in zip(times, frames)]
        sheets = [build_review_sheet(items[i:i + 12], receipt.parent / f"sheet-{i // 12 + 1:02d}.jpg",
                                     cols=6, work=work) for i in range(0, len(items), 12)]
        refs = [Path(ref) for ref in kit.get("refs", {}).get("clean", [])]
        result, used = invoke_vlm(
            [*sheets, *refs], f"The first {len(sheets)} images are chronological sheets at {PRECHECK_FPS} fps. "
            "Return cut for hard or soft edits (including dissolves and same-background jump cuts) and continuous "
            "for one take. Give visible evidence and the approximate time of any cut. "
            f"Deterministic detector candidates: {json.dumps(sample.get('cut_candidates', []))}. " + CONTINUITY_RULE
            + " The remaining images show the target. Check whether the source action is physically feasible with "
            "its documented construction, size and allowed claims. Return adaptable only if a specific feasible "
            "replacement preserves the action's purpose, infeasible if none exists, or uncertain if evidence is "
            "insufficient. Give feasibility_evidence and an adaptation for adaptable; otherwise leave adaptation empty. "
            f"Product kit facts: {json.dumps(kit.get('rules', {}), ensure_ascii=False)}. "
            f"Physical size: {json.dumps(kit.get('size', {}), ensure_ascii=False)}.",
            PRECHECK_SCHEMA, provider=provider,
        )
    _precheck_decision(result)
    require_provider(used)
    if file_sha256(source) != sample["source_sha256"]:
        raise ValueError(f"Sampled source changed during continuity precheck: {source}")
    names = [str(path.relative_to(batch)) for path in sheets]
    evidence = {**result, "sample": sample, "provider": used, "frame_times": times, "sheets": names,
                "kit_images": kit.get("image_sha256", {}),
                "sheet_sha256": {name: file_sha256(batch / name) for name in names}}
    write_json(receipt, evidence)
    return evidence


def _clip_sample(batch: Path, sample: dict) -> Path:
    film = batch / sample["film"]
    source = Path(sample["source"])
    clip = film / "source.mp4"
    receipt = film / "qa/SAMPLE.json"
    if any(path.is_symlink() for path in (film, receipt, clip, film / "qa", film / ".source.part.mp4")):
        raise ValueError(f"Smoke paths cannot be symbolic links: {film}")
    if receipt.exists():
        saved = read_strict_json(receipt)
        if saved["sample"] != sample or not clip.is_file() or file_sha256(clip) != saved["clip_sha256"]:
            raise ValueError(f"{film}: sample or clip changed")
        return clip
    if film.exists() and any(p.name != ".source.part.mp4" for p in film.iterdir()):
        if not clip.is_file() or any(p.name not in {clip.name, ".source.part.mp4"} for p in film.iterdir()):
            raise ValueError(f"{film}: existing directory has no smoke sample receipt")
    if file_sha256(source) != sample["source_sha256"]:
        raise ValueError(f"Sampled source changed before clipping: {source}")
    film.mkdir(exist_ok=True)
    partial = film / ".source.part.mp4"
    start, end = sample["span"]
    try:
        command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-ss", f"{start:.6f}", "-i", str(source),
                   "-t", f"{end - start:.6f}", "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264",
                   "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                   "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                   "-movflags", "+faststart", str(partial)]
        for attempt in range(3):
            try:
                subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
                if not partial.is_file() or not partial.stat().st_size:
                    raise ValueError("FFmpeg wrote no clip")
                break
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    detail = getattr(exc, "stderr", None) or str(exc)
                    raise StageFailure(f"{source}: smoke clip extraction failed: {detail}", "tool_error") from exc
        if file_sha256(source) != sample["source_sha256"]:
            raise ValueError(f"Sampled source changed during clipping: {source}")
        probe = probe_source_video(partial)
        duration = probe["duration"]
        if not probe["width"] or not probe["height"]:
            raise StageFailure("Encoded cut has no video stream", "invalid_clip")
        if not MIN_SHOT_SEC <= duration <= MAX_SHOT_SEC:
            raise StageFailure(f"Encoded cut is {duration:g}s, outside the shot duration limits", "shot_duration")
        partial.replace(clip)
        write_json(receipt, {"sample": sample, "clip_sha256": file_sha256(clip)})
    finally:
        partial.unlink(missing_ok=True)
    return clip


def _summarize_stages(rows: list[dict], target_stage: int) -> dict:
    summaries = {}
    for stage in STAGE_ORDER[:target_stage]:
        reached = [row["stages"][stage] for row in rows if row["verdict"] != "UNUSABLE_SOURCE"
                   and row["stages"][stage]["status"] != "pending"]
        terminal_errors = [record for record in reached if record["status"] == "fail"
                           and "tool_error" in record.get("failure_categories", [])]
        attempted = len(reached)
        quality_reached = attempted - len(terminal_errors)
        passed = sum(record["status"] == "pass" for record in reached)
        attempts = []
        first_pass = 0
        for record in reached:
            value = record.get("attempts", 0)
            fallback = value if isinstance(value, int) else sum(value.values())
            work = record.get("candidate_attempts", record.get("takes", fallback))
            shot_attempts = record.get("shot_attempts", {})
            per_kind = [count for kinds in shot_attempts.values() for count in kinds.values()] if stage == "4_stills" else []
            first = max(per_kind or [work]) <= 1 and fallback <= 1
            attempts.append(work)
            first_pass += record["status"] == "pass" and first
        blocking, minor = Counter(), Counter()
        for record in reached:
            blockers = [item["check"] for item in record.get("blocking_issues", [])]
            blocking.update(check for check in blockers if check != "tool_error")
            if record["status"] == "fail":
                blocking.update(check for check in record.get("failure_categories", [])
                                if check != "tool_error" and check not in blockers)
            minor.update(item["check"] for item in record.get("minor_issues", []))
        summaries[stage] = {
            "attempted": attempted, "quality_attempted": quality_reached, "passed": passed,
            "pass_rate": passed / attempted if attempted else None,
            "quality_pass_rate": passed / quality_reached if quality_reached else None,
            "first_try_passed": first_pass, "first_try_pass_rate": first_pass / quality_reached if quality_reached else None,
            "after_retries_passed": passed - first_pass,
            "after_retries_pass_rate": passed / quality_reached if quality_reached else None,
            "tool_errors": len(terminal_errors),
            "tool_error_attempts": sum(record.get("tool_error_attempts", 0) for record in reached),
            "total_attempts": sum(attempts), "attempts": attempts,
            "blocking_checks": dict(sorted(blocking.items(), key=lambda item: (-item[1], item[0]))),
            "minor_checks": dict(sorted(minor.items(), key=lambda item: (-item[1], item[0]))),
            "unknown_checks": sorted({check for record in reached for check in record.get("unknown_checks", [])}),
        }
    return summaries


def write_report(batch: Path, samples: list[dict], rejected: list[dict], *, requested: int | None = None,
                 selection_error: str | None = None, target_stage: int = 5) -> dict:
    rows, counts, source_counts = [], {}, {}
    errors = batch / BATCH_ERRORS
    input_errors = read_strict_json(errors) if errors.is_file() else {}
    usable = quality_completed = 0
    for sample in samples:
        path = batch / sample["film"] / REPORT_NAME
        input_error = input_errors.get(sample["film"])
        report = input_error if input_error is not None else read_strict_json(path) if path.is_file() else {}
        statuses = {stage: report.get("stages", {}).get(stage, {"status": "pending", "attempts": 0})
                    for stage in STAGE_ORDER[:5]}
        h3 = statuses["5_h3"]
        if "shot_attempts" in h3 or h3["attempts"] == 0:
            statuses["5_h3"] = {**h3, "takes": sum(h3.get("shot_attempts", {}).values())}
        categories = report.get("failure_categories", [])
        verdict = report.get("verdict", "PENDING")
        last = statuses[STAGE_ORDER[target_stage - 1]]["status"]
        if input_error is None and statuses["4_stills"]["status"] == "pass" and target_stage == 4:
            verdict, categories = "PASS", []
        elif verdict == "PASS" and report.get("through_stage", 5) < target_stage and last != "pass":
            verdict = "PENDING"
        unusable = verdict == "FAIL" and bool(UNUSABLE_SOURCE.intersection(categories))
        completed = input_error is None and verdict in {"PASS", "FAIL"} and not unusable
        usable += completed or (input_error is None and statuses["4_stills"]["status"] == "pass")
        quality_completed += completed and "tool_error" not in categories
        if "tool_error" in categories:
            verdict = "TOOL_ERROR"
        for category in categories:
            if category != "tool_error":
                target = source_counts if unusable else counts
                target[category] = target.get(category, 0) + 1
        row = {**sample, "verdict": "UNUSABLE_SOURCE" if unusable else verdict, "stages": statuses,
               "failure_category": report.get("failure_category"), "failure_categories": categories,
               "reason": report.get("reason")}
        precheck = _precheck_path(batch, sample)
        if precheck.is_file():
            row["precheck"] = str(precheck.relative_to(batch))
        rows.append(row)
    selected = len(rows)
    passed = sum(row["verdict"] == "PASS" for row in rows)
    unusable = sum(row["verdict"] == "UNUSABLE_SOURCE" for row in rows)
    pending = sum(row["verdict"] in {"PENDING", "RUNNING"} for row in rows)
    stages = _summarize_stages(rows, target_stage)
    result = {"requested": selected if requested is None else requested, "selected": selected, "passed": passed,
              "usable": usable, "unusable": unusable, "pending": pending,
              "target_stage": target_stage, "quality_completed": quality_completed,
              "pass_rate": passed / quality_completed if quality_completed else 0,
              "usable_pass_rate": passed / usable if usable else 0,
              "selected_pass_rate": passed / selected if selected else 0,
              "tool_errors": sum(row["verdict"] == "TOOL_ERROR" for row in rows),
              "source_scan_tool_errors": sum(row.get("reason") == "tool_error" for row in rejected),
              "precheck_tool_errors": sum("tool_error" in row.get("failure_categories", []) for row in input_errors.values()),
              "stages": stages,
              "failure_counts": counts, "unusable_source_counts": source_counts, "samples": rows, "rejected": rejected}
    if selection_error:
        result["selection_error"] = selection_error
    lines = ["# 单镜试片报告", "",
             f"通过 {passed} 镜。可用样本 {usable} 镜（通过率 {result['usable_pass_rate']:.1%}），"
             f"共抽选 {selected} 镜（通过率 {result['selected_pass_rate']:.1%}）。",
             f"质量判定样本 {quality_completed} 镜（通过率 {result['pass_rate']:.1%}），"
             f"原片不可用 {unusable} 镜，待完成 {pending} 镜。", ""]
    if selection_error:
        lines.extend([selection_error, ""])
    lines.extend(["## 各阶段", "", "| 阶段 | 到达 | 质量分母 | 通过 | 质量通过率 | 首次通过 | 重试后新增通过 | 工具错误 | 总尝试 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for stage, record in stages.items():
        percent = "—" if record["pass_rate"] is None else f"{record['pass_rate']:.1%}"
        quality = "—" if record["quality_pass_rate"] is None else f"{record['quality_pass_rate']:.1%}"
        first = "—" if record["first_try_pass_rate"] is None else f"{record['first_try_pass_rate']:.1%}"
        lines.append(f"| {stage} | {record['attempted']} | {record['quality_attempted']} | {record['passed']} ({percent}) "
                     f"| {quality} | {record['first_try_passed']} ({first}) | {record['after_retries_passed']} "
                     f"| {record['tool_errors']} | {record['total_attempts']} |")
    lines.extend(["", f"预检工具错误 {result['precheck_tool_errors']}，扫描工具错误 {result['source_scan_tool_errors']}。", ""])
    for stage, record in stages.items():
        for key, label in (("blocking_checks", "阻断"), ("minor_checks", "轻微")):
            ranking = ", ".join(f"{check} ({count})" for check, count in list(record[key].items())[:10])
            if ranking:
                lines.append(f"- {stage} {label} {ranking}")
        if record["unknown_checks"]:
            lines.append(f"- {stage} 未知检查项 {', '.join(record['unknown_checks'])}")
    lines.append("")
    for row in rows:
        start, end = row["span"]
        lines.extend([f"## {row['film']} · {row['verdict']}", "",
                      f"- 原片 `{row['source']}`，{start:g}–{end:g} 秒",
                      f"- 失败类别 {', '.join(row['failure_categories']) or '—'}"])
        if "precheck" in row:
            lines.append(f"- 抽样连贯性与商品动作预检 `{row['precheck']}`")
        if row["reason"]:
            lines.append(f"- 原因 {row['reason']}")
        for stage, record in row["stages"].items():
            suffix = f"，逐镜 {record['shot_attempts']}" if record.get("shot_attempts") else ""
            if stage == "5_h3":
                takes = record.get("takes")
                count = f"H3 生成 {takes} 次" if takes is not None else "H3 生成次数未记录"
            else:
                count = f"执行 {record['attempts']} 次"
            lines.append(f"- `{stage}` {record['status']}，{count}{suffix}")
        lines.append("")
    lines.extend(["## 排除的候选", ""])
    lines.extend(f"- `{row['source']}` {row.get('span', '')} · `{row['reason']}`"
                 + (f" · {row['detail']}" if row.get("detail") else "") for row in rejected)
    write_json(batch / "SMOKE-REPORT.json", result)
    if target_stage == 4:
        write_json(batch / "SMOKE-REPORT-STAGES-1-4.json", result)
    tmp = batch / ".SMOKE-REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(batch / "SMOKE-REPORT.md")
    if target_stage == 4:
        shutil.copyfile(batch / "SMOKE-REPORT.md", batch / "SMOKE-REPORT-STAGES-1-4.md")
    return result


def _remote_in_flight(film: Path) -> bool:
    for task in (film / "tasks").glob("*.task.json"):
        shot = task.name.removesuffix(".task.json")
        if _pending_task(film, shot, read_strict_json(task)):
            return True
    return False


def continue_smoke(batch: Path, *, shots: int | None = None, h3_round: int = 1) -> dict:
    batch = batch.resolve()
    config = read_strict_json(batch / BATCH_CONFIG)
    if config.get("version") != 4:
        raise ValueError("Start a new script-mode smoke batch; old smoke batches are historical")
    return _continue_saved_smoke(batch, config, shots=shots, h3_round=h3_round)


def _continue_saved_smoke(batch: Path, config: dict, *, shots: int | None = None, h3_round: int = 1) -> dict:
    kit = config["product_kit"]
    return _run_smoke(Path(config["pool"]), Path(kit["kit"]), batch, shots=config["shots"], seed=config["seed"],
                      provider=config["provider"], h3_size=config["h3_size"],
                      avoid_batches=tuple(Path(path) for path in config.get("avoid", [])), stages="5", h3_shots=shots,
                      script=config.get("version") == 4, h3_round=h3_round, pool_limit=config.get("pool_limit"))


def _round_plan(batch: Path, h3_round: int) -> Path:
    return batch / (BATCH_H3_PLAN if h3_round == 1 else f"SMOKE-H3-PLAN-R{h3_round}.json")


def _limited_h3_samples(batch: Path, samples: list[dict], active: list[dict],
                        shots: int | None, *, h3_round: int = 1) -> tuple[list[dict], int]:
    path = _round_plan(batch, h3_round)
    if path.is_file():
        saved = read_strict_json(path)
        requested, names = saved.get("requested"), saved.get("films")
        if shots is not None and shots != requested:
            raise ValueError("Saved H3 continuation uses a different shot limit")
        if (type(requested) is not int or requested < 1 or not isinstance(names, list)
                or not 1 <= len(names) <= requested or any(not isinstance(name, str) for name in names)):
            raise ValueError("Invalid saved H3 continuation")
        selected = [sample for sample in samples if sample["film"] in names]
        if [sample["film"] for sample in selected] != names:
            raise ValueError("Saved H3 continuation does not match the draw plan")
    else:
        requested = shots
        excluded = set()
        for prior in range(1, h3_round):
            excluded.update(read_strict_json(_round_plan(batch, prior))["films"])
        selected = [sample for sample in samples
                    if sample["film"] not in excluded and pipeline.film_pipeline(batch / sample["film"]).is_file()
                    and pipeline.load(batch / sample["film"])["stages"]["4_stills"]["status"] == "pass"][:requested]
        if not selected or h3_round > 1 and len(selected) != requested:
            raise ValueError("Insufficient previously unsubmitted stage-4 passes for this H3 round")
    if any(sample not in selected for sample in active):
        raise ValueError("An active H3 task is outside the selected continuation")
    if not path.is_file():
        write_json(path, {"requested": requested, "films": [sample["film"] for sample in selected]})
    return selected, requested


def _run_script_sample(batch: Path, sample: dict, product_kit: Path, provider: str,
                       size: dict, seed: int, target_stage: int, resume: bool = False) -> dict | None:
    film = batch / sample["film"]
    try:
        source = _install_script_sample(batch, sample)
        motion = film / MOTION_CONFIG_NAME
        if not motion.is_file():
            write_json(motion, {"h3_size": size})
        elif read_strict_json(motion).get("h3_size") != size:
            raise ValueError(f"{film}: H3 size differs from the smoke batch")
        autorun(film, source=source, product_kit=product_kit, provider=provider, closeness="other",
                selected_beat=sample["beat_id"], seed=seed, through_stage=target_stage, resume_after=4 if resume else 0)
    except ERRORS as exc:
        categories = exc.categories if isinstance(exc, StageFailure) else ["tool_error"]
        return {"verdict": "FAIL", "failure_category": categories[0], "failure_categories": categories, "reason": str(exc)}
    return None


def _parallel_upstream(batch: Path, samples: list[dict], rejected: list[dict], replacements: list[dict], *,
                       already_failed: set[str], errors: dict, limit: int, plan: dict, product_kit: Path,
                       provider: str, size: dict, seed: int, jobs: int) -> dict:
    pending = [sample for sample in samples if sample["film"] not in already_failed
               and not (pipeline.film_pipeline(batch / sample["film"]).is_file()
                        and pipeline.load(batch / sample["film"])["stages"]["4_stills"]["status"] == "pass")]
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        while pending:
            active = {workers.submit(_run_script_sample, batch, sample, product_kit, provider, size, seed, 4):
                      sample["film"] for sample in pending}
            for future in as_completed(active):
                name = active[future]
                problem = future.result()
                if problem:
                    errors[name] = problem
                else:
                    errors.pop(name, None)
                write_json(batch / BATCH_ERRORS, errors)
                write_report(batch, samples, rejected, requested=limit, target_stage=4)
            report = write_report(batch, samples, rejected, requested=limit, target_stage=4)
            need = limit - report["usable"]
            pending = replacements[:max(0, need)]
            if not pending:
                break
            replacements = replacements[len(pending):]
            samples.extend(pending)
            plan["drawn"] = len(samples)
            write_json(batch / BATCH_PLAN, plan)
    report = write_report(batch, samples, rejected, requested=limit, target_stage=4)
    if report["usable"] < limit:
        report = write_report(batch, samples, rejected, requested=limit, target_stage=4,
                              selection_error=f"Found {report['usable']} of {limit} usable beats after {len(samples)} draws.")
    return report


def run_smoke(pool: Path, product_kit: Path, batch: Path, *, shots: int, seed: int, provider: str,
              h3_size: object, avoid_batches: tuple[Path, ...] = (), stages: str = "1-5",
              jobs: int = 1, pool_limit: int | None = None) -> dict:
    return _run_smoke(pool, product_kit, batch, shots=shots, seed=seed, provider=provider, h3_size=h3_size,
                      avoid_batches=avoid_batches, stages=stages, script=True, jobs=jobs, pool_limit=pool_limit)


def _run_smoke(pool: Path, product_kit: Path, batch: Path, *, shots: int, seed: int, provider: str,
              h3_size: object, avoid_batches: tuple[Path, ...] = (), stages: str = "1-5",
              h3_shots: int | None = None, script: bool = False,
              h3_round: int = 1, jobs: int = 1, pool_limit: int | None = None) -> dict:
    if jobs < 1 or jobs > 1 and (stages != "1-4" or not script):
        raise ValueError("Parallel workers are available for script smoke stages 1-4")
    if not 1 <= h3_round <= 3 or h3_round > 1 and (stages != "5" or not script or h3_shots is None):
        raise ValueError("H3 rounds 2-3 require script smoke --stages 5 with --shots")
    if stages not in SMOKE_STAGES:
        raise ValueError(f"Invalid smoke stages: {stages}")
    if pool_limit is not None and (not script or pool_limit < 1):
        raise ValueError("Pool limit must be positive for script smoke")
    pool, product_kit, batch = pool.resolve(), product_kit.resolve(), batch.resolve()
    target_stage = 4 if stages == "1-4" else 5
    if shots < 1 or not pool.is_dir() or batch.is_relative_to(pool):
        raise ValueError("Smoke requires a source pool, a separate output directory, and a positive shot count")
    if h3_shots is not None and (stages != "5" or h3_shots < 1):
        raise ValueError("H3 continuation requires a positive shot limit")
    size = parse_h3_size(h3_size, "--h3-size")
    kit = load_product_kit(product_kit)
    config = {"version": 4 if script else 3, "pool": str(pool), "product_kit": kit, "shots": shots, "seed": seed,
              "provider": provider, "h3_size": size}
    if pool_limit is not None:
        config["pool_limit"] = pool_limit
    avoid = sorted({path.resolve() for path in avoid_batches})
    if batch in avoid:
        raise ValueError("The smoke output directory cannot appear in --avoid")
    excluded = _previous_draws(avoid)
    if avoid:
        config["avoid"] = [str(path) for path in avoid]
        config["excluded_spans"] = [[digest, list(span)] for digest, span in sorted(excluded)]
    config_path = batch / BATCH_CONFIG
    allowed = {".smoke.lock", "source-scans"} if script else {".smoke.lock"}
    if batch.exists() and not config_path.is_file() and any(p.name not in allowed for p in batch.iterdir()):
        raise ValueError(f"Choose a new smoke output directory: {batch}")
    with run_lock(batch / ".smoke.lock"):
        if config_path.is_file():
            saved = read_strict_json(config_path)
            if saved.get("version") != config["version"]:
                raise ValueError("Saved smoke batch uses a different format. Choose a new output directory.")
            if saved != config:
                raise ValueError("Smoke inputs differ from the saved batch configuration")
        elif stages == "5":
            raise ValueError("Stage 5 continuation requires a saved smoke batch")
        else:
            write_json(config_path, config)
        plan_path = batch / BATCH_PLAN
        settings = cut_detection_settings()
        if plan_path.is_file():
            plan = read_strict_json(plan_path)
            if plan.get("cut_detection") != settings:
                raise ValueError(f"{batch}: saved smoke plan uses different cut detection. Choose a new output directory.")
            candidates, rejected = plan["candidates"], plan["rejected"]
        elif stages == "5":
            raise ValueError("Stage 5 continuation requires a saved smoke draw plan")
        else:
            videos, failures = [], []
            for source in sorted(pool.glob("*.mp4"))[:pool_limit]:
                try:
                    scan = scan_script_video if script else scan_video
                    videos.append(scan(source, batch / "source-scans", provider))
                except ERRORS as exc:
                    failures.append({"source": str(source), "reason": "tool_error", "detail": str(exc)})
            options = {"script": True} if script else {}
            candidates, rejected = select_samples(videos, shots * MAX_DRAWS_PER_SHOT, seed, exclude=excluded, **options)
            rejected.extend(failures)
            for i, sample in enumerate(candidates, 1):
                sample["film"] = f"{i:02d}-shot"
            plan = {"cut_detection": settings, "candidates": candidates, "rejected": rejected,
                    "drawn": min(shots, len(candidates))}
            write_json(plan_path, plan)
        drawn = plan["drawn"]
        if (type(drawn) is not int or not min(shots, len(candidates)) <= drawn <= len(candidates)
                or len(candidates) > shots * MAX_DRAWS_PER_SHOT
                or len({_span_key(sample) for sample in candidates}) != len(candidates)
                or any(_span_key(sample) in excluded for sample in candidates)
                or any(sample["film"] != f"{i:02d}-shot" or Path(sample["source"]).parent != pool
                       for i, sample in enumerate(candidates, 1))):
            raise ValueError("Smoke plan has invalid sample paths, counts, or duplicate spans")
        samples = candidates[:drawn]
        errors_path = batch / BATCH_ERRORS
        input_errors = read_strict_json(errors_path) if errors_path.is_file() else {}
        active = [sample for sample in samples if _remote_in_flight(batch / sample["film"])]
        if active and target_stage == 4:
            raise ValueError("Resume the existing H3 task with --stages 5 before running stages 1-4")
        if len(active) > 1:
            raise ValueError("Several films have active H3 tasks; reconcile them before resuming")
        requested = shots
        if stages == "5" and (h3_shots is not None or _round_plan(batch, h3_round).is_file()):
            samples, requested = _limited_h3_samples(batch, samples, active, h3_shots, h3_round=h3_round)
        if script and stages == "5":
            previous_report = batch / "SMOKE-REPORT.json"
            upstream_markdown = batch / "SMOKE-REPORT-STAGES-1-4.md"
            if (not upstream_markdown.is_file() and previous_report.is_file()
                    and read_strict_json(previous_report).get("target_stage") == 4):
                shutil.copyfile(batch / "SMOKE-REPORT.md", upstream_markdown)
        report = write_report(batch, samples, rejected, requested=requested, target_stage=target_stage)
        finished_failures = {row["film"] for row in report["samples"] if row["verdict"] in {"UNUSABLE_SOURCE", "FAIL"}
                             and not (target_stage == 4 and row["stages"]["5_h3"]["status"] != "pending")}
        eligible = samples
        replacements = candidates[drawn:]
        if jobs > 1:
            return _parallel_upstream(batch, samples, rejected, replacements, already_failed=finished_failures,
                                      errors=input_errors, limit=shots, plan=plan, product_kit=product_kit,
                                      provider=provider, size=size, seed=seed, jobs=jobs)
        if stages == "5":
            stage4 = {row["film"] for row in report["samples"]
                      if (row["stages"]["4_stills"]["status"] == "pass"
                          or (pipeline.film_pipeline(batch / row["film"]).is_file()
                              and pipeline.load(batch / row["film"])["stages"]["4_stills"]["status"] == "pass"))}
            if any(row["film"] not in stage4 for row in active):
                raise ValueError("An active H3 task has no passing stage-4 receipt")
            eligible = [sample for sample in samples if sample["film"] in stage4]
            replacements = []
        def current_report():
            result = write_report(batch, samples, rejected, requested=requested, target_stage=target_stage)
            if script and stages == "5":
                write_json(batch / f"SMOKE-REPORT-H3-R{h3_round}.json", result)
                shutil.copyfile(batch / "SMOKE-REPORT.md", batch / f"SMOKE-REPORT-H3-R{h3_round}.md")
            return result

        for sample in active + [row for row in eligible if row not in active] + replacements:
            film = batch / sample["film"]
            if sample not in samples:
                if report["usable"] >= shots:
                    break
                samples.append(sample)
                plan["drawn"] = len(samples)
                write_json(plan_path, plan)
            if stages != "5" and sample not in active and (sample["film"] in finished_failures
                                                            or (sample["film"] in input_errors and report["usable"] >= shots)):
                continue
            if script:
                error = _run_script_sample(batch, sample, product_kit, provider, size, seed, target_stage, stages == "5")
                if error:
                    input_errors[sample["film"]] = error
                else:
                    input_errors.pop(sample["film"], None)
                write_json(errors_path, input_errors)
                report = current_report()
                if _remote_in_flight(film):
                    return report
                continue
            try:
                precheck = _precheck_sample(batch, sample, provider, kit)
                if precheck["decision"] != "continuous":
                    raise StageFailure(f"Sample continuity precheck {precheck['decision']}: {precheck['reason']}",
                                       "source_cut")
                if precheck["feasibility"] not in {"feasible", "adaptable"}:
                    raise StageFailure(f"Product feasibility {precheck['feasibility']}: {precheck['feasibility_evidence']}",
                                       "product_conflict")
                source = _clip_sample(batch, sample)
                if precheck["feasibility"] == "adaptable":
                    suggestion = film / "qa/SMOKE-PRECHECK.json"
                    expected = {"adaptation": precheck["adaptation"], "source_sha256": file_sha256(source)}
                    if not suggestion.is_file() or read_strict_json(suggestion) != expected:
                        write_json(suggestion, expected)
                motion = film / MOTION_CONFIG_NAME
                if motion.is_file():
                    if read_strict_json(motion).get("h3_size") != size:
                        raise ValueError(f"{film}: H3 size differs from the smoke batch")
                else:
                    write_json(motion, {"h3_size": size})
                options = {"through_stage": target_stage} if target_stage == 4 else {}
                if stages == "5":
                    options["resume_after"] = 4
                options["expected_cuts"] = 1
                autorun(film, source=source, product_kit=product_kit, provider=provider, **options)
            except ERRORS as exc:
                categories = exc.categories if isinstance(exc, StageFailure) else ["tool_error"]
                input_errors[sample["film"]] = {"verdict": "FAIL", "failure_category": categories[0],
                                                "failure_categories": categories, "reason": str(exc)}
                write_json(errors_path, input_errors)
            else:
                if sample["film"] in input_errors:
                    del input_errors[sample["film"]]
                    write_json(errors_path, input_errors)
            report = write_report(batch, samples, rejected, requested=requested, target_stage=target_stage)
            if _remote_in_flight(film):
                return report
        if stages != "5" and report["usable"] < shots:
            return write_report(batch, samples, rejected, requested=shots, target_stage=target_stage,
                                selection_error=f"Found {report['usable']} of {shots} usable samples after "
                                                f"{len(samples)} draws. Candidate pool or draw limit exhausted.")
        return report
