#!/usr/bin/env python3
"""Fail-closed replica pipeline CLI.

Usage:
  python pipeline.py init [--batch DIR] [--film DIR]
  python pipeline.py status FILM_DIR
  python pipeline.py require FILM_DIR ACTION   # h3_submit|assemble|superres
  python pipeline.py set FILM_DIR STAGE STATUS [--note TEXT]
  python pipeline.py advance FILM_DIR         # mark current stage pass if artifacts ok
  python pipeline.py gate-check FILM_DIR STAGE
  python pipeline.py audit-batch [BATCH_DIR]
  python pipeline.py void-sparse7 FILM_DIR    # mark old 7-shot sparse work void
  python pipeline.py size-review FILM_DIR --shot S01 --mode worn \\
      --vs-source smaller --refs front-with-size.jpg,worn-scale-ref.jpg

Exit codes: 0 ok, 2 gate fail, 3 bad args.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import re
import sys
import time
from pathlib import Path

try:
    from .stages import (
        ACTION_REQUIRES,
        REQUIRED,
        STAGE_ORDER,
        STAGE_TITLE,
    )
except ImportError:
    from stages import (
        ACTION_REQUIRES,
        REQUIRED,
        STAGE_ORDER,
        STAGE_TITLE,
    )

PIPELINE_NAME = "qa/PIPELINE.json"
VERSION = 1

try:
    from . import beats
    from .action_adaptations import adaptation_report, propose_adaptations, validate_proposals
    from .config import DEFAULT_CUT_THRESHOLD, MAX_SHOT_SEC, MIN_SHOT_SEC, MOTION_CONFIG_NAME
    from .reference_clip import SOURCE_REGIONS_NAME, load_source_regions, motion_timing, overlap, shot_interval, source_info
    from .script_lint import SHOT_RE, adaptation_prompt_errors, beat_plan_sha256, compile_remake_text, compile_script_contract, load_brief_rules, read_strict_json, reviewed_vo_row, speech_chars, validate_action_adaptations, validate_vo_coverage
    from .video_qa import file_sha256
except ImportError:
    import beats
    from action_adaptations import adaptation_report, propose_adaptations, validate_proposals
    from config import DEFAULT_CUT_THRESHOLD, MAX_SHOT_SEC, MIN_SHOT_SEC, MOTION_CONFIG_NAME
    from reference_clip import SOURCE_REGIONS_NAME, load_source_regions, motion_timing, overlap, shot_interval, source_info
    from script_lint import SHOT_RE, adaptation_prompt_errors, beat_plan_sha256, compile_remake_text, compile_script_contract, load_brief_rules, read_strict_json, reviewed_vo_row, speech_chars, validate_action_adaptations, validate_vo_coverage
    from video_qa import file_sha256


def _source_inputs(film: Path) -> dict:
    spec_path = film / "qa/source.json"
    spec = read_strict_json(spec_path)
    duration = spec.get("duration")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("source.json: duration must be positive")
    paths = [spec_path]
    if not beats.script_film(film):
        paths.append(film / "qa/presenter-place.md")
    for key in ("path", "cuts_path", "asr_path", "overview_path"):
        value = spec.get(key) or ("qa/cuts.json" if key == "cuts_path" else None)
        if not value:
            if key == "path":
                raise ValueError("source.json: missing source path")
            continue
        if not isinstance(value, str):
            raise ValueError(f"source.json: {key} must be a path string")
        path = film / value
        if not path.is_file():
            raise ValueError(f"source.json: referenced {key} is missing: {path}")
        paths.append(path)
    stem = spec.get("stem_split") or {}
    if not isinstance(stem, dict):
        raise ValueError("source.json: stem_split must be an object")
    for key in ("path", "bgm", "vocals"):
        value = stem.get(key)
        if value:
            if not isinstance(value, str) or not (film / value).is_file():
                raise ValueError(f"source.json: referenced stem_split.{key} is missing")
            paths.append(film / value)
    cuts_path = film / (spec.get("cuts_path") or "qa/cuts.json")
    detected = read_strict_json(cuts_path)
    if "detector_version" in detected:
        try:
            from .hypit_bridge import cut_detection_settings
        except ImportError:
            from hypit_bridge import cut_detection_settings
        settings = cut_detection_settings(detected["threshold"])
        if any(detected.get(key) != value for key, value in settings.items()):
            raise ValueError("cuts.json: stale cut detector; rerun source-prepare")
    cuts = detected.get("cuts")
    if not isinstance(cuts, list):
        raise ValueError("cuts.json: expected cuts array")
    previous = -1
    for cut in cuts:
        point = cut.get("t", cut.get("time")) if isinstance(cut, dict) else cut
        if type(point) not in (int, float) or not previous < point <= duration or point < 0:
            raise ValueError("cuts.json: cut times must be strictly ordered and in range")
        previous = point
    if spec.get("cuts_count", len(cuts)) != len(cuts):
        raise ValueError("source.json: cuts_count disagrees with cuts.json")
    asr = film / (spec.get("asr_path") or "qa/source-asr.json")
    if asr.is_file():
        paths.append(asr)
    recognized = _source_transcript(asr)
    if not recognized and spec.get("silent_source") is not True:
        raise ValueError("source-asr.json missing or empty; explicitly set silent_source=true for silent footage")
    if beats.script_film(film):
        sheet = beats.load(film)
        paths.extend(film / rel for rel in (beats.SHEET, beats.SHEET_MD, *beats.evidence_paths(sheet)))
    else:
        paths.append(film / SOURCE_REGIONS_NAME)
    evidence = {str(path.relative_to(film)) if path.is_relative_to(film) else str(path): file_sha256(path)
                for path in sorted(set(paths))}
    source = film / spec["path"]
    if not beats.script_film(film):
        load_source_regions(film, evidence[str(source.relative_to(film) if source.is_relative_to(film) else source)])
    return evidence


def _source_transcript(path: Path) -> str:
    if not path.is_file() or not path.stat().st_size:
        return ""
    try:
        from .asr_verify import transcript_text
    except ImportError:
        from asr_verify import transcript_text
    return speech_chars(transcript_text(read_strict_json(path)))


def validate_source(film: Path) -> list[str]:
    try:
        _source_inputs(Path(film))
    except (OSError, ValueError, TypeError) as exc:
        return [str(exc)]
    return []


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def film_pipeline(film: Path) -> Path:
    return film / PIPELINE_NAME


def load(film: Path) -> dict:
    p = film_pipeline(film)
    if not p.is_file():
        raise SystemExit(f"PIPELINE missing: {p}\nRun: pipeline.py init --film {film}")
    return json.loads(p.read_text())


def save(film: Path, data: dict) -> None:
    p = film_pipeline(film)
    p.parent.mkdir(parents=True, exist_ok=True)
    data["updated"] = now()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def blank_state(film_name: str) -> dict:
    stages = {
        s: {"status": "pending", "note": "", "updated": None}
        for s in STAGE_ORDER
    }
    return {
        "version": VERSION,
        "film": film_name,
        "skill": "replica",
        "current": STAGE_ORDER[0],
        "stages": stages,
        "locks": {
            "h3_submit": False,
            "assemble": False,
            "superres": False,
            "superres_user_allow": False,
        },
        "void": {
            "sparse7_template": False,
            "note": "",
        },
        "created": now(),
        "updated": now(),
    }


def discover_films(batch: Path) -> list[Path]:
    return sorted(
        p for p in batch.iterdir()
        if p.is_dir() and re.match(r"^\d{2}-", p.name)
    )


def _required(film: Path, stage: str) -> list[str]:
    paths = REQUIRED[stage]
    if stage == "1_read_source" and beats.script_film(film):
        return ["qa/source.json", "qa/cuts.json", beats.SHEET, beats.SHEET_MD]
    return paths


def artifacts_present(film: Path, stage: str) -> tuple[bool, list[str]]:
    missing = []
    for rel in _required(film, stage):
        if not (film / rel).is_file():
            missing.append(rel)
    if stage == "3_beat_plan":
        plan = film / "qa/REBEAT-PLAN.json"
        if plan.is_file():
            missing.extend(validate_beat_plan(plan))
            if not missing and not beats.script_film(film):
                try:
                    validate_proposals(film, read_strict_json(plan))
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    missing.append(str(exc))
    if stage == "4_stills":
        missing.extend(validate_stills(film))
    if stage == "5_h3":
        missing.extend(validate_h3(film))
    if stage == "6_assemble":
        missing.extend(validate_assemble(film))
    if stage == "2_vo_adapt":
        if not missing:
            try:
                missing.extend(validate_vo_coverage(film))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                missing.append(f"stage 2 requires a draft REBEAT-PLAN for VO coverage: {exc}")
        missing.extend(validate_vo_density(film))
    if stage == "7_superres":
        allow = film / "qa/superres-allow.json"
        if allow.is_file():
            try:
                evidence = read_strict_json(allow)
                if evidence.get("allow") is not True or evidence.get("by") not in ("user", "autorun"):
                    missing.append("qa/superres-allow.json:allow!=true")
            except Exception:
                missing.append("qa/superres-allow.json:invalid")
        if (film / "qa/SUPERRES.json").is_file():
            try:
                from .superres import validate_superres_data
            except ImportError:
                from superres import validate_superres_data
            missing.extend(validate_superres_data(film))
    return (len(missing) == 0, missing)


def validate_beat_plan(plan_path: Path) -> list[str]:
    errors = []
    film = plan_path.parent.parent
    try:
        plan = read_strict_json(plan_path)
        shots = plan.get("shots")
        if not isinstance(shots, list) or not shots or not all(isinstance(s, dict) for s in shots):
            return ["REBEAT-PLAN: expected nonempty shots"]
        if beats.script_film(film):
            try:
                from .automation import validate_beat_jobs
            except ImportError:
                from automation import validate_beat_jobs
            validate_beat_jobs(film, plan)
            return []
        _, duration = source_info(film)
        regions = load_source_regions(film)
        endcards = [s for s in regions["segments"] if s["kind"] == "platform_endcard"]
        cut_points = [s["t1"] for s in regions["segments"][:-1]]
        try:
            from .reference_clip import cut_review_inputs, internal_cut_times, unresolved_cut_times
            from .vlm_review import bound_raw_path
        except ImportError:
            from reference_clip import cut_review_inputs, internal_cut_times, unresolved_cut_times
            from vlm_review import bound_raw_path
        if len(shots) == 7 and plan.get("source_basis") in (None, "fixed7", "nov23_template"):
            errors.append("REBEAT-PLAN: 7 shots without source_basis (cuts/vo) — forbidden template")
        for row in shots:
            sid = row.get("id")
            sec = row.get("sec")
            if not isinstance(sid, str) or not SHOT_RE.fullmatch(sid):
                errors.append(f"REBEAT-PLAN: invalid shot ID {sid!r}")
                continue
            if type(sec) not in (int, float) or not MIN_SHOT_SEC <= sec <= MAX_SHOT_SEC:
                errors.append(f"{sid}: sec must be in [{MIN_SHOT_SEC}, {MAX_SHOT_SEC}]")
                continue
            if not row.get("source") and not plan.get("source_basis"):
                errors.append(f"{sid}: missing source basis")
            try:
                start, end = shot_interval(row, duration)
                if any(start < at < end for at in cut_points):
                    errors.append(f"{sid}: source_cut inside planned shot")
                if "clause_mapping" in row and "beat_evidence" not in row:
                    raise ValueError(f"{sid}: run beat-plan to check the source shot for hard edits")
                if "beat_evidence" in row:
                    evidence = read_strict_json(bound_raw_path(film, row["beat_evidence"]))
                    response = evidence["response"]
                    fields = ("job", "product_conflict_note", "source_internal_cut", "source_internal_cut_times")
                    if (evidence["inputs"]["span"] != [start, end]
                            or evidence["inputs"]["source_sha256"] != regions["source_sha256"]
                            or any(key not in response or row.get(key) != response[key] for key in fields)):
                        raise ValueError(f"{sid}: beat plan evidence changed or stale; rerun beat-plan")
                    inputs = cut_review_inputs(film, row, start, end, regions["source_sha256"])
                    if inputs["times"]:
                        if not isinstance(row.get("cut_review_evidence"), dict):
                            raise ValueError(f"{sid}: missing cut review evidence; rerun beat-plan")
                        focused = read_strict_json(bound_raw_path(film, row["cut_review_evidence"]))
                        if any(focused["inputs"].get(key) != value for key, value in inputs.items()):
                            raise ValueError(f"{sid}: cut review evidence changed or stale; rerun beat-plan")
                        if unresolved_cut_times(focused["response"], inputs["times"]):
                            errors.append(f"{sid}: source_cut inside planned shot")
                elif "source_internal_cut" in row or "source_internal_cut_times" in row:
                    if internal_cut_times(sid, row, start, end):
                        errors.append(f"{sid}: source_cut inside planned shot")
                adaptations = validate_action_adaptations(row)
                if (row.get("product_conflict_note") or "").strip() and not adaptations:
                    errors.append(f"{sid}: product_conflict requires a declared action adaptation")
                if adaptations:
                    try:
                        from .h3_submit import shot_prompt
                    except ImportError:
                        from h3_submit import shot_prompt
                    mode = (row.get("generation_mode") or {}).get("mode", "motion")
                    prompt = shot_prompt(film, row, mode, 3)
                    errors.extend(adaptation_prompt_errors(prompt, sid, adaptations))
                if sum(overlap(start, end, cut) for cut in endcards) > (end - start) / 2:
                    errors.append(f"{sid}: overlaps platform_endcard for more than half its span; remove from REBEAT-PLAN")
                try:
                    motion_timing(row, end - start)
                except ValueError:
                    if not _reviewed_still_fallback(film, row):
                        raise
            except ValueError as exc:
                errors.append(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"REBEAT-PLAN.json: {exc}")
    return errors



def _reviewed_still_fallback(film: Path, row: dict) -> bool:
    mode = row.get("generation_mode")
    if not isinstance(mode, dict) or mode.get("mode") != "first_frame":
        return False
    try:
        from .vlm_review import VLM_STILL_LOCK_NAME, validate_vlm_still_review_data
    except ImportError:
        from vlm_review import VLM_STILL_LOCK_NAME, validate_vlm_still_review_data
    lock = film / VLM_STILL_LOCK_NAME
    return lock.is_file() and not validate_vlm_still_review_data(read_strict_json(lock), film, [row])


def validate_vo_density(film: Path, *, remake_text: str | None = None) -> list[str]:
    p = film / "qa/vo-density.json"
    if not p.is_file():
        return []
    errs = []
    try:
        d = read_strict_json(p)
    except Exception as e:
        return [f"vo-density.json: {e}"]
    src = d.get("source_chars") or 0
    rem = d.get("remake_chars") or 0
    source = film / "qa/source.json"
    script = film / "qa/VO-REMAKE.md"
    if source.is_file() and source.stat().st_size and script.is_file() and script.stat().st_size:
        try:
            spec = read_strict_json(source)
            rows = read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"] if beats.script_film(film) else []
            if rows:
                base = beats.saved_film_plan_base(film, rows)
                actual_src = sum(len(speech_chars(row["beat"]["source_line"])) for row in base["shots"])
            else:
                actual_src = len(_source_transcript(film / (spec.get("asr_path") or "qa/source-asr.json")))
            text = script.read_text()
            if any("visible_outcome_repair" in row for row in rows):
                if remake_text is None:
                    remake_text = text
                text = _visible_outcome_original_script(film, rows, text)
            actual_rem = len(speech_chars(compile_remake_text(text)))
            expected = actual_rem / actual_src if actual_src else 0
            ratio = d.get("ratio")
            if src != actual_src or rem != actual_rem or type(ratio) not in (int, float) or abs(ratio - expected) > 0.005:
                errs.append(f"vo-density.json: expected source_chars={actual_src}, remake_chars={actual_rem}, ratio={expected:.4f}")
        except (OSError, ValueError, TypeError) as exc:
            return [f"vo-density.json: {exc}"]
    if remake_text is not None:
        # Keep the approved density evidence bound to the original VO and apply the same limit to the live VO.
        actual = len(speech_chars(compile_remake_text(remake_text)))
        errs.extend(vo_density_errors({**d, "remake_chars": actual, "ratio": actual / src if src else 0}))
    return errs + vo_density_errors(d)


def _visible_outcome_original_script(film: Path, rows: list[dict], text: str) -> str:
    try:
        from .automation import _replace_visible_outcome_line, visible_outcome_prior_rows
    except ImportError:
        from automation import _replace_visible_outcome_line, visible_outcome_prior_rows
    for row, prior in zip(rows, visible_outcome_prior_rows(film, rows)):
        if row is not prior:
            text = _replace_visible_outcome_line(text, row["id"], row["spoken"], prior["spoken"])
    return text


def displayed_density_ratio(ratio: float) -> float:
    """Ratio as printed in vo-density errors. 0.7996 displays as 0.80 and must pass the floor."""
    return float(f"{float(ratio):.2f}")


# Nominal remake/source floor. When speech_budget physics cannot hold 0.80 of
# source chars, vo_density_errors lowers the gate (see budget_cap_chars).
VO_DENSITY_FLOOR = 0.80
# Remakes below this stay hard-fail even with facts_exhausted / budget relief.
VO_DENSITY_HARD_FLOOR = 0.55
# When budget_cap/source < 0.80, effective floor = min(0.80, budget_ratio * this).
# 0.85 leaves a usable corridor under the physical speech_budget cap (e.g. 0.70 → 0.595).
VO_DENSITY_BUDGET_RELIEF = 0.85


def effective_vo_density_floor(d: dict) -> tuple[float, bool]:
    """Return (floor, budget_constrained) for remake/source density checks."""
    src = d.get("source_chars") or 0
    budget_cap = d.get("budget_cap_chars")
    if (type(src) in (int, float) and src > 0
            and type(budget_cap) in (int, float) and budget_cap >= 0):
        budget_ratio = float(budget_cap) / float(src)
        if budget_ratio < VO_DENSITY_FLOOR:
            floor = min(VO_DENSITY_FLOOR, budget_ratio * VO_DENSITY_BUDGET_RELIEF)
            return max(VO_DENSITY_HARD_FLOOR, floor), True
    return VO_DENSITY_FLOOR, bool(d.get("budget_constrained"))


def vo_density_errors(d: dict) -> list[str]:
    src, rem = d.get("source_chars") or 0, d.get("remake_chars") or 0
    if type(src) not in (int, float) or type(rem) not in (int, float):
        return ["vo-density.json: character counts must be numeric"]
    if src <= 0:
        return []
    errs = []
    ratio = rem / src
    if d.get("ratio") is None:
        errs.append("vo-density.json: missing ratio")
    # Compare the displayed two-decimal ratio. A value that prints as 0.80
    # (for example 0.7996) is on the floor, not under it.
    shown = displayed_density_ratio(ratio)
    floor, budget_constrained = effective_vo_density_floor(d)
    floor_shown = displayed_density_ratio(floor)
    if shown < VO_DENSITY_HARD_FLOOR:
        errs.append(
            f"vo-density: remake/source={shown:.2f} < {VO_DENSITY_HARD_FLOOR:.2f} hard floor "
            "(collapse into short lines forbidden)"
        )
    elif d.get("facts_exhausted") is not True and shown < floor_shown:
        if budget_constrained:
            budget_ratio = float(d.get("budget_cap_chars") or 0) / float(src)
            errs.append(
                f"vo-density: remake/source={shown:.2f} < {floor_shown:.2f} "
                f"(budget_constrained; budget_cap/source={displayed_density_ratio(budget_ratio):.2f}) "
                "and facts_exhausted!=true"
            )
        else:
            errs.append(
                f"vo-density: remake/source={shown:.2f} < {floor_shown:.2f} and facts_exhausted!=true "
                "(collapse into short lines forbidden)"
            )
    if d.get("looped_claims"):
        errs.append("vo-density: looped_claims=true forbidden")
    return errs


def validate_size_lock(film: Path, shots: list) -> list[str]:
    """Film-level product scale: user_spec wins; else first_frame (S01) is canon."""
    p = film / "qa/SIZE-LOCK.json"
    if not p.is_file():
        return ["qa/SIZE-LOCK.json required (film-level product scale canon)"]
    try:
        data = json.loads(p.read_text())
    except Exception as e:
        return [f"SIZE-LOCK.json: {e}"]
    try:
        from .size_lock import validate_size_lock_data
    except ImportError:
        from size_lock import validate_size_lock_data
    return validate_size_lock_data(data, film, shots, require_still_hash=True)


def validate_stills(film: Path) -> list[str]:
    errs = []
    plan = film / "qa/REBEAT-PLAN.json"
    if not plan.is_file():
        return ["qa/REBEAT-PLAN.json required before stills"]
    shots = json.loads(plan.read_text()).get("shots") or []

    try:
        from .still_qa import (
            check_still_geometry,
            validate_product_lock_data,
            validate_still_sheet,
        )
        from .vlm_review import VLM_STILL_LOCK_NAME, validate_vlm_still_review_data
    except ImportError:
        from still_qa import (
            check_still_geometry,
            validate_product_lock_data,
            validate_still_sheet,
        )
        from vlm_review import VLM_STILL_LOCK_NAME, validate_vlm_still_review_data

    for s in shots:
        sid = s["id"]
        still = film / "first-frames" / "h3" / f"{sid}-first.jpg"
        if not still.is_file():
            alt = film / "first-frames" / f"{sid}.jpg"
            if not alt.is_file():
                errs.append(f"missing still {sid}")
            else:
                errs.append(f"missing h3 still first-frames/h3/{sid}-first.jpg")
            continue
        errs.extend(check_still_geometry(still)[2])
        if (s.get("generation_mode") or {}).get("mode") == "first_frame":
            errs.extend(check_still_geometry(still.with_name(f"{sid}-end.jpg"))[2])

    errs.extend(validate_still_sheet(film, shots))

    prod_p = film / "qa/STILL-PRODUCT-LOCK.json"
    if not prod_p.is_file():
        errs.append("qa/STILL-PRODUCT-LOCK.json required (run: product-review)")
    else:
        try:
            errs.extend(validate_product_lock_data(json.loads(prod_p.read_text()), film, shots))
        except Exception as e:
            errs.append(f"STILL-PRODUCT-LOCK.json: {e}")

    vlm_p = film / VLM_STILL_LOCK_NAME
    if not vlm_p.is_file():
        errs.append(f"{VLM_STILL_LOCK_NAME} required (run: vlm-review-still)")
    else:
        try:
            errs.extend(validate_vlm_still_review_data(json.loads(vlm_p.read_text()), film, shots))
        except Exception as e:
            errs.append(f"VLM-STILL-REVIEW.json: {e}")

    errs.extend(validate_size_lock(film, shots))
    errs.extend(validate_person_lock(film, shots))
    return errs


def validate_person_lock(film: Path, shots: list) -> list[str]:
    """Same presenter across shots — match source continuity degree."""
    p = film / "qa/PERSON-LOCK.json"
    if not p.is_file():
        return [
            "qa/PERSON-LOCK.json required (same person/outfit across shots; "
            "canon usually S01 still + presenter-place.md)"
        ]
    try:
        data = json.loads(p.read_text())
    except Exception as e:
        return [f"PERSON-LOCK.json: {e}"]
    try:
        from .person_lock import validate_person_lock_data
    except ImportError:
        from person_lock import validate_person_lock_data
    return validate_person_lock_data(data, film, shots)


def validate_assemble(film: Path) -> list[str]:
    try:
        from .assemble_tools import validate_assemble_data
    except ImportError:
        from assemble_tools import validate_assemble_data
    return validate_assemble_data(film)


def validate_h3(film: Path) -> list[str]:
    try:
        from .h3_submit import accepted_shot_errors
        from .automation import visible_outcome_prior_rows
    except ImportError:
        from h3_submit import accepted_shot_errors
        from automation import visible_outcome_prior_rows
    try:
        shots = read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"]
        visible_outcome_prior_rows(film, shots)
        return [error for row in shots for error in accepted_shot_errors(film, row)]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [str(exc)]


def refresh_locks(data: dict) -> None:
    stages = data["stages"]
    def passed(s: str) -> bool:
        return stages.get(s, {}).get("status") == "pass"

    data["locks"]["h3_submit"] = (
        passed("1_read_source")
        and passed("2_vo_adapt")
        and passed("3_beat_plan")
        and passed("4_stills")
    )
    data["locks"]["assemble"] = passed("5_h3")
    # Open only with user allow + assemble pass; stage 7 pass means superres already done.
    data["locks"]["superres"] = passed("6_assemble") and bool(
        data["locks"].get("superres_user_allow")
    )


def cmd_init(args: argparse.Namespace) -> int:
    batch = Path(args.batch) if args.batch else Path(__file__).resolve().parent.parent
    films = [Path(args.film)] if args.film else discover_films(batch)
    for film in films:
        if not film.is_dir():
            print("skip missing", film)
            continue
        p = film_pipeline(film)
        if p.exists() and not args.force:
            print("exists", p)
            continue
        data = blank_state(film.name)
        data["closeness"] = beats.check_closeness(getattr(args, "closeness", None))
        # If REBEAT already written, note it but do not auto-pass
        if (film / "qa/REBEAT-PLAN.json").is_file():
            data["stages"]["3_beat_plan"]["note"] = "REBEAT-PLAN.json present — run advance after source/vo pass"
        save(film, data)
        print("init", film.name)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    film = Path(args.film)
    data = load(film)
    refresh_locks(data)
    print(f"film: {data['film']}")
    print(f"current: {data['current']} — {STAGE_TITLE.get(data['current'], '')}")
    print(f"void.sparse7: {data.get('void', {}).get('sparse7_template')}")
    print("stages:")
    for s in STAGE_ORDER:
        st = data["stages"][s]
        mark = {"pass": "PASS", "fail": "FAIL", "pending": "....", "running": "RUN "}.get(st["status"], st["status"])
        print(f"  [{mark}] {s}  {STAGE_TITLE[s]}" + (f"  — {st['note']}" if st.get("note") else ""))
    print("locks:", json.dumps(data["locks"], ensure_ascii=False))
    ok, missing = artifacts_present(film, data["current"])
    if missing:
        print("current stage missing:", ", ".join(missing))
    else:
        print("current stage artifacts: OK")
    return 0


def _generated_evidence(film: Path, stage: str) -> dict:
    try:
        from . import review_policy
        from .automation import (visible_outcome_prior_rows, PERSON_FLAGS, PRODUCT_FLAGS, VO_ATTEMPTS, VO_REVIEW_SCHEMA, SCRIPT_VO_REVIEW_SCHEMA, _vo_draft,
                                 _still_history_records, still_lock_inputs, vo_requirements, vo_review_rows)
        from .vlm_review import bound_raw_path
    except ImportError:
        import review_policy
        from automation import (visible_outcome_prior_rows, PERSON_FLAGS, PRODUCT_FLAGS, VO_ATTEMPTS, VO_REVIEW_SCHEMA, SCRIPT_VO_REVIEW_SCHEMA, _vo_draft,
                                _still_history_records, still_lock_inputs, vo_requirements, vo_review_rows)
        from vlm_review import bound_raw_path

    snapshot = {}

    def bind(record):
        path = bound_raw_path(film, record)
        snapshot[str(path.relative_to(film))] = record["raw"]["sha256"]

    if stage == "1_read_source":
        path = film / "qa/PRESENTER-PLACE.json"
        if path.is_file():
            bind(read_strict_json(path))
            snapshot[str(path.relative_to(film))] = file_sha256(path)
    elif stage == "2_vo_adapt":
        density = read_strict_json(film / "qa/vo-density.json")
        if "raw" in density:
            attempts = density.get("attempts")
            content_attempts = [item for item in attempts if isinstance(item, dict) and not item.get("format_retry")] \
                if isinstance(attempts, list) else []
            if (not 1 <= len(content_attempts) <= VO_ATTEMPTS + 1
                    or any(not isinstance(item, dict) for item in attempts)
                    or len(attempts) - len(content_attempts) > 2
                    or any(item.get("format_retry") and item.get("content_recovery") for item in attempts)
                    or any(bool(item.get("content_recovery")) != (index == VO_ATTEMPTS)
                           for index, item in enumerate(content_attempts))
                    or any(item.get("status") != "fail" for item in attempts[:-1])
                    or attempts[-1].get("status") != "pass"
                    or attempts[-1].get("format_retry")
                    or attempts[-1].get("adaptation") != {key: density.get(key) for key in ("provider", "raw")}
                    or not isinstance(density.get("review"), dict)
                    or attempts[-1].get("review") != density["review"]):
                raise ValueError("vo-density.json: missing or inconsistent VO attempts; rerun vo-adapt")
            for item in attempts:
                for label in ("adaptation", "review"):
                    if label in item:
                        bind(item[label])
            adaptation = read_strict_json(bound_raw_path(film, density))
            review = read_strict_json(bound_raw_path(film, density["review"]))
            live_rows = read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"]
            rows = [reviewed_vo_row(row) for row in visible_outcome_prior_rows(film, live_rows)]
            adaptation_inputs, review_inputs = adaptation.get("inputs"), review.get("inputs")
            if not isinstance(adaptation_inputs, dict) or not isinstance(review_inputs, dict):
                raise ValueError("vo-density.json: raw VO inputs must be objects; rerun vo-adapt")
            source_rows = adaptation_inputs.get("source_rows")
            script = beats.script_film(film)
            if script:
                base = beats.saved_film_plan_base(film, rows)
                expected_lines = [row["beat"]["source_line"] for row in base["shots"]]
                try:
                    from .script_lint import shot_max_speech_chars, speech_sayable_budget
                except ImportError:
                    from script_lint import shot_max_speech_chars, speech_sayable_budget
                expected_source_rows = [{
                    **row,
                    "asr": line,
                    "source_chars": len(speech_chars(line)),
                    "max_chars": shot_max_speech_chars(row["sec"]),
                    "sayable_sec": speech_sayable_budget(row["sec"]),
                } for row, line in zip(base["shots"], expected_lines)]
                if source_rows != expected_source_rows or adaptation_inputs.get("source_chars") != sum(
                        item["source_chars"] for item in expected_source_rows):
                    raise ValueError("vo-density.json: source rows differ from the beat sheet")
                text, replay = _vo_draft(base, adaptation["response"], expected_lines, load_brief_rules(film),
                                         adaptation_inputs["source_chars"], film=film, check_wardrobe=False)
                live_text = (film / "qa/VO-REMAKE.md").read_text()
                if (text != _visible_outcome_original_script(film, live_rows, live_text)
                        or any(density.get(k) != v for k, v in replay.items())):
                    raise ValueError("vo-density.json: script or timing differs from raw VO evidence")
                if any(any(row.get(k) != v for k, v in expected.items())
                       for row, expected in zip(rows, base["shots"])):
                    raise ValueError("vo-density.json: planned VO differs from reviewed VO")
            if (not isinstance(source_rows, list) or not source_rows or len(source_rows) != len(rows)
                    or any(not isinstance(item, dict) or not isinstance(item.get("asr"), str)
                           or any(item.get(key) != row[key] for key in (("id", "t0", "t1") if script else ("id", "t0", "t1", "sec")))
                           for item, row in zip(source_rows, rows))):
                raise ValueError("vo-density.json: missing or invalid vo-adapt inputs.source_rows; rerun vo-adapt")
            source_lines = [row["asr"] for row in source_rows]
            reviewed = review.get("response")
            if not isinstance(reviewed, dict) or reviewed.keys() != (SCRIPT_VO_REVIEW_SCHEMA if script else VO_REVIEW_SCHEMA)["properties"].keys():
                raise ValueError("vo-density.json: missing or invalid structured vo-review response; rerun vo-adapt")
            adapted = adaptation["response"]
            proposed = adapted["shots"]
            source, _ = source_info(film)
            spec = read_strict_json(film / "qa/source.json")
            asr = film / (spec.get("asr_path") or "qa/source-asr.json")
            rules = load_brief_rules(film)
            if (adaptation_inputs.get("review_kind") != "vo-adapt"
                    or adaptation_inputs.get("source_sha256") != file_sha256(source)
                    or adaptation_inputs["asr_sha256"] != (file_sha256(asr) if asr.is_file() else None)
                    or adaptation_inputs.get("brief") != rules
                    or review_inputs.get("review_kind") != "vo"
                    or review_inputs.get("adaptation_sha256") != density["raw"]["sha256"]
                    or adapted["facts_exhausted"] is not density["facts_exhausted"]
                    or adapted["density_reason"] != density["reason"]
                    or len(rows) != len(proposed)
                    or any(row["id"] != item["id"] or row["spoken"] != item["spoken"].strip()
                           or row.get("role", "") != item["role"]
                           or row["clause_mapping"] != item["clause_mapping"] for row, item in zip(rows, proposed))
                    or rows[0]["hook"] != proposed[0]["hook"]):
                raise ValueError("vo-density.json: stale or unapproved VO review; rerun vo-adapt")
            locked_shot_ids = review_inputs.get("locked_shot_ids", ())
            if "locked_shot_ids" in review_inputs:
                protected = {item["id"]: item for item in adaptation_inputs.get("protected_vo", [])}
                unchanged = {item["id"]: item for item in proposed if item["id"] in protected}
                if protected != unchanged or locked_shot_ids != list(unchanged):
                    raise ValueError("vo-density.json: VO review locked shots differ from protected rows; rerun vo-adapt")
            decision = review_policy.vo_review(reviewed, computed=vo_requirements(rows, rules, source_lines),
                                               locked_shot_ids=locked_shot_ids)
            if (review_inputs.get("brief") != rules or review_inputs.get("rows") != vo_review_rows(rows)
                    or review_inputs.get("source_lines") != source_lines
                    or decision["verdict"] != "PASS"
                    or any(density["review"].get(key) != value for key, value in decision.items())):
                raise ValueError("vo-density.json: VO review differs from raw response or policy; rerun vo-adapt")
            compile_script_contract(film, write=False, check_prompts=False)
        elif (film / "qa/PRODUCT-KIT.json").is_file():
            raise ValueError("vo-density.json: raw VO review required; rerun vo-adapt")
    elif stage == "3_beat_plan":
        plan = read_strict_json(film / "qa/REBEAT-PLAN.json")
        if beats.script_film(film):
            bind(plan["beat_plan_evidence"])
            snapshot[beats.SHEET] = file_sha256(film / beats.SHEET)
        rows = plan["shots"]
        for row in rows:
            for label in ("beat_evidence", "cut_review_evidence"):
                if label in row:
                    bind(row[label])
    elif stage == "4_stills":
        if __package__:
            from .vlm_review import VLM_STILL_LOCK_NAME, _independent_still_generation, historical_canon_hashes
        else:
            from vlm_review import VLM_STILL_LOCK_NAME, _independent_still_generation, historical_canon_hashes

        rows = read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"]
        still_reviews = read_strict_json(film / VLM_STILL_LOCK_NAME)["shots"]
        product, size, person = [read_strict_json(film / f"qa/{name}.json")
                                 for name in ("STILL-PRODUCT-LOCK", "SIZE-LOCK", "PERSON-LOCK")]
        if "presenter_evidence" in person:
            bind(person["presenter_evidence"])
        for row in rows:
            sid = row["id"]
            lock_rows = [lock["shots"][sid] for lock in (product, size, person)]
            evidence = lock_rows[0].get("evidence")
            if not isinstance(evidence, dict) or any(entry.get("evidence") != evidence for entry in lock_rows):
                raise ValueError(f"{sid}: matching raw still-lock review required; run product-review")
            bind(evidence)
            raw = read_strict_json(bound_raw_path(film, evidence))
            legacy = review_policy.legacy_visual_review(raw["inputs"])
            review = still_reviews.get(sid, {})
            generation = review.get("historical_canon_generation")
            canon = None
            if generation is not None:
                if not _independent_still_generation(film, sid, review, generation):
                    raise ValueError(f"{sid}: archived still review depended on the prior canon")
                bind(generation)
                canon = historical_canon_hashes(raw["inputs"]["refs_sha256"])
            inputs, _, _, _, _ = still_lock_inputs(
                film, row, legacy=legacy, legacy_scale=review_policy.uses_legacy_scale(raw["inputs"]),
                historical_canon=canon)
            response = raw["response"]
            decision = review_policy.still_review(response, inputs, legacy=legacy)
            mode = response["scale"]["mode"]
            if (not Path(evidence["raw"]["path"]).stem.endswith("-still-locks")
                    or any(raw["inputs"].get(key) != value for key, value in inputs.items())
                    or decision["verdict"] != "PASS"
                    or any(evidence.get(key) != value for key, value in decision.items())
                    or any(lock_rows[0].get(flag) is not response[flag] for flag in PRODUCT_FLAGS)
                    or any(lock_rows[2].get(flag) is not response[flag] for flag in PERSON_FLAGS)
                    or lock_rows[1].get("review_measurement") != "numeric"
                    or lock_rows[1].get("mode") != {"held": "handheld", "desk": "other"}.get(mode, mode)):
                raise ValueError(f"{sid}: still locks differ from raw response or policy; rerun product-review")
        path = film / "qa/MAKE-STILLS.json"
        if path.is_file():
            latest, _ = _still_history_records(read_strict_json(path)["history"])
            rows = read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"]
            for row in rows:
                kinds = ("first", "end") if (row.get("generation_mode") or {}).get("mode") == "first_frame" else ("first",)
                for kind in kinds:
                    sid = row["id"]
                    item = latest[sid, kind]
                    evidence = item["generation"]
                    if (item["status"] != "pass"
                            or file_sha256(film / "first-frames/h3" / f"{sid}-{kind}.jpg") != evidence["still_sha256"]):
                        raise ValueError(f"{sid} {kind}: generated still evidence changed")
                    bind(evidence)
            snapshot[str(path.relative_to(film))] = file_sha256(path)
    return snapshot


def _validate_stage(film: Path, stage: str, *, record: bool = False, state: dict | None = None) -> list[str]:
    try:
        errors = artifacts_present(film, stage)[1]
        if errors:
            return errors
        snapshot = {rel: file_sha256(film / rel) for rel in _required(film, stage) if rel != "qa/REBEAT-PLAN.json"}
        if stage == "1_read_source":
            snapshot.update(_source_inputs(film))
        elif stage == "3_beat_plan":
            snapshot["qa/REBEAT-PLAN.json"] = beat_plan_sha256(film / "qa/REBEAT-PLAN.json")
            current = compile_script_contract(film, write=record)
            if not record:
                locked = read_strict_json(film / "qa/SCRIPT-LOCK.json")
                if locked["shots"] != current["shots"] or locked["inputs"] != current["inputs"]:
                    return ["SCRIPT-LOCK.json stale; re-pass 3_beat_plan"]
            snapshot["qa/SCRIPT-LOCK.json"] = file_sha256(film / "qa/SCRIPT-LOCK.json")
        elif stage == "4_stills":
            config = film / MOTION_CONFIG_NAME
            if config.is_file():
                snapshot[MOTION_CONFIG_NAME] = file_sha256(config)
        elif stage == "5_h3":
            snapshot["qa/H3-MEANING.json"] = file_sha256(film / "qa/H3-MEANING.json")
            adaptations = adaptation_report(read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"])
            if record and state is not None:
                state["action_adaptations"] = adaptations
            elif (state or {}).get("action_adaptations") != adaptations:
                return ["action adaptation evidence changed; re-pass 5_h3"]
        elif stage == "6_assemble":
            try:
                from .assemble_tools import validate_assemble_data
            except ImportError:
                from assemble_tools import validate_assemble_data
            errors = validate_assemble_data(film, strict=True)
            if errors:
                return errors
        snapshot.update(_generated_evidence(film, stage))
        if record and state is not None:
            state["inputs"] = snapshot
        elif not record and (state or {}).get("inputs") != snapshot:
            return [f"stage evidence changed or not locked; re-pass {stage}"]
        return []
    except (TypeError, KeyError, AttributeError) as exc:
        if stage == "2_vo_adapt":
            return [f"vo-density.json: malformed VO evidence ({exc}); rerun vo-adapt"]
        return [str(exc)]
    except (OSError, ValueError) as exc:
        return [str(exc)]


def cmd_require(args: argparse.Namespace) -> int:
    film = Path(args.film).resolve()
    action = args.action
    if action not in ACTION_REQUIRES:
        return 3
    data = load(film)
    need = ACTION_REQUIRES[action]
    for stage in STAGE_ORDER[:STAGE_ORDER.index(need) + 1]:
        errors = ([f"{stage} is not pass"] if data["stages"][stage]["status"] != "pass"
                  else _validate_stage(film, stage, state=data["stages"][stage]))
        if errors:
            print(f"GATE FAIL: {stage}: " + "; ".join(errors), file=sys.stderr)
            return 2
    if action == "superres":
        try:
            allowed = read_strict_json(film / "qa/superres-allow.json")
            if allowed.get("allow") is not True or allowed.get("by") not in ("user", "autorun"):
                raise ValueError("superres requires permission from user or autorun")
        except ValueError as exc:
            print(f"GATE FAIL: {exc}", file=sys.stderr)
            return 2
    shot = getattr(args, "shot", None)
    if shot and action != "h3_submit":
        ids = {row["id"] for row in read_strict_json(film / "qa/REBEAT-PLAN.json")["shots"]}
        if shot not in ids:
            print(f"GATE FAIL: {shot} not in REBEAT-PLAN", file=sys.stderr)
            return 2
    if action == "h3_submit" and shot:
        try:
            from .h3_submit import accepted_shot_errors
            from .reference_clip import shot_row
            from .voice_lock import voice_requirements
        except ImportError:
            from h3_submit import accepted_shot_errors
            from reference_clip import shot_row
            from voice_lock import voice_requirements
        try:
            role, bootstrap, bank = voice_requirements(film, shot)
            if role and bootstrap != shot:
                if bank is None or accepted_shot_errors(film, shot_row(film, bootstrap)):
                    raise ValueError(f"{bootstrap}: accept {role} bootstrap shot before submitting {shot}")
        except (OSError, ValueError, TypeError) as exc:
            print(f"GATE FAIL: {exc}", file=sys.stderr)
            return 2
    print(json.dumps({"ok": True, "action": action, "film": film.name}, ensure_ascii=False))
    return 0


def _reset_stages(data: dict, stages: list[str], changed: str) -> None:
    for stage in stages:
        if data["stages"][stage]["status"] != "pending" or "inputs" in data["stages"][stage]:
            data["stages"][stage] = {"status": "pending", "note": f"revalidate after {changed} changed", "updated": now()}


def cmd_set(args: argparse.Namespace) -> int:
    film = Path(args.film).resolve()
    stage = args.stage
    status = args.status
    if stage not in STAGE_ORDER:
        print("bad stage", file=sys.stderr)
        return 3
    if status not in {"pending", "running", "pass", "fail"}:
        print("bad status", file=sys.stderr)
        return 3
    data = load(film)
    evidence = {}
    old_evidence = data["stages"][stage].get("inputs")
    if status == "pass":
        for prior in STAGE_ORDER[:STAGE_ORDER.index(stage) + 1]:
            if prior != stage and data["stages"][prior]["status"] != "pass":
                print(f"cannot PASS {stage}; prior {prior} not pass", file=sys.stderr)
                return 2
            missing = _validate_stage(film, prior, record=prior == stage,
                                      state=evidence if prior == stage else data["stages"][prior])
            if missing:
                print(f"cannot PASS {stage}; {prior}: " + "; ".join(missing), file=sys.stderr)
                return 2
    data["stages"][stage] = {
        "status": status,
        "note": args.note or data["stages"][stage].get("note", ""),
        "updated": now(),
        **evidence,
    }
    # bump current
    if status == "pass":
        if stage == "4_stills":
            data.pop("visible_outcome_still_shot", None)
        idx = STAGE_ORDER.index(stage)
        if old_evidence != evidence.get("inputs"):
            _reset_stages(data, STAGE_ORDER[idx + 1:], stage)
        if idx + 1 < len(STAGE_ORDER):
            data["current"] = STAGE_ORDER[idx + 1]
        else:
            data["current"] = stage
    elif status == "running":
        data["current"] = stage
    refresh_locks(data)
    save(film, data)
    print(json.dumps({"ok": True, "stage": stage, "status": status, "current": data["current"]}, ensure_ascii=False))
    return 0


def cmd_advance(args: argparse.Namespace) -> int:
    film = Path(args.film)
    data = load(film)
    stage = data["current"]
    args.stage = stage
    args.status = "pass"
    args.note = args.note or "advance"
    return cmd_set(args)


def cmd_gate_check(args: argparse.Namespace) -> int:
    film = Path(args.film)
    stage = args.stage
    ok, missing = artifacts_present(film, stage)
    print(json.dumps({"stage": stage, "ok": ok, "missing": missing}, ensure_ascii=False))
    return 0 if ok else 2


def cmd_void_sparse7(args: argparse.Namespace) -> int:
    film = Path(args.film)
    data = load(film)
    data["void"] = {
        "sparse7_template": True,
        "note": args.note or "Old 7-shot sparse VO/cut plan void — must rebeat via pipeline",
        "at": now(),
    }
    # Reset pipeline stages so nothing is falsely pass
    for s in STAGE_ORDER:
        data["stages"][s] = {"status": "pending", "note": "reset after void-sparse7", "updated": now()}
    data["current"] = STAGE_ORDER[0]
    data["locks"]["superres_user_allow"] = False
    refresh_locks(data)
    save(film, data)
    # stamp a marker file
    marker = film / "qa/VOID-SPARSE7.md"
    marker.write_text(
        f"# VOID sparse7\n\n{data['void']['note']}\n\nat: {data['void']['at']}\n"
        "Do not submit H3 from old 7-shot prompts. Follow REBEAT-PLAN + pipeline stages.\n"
    )
    print("voided", film.name)
    return 0


def cmd_allow_superres(args: argparse.Namespace) -> int:
    film = Path(args.film)
    data = load(film)
    data["locks"]["superres_user_allow"] = True
    allow = film / "qa/superres-allow.json"
    allow.write_text(json.dumps({"allow": True, "by": "user", "at": now()}, ensure_ascii=False, indent=2) + "\n")
    refresh_locks(data)
    save(film, data)
    print("superres allowed for", film.name)
    return 0


def cmd_extract_voice(args: argparse.Namespace) -> int:
    try:
        from .voice_lock import ensure_voice_lock, first_shot_id, shot_roles
        from .asr_verify import validate_meaning_lock_data
    except ImportError:
        from voice_lock import ensure_voice_lock, first_shot_id, shot_roles
        from asr_verify import validate_meaning_lock_data

    film = Path(args.film)
    role = getattr(args, "role", None)
    shot = getattr(args, "shot", None) or (next((sid for sid, value in shot_roles(film).items() if value == role), None) if role else first_shot_id(film))
    if shot not in shot_roles(film):
        raise ValueError("role/shot is not in the plan")
    task = read_strict_json(film / "tasks" / f"{shot}.task.json")
    if (task.get("acceptance") != "PASS" or task.get("state") != "DOWNLOADED"
            or task.get("sha256") != file_sha256(film / "shots" / f"{shot}.mp4")
            or validate_meaning_lock_data(film, [shot])):
        raise ValueError(f"{shot}: complete accept-shot before extracting a voice bank")
    meta = ensure_voice_lock(film, force=bool(args.force), role=role, shot=shot)
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False))
    return 0


def cmd_inspect_stills(args: argparse.Namespace) -> int:
    """Check still geometry/aspect ratios and build qa/still-contact-sheet.jpg."""
    try:
        from .still_qa import inspect_film_stills
    except ImportError:
        from still_qa import inspect_film_stills

    res = inspect_film_stills(Path(args.film))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


def cmd_still_locks(args: argparse.Namespace) -> int:
    try:
        from .automation import StageFailure, _init_person, _write_still_reviews, run_lock
        from .reference_clip import shot_row
    except ImportError:
        from automation import StageFailure, _init_person, _write_still_reviews, run_lock
        from reference_clip import shot_row
    film = Path(args.film).resolve()
    with run_lock(film / "qa/.autorun.lock"):
        if not (film / "qa/PERSON-LOCK.json").is_file():
            _init_person(film, args.provider)
        try:
            result = _write_still_reviews(film, shot_row(film, args.shot), args.provider)
        except StageFailure as exc:
            result = {"verdict": "FAIL", "reason": str(exc), **(exc.evidence or {})}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "PASS" else 2


def _shot_ids_for_film(film: Path, shot_arg: str | None) -> list[str]:
    if shot_arg:
        return [shot_arg]
    plan = film / "qa" / "REBEAT-PLAN.json"
    if plan.is_file():
        return [s["id"] for s in (json.loads(plan.read_text()).get("shots") or [])]
    return sorted(p.stem.replace("-first", "") for p in (film / "first-frames" / "h3").glob("S*-first.jpg"))


def cmd_vlm_review_still(args: argparse.Namespace) -> int:
    """Run independent VLM review on pre-H3 first-frame still(s)."""
    try:
        from .vlm_review import review_still_with_vlm
    except ImportError:
        from vlm_review import review_still_with_vlm

    film = Path(args.film)
    sids = _shot_ids_for_film(film, args.shot)
    out = {}
    all_pass = True
    for sid in sids:
        entry = review_still_with_vlm(film, sid, provider=args.provider)
        out[sid] = entry
        if entry["verdict"] != "PASS" or entry.get("end_required") or entry.get("end", {}).get("verdict", "PASS") != "PASS":
            all_pass = False
    print(json.dumps({"ok": all_pass, "film": film.name, "shots": out}, ensure_ascii=False, indent=2))
    return 0 if all_pass else 2


def cmd_vlm_review_video(args: argparse.Namespace) -> int:
    """Run independent VLM review on post-H3 source-aligned video contact sheets."""
    try:
        from .vlm_review import review_video_with_vlm
    except ImportError:
        from vlm_review import review_video_with_vlm

    film = Path(args.film)
    sids = _shot_ids_for_film(film, args.shot)
    out = {}
    all_pass = True
    for sid in sids:
        entry = review_video_with_vlm(film, sid, provider=args.provider)
        out[sid] = entry
        if entry["status"] != "PASS":
            all_pass = False
    print(json.dumps({"ok": all_pass, "film": film.name, "shots": out}, ensure_ascii=False, indent=2))
    return 0 if all_pass else 2


def cmd_propose_adaptations(args: argparse.Namespace) -> int:
    film = Path(args.film).resolve()
    try:
        result = propose_adaptations(film, shots=args.shot, provider=args.provider)
        if result["changed"] and film_pipeline(film).is_file():
            data = load(film)
            stage = "3_beat_plan"
            _reset_stages(data, STAGE_ORDER[STAGE_ORDER.index(stage):], stage)
            data["current"] = next(s for s in STAGE_ORDER if data["stages"][s]["status"] != "pass")
            refresh_locks(data)
            save(film, data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, **result}, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect_shots(args: argparse.Namespace) -> int:
    """Extract 4-frame contact sheets and scan audio glitches for H3 shots."""
    try:
        from .video_qa import inspect_film_shots
    except ImportError:
        from video_qa import inspect_film_shots

    film = Path(args.film)
    results = inspect_film_shots(film, shot_id=args.shot)
    print(json.dumps({"ok": True, "film": film.name, "shots": results}, ensure_ascii=False, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    try:
        from .h3_submit import configure_h3_mode, generate
        from . import runtime_opts
    except ImportError:
        from h3_submit import configure_h3_mode, generate  # type: ignore
        import runtime_opts  # type: ignore
    profile = runtime_opts.apply_h3_mode_profile(
        getattr(args, "h3_mode", None),
        h3_concurrency_cli=getattr(args, "h3_concurrency", None),
    )
    configure_h3_mode(profile["h3_mode"], h3_endpoints=getattr(args, "h3_endpoints", None))
    film = Path(args.film).resolve()
    result = generate(
        film, shots=args.shot, base_seed=args.seed, provider=args.provider,
        concurrency=profile["h3_concurrency"],
    )
    print(json.dumps(result, ensure_ascii=False))
    if not result["ok"]:
        return 2
    if result["complete"]:
        return cmd_set(argparse.Namespace(film=film, stage="5_h3", status="pass", note=""))
    return 0


def cmd_recheck_candidates(args: argparse.Namespace) -> int:
    try:
        from .h3_submit import recheck_candidates
    except ImportError:
        from h3_submit import recheck_candidates
    film = Path(args.film).resolve()
    options = {"candidate": args.candidate} if getattr(args, "candidate", None) else {}
    result = recheck_candidates(film, shots=args.shot, provider=args.provider, **options)
    print(json.dumps(result, ensure_ascii=False))
    status = 0
    if result["complete"]:
        status = cmd_set(argparse.Namespace(film=film, stage="5_h3", status="pass", note=""))
    return status if result["ok"] else 2


def cmd_audit_batch(args: argparse.Namespace) -> int:
    batch = Path(args.batch) if args.batch else Path(__file__).resolve().parent.parent
    rows = []
    for film in discover_films(batch):
        p = film_pipeline(film)
        if not p.is_file():
            rows.append((film.name, "NO_PIPELINE", "-", "-"))
            continue
        data = load(film)
        cur = data["current"]
        st = data["stages"][cur]["status"]
        rows.append((film.name, cur, st, "void7" if data.get("void", {}).get("sparse7_template") else ""))
    print(f"{'film':28} {'current':16} {'status':8} flag")
    for r in rows:
        print(f"{r[0]:28} {r[1]:16} {r[2]:8} {r[3]}")
    return 0



def cmd_review_calibrate(args: argparse.Namespace) -> int:
    try:
        from .review_policy import calibrate
    except ImportError:
        from review_policy import calibrate
    report = calibrate(Path(args.labels))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["scored"] == report["labeled"] else 2


def cmd_calibration_pack(args: argparse.Namespace) -> int:
    try:
        from .calibration import build_pack
    except ImportError:
        from calibration import build_pack

    result = build_pack(Path(args.batch).resolve(), Path(args.out).resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_night_batch(args: argparse.Namespace) -> int:
    try:
        from .night_batch import batch_autorun
    except ImportError:
        from night_batch import batch_autorun
    films = [Path(p) for p in args.films]
    if args.parent:
        films.extend(Path(p) for p in args.parent)
    endpoints = getattr(args, "h3_endpoints", None)
    resume = getattr(args, "batch_resume", None)
    if resume is None:
        resume = getattr(args, "resume_batch", None)
    retry_failed = bool(getattr(args, "retry_failed", False))
    if retry_failed and not resume:
        raise SystemExit("night_batch: --retry-failed requires --resume PATH")
    if not resume and not films and not args.parent:
        raise SystemExit("night_batch: provide film paths / --parent, or --resume PATH")
    result = batch_autorun(
        films,
        product_kit=Path(args.product_kit) if args.product_kit else None,
        provider=args.provider,
        seed=args.seed,
        assemble=args.assemble,
        through_stage=args.through_stage,
        closeness=args.closeness,
        allow_action_swap=args.allow_action_swap,
        presenter_template=Path(args.presenter_template) if args.presenter_template else None,
        master_voice_bank=Path(args.master_voice_bank) if args.master_voice_bank else None,
        export_dir=Path(args.export_dir) if args.export_dir else None,
        report_dir=Path(args.report_dir) if args.report_dir else None,
        enable_tts_fallback=bool(getattr(args, "enable_tts_fallback", False)),
        require_tts=bool(getattr(args, "require_tts", False)),
        on_stage_cmd=getattr(args, "on_stage_cmd", None),
        stills_concurrency=getattr(args, "stills_concurrency", None),
        h3_concurrency=getattr(args, "h3_concurrency", None),
        overlap_stages=bool(getattr(args, "overlap_stages", True)),
        h3_endpoints=endpoints,
        h3_mode=getattr(args, "h3_mode", None),
        h3_batch_slots=getattr(args, "h3_batch_slots", None),
        resume=Path(resume) if resume else None,
        retry_failed=retry_failed,
    )
    print(json.dumps({"passed": result["passed"], "failed": result["failed"],
                      "skipped": result.get("skipped", 0),
                      "total": result["total"], "elapsed_sec": result["elapsed_sec"]},
                     ensure_ascii=False))
    return 0 if result["failed"] == 0 else 2


def cmd_automation(args: argparse.Namespace) -> int:
    try:
        from . import automation
        from .product_kit import install_product_kit, load_product_kit
        from .smoke import continue_smoke, run_smoke
    except ImportError:
        import automation
        from product_kit import install_product_kit, load_product_kit
        from smoke import continue_smoke, run_smoke

    if args.cmd == "smoke":
        if args.stages == "5":
            round_option = {"h3_round": args.round} if args.round != 1 else {}
            result = continue_smoke(Path(args.out), shots=args.shots, **round_option)
            ok = not result["pending"] and result["passed"] == result["requested"]
        else:
            if not (args.pool and args.product_kit and args.shots):
                raise ValueError("Smoke requires --pool, --product-kit and --shots")
            options = {"stages": args.stages} if args.stages != "1-5" else {}
            if args.jobs != 1:
                options["jobs"] = args.jobs
            if args.pool_limit is not None:
                options["pool_limit"] = args.pool_limit
            result = run_smoke(Path(args.pool), Path(args.product_kit), Path(args.out), shots=args.shots, seed=args.seed,
                               provider=args.provider, h3_size=args.h3_size, avoid_batches=tuple(map(Path, args.avoid)),
                               **options)
            ok = result["passed"] == args.shots
    else:
        film = Path(args.film).resolve()
        kit = Path(args.product_kit) if getattr(args, "product_kit", None) else None
        if args.cmd == "autorun":
            try:
                from .h3_submit import configure_h3_mode
                from . import runtime_opts
            except ImportError:
                from h3_submit import configure_h3_mode  # type: ignore
                import runtime_opts  # type: ignore
            profile = runtime_opts.apply_h3_mode_profile(
                getattr(args, "h3_mode", None),
                h3_concurrency_cli=getattr(args, "h3_concurrency", None),
            )
            configure_h3_mode(
                profile["h3_mode"],
                h3_endpoints=getattr(args, "h3_endpoints", None),
            )
            result = automation.autorun(
                film, source=Path(args.source) if args.source else None, product_kit=kit,
                provider=args.provider, seed=args.seed, assemble=args.assemble,
                closeness=args.closeness, through_stage=args.through_stage,
                allow_action_swap=getattr(args, "allow_action_swap", False),
                presenter_template=Path(args.presenter_template) if getattr(args, "presenter_template", None) else None,
                master_voice_bank=Path(args.master_voice_bank) if getattr(args, "master_voice_bank", None) else None,
                export_dir=Path(args.export_dir) if getattr(args, "export_dir", None) else None,
                enable_tts_fallback=bool(getattr(args, "enable_tts_fallback", False)),
                require_tts=bool(getattr(args, "require_tts", False)),
                on_stage_cmd=getattr(args, "on_stage_cmd", None),
                stills_concurrency=getattr(args, "stills_concurrency", None),
                h3_concurrency=profile["h3_concurrency"],
            )
            ok = result["verdict"] in {"PASS", "RUNNING"}
        else:
            with automation.run_lock(film / "qa/.autorun.lock"):
                if kit:
                    install_product_kit(film, load_product_kit(kit))
                if args.cmd == "make-stills":
                    if cmd_require(argparse.Namespace(film=film, action="stills", shot=None)):
                        return 2
                    result = automation.make_stills(
                        film, provider=args.provider,
                        attempts=automation.STILL_ATTEMPTS if args.attempts is None else args.attempts,
                        concurrency=getattr(args, "stills_concurrency", None),
                    )
                else:
                    if args.cmd != "beat-sheet" and not beats.script_film(film):
                        raise ValueError("Prepare the source and run beat-sheet for a new script replication film")
                    command = {"beat-sheet": beats.build, "vo-adapt": automation.vo_adapt,
                               "beat-plan": automation.beat_plan}[args.cmd]
                    result = command(film, provider=args.provider)
                ok = True
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 2


def cmd_source_prepare(args: argparse.Namespace) -> int:
    """Prepare stage-1 source artifacts (probe, BGM stem split, cuts, ASR, overview)."""
    try:
        from .hypit_bridge import prepare_source, prepare_source_excerpt
    except ImportError:
        from hypit_bridge import prepare_source, prepare_source_excerpt

    film, source = Path(args.film), Path(args.source)
    if args.first_seconds is not None:
        source = prepare_source_excerpt(film, source, args.first_seconds)
    res = prepare_source(
        film, source,
        language=args.language,
        threshold=float(args.threshold),
        use_hypit=bool(args.use_hypit),
        transcribe=bool(args.transcribe),
        extract_bgm=bool(args.extract_bgm),
        bgm_engine=args.bgm_engine,
        vlm_provider=args.provider,
        project_asr=bool(args.transcribe),
        script=True,
    )
    if getattr(args, "describe_presenter", False):
        beats.build(Path(args.film), provider=args.provider)
    print(json.dumps({"ok": True, **res}, ensure_ascii=False, indent=2))
    return 0


def cmd_extract_bgm(args: argparse.Namespace) -> int:
    """Separate source vocals (qa/source-vocals.wav) and usable BGM (qa/bgm.wav)."""
    try:
        from .audio_stem import extract_source_stems
    except ImportError:
        from audio_stem import extract_source_stems

    try:
        res = extract_source_stems(
            Path(args.film),
            Path(args.source),
            engine=args.engine,
            model=args.model,
            force=bool(args.force),
        )
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, **res}, ensure_ascii=False, indent=2))
    return 0


def cmd_lint_prompts(args: argparse.Namespace) -> int:
    """Lint H3 prompts for spoken duration fit, complete clauses, tags, and brief claims."""
    try:
        from .script_lint import lint_film_prompts
    except ImportError:
        from script_lint import lint_film_prompts

    res = lint_film_prompts(Path(args.film), shot_id=args.shot, pace=args.pace)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


def cmd_estimate_speech(args: argparse.Namespace) -> int:
    """Estimate spoken seconds for Chinese/mixed copy before locking shot duration."""
    try:
        from .script_lint import estimate_with_hypit, estimate_zh_speech
    except ImportError:
        from script_lint import estimate_with_hypit, estimate_zh_speech

    text = Path(args.file).read_text() if args.file else (args.text or "")
    if not text.strip():
        print("Provide --text or --file", file=sys.stderr)
        return 3
    if args.use_hypit:
        res = estimate_with_hypit(text, language=args.language, pace=args.pace)
    else:
        res = estimate_zh_speech(text, pace=args.pace, padding=float(args.padding))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_candidate_list(args: argparse.Namespace) -> int:
    """List archived H3 attempt candidates for a film or one shot."""
    try:
        from .candidates import list_candidates
    except ImportError:
        from candidates import list_candidates

    print(json.dumps(list_candidates(Path(args.film), shot=args.shot), ensure_ascii=False, indent=2))
    return 0


def cmd_candidate_archive(args: argparse.Namespace) -> int:
    """Archive current shot video/task into shots/candidates/ before rerolling."""
    try:
        from .candidates import archive_current_shot
    except ImportError:
        from candidates import archive_current_shot

    entry = archive_current_shot(
        Path(args.film),
        args.shot,
        note=args.note or "",
        clear_active=bool(args.clear),
    )
    if entry is None:
        print(f"Nothing to archive for {args.shot}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "candidate": entry}, ensure_ascii=False, indent=2))
    return 0


def cmd_candidate_select(args: argparse.Namespace) -> int:
    """Restore a preserved H3 candidate into active shots/ and contact sheets."""
    try:
        from .candidates import select_candidate
    except ImportError:
        from candidates import select_candidate

    try:
        res = select_candidate(Path(args.film), args.shot, args.candidate)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    """Assemble trimmed shots with ducked BGM and ASR-aligned Douyin captions."""
    try:
        from .assemble_tools import assemble_film
    except ImportError:
        from assemble_tools import assemble_film

    try:
        res = assemble_film(
            Path(args.film),
            bgm_path=Path(args.bgm) if args.bgm else None,
            bgm_source=args.bgm_source,
            bgm_db=float(args.bgm_db) if args.bgm_db is not None else None,
            asr_dir=Path(args.asr_dir) if args.asr_dir else None,
            width=int(args.width),
            height=int(args.height),
            allow_uncaptioned=bool(args.allow_uncaptioned),
            matrix_seed=getattr(args, "matrix_seed", None),
            differentiate=getattr(args, "differentiate", False),
            strip_h3_music=getattr(args, "strip_h3_music", True),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_review_html(args: argparse.Namespace) -> int:
    """Generate a Hypit Studio-inspired interactive HTML review & feedback page."""
    try:
        from .review_gallery import write_review_html
    except ImportError:
        from review_gallery import write_review_html

    film = Path(args.film) if args.film else None
    batch = Path(args.batch) if args.batch else (None if film else Path.cwd())
    out = Path(args.out) if args.out else None
    p = write_review_html(film=film, batch=batch, out=out)
    print(json.dumps({"ok": True, "review_html": str(p)}, ensure_ascii=False))
    return 0


def cmd_export_hypit(args: argparse.Namespace) -> int:
    """Export film shots, script, timeline, and BGM as an editable Hypit SVML/SVRun project."""
    try:
        from .hypit_bridge import export_hypit_project
    except ImportError:
        from hypit_bridge import export_hypit_project

    try:
        res = export_hypit_project(
            Path(args.film),
            out_dir=Path(args.out) if args.out else None,
            width=int(args.width),
            height=int(args.height),
            fps=int(args.fps),
        )
    except (FileNotFoundError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    return cmd_require(argparse.Namespace(film=args.film, action={"h3": "h3_submit"}.get(args.before, args.before), shot=args.shot))


def cmd_asr_verify(args: argparse.Namespace) -> int:
    try:
        from .asr_verify import verify_shot_meaning
    except ImportError:
        from asr_verify import verify_shot_meaning
    result = verify_shot_meaning(Path(args.film), args.shot, asr_path=args.asr_path, language=args.language)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "PASS" else 2


def cmd_accept_shot(args: argparse.Namespace) -> int:
    try:
        from .h3_submit import accept_downloaded_shot
    except ImportError:
        from h3_submit import accept_downloaded_shot
    result = accept_downloaded_shot(Path(args.film), args.shot, vlm_provider=args.vlm_provider, asr_path=args.asr_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_audit_matrix(args: argparse.Namespace) -> int:
    try:
        from .matrix_audit import audit_matrix
    except ImportError:
        from matrix_audit import audit_matrix
    result = audit_matrix(args.batch, out_dir=args.out, policy_path=args.policy)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


def cmd_superres(args: argparse.Namespace) -> int:
    try:
        from .superres import run_superres
    except ImportError:
        from superres import run_superres
    result = run_superres(Path(args.film), base_url=args.base_url, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Replica fail-closed pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("--batch")
    p.add_argument("--film")
    p.add_argument("--force", action="store_true")
    p.add_argument("--closeness", choices=("other", "own"))
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("status")
    p.add_argument("film")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("require")
    p.add_argument("film")
    p.add_argument("action", choices=list(ACTION_REQUIRES))
    p.add_argument("--shot")
    p.set_defaults(func=cmd_require)

    p = sub.add_parser("preflight")
    p.add_argument("film")
    p.add_argument("--before", required=True, choices=("stills", "h3", "assemble"))
    p.add_argument("--shot")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("asr-verify")
    p.add_argument("film")
    p.add_argument("--shot", required=True)
    p.add_argument("--asr-path")
    p.add_argument("--language", default="zh")
    p.set_defaults(func=cmd_asr_verify)

    p = sub.add_parser("accept-shot")
    p.add_argument("film")
    p.add_argument("--shot", required=True)
    p.add_argument("--asr-path")
    p.add_argument("--vlm-provider", choices=("auto", "codex", "openai"), default="auto")
    p.set_defaults(func=cmd_accept_shot)

    p = sub.add_parser("audit-matrix")
    p.add_argument("--batch", action="append", required=True)
    p.add_argument("--policy")
    p.add_argument("--out")
    p.set_defaults(func=cmd_audit_matrix)

    p = sub.add_parser("superres")
    p.add_argument("film")
    p.add_argument("--base-url")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_superres)

    p = sub.add_parser("set")
    p.add_argument("film")
    p.add_argument("stage", choices=STAGE_ORDER)
    p.add_argument("status", choices=["pending", "running", "pass", "fail"])
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_set)

    p = sub.add_parser("advance")
    p.add_argument("film")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_advance)

    p = sub.add_parser("gate-check")
    p.add_argument("film")
    p.add_argument("stage", choices=STAGE_ORDER)
    p.set_defaults(func=cmd_gate_check)

    p = sub.add_parser("void-sparse7")
    p.add_argument("film")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_void_sparse7)

    p = sub.add_parser("allow-superres")
    p.add_argument("film")
    p.set_defaults(func=cmd_allow_superres)

    p = sub.add_parser("extract-voice")
    p.add_argument("film")
    p.add_argument("--role")
    p.add_argument("--shot")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_extract_voice)

    for name in ("size-review", "person-review", "product-review"):
        p = sub.add_parser(name, help="Run the product, size and presenter still checks")
        p.add_argument("film")
        p.add_argument("--shot", required=True)
        p.add_argument("--provider", default="auto", choices=["auto", "codex", "openai"])
        p.set_defaults(func=cmd_still_locks)

    p = sub.add_parser("inspect-stills")
    p.add_argument("film")
    p.set_defaults(func=cmd_inspect_stills)

    p = sub.add_parser("vlm-review-still")
    p.add_argument("film")
    p.add_argument("--shot", default=None)
    p.add_argument("--provider", default="auto", choices=["auto", "codex", "openai"])
    p.set_defaults(func=cmd_vlm_review_still)

    p = sub.add_parser("vlm-review-video")
    p.add_argument("film")
    p.add_argument("--shot", default=None)
    p.add_argument("--provider", default="auto", choices=["auto", "codex", "openai"])
    p.set_defaults(func=cmd_vlm_review_video)

    p = sub.add_parser("propose-adaptations")
    p.add_argument("film")
    p.add_argument("--shot", action="extend", nargs="+")
    p.add_argument("--provider", default="auto", choices=["auto", "codex", "openai"])
    p.set_defaults(func=cmd_propose_adaptations)

    p = sub.add_parser("inspect-shots")
    p.add_argument("film")
    p.add_argument("--shot", default=None)
    p.set_defaults(func=cmd_inspect_shots)


    p = sub.add_parser("generate")
    p.add_argument("film")
    p.add_argument("--shot", action="append")
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--provider", choices=("auto", "codex", "openai"), default="auto")
    p.add_argument("--h3-mode", choices=("local", "online"), default=None,
                   help="H3 backend profile (CLI > env H3_MODE > local). "
                        "local: concurrency default 2; online: 5 + H3_ONLINE_* auth")
    p.add_argument("--h3-concurrency", type=int, default=None,
                   help="Parallel H3 workers for S02–SN after S01 bootstrap "
                        "(default 2 local / 5 online; explicit CLI overrides profile)")
    p.add_argument("--h3-endpoints", default=None,
                   help="Comma-separated H3 base URLs (overrides H3_LOCAL_ENDPOINTS / "
                        "H3_ENDPOINTS / H3_BASE_URL); ignored for online mode")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("recheck-candidates")
    p.add_argument("film")
    p.add_argument("--shot", action="extend", nargs="+")
    p.add_argument("--provider", choices=("auto", "codex", "openai"), default="auto")
    p.add_argument("--candidate")
    p.set_defaults(func=cmd_recheck_candidates)

    p = sub.add_parser("audit-batch")
    p.add_argument("--batch")
    p.set_defaults(func=cmd_audit_batch)

    p = sub.add_parser("source-prepare")
    p.add_argument("film")
    p.add_argument("--source", required=True)
    p.add_argument("--language", default="zh")
    p.add_argument("--threshold", type=float, default=DEFAULT_CUT_THRESHOLD)
    p.add_argument("--use-hypit", action="store_true")
    p.add_argument("--transcribe", action="store_true")
    p.add_argument("--extract-bgm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bgm-engine", default="auto", choices=["auto", "demucs", "audio-separator", "center-cancel"])
    p.add_argument("--provider", choices=("auto", "codex", "openai"), default="auto")
    p.add_argument("--first-seconds", type=float)
    p.add_argument("--describe-presenter", action="store_true")
    p.set_defaults(func=cmd_source_prepare)

    p = sub.add_parser("review-calibrate")
    p.add_argument("--labels", required=True)
    p.set_defaults(func=cmd_review_calibrate)

    p = sub.add_parser("calibration-pack")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_calibration_pack)

    for name in ("beat-sheet", "vo-adapt", "beat-plan", "make-stills", "autorun", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--provider", choices=("auto", "codex", "openai"), default="auto")
        p.set_defaults(func=cmd_automation)
        if name == "smoke":
            p.add_argument("--pool")
            p.add_argument("--pool-limit", type=int, help="Use the first N sources in filename order")
            p.add_argument("--product-kit")
            p.add_argument("--stages", choices=("1-4", "1-5", "5"), default="1-5")
            p.add_argument("--out", required=True)
            p.add_argument("--shots", type=int)
            p.add_argument("--seed", type=int, default=83)
            p.add_argument("--jobs", type=int, default=1, help="Independent workers for stages 1-4 only")
            p.add_argument("--round", type=int, choices=range(1, 4), default=1, help="H3 continuation round")
            p.add_argument("--h3-size", default="480x864")
            p.add_argument("--avoid", action="append", default=[], metavar="BATCH_DIR",
                           help="Exclude spans drawn in an earlier smoke batch. Repeat for multiple batches.")
            continue
        p.add_argument("film")
        if name in {"autorun", "vo-adapt"}:
            p.add_argument("--product-kit")
        if name == "autorun":
            p.add_argument("--source")
            p.add_argument("--seed", type=int, default=83)
            p.add_argument("--assemble", action="store_true")
            p.add_argument("--closeness", choices=("other", "own"))
            p.add_argument("--through-stage", type=int, choices=range(1, 6), default=5)
            p.add_argument("--allow-action-swap", action="store_true",
                           help="Allow replacing an action that cannot be shown with a visible outcome")
            p.add_argument("--presenter-template",
                           help="External presenter template dir/film used to seed qa/ PERSON-LOCK assets")
            p.add_argument("--master-voice-bank",
                           help="Global/template master voice bank directory for S01 timbre lock")
            p.add_argument("--export-dir",
                           help="Archive assembled captioned.mp4 here after QC (default: <parent>/exports)")
            p.add_argument("--enable-tts-fallback", action="store_true",
                           help="Allow Doubao TTS remux when native H3 speech fails "
                                "(default: keep H3 audio; never call macOS say)")
            p.add_argument("--require-tts", action="store_true",
                           help="Fail preflight when Doubao TTS credentials are missing "
                                "(also enables --enable-tts-fallback)")
            p.add_argument("--on-stage-cmd",
                           help="Optional shell command run on progress events "
                                "(env: PROGRESS_EVENT/FILM/STAGE/SHOT/STATUS/MESSAGE); failures are ignored")
            p.add_argument("--stills-concurrency", type=int, default=None,
                           help="Parallel still generation/review workers after PERSON-LOCK (default 4)")
            p.add_argument("--h3-mode", choices=("local", "online"), default=None,
                           help="H3 backend profile (CLI > env H3_MODE > local)")
            p.add_argument("--h3-concurrency", type=int, default=None,
                           help="Parallel H3 workers for S02–SN after S01 bootstrap "
                                "(default 2 local / 5 online)")
            p.add_argument("--h3-endpoints", default=None,
                           help="Comma-separated H3 base URLs (local mode; "
                                "overrides H3_LOCAL_ENDPOINTS / H3_ENDPOINTS / H3_BASE_URL)")
        if name == "make-stills":
            p.add_argument("--attempts", type=int)
            p.add_argument("--stills-concurrency", type=int, default=None,
                           help="Parallel still generation/review workers after PERSON-LOCK (default 4)")

    for name in ("night-batch", "batch-autorun"):
        p = sub.add_parser(name, help="Overnight autorun queue across multiple films (overlap Stage 1–4/5/6)")
        p.add_argument("films", nargs="*", help="Film directories (and/or use --parent)")
        p.add_argument("--parent", action="append", default=[],
                       help="Parent directory; each runnable child film is queued")
        p.add_argument("--product-kit")
        p.add_argument("--provider", choices=("auto", "codex", "openai"), default="auto")
        p.add_argument("--seed", type=int, default=83)
        p.add_argument("--assemble", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--through-stage", type=int, choices=range(1, 6), default=5)
        p.add_argument("--closeness", choices=("other", "own"))
        p.add_argument("--allow-action-swap", action="store_true")
        p.add_argument("--presenter-template")
        p.add_argument("--master-voice-bank")
        p.add_argument("--export-dir")
        p.add_argument("--report-dir", help="Where to write BATCH_REPORT.json/md (default: first film parent)")
        p.add_argument("--enable-tts-fallback", action="store_true",
                       help="Allow Doubao TTS remux (default: native H3 audio only)")
        p.add_argument("--require-tts", action="store_true",
                       help="Fail preflight when Doubao TTS credentials are missing "
                            "(also enables --enable-tts-fallback)")
        p.add_argument("--on-stage-cmd",
                       help="Optional shell command run on progress events "
                            "(env: PROGRESS_EVENT/FILM/STAGE/SHOT/STATUS/MESSAGE); failures are ignored")
        p.add_argument("--stills-concurrency", type=int, default=None,
                       help="Per-film parallel still workers after PERSON-LOCK (default 4)")
        p.add_argument("--h3-mode", choices=("local", "online"), default=None,
                       help="H3 backend profile (CLI > env H3_MODE > local). "
                            "online links concurrency=5 and --h3-batch-slots=2 unless overridden")
        p.add_argument("--h3-concurrency", type=int, default=None,
                       help="Per-film parallel H3 workers for S02–SN after S01 "
                            "(default 2 local / 5 online)")
        p.add_argument("--h3-batch-slots", type=int, default=None,
                       help="Concurrent Stage 5 films under --overlap-stages "
                            "(default 1 local / 2 online)")
        p.add_argument("--overlap-stages", action=argparse.BooleanOptionalAction, default=True,
                       help="Overlap Stage 1–4 prefetch / Stage 5 H3 (up to batch-slots) / "
                            "async Stage 6 (default on)")
        p.add_argument("--h3-endpoints", default=None,
                       help="Comma-separated local H3 base URLs for least-inflight multi-node pool "
                            "(env H3_LOCAL_ENDPOINTS / H3_ENDPOINTS); online uses H3_ONLINE_BASE_URL")
        p.add_argument("--resume", dest="batch_resume", metavar="PATH", default=None,
                       help="Resume an existing batch directory (reads BATCH_MANIFEST.json + "
                            "per-film progress; does not wipe/rebuild)")
        p.add_argument("--retry-failed", action="store_true", default=False,
                       help="With --resume: also rerun films previously marked FAIL (default: skip)")
        p.set_defaults(func=cmd_night_batch)

    p = sub.add_parser("extract-bgm")
    p.add_argument("film")
    p.add_argument("--source", required=True)
    p.add_argument("--engine", default="auto", choices=["auto", "demucs", "audio-separator", "center-cancel"])
    p.add_argument("--model", default="htdemucs")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_extract_bgm)

    p = sub.add_parser("lint-prompts")
    p.add_argument("film")
    p.add_argument("--shot", default=None)
    p.add_argument("--pace", default="normal", choices=["slow", "normal", "fast"])
    p.set_defaults(func=cmd_lint_prompts)

    p = sub.add_parser("estimate-speech")
    p.add_argument("--text", default="")
    p.add_argument("--file", default=None)
    p.add_argument("--language", default="zh")
    p.add_argument("--pace", default="normal", choices=["slow", "normal", "fast"])
    p.add_argument("--padding", default="0")
    p.add_argument("--use-hypit", action="store_true")
    p.set_defaults(func=cmd_estimate_speech)

    p = sub.add_parser("candidate-list")
    p.add_argument("film")
    p.add_argument("--shot", default=None)
    p.set_defaults(func=cmd_candidate_list)

    p = sub.add_parser("candidate-archive")
    p.add_argument("film")
    p.add_argument("--shot", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--clear", action="store_true")
    p.set_defaults(func=cmd_candidate_archive)

    p = sub.add_parser("candidate-select")
    p.add_argument("film")
    p.add_argument("--shot", required=True)
    p.add_argument("--candidate", required=True)
    p.set_defaults(func=cmd_candidate_select)

    p = sub.add_parser("assemble")
    p.add_argument("film")
    p.add_argument("--bgm", default=None)
    p.add_argument("--bgm-source", default="none", choices=["source", "new", "none"])
    p.add_argument("--bgm-db", default=None)
    p.add_argument("--asr-dir", default=None)
    p.add_argument("--width", default="1152")
    p.add_argument("--height", default="2048")
    p.add_argument("--allow-uncaptioned", action="store_true")
    p.add_argument("--matrix-seed")
    p.add_argument("--differentiate", action="store_true")
    p.add_argument("--strip-h3-music", action=argparse.BooleanOptionalAction, default=True,
                   help="Detect and strip hallucinated H3 BGM before Stage 6 mux (default on)")
    p.set_defaults(func=cmd_assemble)

    p = sub.add_parser("review-html")
    p.add_argument("--film", default=None)
    p.add_argument("--batch", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_review_html)

    p = sub.add_parser("export-hypit")
    p.add_argument("film")
    p.add_argument("--out", default=None)
    p.add_argument("--width", default="1080")
    p.add_argument("--height", default="1920")
    p.add_argument("--fps", default="30")
    p.set_defaults(func=cmd_export_hypit)

    args = ap.parse_args()
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"{args.cmd}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
