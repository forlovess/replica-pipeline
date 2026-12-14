"""Unit tests for pre-H3 still geometry, comparison board, structured locks, and VLM review."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replica_pipeline.person_lock import (  # noqa: E402
    build_person_lock,
    validate_person_lock_data,
)
from replica_pipeline import automation, pipeline, vlm_review  # noqa: E402
from replica_pipeline.video_qa import file_sha256  # noqa: E402
from replica_pipeline.pipeline import validate_stills  # noqa: E402
from replica_pipeline.still_qa import (  # noqa: E402
    SHEET_MANIFEST_NAME,
    apply_product_review,
    build_product_lock,
    check_still_geometry,
    extract_review_frame,
    inspect_film_stills,
    render_label_ppm,
    validate_product_lock_data,
    validate_still_sheet,
)
from replica_pipeline.vlm_review import (  # noqa: E402
    review_still_with_vlm,
    validate_vlm_still_review_data,
)


def _make_jpg(path: Path, w: int = 576, h: int = 1024) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=pink:s={w}x{h}:d=1", "-frames:v", "1", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


class ReviewFrameTests(unittest.TestCase):
    def test_extracts_tv_range_video_after_audio_stream_and_rejects_missing_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, frame = root / "source.mp4", root / "frame.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc", "-f", "lavfi", "-i",
                            "color=blue:s=32x48:r=24:d=1", "-map", "0:a:0", "-map", "1:v:0", "-t", "1",
                            "-c:v", "libx264", "-color_range", "tv", "-c:a", "aac", str(source)], check=True)
            extract_review_frame(source, .5, frame)
            image = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,color_range",
                                             "-of", "csv=p=0", str(frame)], text=True).strip()
            self.assertEqual(image, "mjpeg,pc")
            before = frame.read_bytes()
            with self.assertRaisesRegex(ValueError, r"source\.mp4.*10\.000s"):
                extract_review_frame(source, 10, frame)
            self.assertEqual(frame.read_bytes(), before)


class StillGeometryAndProductLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.film = Path(self.tmp.name)
        (self.film / "qa").mkdir()
        (self.film / "qa" / "REBEAT-PLAN.json").write_text(
            json.dumps({"source_basis": "scene_merge", "shots": [{"id": "S01", "sec": 8}, {"id": "S02", "sec": 8}]})
        )
        _make_jpg(self.film / "first-frames" / "h3" / "S01-first.jpg", 576, 1024)
        _make_jpg(self.film / "first-frames" / "h3" / "S02-first.jpg", 576, 1024)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_geometry_rejects_landscape_and_accepts_portrait(self) -> None:
        ok, info, errs = check_still_geometry(self.film / "first-frames" / "h3" / "S01-first.jpg")
        self.assertTrue(ok, errs)
        self.assertEqual((info["width"], info["height"]), (576, 1024))

        bad = self.film / "bad.jpg"
        _make_jpg(bad, 1024, 576)
        ok_bad, _, errs_bad = check_still_geometry(bad)
        self.assertFalse(ok_bad)
        self.assertTrue(any("portrait" in e for e in errs_bad))

    def test_inspect_stills_builds_comparison_sheet(self) -> None:
        res = inspect_film_stills(self.film)
        self.assertTrue(res["ok"], res)
        self.assertTrue((self.film / "qa" / "still-contact-sheet.jpg").is_file())
        manifest = json.loads((self.film / SHEET_MANIFEST_NAME).read_text())
        self.assertEqual(manifest["stills"].keys(), {"S01", "S02"})
        self.assertTrue(manifest["sheet_sha256"])

    def test_inspect_stills_without_stills_does_not_crash(self) -> None:
        empty = self.film / "empty_film"
        (empty / "qa").mkdir(parents=True)
        (empty / "qa" / "REBEAT-PLAN.json").write_text(
            json.dumps({"shots": [{"id": "S01", "sec": 8}]})
        )
        res = inspect_film_stills(empty)
        self.assertFalse(res["ok"])
        self.assertIsNone(res["comparison_sheet"])
        self.assertIn("no first-frames", res["error"])

    def test_board_manifest_blocks_redrawn_still(self) -> None:
        shots = [{"id": "S01"}, {"id": "S02"}]
        inspect_film_stills(self.film)
        self.assertEqual(validate_still_sheet(self.film, shots), [])

        # Regenerate a still the board was built from -> board is stale
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=576x1024:d=1",
             "-frames:v", "1", str(self.film / "first-frames" / "h3" / "S02-first.jpg")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        errs = validate_still_sheet(self.film, shots)
        self.assertTrue(any("S02 stale" in e for e in errs), errs)

    def test_label_renderer_emits_valid_ppm(self) -> None:
        blob = render_label_ppm("SIZE-DIAGRAM", 270, 28)
        header = b"P6\n270 28\n255\n"
        self.assertTrue(blob.startswith(header))
        self.assertEqual(len(blob), len(header) + 270 * 28 * 3)

    def test_product_lock_bans_bare_pass_and_checks_sha(self) -> None:
        shots = [{"id": "S01"}, {"id": "S02"}]
        bare = build_product_lock({"S01": "PASS", "S02": "PASS"})
        errs = validate_product_lock_data(bare, self.film, shots)
        self.assertEqual(len(errs), 2)
        self.assertIn("bare PASS forbidden", errs[0])

        doc = build_product_lock()
        doc = apply_product_review(self.film, doc, "S01")
        doc = apply_product_review(self.film, doc, "S02")
        self.assertEqual(validate_product_lock_data(doc, self.film, shots), [])

        # Redraw S01 invalidates its product lock
        _make_jpg(self.film / "first-frames" / "h3" / "S01-first.jpg", 576, 1024)
        # Re-encode with slightly different color to guarantee sha change
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=white:s=576x1024:d=1", "-frames:v", "1",
             str(self.film / "first-frames" / "h3" / "S01-first.jpg")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        errs2 = validate_product_lock_data(doc, self.film, shots)
        self.assertTrue(any("still_sha256 mismatch" in e for e in errs2), errs2)

    def test_person_lock_bans_bare_pass(self) -> None:
        (self.film / "qa" / "presenter-place.md").write_text("mom")
        pdata = build_person_lock(
            canon_still="first-frames/h3/S01-first.jpg",
            traits={"gender": "女", "apparent_age": "成人", "hair": "长发", "outfit": "白Polo"},
            shots={"S01": "PASS"},
        )
        errs = validate_person_lock_data(pdata, self.film, [{"id": "S01"}])
        self.assertTrue(any("bare PASS forbidden" in e for e in errs), errs)


class VlmReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.film = Path(self.tmp.name)
        (self.film / "qa").mkdir()
        self.plan = self.film / "qa/REBEAT-PLAN.json"
        self.plan.write_text(json.dumps({"shots": [{"id": "S01", "sec": 4, "t0": 0, "t1": 4}]}))
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        from replica_pipeline.video_qa import file_sha256

        fixtures = {
            "source.json": {"path": "source.mp4", "duration": 4},
            "cuts.json": {"cuts": []},
            "source-regions.json": {
                "source_sha256": file_sha256(source),
                "segments": [{"t0": 0, "t1": 4, "kind": "product_demo"}],
                "text_regions": [], "product_regions": [{"t0": 0, "t1": 4, "box": [0, 0, 0.4, 0.5]}],
            },
            "SIZE-LOCK.json": {"physical_cm": {"w": 20, "h": 30, "d": 10}},
            "PRODUCT-REFS.json": {"clean": ["product.jpg"]},
        }
        for name, doc in fixtures.items():
            (self.film / "qa" / name).write_text(json.dumps(doc))
        self.still = self.film / "first-frames/h3/S01-first.jpg"
        _make_jpg(self.still)
        (self.film / "product.jpg").write_bytes(b"product")
        self.passing = {
            "identity_match": True, "person_match": True, "no_extra_tags": True, "no_captions": True,
            "scale": {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None},
            "product_box": [0, 0, 0.4, 0.5], "clean_refs_ok": [True], "issues": [],
        }

    def _review(self, response):
        with mock.patch("replica_pipeline.vlm_review.extract_review_frame", return_value=self.still), mock.patch(
            "replica_pipeline.vlm_review.invoke_vlm", return_value=(response, "codex:cli")
        ) as mocked:
            entry = review_still_with_vlm(self.film, "S01")
            self.assertNotIn("verdict", mocked.call_args.args[2]["properties"])
        return entry

    def _validate(self, doc=None):
        if doc is None:
            doc = json.loads((self.film / "qa/VLM-STILL-REVIEW.json").read_text())
        return validate_vlm_still_review_data(doc, self.film, json.loads(self.plan.read_text())["shots"])

    def test_still_verdict_is_computed_and_recomputed(self):
        entry = self._review({**self.passing, "verdict": "PASS", "identity_match": False})
        self.assertEqual(entry["verdict"], "FAIL")
        self.assertIn("verdict!=PASS", self._validate()[0])
        self.assertIn("differ from raw", self._validate({"shots": {"S01": {**entry, "verdict": "PASS"}}})[0])
        self.assertIn("provider", self._validate({"shots": {"S01": {**entry, "provider": "vlm:user-eye"}}})[0])
        self.assertEqual(self._review({**self.passing, "verdict": "FAIL"})["verdict"], "PASS")
        self.assertEqual(self._validate(), [])
        self.still.write_bytes(b"redrawn")
        self.assertIn("still_sha256 mismatch", self._validate()[0])

    def test_still_review_rejects_changed_and_new_references(self):
        self._review(self.passing)
        self.assertEqual(self._validate(), [])
        ref = self.film / "qa/worn-scale-ref.jpg"
        ref.write_bytes(b"reference")
        size = self.film / "qa/SIZE-LOCK.json"
        data = json.loads(size.read_text())
        size.write_text(json.dumps({**data, "worn_scale_ref": "qa/worn-scale-ref.jpg"}))
        self.assertIn("reference sha256 mismatch", self._validate()[0])
        self._review(self.passing)
        self.assertEqual(self._validate(), [])
        ref.write_bytes(b"changed")
        self.assertIn("reference sha256 mismatch", self._validate()[0])
        self.assertTrue(any("still-contact-sheet.jpg" in e for e in validate_stills(self.film)))

    def test_unclean_reference_fails_still_gate(self):
        entry = self._review({**self.passing, "clean_refs_ok": [False]})
        self.assertEqual(entry["verdict"], "FAIL")
        self.assertIn("clean reference 1", self._validate()[0])

    def test_large_gap_requires_a_reviewed_end_still(self):
        response = {**self.passing, "product_box": [0, 0, 0.4, 0.2]}
        entry = self._review(response)
        self.assertEqual(entry["generation_mode"]["mode"], "first_frame")
        self.assertEqual(entry["generation_mode"]["ratio"], 2.5)
        self.assertTrue(entry["end_required"].endswith("S01-end.jpg"))
        self.assertTrue(self._validate())
        end = self.still.with_name("S01-end.jpg")
        end.write_bytes(b"completion still")

        def frame(_source, _time, dest):
            dest.write_bytes(b"original frame")
            return dest

        with mock.patch("replica_pipeline.vlm_review.extract_review_frame", side_effect=frame), mock.patch(
            "replica_pipeline.vlm_review.invoke_vlm",
            side_effect=[(response, "codex:cli"), ({**response, "completed_action_match": True}, "codex:cli")],
        ):
            review_still_with_vlm(self.film, "S01")
        self.assertEqual(self._validate(), [])
        end.write_bytes(b"redrawn")
        self.assertIn("end still still_sha256 mismatch", self._validate()[0])

    def test_end_redraw_reuses_only_a_current_passing_first_review(self):
        response = {**self.passing, "product_box": [0, 0, 0.4, 0.2]}
        first = self._review(response)
        self.still.with_name("S01-end.jpg").write_bytes(b"completion still")
        with mock.patch("replica_pipeline.vlm_review.extract_review_frame", return_value=self.still), mock.patch(
            "replica_pipeline.vlm_review.invoke_vlm",
            return_value=({**response, "completed_action_match": True}, "codex:cli"),
        ) as judge:
            entry = review_still_with_vlm(self.film, "S01", reuse_first=True)
            self.assertEqual(entry["raw"], first["raw"])
            self.assertEqual(entry["end"]["verdict"], "PASS")
            judge.assert_called_once()
            self.assertIn("completed_action_match", judge.call_args.args[2]["properties"])
            self.assertEqual(self._validate(), [])
            self.still.write_bytes(b"redrawn")
            with self.assertRaisesRegex(ValueError, "still_sha256 mismatch"):
                review_still_with_vlm(self.film, "S01", reuse_first=True)
            judge.assert_called_once()


class StillResumeTests(unittest.TestCase):
    adaptation = "用实物侧插袋替代侧网袋，呈现袋口和它在整包上的位置。"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.film = Path(tmp.name)
        self.source = self.film / "source.mp4"
        self.source.write_bytes(b"source")
        self.write("qa/source.json", {"path": "source.mp4", "duration": 6, "beat_sheet_required": True})
        self.rows = [
            {"id": sid, "t0": at, "t1": at + 2, "sec": 2, "closeness": "other",
             "job": job, "adaptation_reason": reason,
             "beat": {"t0": at, "shot_size": "close_up", "subject": subject, "intent": "展示袋口",
                      "action_category": "展示", "presenter_visible": True, "product_visible": True,
                      "copy_visual_sync": "网眼与袋口" if reason else "包身"}}
            for sid, at, job, reason, subject in (
                ("S01", 0, "Show bag front", "", "包身"),
                ("S02", 2, "Show zip", "", "拉链"),
                ("S12", 4, "Show side slip pocket", self.adaptation, "背包侧网袋")
            )
        ]
        self.write("qa/PRODUCT-KIT.json", {"presenter": {"traits": {"outfit": "Plain linen shirt", "gender": "female", "apparent_age": "adult", "hair": "Brown curls"}, "place": "Daylit studio"}})
        self.write(automation.PLAN_NAME, {"shots": self.rows})
        self.ref = self.film / "product.jpg"
        _make_jpg(self.ref)
        self.write("qa/PRODUCT-REFS.json", {"clean": ["product.jpg"]})
        self.write("qa/SIZE-LOCK.json", {
            "source": "first_frame", "canon_still": "first-frames/h3/S01-first.jpg",
            "physical_cm": {"w": 20, "h": 30, "d": 10}, "worn_rule": "Keep the bag above the waist.",
        })
        for row in self.rows:
            still = self.still(row["id"])
            still.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.ref, still)
        self.scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        self.lock_response = {
            **dict.fromkeys(automation.PRODUCT_FLAGS + automation.PERSON_FLAGS + ("no_captions",), True),
            "shot_size_delta": 0, "scale": self.scale, "issues": [], "note": "",
        }
        self.still_response = {
            **dict.fromkeys(vlm_review.STILL_FLAGS, True),
            "shot_size_delta": 0, "opening_composition_match": True, "clean_refs_ok": [True],
            "product_box": [.1, .1, .4, .4], "scale": self.scale, "issues": [],
        }

    def still(self, sid, kind="first"):
        return self.film / "first-frames/h3" / f"{sid}-{kind}.jpg"

    def write(self, path, data):
        vlm_review.write_json(self.film / path, data)

    def read(self, path):
        return json.loads((self.film / path).read_text())

    def edit(self, images, prompt, output, **kwargs):
        shutil.copyfile(self.ref, output)
        return {}, "codex:test"

    def test_script_prompts_include_substitution_with_existing_input_keys(self):
        row = self.rows[-1]
        sid = row["id"]
        automation._init_person(self.film, "auto")
        with mock.patch.object(automation, "edit_image", side_effect=self.edit) as draw, \
                mock.patch.object(automation, "invoke_vlm", return_value=(self.lock_response, "codex:test")) as lock, \
                mock.patch.object(vlm_review, "invoke_vlm", return_value=(self.still_response, "codex:test")) as review:
            automation._draw_still(self.film, row, "first", "", provider="auto")
            automation._write_still_reviews(self.film, row, "auto")
            vlm_review._review_still(self.film, sid, "first", "auto")
            shutil.copyfile(self.ref, self.still(sid, "end"))
            review.return_value = ({**self.still_response, "completed_action_match": True}, "codex:test")
            vlm_review._review_still(self.film, sid, "end", "auto")

        documented = f"Documented feature substitution: {self.adaptation}."
        draw_prompt = draw.call_args.args[1]
        self.assertIn(documented, draw_prompt)
        self.assertIn("Our target opening and action plan", draw_prompt)
        self.assertIn("depict the target construction", draw_prompt)
        for call in [lock.call_args, *review.call_args_list]:
            self.assertIn(documented, call.args[1])
            self.assertIn("Accept documented product-trait substitutions matching Target visual plan "
                          "and the target product references", call.args[1])

        script_keys = {"beat", "closeness", "strict_hook", "target_person", "visual_review_schema"}
        lock_inputs = automation.still_lock_inputs(self.film, row)[0]
        self.assertEqual(set(lock_inputs), script_keys | {
            "still_sha256", "source_time", "source_sha256", "review_kind", "size", "refs_sha256",
        })
        refs, _ = vlm_review._gather_still_refs(self.film, sid)
        first_keys = script_keys | {
            "still_sha256", "refs_sha256", "size_lock_sha256", "size", "review_kind", "clean_count",
            "source_sha256", "source_span", "source_time", "product_required", "job",
        }
        self.assertEqual(set(vlm_review._still_inputs(self.film, sid, self.still(sid), refs, end=False)), first_keys)
        self.assertEqual(set(vlm_review._still_inputs(self.film, sid, self.still(sid, "end"), refs, end=True)),
                         first_keys | {"first_sha256"})

    def seed_reviews(self, failed):
        automation._init_person(self.film, "auto")
        history = []
        with mock.patch.object(automation, "extract_review_frame", return_value=self.ref), \
                mock.patch.object(vlm_review, "extract_review_frame", return_value=self.ref), \
                mock.patch.object(automation, "invoke_vlm", return_value=(self.lock_response, "codex:test")), \
                mock.patch.object(vlm_review, "invoke_vlm", return_value=(self.still_response, "codex:test")):
            lock_evidence = {row["id"]: automation._write_still_reviews(self.film, row, "auto")
                             for row in self.rows}
            for path in ("qa/SIZE-LOCK.json", "qa/PERSON-LOCK.json"):
                self.write(path, {**self.read(path), "updated": "2026-01-01T00:00:00+0000"})
            for row in self.rows:
                sid = row["id"]
                entry = {} if sid == failed else vlm_review.review_still_with_vlm(self.film, sid)
                for kind in ("first", "end") if "end" in entry else ("first",):
                    archive = self.film / "qa/still-candidates" / sid / f"{kind}-original.jpg"
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.still(sid, kind), archive)
                    digest = file_sha256(archive)
                    raw = vlm_review.save_raw(self.film, sid, "0" * 32, f"image-{kind}", {}, "codex:test", {})
                    history.append({"shot": sid, "kind": kind, "attempt": 1,
                                    "status": "fail" if sid == failed else "pass",
                                    "generation": {"still_sha256": digest, "provider": "codex:test", "raw": raw,
                                                   "archive_path": str(archive.relative_to(self.film))}})
                    if kind == "first":
                        history[-1]["lock_evidence"] = lock_evidence[sid]
        self.write(automation.STILL_RUN, {"history": history, "total_attempts": {
            row["id"]: {"first": 1, "end": int(any(item["shot"] == row["id"] and item["kind"] == "end"
                                                   for item in history))}
            for row in self.rows
        }})
        return history

    def resume(self, *, reject_once=False):
        responses = [({**self.still_response, "identity_match": False}, "codex:test")] if reject_once else []

        def judge(*args, **kwargs):
            return responses.pop(0) if responses else (self.still_response, "codex:test")

        with mock.patch.object(automation, "edit_image", side_effect=self.edit) as image_call, \
                mock.patch.object(automation, "extract_review_frame", return_value=self.ref), \
                mock.patch.object(vlm_review, "extract_review_frame", return_value=self.ref), \
                mock.patch.object(automation, "invoke_vlm", return_value=(self.lock_response, "codex:test")) as lock_call, \
                mock.patch.object(vlm_review, "invoke_vlm", side_effect=judge) as review_call, \
                mock.patch.object(automation, "_draw_still", wraps=automation._draw_still) as draw, \
                mock.patch.object(automation, "_write_still_reviews", wraps=automation._write_still_reviews) as lock, \
                mock.patch.object(automation, "review_still_with_vlm", wraps=vlm_review.review_still_with_vlm) as review, \
                mock.patch.object(automation, "inspect_film_stills", wraps=inspect_film_stills) as inspect:
            result = automation.make_stills(self.film)
        self.assertEqual(image_call.call_count, draw.call_count)
        self.assertEqual(lock_call.call_count, lock.call_count)
        if all("beat" in row for row in self.rows):
            self.assertEqual(review_call.call_count, review.call_count)
        self.assertEqual(validate_stills(self.film), [])
        pipeline._generated_evidence(self.film, "4_stills")
        return (result, [call.args[1]["id"] for call in draw.call_args_list],
                [call.args[1]["id"] for call in lock.call_args_list],
                [call.args[1] for call in review.call_args_list], inspect.call_count)

    def test_resume_redraws_and_reviews_only_failed_shot(self):
        history = self.seed_reviews("S12")
        old_size = file_sha256(self.film / "qa/SIZE-LOCK.json")
        originals = {sid: file_sha256(self.still(sid)) for sid in ("S01", "S02")}
        result, drawn, locked, reviewed, inspections = self.resume(reject_once=True)
        self.assertEqual(drawn, ["S12", "S12"])
        self.assertEqual(locked, drawn)
        self.assertEqual(reviewed, drawn)
        self.assertEqual(inspections, 2)
        self.assertEqual(result["history"][:3], history)
        self.assertEqual({sid: file_sha256(self.still(sid)) for sid in originals}, originals)
        self.assertNotEqual(file_sha256(self.film / "qa/SIZE-LOCK.json"), old_size)
        _, drawn, locked, reviewed, inspections = self.resume()
        self.assertEqual((drawn, locked, reviewed, inspections), ([], [], [], 1))

    def test_failed_still_keeps_its_parent_after_two_worse_edits(self):
        self.seed_reviews("S12")
        run = self.read(automation.STILL_RUN)
        record = run["history"][-1]
        finding = automation.review_policy.issue("identity_match", "The trim is missing.", "Restore the trim.")
        record.update(worse_edits=2, blocking_issues=[finding], failure_categories=["identity_match"])
        self.write(automation.STILL_RUN, run)
        original = self.still("S12").read_bytes()
        with mock.patch.object(self, "edit", wraps=self.edit) as edit:
            result, drawn, _, _, _ = self.resume()
        self.assertEqual(drawn, ["S12"])
        images, prompt, _ = edit.call_args.args
        self.assertEqual(images[0], self.still("S12"))
        self.assertEqual(result["history"][-1]["parent_sha256"], hashlib.sha256(original).hexdigest())
        self.assertTrue(prompt.startswith(
            "Edit image 1. Keep the presenter, product, pose, framing, and setting. "
            "Change only these findings: " + json.dumps([finding], ensure_ascii=False)))
        self.assertIn(self.read("qa/SIZE-LOCK.json")["worn_rule"], prompt)

    def test_placement_repair_redraws_only_the_changed_job_even_for_the_canon(self):
        self.seed_reviews(None)
        plan = self.read(automation.PLAN_NAME)
        plan["shots"][0].update(job="Slip the cloth into the compartment.",
                               adaptation_reason="镜头太短，刷子留在原位。",
                               placement_repair={"raw": {}})
        self.write(automation.PLAN_NAME, plan)
        edited = self.film / "edited.jpg"
        _make_jpg(edited, w=720, h=1280)
        old_canon_sha = file_sha256(self.still("S01"))

        def edit(_images, _prompt, output, **_kwargs):
            shutil.copyfile(edited, output)
            return {}, "codex:test"

        with mock.patch.object(self, "edit", side_effect=edit):
            _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), (["S01"], ["S01"], ["S01"]))
        self.assertNotEqual(file_sha256(self.still("S01")), old_canon_sha)
        refs, _ = vlm_review._gather_still_refs(self.film, "S02")
        self.assertEqual(file_sha256(dict(refs)["presenter_canon"]), old_canon_sha)

    def test_resume_rebinds_reviews_after_another_shots_size_entry_changes(self):
        self.seed_reviews("S12")
        size_path = "qa/SIZE-LOCK.json"
        review_path = vlm_review.VLM_STILL_LOCK_NAME
        old_reviews = self.read(review_path)["shots"]
        size = self.read(size_path)
        size["shots"]["S12"]["note"] = "New lock review for S12"
        self.write(size_path, size)
        self.assertNotEqual(old_reviews["S01"]["size_lock_sha256"], file_sha256(self.film / size_path))
        with self.assertRaisesRegex(ValueError, "size_lock_sha256 mismatch"):
            vlm_review._checked_still(self.film, "S01", old_reviews["S01"], "first")

        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), (["S12"], ["S12"], ["S12"]))
        for sid in ("S01", "S02"):
            entry = self.read(review_path)["shots"][sid]
            self.assertEqual(entry["size_lock_sha256"], file_sha256(self.film / size_path))
            self.assertNotEqual(entry["raw"], old_reviews[sid]["raw"])
            old_raw = vlm_review.bound_raw_path(self.film, old_reviews[sid])
            self.assertEqual(vlm_review._checked_still(self.film, sid, entry, "first"),
                             json.loads(old_raw.read_text())["response"])

    def interrupt_attempt(self, sid, status, *, generation=None, lock_evidence=None):
        run = self.read(automation.STILL_RUN)
        row = {"shot": sid, "kind": "first", "attempt": 2, "status": status, "parent_sha256": None}
        if generation is not None:
            row["generation"] = generation
        if lock_evidence is not None:
            row["lock_evidence"] = lock_evidence
        run["history"].append(row)
        run["total_attempts"][sid]["first"] = 2
        self.write(automation.STILL_RUN, run)
        return row

    def interrupt_canon_redraw(self):
        # Different decodable bytes, with locks written before the VLM still review ran.
        _make_jpg(self.still("S01"), w=720, h=1280)
        with mock.patch.object(automation, "invoke_vlm", return_value=(self.lock_response, "codex:test")):
            locks = automation._write_still_reviews(self.film, self.rows[0], "auto")
        digest = file_sha256(self.still("S01"))
        return self.interrupt_attempt("S01", "locks_pass", generation={"still_sha256": digest}, lock_evidence=locks)

    def test_resume_restores_interrupted_canon_and_reuses_other_passing_stills(self):
        passing_canon, *_ = self.seed_reviews("S12")
        interrupted = self.interrupt_canon_redraw()
        running = self.interrupt_attempt("S02", "running")
        original = passing_canon["generation"]["still_sha256"]
        self.assertNotEqual(original, interrupted["generation"]["still_sha256"])
        self.assertEqual(self.read(vlm_review.VLM_STILL_LOCK_NAME)["shots"]["S01"]["still_sha256"], original)

        result, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), (["S12"], ["S12"], ["S12"]))
        self.assertEqual(result["history"][3:5], [interrupted, running])
        self.assertEqual(file_sha256(self.still("S01")), original)
        for name in ("STILL-PRODUCT-LOCK", "SIZE-LOCK", "PERSON-LOCK"):
            lock = self.read(f"qa/{name}.json")["shots"]["S01"]
            self.assertEqual(lock["still_sha256"], original)
            self.assertEqual(lock["evidence"], passing_canon["lock_evidence"])
            self.assertEqual(lock["status"], "PASS")
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), ([], [], []))

    def test_resume_ignores_running_row_when_still_matches_pass(self):
        history = self.seed_reviews(None)
        running = self.interrupt_attempt("S02", "running")
        result, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), ([], [], []))
        self.assertEqual(result["history"], [*history, running])

    def test_resume_reuses_passing_stills_when_interrupted_canon_archive_is_missing(self):
        passing_canon, *_ = self.seed_reviews("S12")
        self.interrupt_canon_redraw()
        (self.film / passing_canon["generation"]["archive_path"]).unlink()
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S01", "S12"])
        self.assertEqual(locked, ["S01", "S02", "S12"])
        self.assertEqual(reviewed, locked)

    def test_resume_reuses_passing_stills_when_archived_canon_locks_fail_policy(self):
        self.seed_reviews("S12")
        self.interrupt_canon_redraw()
        run = self.read(automation.STILL_RUN)
        evidence = run["history"][0]["lock_evidence"]
        raw_path = vlm_review.bound_raw_path(self.film, evidence)
        raw = json.loads(raw_path.read_text())
        raw["response"]["features_intact"] = False
        evidence["raw"] = vlm_review.save_raw(self.film, "S01", "f" * 32, "still-locks",
                                              raw["response"], raw["provider"], raw["inputs"])
        self.write(automation.STILL_RUN, run)
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S01", "S12"])
        self.assertEqual(locked, ["S01", "S02", "S12"])
        self.assertEqual(reviewed, locked)

    def test_resume_redraws_all_shots_when_size_context_changes(self):
        self.seed_reviews("S12")
        size_path = "qa/SIZE-LOCK.json"
        size = self.read(size_path)
        size["physical_cm"]["w"] += 5
        self.write(size_path, size)
        previous = self.read(vlm_review.VLM_STILL_LOCK_NAME)["shots"]["S01"]
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            vlm_review.rebind_still_review(self.film, "S01", previous, "first")
        _, drawn, locked, reviewed, _ = self.resume()
        # All three shots redraw/lock/review; iteration order follows plan vs lock-map insert.
        self.assertCountEqual(drawn, ["S01", "S02", "S12"])
        self.assertCountEqual(locked, drawn)
        self.assertCountEqual(reviewed, drawn)

    def test_canon_change_rechecks_only_stills_that_used_it_in_generation(self):
        history = self.seed_reviews("S01")
        saved = next(item["generation"] for item in history if item["shot"] == "S02" and item["kind"] == "first")
        saved["raw"] = vlm_review.save_raw(self.film, "S02", "1" * 32, "image-first", {}, "codex:test",
                                          {"film_images": ["product.jpg"]})
        run = self.read(automation.STILL_RUN)
        self.write(automation.STILL_RUN, {**run, "history": history})
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S01"])
        self.assertEqual(locked, ["S01", "S12"])
        self.assertEqual(reviewed, locked)
        entry = self.read(vlm_review.VLM_STILL_LOCK_NAME)["shots"]["S02"]
        self.assertEqual(entry["historical_canon_generation"], saved)
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), ([], [], []))

    def test_resume_reuses_passing_stills_when_canon_failed(self):
        self.seed_reviews("S01")
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S01"])
        self.assertEqual(locked, ["S01", "S02", "S12"])
        self.assertEqual(reviewed, locked)

    def test_resume_reuses_passing_stills_when_canon_review_is_stale(self):
        self.seed_reviews("S12")
        path = vlm_review.VLM_STILL_LOCK_NAME
        reviews = self.read(path)
        reviews["shots"]["S01"]["review_version"] = -1
        self.write(path, reviews)
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S01", "S12"])
        self.assertEqual(locked, ["S01", "S02", "S12"])
        self.assertEqual(reviewed, locked)

    def test_resume_redraws_shot_with_mismatched_lock_evidence(self):
        self.seed_reviews(None)
        locks = self.read("qa/STILL-PRODUCT-LOCK.json")
        locks["shots"]["S02"]["evidence"] = locks["shots"]["S01"]["evidence"]
        self.write("qa/STILL-PRODUCT-LOCK.json", locks)
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S02"])
        self.assertEqual(locked, drawn)
        self.assertEqual(reviewed, drawn)

    def use_legacy_plan_with_end_still(self):
        automation._init_person(self.film, "auto")
        self.write("qa/source.json", {"path": "source.mp4", "duration": 6})
        self.write("qa/cuts.json", {"cuts": []})
        self.write("qa/source-regions.json", {
            "source_sha256": file_sha256(self.source),
            "segments": [{"t0": 0, "t1": 6, "kind": "product_demo"}],
            "text_regions": [],
            "product_regions": [
                {"t0": at, "t1": at + 2, "box": [0, 0, .4, height]}
                for at, height in ((0, .4), (2, .8), (4, .4))
            ],
        })
        for row in self.rows:
            del row["beat"]
        self.write(automation.PLAN_NAME, {"shots": self.rows})
        del self.lock_response["shot_size_delta"]
        self.lock_response["framing_match"] = True
        self.still_response["completed_action_match"] = True
        shutil.copyfile(self.ref, self.still("S02", "end"))

    def test_resume_reuses_valid_first_frame_pair(self):
        self.use_legacy_plan_with_end_still()
        history = self.seed_reviews("S12")
        self.assertTrue(any(item["shot"] == "S02" and item["kind"] == "end" for item in history))
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual(drawn, ["S12"])
        self.assertEqual(locked, drawn)
        self.assertEqual(reviewed, drawn)

    def test_resume_rebinds_legacy_pair_after_person_lock_digest_changes(self):
        self.use_legacy_plan_with_end_still()
        self.seed_reviews("S12")
        person_path = "qa/PERSON-LOCK.json"
        person = self.read(person_path)
        person["shots"]["S12"]["note"] = "New lock review for S12"
        self.write(person_path, person)
        _, drawn, locked, reviewed, _ = self.resume()
        self.assertEqual((drawn, locked, reviewed), (["S12"], ["S12"], ["S12"]))
        entry = self.read(vlm_review.VLM_STILL_LOCK_NAME)["shots"]["S02"]
        self.assertEqual(entry["person_lock_sha256"], file_sha256(self.film / person_path))
        self.assertEqual(entry["end"]["person_lock_sha256"], entry["person_lock_sha256"])

    def test_resume_redraws_first_frame_pair_with_bad_end_evidence(self):
        self.use_legacy_plan_with_end_still()
        for invalid in ("generation", "review"):
            with self.subTest(invalid=invalid):
                # Fresh attempt ledger per subcase so prior charges do not trip the hard cap.
                autorun = self.film / automation.REPORT_NAME
                if autorun.is_file():
                    autorun.unlink()
                self.seed_reviews(None)
                if invalid == "generation":
                    run = self.read(automation.STILL_RUN)
                    end = next(item for item in run["history"] if item["kind"] == "end")
                    end["generation"]["still_sha256"] = "stale"
                    self.write(automation.STILL_RUN, run)
                else:
                    reviews = self.read(vlm_review.VLM_STILL_LOCK_NAME)
                    reviews["shots"]["S02"]["end"]["review_version"] = -1
                    self.write(vlm_review.VLM_STILL_LOCK_NAME, reviews)
                _, drawn, locked, reviewed, _ = self.resume()
                self.assertEqual(drawn, ["S02", "S02"] if invalid == "generation" else ["S02"])
                self.assertEqual(locked, ["S02"])
                self.assertEqual(reviewed, drawn)


if __name__ == "__main__":
    unittest.main()
