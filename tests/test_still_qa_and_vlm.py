"""Unit tests for pre-H3 still geometry, comparison board, structured locks, and VLM review."""
from __future__ import annotations

import json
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


if __name__ == "__main__":
    unittest.main()
