import argparse
import base64
import contextlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import assemble_tools, h3_submit, pipeline, reference_clip, script_lint, shot_review, still_qa, video_qa, vlm_review


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pair_response(count, *, good=True):
    return {
        "action_match": [{"match": good or i != 2, "reason": "Hand position"} for i in range(count)],
        "framing_match": True,
        "source_product_frames": [],
        "source_text_frames": [],
    }


def product_response(count):
    return {
        "identity_ok": [True] * count, "size_vs_spec": ["match"] * count,
        "person_consistent": True, "no_baked_captions": True, "no_hallucinated_tags": True,
    }


class RepairWorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.film = Path(directory.name)
        self.row = {"id": "S01", "sec": 4, "t0": 0, "t1": 4, "silent": True, "job": "Show the product"}
        self.plan = self.film / "qa/REBEAT-PLAN.json"
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [self.row]})
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        write_json(self.film / "qa/source.json", {"path": "source.mp4", "duration": 8})
        write_json(self.film / "qa/cuts.json", {"cuts": [{"t": 4}]})
        write_json(self.film / "qa/source-regions.json", {
            "source_sha256": video_qa.file_sha256(source),
            "segments": [{"t0": 0, "t1": 4, "kind": "product_demo"}, {"t0": 4, "t1": 8, "kind": "platform_endcard"}],
            "text_regions": [{"t0": 1, "t1": 2, "box": [0.1, 0.1, 0.4, 0.2]}],
            "product_regions": [{"t0": 0, "t1": 4, "box": [0.1, 0.3, 0.6, 0.6]}],
        })

    def test_legacy_provider_cannot_authorize_assembly(self):
        video = self.film / "shots/S01.mp4"
        video.parent.mkdir()
        video.write_bytes(b"clip")
        sheet = self.film / "qa/sheet.jpg"
        sheet.write_bytes(b"sheet")
        report = {"shots": {"S01": {
            "reviewer": "vlm:user-eye", "status": "PASS", "shot_sha256": video_qa.file_sha256(video),
            "contact_sheet": "qa/sheet.jpg", "size_stable": True, "size_vs_spec": "match",
            **dict.fromkeys(("identity_intact", "no_baked_captions", "no_hallucinated_tags", "person_consistent"), True),
        }}}
        self.assertTrue(video_qa.validate_visual_lock_data(report, self.film, [self.row]))

    def test_beat_plan_rejects_platform_endcard(self):
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [{**self.row, "t0": 4, "t1": 8}]})
        self.assertTrue(any("platform_endcard" in error for error in pipeline.validate_beat_plan(self.plan)))

    def test_beat_plan_rejects_large_timing_gap_without_speed(self):
        plan = {"source_basis": "scene_merge", "shots": [{**self.row, "sec": 6}]}
        write_json(self.plan, plan)
        self.assertTrue(any("ref_speed" in error for error in pipeline.validate_beat_plan(self.plan)))
        plan["shots"][0]["ref_speed"] = 0.8
        write_json(self.plan, plan)
        self.assertEqual(pipeline.validate_beat_plan(self.plan), [])

    def test_h3_false_failure_uses_output_mp4(self):
        history = {"engine": {"outputs": {"node": {"images": [
            {"filename": "reference.mp4", "type": "input"},
            {"filename": "poster.png", "type": "output"},
            {"filename": "render.mp4", "type": "output"},
        ]}}}}
        self.assertEqual(h3_submit.output_video_from_history(history, "engine")["filename"], "render.mp4")

    def _assets(self):
        frames = self.film / "first-frames/h3"
        frames.mkdir(parents=True)
        self.still = frames / "S01-first.jpg"
        self.still.write_bytes(b"first")
        (self.film / "product.jpg").write_bytes(b"product")
        (self.film / "diagram.jpg").write_bytes(b"diagram")
        write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"], "size_diagram": "diagram.jpg"})
        write_json(self.film / "qa/SIZE-LOCK.json", {"physical_cm": {"w": 20, "h": 30, "d": 10}})
        video = self.film / "shots/S01.mp4"
        video.parent.mkdir()
        video.write_bytes(b"video")
        return video

    def _review(self, *, good=False):
        count = max(6, int(self.row["sec"]))

        def frame(_path, at, dest):
            dest.write_bytes(str(at).encode())
            return dest

        def sheet(items, dest, *, cols, work, bottom_row=None):
            dest.write_text(str([label for label, _ in items + (bottom_row or [])]))
            return dest

        with (
            mock.patch.object(shot_review, "extract_review_frame", side_effect=frame) as extract,
            mock.patch.object(shot_review, "build_review_sheet", side_effect=sheet),
            mock.patch.object(shot_review, "ffprobe_duration", return_value=self.row["sec"]),
            mock.patch.object(shot_review, "invoke_vlm", side_effect=[
                ({**pair_response(count, good=good), "verdict": "PASS"}, "codex:cli"),
                ({**product_response(count), "verdict": "FAIL"}, "codex:cli"),
            ]) as invoke,
        ):
            entry = shot_review.review_shot(self.film, "S01")
        self.assertEqual(extract.call_count, count * 2)
        self.assertEqual(invoke.call_count, 2)
        for call in invoke.call_args_list:
            self.assertEqual(len(call.args[0]), 1)
            self.assertNotIn("verdict", call.args[2]["properties"])
        return entry

    def _visual_errors(self, *, overrides=None):
        report = json.loads((self.film / video_qa.VISUAL_LOCK_NAME).read_text())
        return video_qa.validate_visual_lock_data(report, self.film, [self.row], overrides=overrides)

    def test_visual_gate_recomputes_after_status_edit_and_binds_provider_and_raw(self):
        self._assets()
        entry = self._review()
        path = self.film / video_qa.VISUAL_LOCK_NAME

        def edit(**change):
            write_json(path, {"shots": {"S01": {**entry, **change}}})

        self.assertEqual(entry["status"], "FAIL")
        self.assertIn("frame 3", self._visual_errors()[0])
        edit(status="PASS", issues=[])
        self.assertIn("differ from raw responses", self._visual_errors()[0])
        edit(provider="openai:forged")
        self.assertIn("differs from invoke_vlm", self._visual_errors()[0])
        edit(review_version=entry["review_version"] - 1)
        self.assertIn("review_version", self._visual_errors()[0])
        edit()
        raw = self.film / entry["raw"]["pair"]["path"]
        raw.write_bytes(raw.read_bytes() + b"\n")
        self.assertIn("raw response sha256 mismatch", self._visual_errors()[0])

    def test_true_pass_is_bound_to_shot_and_sheets(self):
        video = self._assets()
        entry = self._review(good=True)
        self.assertEqual(entry["status"], "PASS")
        self.assertEqual(self._visual_errors(), [])
        video.write_bytes(b"different")
        self.assertIn("shot_sha256 mismatch", self._visual_errors()[0])
        video.write_bytes(b"video")
        sheet = self.film / video_qa.CONTACT_DIR_NAME / f"S01-{entry['shot_sha256'][:12]}-pair.jpg"
        sheet.write_bytes(b"different")
        self.assertIn("pair_sheet_sha256 mismatch", self._visual_errors()[0])

    def test_frame_times_map_uniformly_into_source(self):
        row = {**self.row, "sec": 7.4, "t0": 2, "t1": 8}
        times = shot_review.frame_times(row, 8)
        self.assertEqual(len(times), 8)
        self.assertLess(times[0]["generated"], 0.2)
        self.assertGreater(times[-1]["generated"], 7.2)
        spacing = times[1]["generated"] - times[0]["generated"]
        for i, time in enumerate(times):
            self.assertAlmostEqual(time["source"], 2 + time["generated"] / 7.4 * 6)
            self.assertAlmostEqual(time["generated"], times[0]["generated"] + i * spacing)

    def test_shot_review_fails_for_each_required_check(self):
        pair, product = pair_response(6), product_response(6)
        for name, value in (
            ("framing_match", False), ("source_product_frames", [4]), ("source_text_frames", [3]),
            ("action_match", pair_response(6, good=False)["action_match"]),
        ):
            with self.subTest(name=name):
                status, _ = shot_review.shot_result({**pair, name: value}, product, 6)
                self.assertEqual(status, "FAIL")
        for name, value in (
            ("identity_ok", [True] * 5), ("identity_ok", [True, False] + [True] * 4),
            ("size_vs_spec", ["match"] * 5 + ["too_small"]), ("person_consistent", False),
            ("no_baked_captions", False), ("no_hallucinated_tags", False),
        ):
            with self.subTest(name=name, value=value):
                status, _ = shot_review.shot_result(pair, {**product, name: value}, 6)
                self.assertEqual(status, "FAIL")

    def test_source_detection_samples_and_classifies_in_one_call(self):
        source = self.film / "source.mp4"
        cuts = [{"t": 4}]
        response = {"segment_kinds": ["product_demo", "platform_endcard"], "text_regions": [], "product_regions": []}

        def frame(_source, _at, path):
            return path

        with (
            mock.patch.object(reference_clip, "extract_review_frame", side_effect=frame) as extract,
            mock.patch.object(reference_clip, "build_review_sheet", side_effect=lambda _cells, path, **_: path),
            mock.patch.object(vlm_review, "invoke_vlm", return_value=(response, "codex:cli")) as model,
        ):
            data = reference_clip.detect_source_regions(self.film, source, 8, cuts)
        self.assertEqual([item.args[1] for item in extract.call_args_list], [i * 0.5 for i in range(16)])
        model.assert_called_once()
        self.assertEqual(data["segments"][1], {"t0": 4, "t1": 8, "kind": "platform_endcard"})
        self.assertEqual(reference_clip.load_source_regions(self.film), data)
        source.write_bytes(b"other film")
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            reference_clip.load_source_regions(self.film)

    def test_stage_two_rejects_endcard_and_unassigned_dialogue(self):
        self.row = {**self.row, "silent": False, "vo": "Show how it works."}
        write_json(self.plan, {"shots": [self.row]})
        write_json(self.film / "qa/vo-density.json", {"source_chars": 0, "remake_chars": 14, "ratio": 0})
        vo = self.film / "qa/VO-REMAKE.md"
        for text in ("S01: Show how it works.\nS02: Search for the channel.", "S01: Show how it works.\nSearch for the channel."):
            with self.subTest(text=text):
                vo.write_text(text)
                self.assertTrue(any("outside" in err for err in pipeline.artifacts_present(self.film, "2_vo_adapt")[1]))
        vo.write_text("S01: Show how it works.")
        self.assertEqual(pipeline.artifacts_present(self.film, "2_vo_adapt"), (True, []))

    def test_ref_speed_rejects_out_of_range_and_illegal_clip_length(self):
        with self.assertRaisesRegex(ValueError, "ref_speed"):
            reference_clip.motion_timing({**self.row, "ref_speed": 1.3}, 4)
        with self.assertRaisesRegex(ValueError, "reference length"):
            reference_clip.motion_timing({**self.row, "ref_speed": 0.75}, 15)
        with self.assertRaisesRegex(ValueError, "source span"):
            reference_clip.motion_timing({**self.row, "ref_speed": 1.25}, 16)

    def _mode(self, mode):
        self.row = {**self.row, "generation_mode": {"mode": mode}}
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [self.row]})

    def test_motion_payload_separates_sources_from_product_and_limits_pictures(self):
        self._assets()
        self._mode("motion")
        clean = []
        for i in range(5):
            name = f"clean-{i}.jpg"
            (self.film / name).write_bytes(name.encode())
            clean.append(name)
        write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": clean, "size_diagram": "diagram.jpg"})

        def clip(_film, _row, path):
            path.write_bytes(b"motion")
            return path

        with mock.patch.object(h3_submit, "prepare_reference_clip", side_effect=clip):
            payload, _ = h3_submit.build_payload(self.film, "S01", 4)
        self.assertEqual([base64.b64decode(p) for p in payload["referenceImagesBase64"]],
                         [b"first", *[name.encode() for name in clean[:3]]])
        self.assertEqual([base64.b64decode(v) for v in payload["referenceVideosBase64"]], [b"motion"])
        self.assertIn("<Video 1>", payload["prompt"])
        self.assertNotIn("firstFrameBase64", payload)
        self.assertNotIn("referenceImageSize", payload)
        self.assertFalse(script_lint.lint_prompt("<Picture 1>", shot_id="S01", mode="motion")["ok"])
        self.assertTrue(script_lint.lint_prompt(payload["prompt"], shot_id="S01", mode="motion", silent=True)["ok"])

    def test_large_gap_payload_uses_start_end_and_clean_refs_only(self):
        self._assets()
        self._mode("first_frame")
        self.still.with_name("S01-end.jpg").write_bytes(b"end")
        with mock.patch.object(h3_submit, "prepare_reference_clip") as clip:
            payload, _ = h3_submit.build_payload(self.film, "S01", 4)
        clip.assert_not_called()
        self.assertNotIn("referenceVideosBase64", payload)
        self.assertEqual([base64.b64decode(p) for p in payload["referenceImagesBase64"]], [b"first", b"end", b"product"])
        self.assertIn("<Picture 2> shows the completed action", payload["prompt"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_reference_clip_blurs_only_detected_regions_at_their_times(self):
        source = self.film / "source.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=144x256:r=24:d=8",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
                        "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
        regions_path = self.film / "qa/source-regions.json"
        regions = json.loads(regions_path.read_text())
        regions["source_sha256"] = video_qa.file_sha256(source)
        write_json(regions_path, regions)
        text = reference_clip.prepare_reference_clip(self.film, self.row, self.film / "text.mp4")
        write_json(self.film / "qa/MOTION-CONFIG.json", {"source_product_blur": "box"})
        both = reference_clip.prepare_reference_clip(self.film, self.row, self.film / "both.mp4")
        write_json(regions_path, {**regions, "text_regions": [], "product_regions": []})
        plain = reference_clip.prepare_reference_clip(self.film, self.row, self.film / "plain.mp4")
        info = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(text)]
        ))["streams"]
        self.assertEqual([(row["codec_type"], row["width"], row["height"], row["r_frame_rate"]) for row in info],
                         [("video", 576, 1024, "24/1")])
        self.assertAlmostEqual(video_qa.ffprobe_duration(text), 4)
        faster = reference_clip.prepare_reference_clip(self.film, {**self.row, "ref_speed": 1.25}, self.film / "faster.mp4")
        self.assertAlmostEqual(video_qa.ffprobe_duration(faster), 3.2, delta=0.05)

        def pixel_distance(one, two, at, crop):
            frames = [
                subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
                                         "-frames:v", "1", "-vf", crop, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                for path in (one, two)
            ]
            return sum(abs(a - b) for a, b in zip(*frames)) / len(frames[0])

        text_box = "crop=200:150:62:118"
        product_box = "crop=310:450:65:342"
        self.assertGreater(pixel_distance(plain, text, 1.5, text_box), 5)
        self.assertLess(pixel_distance(plain, text, 0.5, text_box), 3)
        self.assertGreater(pixel_distance(text, both, 1.5, product_box), 5)

    def _mock_generation_media(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)

        def create(_source, _at, dest):
            dest.write_bytes(b"frame")
            return dest

        def sheet(_items, dest, **_kwargs):
            dest.write_bytes(b"sheet")
            return dest

        def clip(_film, _row, dest):
            dest.write_bytes(b"reference")
            return dest

        stack.enter_context(mock.patch.object(h3_submit, "pipeline_require"))
        stack.enter_context(mock.patch.object(h3_submit, "api_key", return_value="mock"))
        stack.enter_context(mock.patch.object(h3_submit, "prepare_reference_clip", side_effect=clip))
        stack.enter_context(mock.patch.object(h3_submit, "ffprobe_duration", return_value=4))
        stack.enter_context(mock.patch.object(h3_submit, "has_audio_stream", return_value=False))
        stack.enter_context(mock.patch.object(h3_submit.subprocess, "run"))
        stack.enter_context(mock.patch.object(shot_review, "ffprobe_duration", return_value=4))
        stack.enter_context(mock.patch.object(shot_review, "extract_review_frame", side_effect=create))
        stack.enter_context(mock.patch.object(shot_review, "build_review_sheet", side_effect=sheet))
        return stack

    def test_four_failed_submissions_are_archived_and_assembly_is_blocked(self):
        self._assets().unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        submissions = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                submissions.append(body["seed"])
                return json.dumps({"taskId": f"job-{len(submissions)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status": "SUCCEEDED"}'

        def model(_images, _prompt, schema, **_kwargs):
            return (pair_response(6, good=False) if schema == shot_review.PAIR_SCHEMA else product_response(6), "codex:cli")

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=model))
        stack.enter_context(mock.patch.object(assemble_tools, "_encode_trimmed_clip", side_effect=AssertionError("assembled rejected shot")))
        args = argparse.Namespace(film=self.film, shot=None, seed=31, provider="auto")
        self.assertNotEqual(pipeline.cmd_generate(args), 0)
        self.assertEqual(submissions, [31, 1031, 2031, 3031])
        path = self.film / h3_submit.FAILURES_NAME
        attempts = json.loads(path.read_text())["shots"]["S01"]
        self.assertEqual([attempt["seed"] for attempt in attempts], submissions)
        for attempt in attempts:
            self.assertTrue((self.film / attempt["candidate"]).is_file())
            self.assertIn("frame 3", attempt["issues"][0])
        self.assertIn("visual review failed", " ".join(pipeline.validate_h3(self.film)))
        with self.assertRaisesRegex(ValueError, "visual review failed"):
            assemble_tools.assemble_film(self.film, skip_gate=True)
        self.assertFalse((self.film / "qa/assemble-check.json").is_file())
        self.assertFalse(h3_submit.generate(self.film, base_seed=31)["ok"])
        self.assertEqual(len(submissions), 4)

    def test_successful_unchanged_shot_is_not_resubmitted(self):
        self._assets().unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        request = stack.enter_context(mock.patch.object(
            h3_submit, "req", side_effect=[b'{"taskId":"once"}', b'{"status":"SUCCEEDED"}', b'movie']
        ))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli")
        ]))
        self.assertTrue(h3_submit.generate(self.film)["complete"])
        self.assertEqual(h3_submit.generate(self.film)["skipped"], ["S01"])
        self.assertEqual(request.call_count, 3)

    def test_recovered_comfy_output_enters_normal_acceptance(self):
        video = self._assets()
        video.unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        req = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=[
            b'{"taskId":"job"}',
            b'{"status":"FAILED","engineTaskId":"engine","error":{"message":"reference_video_abc.mp4"}}',
        ]))
        history = {"engine": {"outputs": {"node": {"gifs": [
            {"filename": "reference.mp4", "type": "input"},
            {"filename": "render.mp4", "type": "output", "subfolder": "jobs"},
        ]}}}}
        responses = [json.dumps(history).encode(), b"recovered mp4"]

        def urlopen(_url, **_kwargs):
            response = mock.MagicMock()
            response.__enter__.return_value.read.return_value = responses.pop(0)
            return response

        comfy = stack.enter_context(mock.patch.object(h3_submit.urllib.request, "urlopen", side_effect=urlopen))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli")
        ]))
        self.assertTrue(h3_submit.generate(self.film)["complete"])
        self.assertEqual(req.call_count, 2)
        self.assertTrue(comfy.call_args_list[0].args[0].endswith("/history/engine"))
        self.assertIn("filename=render.mp4&subfolder=jobs&type=output", comfy.call_args_list[1].args[0])
        self.assertEqual(video.read_bytes(), b"recovered mp4")
        state = json.loads((self.film / "tasks/S01.task.json").read_text())
        self.assertTrue(state["recovered_from_comfy"])
        self.assertEqual(state["acceptance"], "PASS")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_override_leaves_failed_review_intact_and_is_in_stage_and_assembly(self):
        video = self._assets()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=144x256:r=24:d=4",
                        "-c:v", "libx264", str(video)], check=True)
        self._review()
        lock = self.film / video_qa.VISUAL_LOCK_NAME
        original = lock.read_bytes()
        with mock.patch.object(h3_submit, "pipeline_require"), mock.patch.object(
            h3_submit, "review_shot", side_effect=AssertionError("override reran VLM")
        ):
            outcome = pipeline.cmd_override_shot(argparse.Namespace(film=self.film, shot="S01", reason="Reviewed the action"))
            self.assertEqual(outcome, 0)
            self.assertTrue(h3_submit.accept_downloaded_shot(self.film, "S01")["ok"])
        override = json.loads((self.film / shot_review.OVERRIDE_NAME).read_text())["shots"]["S01"]
        self.assertEqual(override["by"], "human")
        self.assertEqual(lock.read_bytes(), original)
        self.assertEqual(json.loads(original)["shots"]["S01"]["status"], "FAIL")
        receipt = {}
        self.assertEqual(pipeline._validate_stage(self.film, "5_h3", record=True, state=receipt), [])
        self.assertEqual(receipt["human_override"], [override])
        with mock.patch.object(assemble_tools, "pipeline_require"):
            result = assemble_tools.assemble_film(self.film, allow_uncaptioned=True, width=144, height=256)
        self.assertEqual(result["human_override"], [override])
        self.assertEqual(json.loads((self.film / "qa/assemble-check.json").read_text())["human_override"], [override])
        self.assertEqual(lock.read_bytes(), original)
        write_json(self.film / shot_review.OVERRIDE_NAME, {"shots": {"S01": {**override, "review_raw_sha256": "wrong"}}})
        self.assertTrue(self._visual_errors())

    def test_provider_none_is_test_only(self):
        with mock.patch.dict(h3_submit.os.environ, {"REPLICA_TEST_ALLOW_NO_VLM": ""}):
            with self.assertRaisesRegex(ValueError, "review is required"):
                h3_submit.accept_downloaded_shot(self.film, "S01", vlm_provider="none")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_review_creates_two_real_sheets_with_mocked_vlm(self):
        video = self._assets()
        for path, color, duration in ((self.film / "source.mp4", "red", 8), (video, "blue", 4)):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            f"color={color}:s=144x256:r=24:d={duration}", "-c:v", "libx264", str(path)], check=True)
        for path, color in ((self.still, "white"), (self.film / "product.jpg", "green"), (self.film / "diagram.jpg", "gray")):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=144x256",
                            "-frames:v", "1", str(path)], check=True)
        widths = []

        def inspect(sheets, _prompt, schema, **_kwargs):
            self.assertEqual(len(sheets), 1)
            size = still_qa.probe_image(sheets[0])
            self.assertGreater(size["height"], 600)
            widths.append(size["width"])
            return (pair_response(6) if schema == shot_review.PAIR_SCHEMA else product_response(6), "openai:mock")

        with mock.patch.object(shot_review, "invoke_vlm", side_effect=inspect):
            self.assertEqual(shot_review.review_shot(self.film, "S01")["status"], "PASS")
        self.assertEqual(len(widths), 2)
        self.assertEqual(widths[0], widths[1])
        self.assertEqual(self._visual_errors(), [])

    def test_uncertain_submission_blocks_other_shots(self):
        task = self.film / "tasks/S01.task.json"
        write_json(task, {"state": "UNCERTAIN_SUBMIT", "task_id": None})
        with self.assertRaisesRegex(ValueError, "Active task exists"):
            h3_submit.active_task_guard(task.parent, task.with_name("S02.task.json"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_stage_gates_accept_a_mock_render_using_canon_scale(self):
        from replica_pipeline import person_lock, size_lock

        video = self._assets()
        source = self.film / "source.mp4"
        clip = self.film / "mock-h3.mp4"
        for path, color, duration in ((source, "red", 8), (clip, "blue", 4)):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            f"color={color}:s=144x256:r=24:d={duration}", "-c:v", "libx264", str(path)], check=True)
        video.unlink()
        for path, color in ((self.still, "white"), (self.film / "product.jpg", "green"), (self.film / "diagram.jpg", "gray")):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=576x1024",
                            "-frames:v", "1", str(path)], check=True)
        write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"]})
        source_json = self.film / "qa/source.json"
        write_json(source_json, {**json.loads(source_json.read_text()), "silent_source": True})
        regions = self.film / "qa/source-regions.json"
        write_json(regions, {**json.loads(regions.read_text()), "source_sha256": video_qa.file_sha256(source)})
        (self.film / "qa/presenter-place.md").write_text("A presenter at a table.")
        (self.film / "qa/VO-REMAKE.md").write_text("")
        write_json(self.film / "qa/vo-density.json", {"source_chars": 0, "remake_chars": 0, "ratio": 0})
        self.row.update(hook="Show the product", hook_end_sec=1)
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [self.row]})
        pipeline.save(self.film, pipeline.blank_state("test"))
        for stage in pipeline.STAGE_ORDER[:3]:
            self.assertEqual(pipeline.cmd_set(argparse.Namespace(film=self.film, stage=stage, status="pass", note="")), 0)

        canon = str(self.still.relative_to(self.film))
        size = size_lock.build_size_lock(source="first_frame", canon_still=canon, shots={})
        size_lock.write_size_lock(self.film, size_lock.apply_size_review(size, "S01", mode="detail", film=self.film))
        person = person_lock.build_person_lock(canon_still=canon, shots={},
                                              traits=dict.fromkeys(person_lock.REQUIRED_TRAITS, "fixed"))
        person_lock.write_person_lock(self.film, person_lock.apply_person_review(person, "S01", film=self.film))
        write_json(self.film / still_qa.PRODUCT_LOCK_NAME,
                   still_qa.apply_product_review(self.film, still_qa.build_product_lock(), "S01"))
        still_qa.build_still_comparison_sheet(self.film)
        still_response = {**dict.fromkeys(vlm_review.STILL_FLAGS, True), "clean_refs_ok": [True],
                          "product_box": [0.1, 0.3, 0.6, 0.6], "issues": []}
        with mock.patch.object(vlm_review, "invoke_vlm", return_value=(still_response, "codex:cli")):
            vlm_review.review_still_with_vlm(self.film, "S01")
        self.assertEqual(pipeline.cmd_set(argparse.Namespace(film=self.film, stage="4_stills", status="pass", note="")), 0)
        self.assertTrue(script_lint.lint_film_prompts(self.film)["ok"])

        with (
            mock.patch.object(h3_submit, "api_key", return_value="mock"),
            mock.patch.object(h3_submit, "req", side_effect=[
                b'{"taskId":"job"}', b'{"status":"SUCCEEDED"}', clip.read_bytes()
            ]),
            mock.patch.object(shot_review, "invoke_vlm", side_effect=[
                (pair_response(6), "codex:cli"), (product_response(6), "codex:cli")
            ]),
        ):
            args = argparse.Namespace(film=self.film, shot=None, seed=83, provider="auto")
            self.assertEqual(pipeline.cmd_generate(args), 0)
        self.assertEqual(pipeline.load(self.film)["stages"]["5_h3"]["human_override"], [])
        result = assemble_tools.assemble_film(self.film, allow_uncaptioned=True, width=144, height=256)
        self.assertEqual(result["human_override"], [])
        self.assertTrue(Path(result["captioned"]).is_file())
