import argparse
import base64
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from urllib.error import HTTPError
from pathlib import Path
from unittest import mock

from replica_pipeline import automation, asr_verify, assemble_tools, candidates, config, h3_submit, pipeline, reference_clip, review_gallery, script_lint, shot_review, spoken_normalize, still_qa, video_qa, vlm_review


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pair_response(count, *, good=True):
    return {
        "action_match": [{"aligned": good or i != 2, "earlier": False, "later": False, "reason": "Hand position"}
                         for i in range(count)],
        "framing_match": True,
        "source_product_frames": [],
        "source_text_frames": [], "issues": [],
    }


def product_response(count):
    return {
        "identity_ok": [True] * count, "issues": [],
        "scale": [{"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None} for _ in range(count)],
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

    def _review(self, *, good=False, pair=None, product=None, malformed_pairs=()):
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
                *((item, "codex:cli") for item in malformed_pairs),
                ({**(pair or pair_response(count, good=good)), "verdict": "PASS"}, "codex:cli"),
                ({**(product or product_response(count)), "verdict": "FAIL"}, "codex:cli"),
            ]) as invoke,
        ):
            entry = shot_review.review_shot(self.film, "S01")
        self.assertGreater(extract.call_count, count * 2)
        self.assertEqual(invoke.call_count, len(malformed_pairs) + 2)
        for call in invoke.call_args_list:
            self.assertEqual(len(call.args[0]), 1)
            self.assertNotIn("verdict", call.args[2]["properties"])
        self.pair_prompt = invoke.call_args_list[0].args[1]
        return entry

    def test_malformed_action_response_retries_on_same_video_and_retains_evidence(self):
        video = self._assets()
        malformed = pair_response(6)
        malformed["action_match"][0]["earlier"] = True
        entry = self._review(malformed_pairs=[malformed])
        self.assertEqual(entry["status"], "FAIL")
        self.assertIn("frame 3: action_match failed", entry["issues"][0])
        self.assertEqual(entry["shot_sha256"], video_qa.file_sha256(video))
        binding, = entry["invalid_pair_attempts"]
        receipt = self.film / binding["path"]
        self.assertEqual(binding["sha256"], video_qa.file_sha256(receipt))
        evidence = json.loads(receipt.read_text())
        self.assertEqual(evidence["response"], malformed)
        self.assertEqual(evidence["inputs"]["pair_sheet_sha256"], entry["pair_sheet_sha256"])
        self.assertIn("earlier", evidence["inputs"]["validation_error"])

    def test_persistent_malformed_action_response_cannot_write_visual_review(self):
        self._assets()
        malformed = pair_response(6)
        malformed["action_match"][0]["earlier"] = True
        with self.assertRaisesRegex(ValueError, "return false for SKIP: earlier"):
            self._review(malformed_pairs=[malformed] * shot_review.PAIR_REVIEW_ATTEMPTS)
        self.assertFalse((self.film / video_qa.VISUAL_LOCK_NAME).exists())
        receipts = list((self.film / vlm_review.RAW_DIR).glob("*-pair-invalid-*.json"))
        self.assertEqual(len(receipts), shot_review.PAIR_REVIEW_ATTEMPTS)

    def test_other_beat_uses_target_job_for_fresh_and_saved_reviews(self):
        video = self._assets()
        self.row.update(
            sec=.9, t0=5, t1=5.9, closeness="other", adaptation_reason="",
            job=("Medium rear shot in the naturally window-lit light-gray studio. The young adult woman with "
                 "shoulder-length black hair, a plain light-blue knit top and off-white trousers starts centered "
                 "with the full pink checked backpack visible on her shoulders. She takes a step away from the "
                 "camera along the light wood table, showing the bag's outline and how it sits against her back."),
            beat={"t0": 5, "t1": 5.9, "shot_size": "medium", "subject": "人物和背包",
                  "intent": "让观众看清背包的上身轮廓和户外使用场景。",
                  "action_category": "背包上身展示", "presenter_visible": True, "product_visible": True},
        )
        self._mode("beat")
        issue = shot_review.review_policy.issue(
            "beat_intent",
            "The studio plan is followed and the worn backpack's outline and fit are clearly visible, "
            "but the outdoor use scene from the source beat is missing.",
            "Show outdoor use.", "blocking",
        )
        response = {
            **product_response(6), **dict.fromkeys(shot_review.BEAT_FLAGS, True),
            "beat_intent_shown": False, "opening_composition_match": True, "shot_size_delta": 0,
            "product_visible": [True] * 6, "issues": [issue],
        }
        stack = self._mock_generation_media()
        stack.enter_context(mock.patch.object(shot_review, "ffprobe_duration", return_value=.9))
        invoke = stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", return_value=(response, "codex:test")))

        entry = shot_review.review_shot(self.film, "S01", candidate_video=video)

        prompt = invoke.call_args.args[1]
        self.assertIn("Judge beat_intent against the target job", prompt)
        self.assertNotIn("Show this visual result: " + self.row["beat"]["intent"], prompt)
        self.assertEqual(entry["failure_categories"], [])
        self.assertEqual(shot_review.checked_review(self.film, self.row, entry, video=video), ("PASS", []))

        inputs = shot_review._beat_inputs(self.film, self.row, video, *shot_review._beat_refs(self.film, "S01"))
        inputs["beat_sheet_sha256"] = entry["beat_sheet_sha256"]
        old_decision = shot_review.beat_decision(response, {**inputs, "closeness": "own"})
        self.assertEqual(old_decision["failure_categories"], ["beat_intent"])
        old_entry = {**entry, **old_decision}
        self.assertEqual(shot_review.checked_review(self.film, self.row, old_entry, video=video), ("PASS", []))
        with self.assertRaisesRegex(ValueError, "verdict or issues differ"):
            shot_review.checked_review(self.film, self.row, {**old_entry, "issues": ["unbound evidence"]}, video=video)

        for job in ("Show the backpack in an outdoor setting.", "在户外展示背包上身轮廓。"):
            with self.subTest(job=job):
                decision = shot_review.beat_decision(response, {**inputs, "job": job})
                self.assertIn("beat_intent", decision["failure_categories"])
        for evidence in (
            "影棚计划已做到，背包的上身轮廓和贴合清楚可见，只缺源节拍的户外使用场景。",
            "影棚计划已做到，背包轮廓可见，但没有展示源节拍要求的户外使用场景。",
            "The studio plan is followed and backpack fit is clear, but no mountain trail is visible.",
            "No woodland scene is shown, but the studio plan is followed and the backpack outline is clear.",
            "The backpack outline is visible and the clip follows the studio plan, but the clip never depicts "
            "the outdoor usage context called for in the source intent.",
        ):
            with self.subTest(evidence=evidence):
                decision = shot_review.beat_decision({**response, "issues": [{**issue, "evidence": evidence}]}, inputs)
                self.assertEqual(decision["failure_categories"], [])
        for evidence in (
            "No outdoor scene is visible.",
            "The studio plan is followed, but the backpack is off her shoulders.",
            "The studio plan is followed, but the outdoor scene and the backpack outline are missing.",
            "The studio plan is followed, but the strap fit is obscured. Only the outdoor scene is missing.",
        ):
            with self.subTest(evidence=evidence):
                decision = shot_review.beat_decision({**response, "issues": [{**issue, "evidence": evidence}]}, inputs)
                self.assertIn("beat_intent", decision["failure_categories"])

    def _propose(self, adaptations, *shots, provider="codex:cli"):
        with (
            mock.patch("replica_pipeline.action_adaptations.extract_review_frame", side_effect=lambda *args: args[-1]),
            mock.patch("replica_pipeline.action_adaptations.build_review_sheet", side_effect=lambda _, path, **kw: path),
            mock.patch("replica_pipeline.action_adaptations.invoke_vlm",
                       return_value=({"action_adaptations": adaptations}, provider)) as invoke,
        ):
            with mock.patch("sys.argv", ["replica_pipeline", "propose-adaptations", str(self.film), "--provider", "codex",
                                         *sum((["--shot", sid] for sid in shots), [])]):
                code = pipeline.main()
        return code, invoke

    def test_proposals_bind_raw_output_to_current_plan_and_invalidate_stages(self):
        self._assets()
        state = pipeline.blank_state("test")
        for stage in pipeline.STAGE_ORDER:
            state["stages"][stage].update(status="pass", inputs={"old": True})
        pipeline.save(self.film, state)
        self.assertIn("propose-adaptations", " ".join(pipeline.artifacts_present(self.film, "3_beat_plan")[1]))
        self.row["product_conflict_note"] = "The structured bag cannot fold."
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [self.row]})
        adaptation = {"t0": 0, "t1": .5, "source_action": "Fold the soft bag",
                      "replacement_action": "Hold the backpack upright", "reason": "Rigid shell"}
        code, invoke = self._propose([adaptation], "S01")
        self.assertEqual(code, 0)
        self.assertIn(self.row["product_conflict_note"], invoke.call_args.args[1])
        self.assertIn((self.film / "product.jpg").resolve(), invoke.call_args.args[0])
        self.assertEqual(pipeline.artifacts_present(self.film, "3_beat_plan"), (True, []))
        self.assertTrue(all(pipeline.load(self.film)["stages"][stage]["status"] == "pending"
                            for stage in pipeline.STAGE_ORDER[2:]))
        plan = script_lint.read_strict_json(self.plan)
        row = plan["shots"][0]
        self.assertEqual(row["action_adaptations"], [adaptation])
        proposal = row["action_adaptation_proposal"]
        self.assertEqual(proposal["proposed_by"], "codex:cli")
        self.assertTrue(proposal["raw"]["path"].startswith("qa/vlm-raw/"))
        row["generation_mode"] = {"mode": "motion"}
        write_json(self.plan, plan)
        self.assertEqual(pipeline.artifacts_present(self.film, "3_beat_plan"), (True, []))
        row["job"] = "Lift the product"
        write_json(self.plan, plan)
        self.assertIn("propose-adaptations", " ".join(pipeline.artifacts_present(self.film, "3_beat_plan")[1]))
        row["job"] = self.row["job"]
        write_json(self.plan, plan)
        raw = self.film / proposal["raw"]["path"]
        raw.write_bytes(raw.read_bytes() + b"\n")
        self.assertIn("raw response sha256 mismatch", " ".join(pipeline.artifacts_present(self.film, "3_beat_plan")[1]))

    def test_stage_three_requires_proposal_for_each_shot(self):
        self._assets()
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [
            {**self.row, "sec": 2, "t1": 2},
            {**self.row, "id": "S02", "sec": 2, "t0": 2},
        ]})
        self.assertEqual(self._propose([], "S01")[0], 0)
        self.assertFalse(pipeline.artifacts_present(self.film, "3_beat_plan")[0])
        self.assertEqual(self._propose([], "S02")[0], 0)
        self.assertEqual(pipeline.artifacts_present(self.film, "3_beat_plan"), (True, []))

    def test_proposal_rejects_malformed_ranges_and_provider(self):
        self._assets()
        adaptation = {"t0": 0, "t1": 0.8, "source_action": "Fold the soft bag",
                      "replacement_action": "Hold the backpack upright", "reason": "Rigid shell"}
        for invalid in ([{**adaptation, "t0": -0.1}], [{**adaptation, "t1": 4.1}],
                        [{**adaptation, "t1": 1.61}], [adaptation, {**adaptation, "t0": 0.7, "t1": 1.5}],
                        [adaptation, {**adaptation, "t0": 0.85, "t1": 1.7}],
                        [{**adaptation, "reason": " "}]):
            with self.subTest(invalid=invalid):
                self.assertNotEqual(self._propose(invalid)[0], 0)
        self.assertNotEqual(self._propose([], provider="fake:cli")[0], 0)
        self.assertNotIn("action_adaptations", script_lint.read_strict_json(self.plan)["shots"][0])
        self.assertEqual(self._propose([adaptation, {**adaptation, "t0": 0.8, "t1": 1.6}])[0], 0)
        self.assertEqual(pipeline.artifacts_present(self.film, "3_beat_plan"), (True, []))

    def test_declared_adaptation_is_in_prompt_and_limited_to_its_source_range(self):
        self._assets()
        self.row.update(t0=0.25, t1=4.25, generation_mode={"mode": "motion"})
        write_json(self.plan, {"source_basis": "scene_merge", "shots": [self.row]})
        adaptation = {"t0": 0, "t1": 0.5, "source_action": "Fold the soft bag",
                      "replacement_action": "Hold the backpack upright", "reason": "Rigid shell"}
        self.assertEqual(self._propose([adaptation])[0], 0)
        self.row = script_lint.read_strict_json(self.plan)["shots"][0]
        prompt = h3_submit.shot_prompt(self.film, self.row, "motion", 2)
        self.assertIn("From 0–0.5 s follow <Video 1>'s timing and camera but perform: Hold the backpack upright instead of Fold the soft bag.", prompt)
        self.assertIn("No on-screen text or subtitles of any kind.", prompt)
        self.assertIn("Product-specific content focus: Show the product", prompt)
        self.assertTrue(script_lint.lint_film_prompts(self.film)["ok"])
        with mock.patch.object(h3_submit, "shot_prompt", return_value="<Video 1> <Picture 1>"):
            self.assertFalse(script_lint.lint_film_prompts(self.film)["ok"])
            self.assertFalse(pipeline.artifacts_present(self.film, "3_beat_plan")[0])
        entry = self._review(good=True)
        self.assertIn("Hold the backpack upright", self.pair_prompt)
        self.assertEqual(entry["review_version"], shot_review.REVIEW_VERSION)
        self.assertEqual([frame["adapted"] for frame in entry["frames"]], [True, False, False, False, False, False])
        self.assertEqual(self._visual_errors(), [])
        report = review_gallery.collect_film_review(self.film, out_dir=self.film)
        self.assertEqual(report["shots"][0]["action_adaptations"], [adaptation])
        self.assertIn("Hold the backpack upright", review_gallery.render_review_html([report]))
        pair = pair_response(6)
        pair["action_match"][1].update(aligned=False, earlier=True)
        with self.assertRaisesRegex(ValueError, "invalid per-frame action_match"):
            self._review(malformed_pairs=[pair] * shot_review.PAIR_REVIEW_ATTEMPTS)
        product = {**product_response(6), "no_baked_captions": False}
        self.assertIn("no_baked_captions=false", self._review(good=True, product=product)["issues"])

    def test_temporal_review_finds_neighbor_matches_and_rejects_reordering(self):
        self._assets()
        pair = pair_response(6)
        pair["action_match"][2].update(aligned=False, earlier=True)
        entry = self._review(pair=pair)
        self.assertEqual(entry["status"], "PASS")
        self.assertAlmostEqual(entry["frames"][2]["matched_source"], entry["frame_times"][2]["source"] - 0.5)
        self.assertEqual(self._visual_errors(), [])
        pair["action_match"][1].update(aligned=False, later=True)
        self.assertIn("out of source order", " ".join(self._review(pair=pair)["issues"]))
        self.assertTrue(self._visual_errors())
        pair["action_match"][1]["aligned"] = True
        self.assertEqual(self._review(pair=pair)["status"], "PASS")

    def _visual_errors(self):
        report = json.loads((self.film / video_qa.VISUAL_LOCK_NAME).read_text())
        return video_qa.validate_visual_lock_data(report, self.film, [self.row])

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
        sheet = self.film / video_qa.CONTACT_DIR_NAME / f"S01-{entry['review_id']}-pair.jpg"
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
        windows = shot_review.action_windows(self.row, shot_review.frame_times(self.row, 8))
        for name, value in (
            ("framing_match", False), ("source_product_frames", [4]), ("source_text_frames", [3]),
            ("action_match", pair_response(6, good=False)["action_match"]),
        ):
            with self.subTest(name=name):
                decision = shot_review.shot_decision({**pair, name: value}, product, windows, {})
                self.assertEqual(decision["verdict"], "FAIL")
        for name, value in (
            ("identity_ok", [True, False] + [True] * 4),
            ("scale", [{**product["scale"][0], "measurements": [{"dimension": "height", "cue": "hand_width", "ratio": 1}]}] * 6),
            ("scale", [{**product["scale"][0], "carry": "unnatural"}] + product["scale"][1:]),
            ("person_consistent", False),
            ("no_baked_captions", False), ("no_hallucinated_tags", False),
        ):
            with self.subTest(name=name, value=value):
                decision = shot_review.shot_decision(pair, {**product, name: value}, windows, {"physical_cm": {"h": 27}})
                self.assertEqual(decision["verdict"], "FAIL")
        with self.assertRaisesRegex(ValueError, "per-frame identity_ok"):
            shot_review.shot_decision(pair, {**product, "identity_ok": [True] * 5}, windows, {})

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

    def test_source_regions_clamp_rounding_and_record_dropped_zero_area(self):
        source = self.film / "source.mp4"
        response = {"segment_kinds": ["product_demo", "platform_endcard"], "product_regions": [],
                    "text_regions": [{"t0": 7, "t1": 8.002, "box": [-0.001, 0.9, 0.5, 0.102]},
                                     {"t0": 1, "t1": 2, "box": [0.2, 0.2, 0, 0.1]}]}
        with (
            mock.patch.object(reference_clip, "extract_review_frame", side_effect=lambda _src, _at, path: path),
            mock.patch.object(reference_clip, "build_review_sheet", side_effect=lambda _cells, path, **_: path),
            mock.patch.object(vlm_review, "invoke_vlm", return_value=(response, "codex:cli")) as model,
        ):
            data = reference_clip.detect_source_regions(self.film, source, 8, [{"t": 4}])
        model.assert_called_once()
        self.assertEqual(data["text_regions"], [{"t0": 7, "t1": 8, "box": [0, 0.9, 0.499, 0.1]}])
        self.assertTrue(any("zero-area" in note for note in data["normalization_notes"]))
        raw = vlm_review.bound_raw_path(self.film, data)
        self.assertEqual(json.loads(raw.read_text())["response"], response)
        self.assertEqual(reference_clip.load_source_regions(self.film), data)
        data["normalization_notes"] = []
        write_json(self.film / reference_clip.SOURCE_REGIONS_NAME, data)
        with self.assertRaisesRegex(ValueError, "differs from raw VLM response"):
            reference_clip.load_source_regions(self.film)

    def test_source_regions_retry_with_validation_feedback_and_fail_closed(self):
        source = self.film / "source.mp4"
        good = {"segment_kinds": ["product_demo", "platform_endcard"], "product_regions": [], "text_regions": []}
        bad = {**good, "text_regions": [{"t0": 0, "t1": 2, "box": [0.9, 0.2, 0.3, 0.1]}]}
        malformed = {**good, "text_regions": [{"t0": 2, "t1": 1, "box": [0.1, 0.2, 0, 0.1]}]}
        path = self.film / reference_clip.SOURCE_REGIONS_NAME
        for responses in ((bad, malformed, good), (bad, malformed, bad)):
            with (
                self.subTest(recovered=responses[-1] is good),
                mock.patch.object(reference_clip, "extract_review_frame", side_effect=lambda _src, _at, path: path),
                mock.patch.object(reference_clip, "build_review_sheet", side_effect=lambda _cells, path, **_: path),
                mock.patch.object(vlm_review, "invoke_vlm",
                                  side_effect=[(r, "codex:cli") for r in responses]) as model,
            ):
                previous = path.read_bytes()
                if responses[-1] is good:
                    data = reference_clip.detect_source_regions(self.film, source, 8, [{"t": 4}])
                    self.assertEqual(reference_clip.load_source_regions(self.film), data)
                    self.assertEqual(data["text_regions"], [])
                else:
                    with self.assertRaisesRegex(ValueError, r"3 attempts.*text_regions\[0\].*box"):
                        reference_clip.detect_source_regions(self.film, source, 8, [{"t": 4}])
                    self.assertEqual(path.read_bytes(), previous)
                self.assertEqual(model.call_count, 3)
                self.assertRegex(model.call_args_list[1].args[1], r"text_regions\[0\].*box")
                self.assertRegex(model.call_args_list[2].args[1], r"text_regions\[0\].*time")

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

    def test_h3_size_precedence(self):
        with mock.patch.dict(os.environ, clear=True):
            self.assertEqual(config.motion_config(self.film).get("h3_size"), {"width": 576, "height": 1024})
            os.environ["REPLICA_H3_SIZE"] = "480x864"
            self.assertEqual(config.motion_config(self.film).get("h3_size"), {"width": 480, "height": 864})
            path = self.film / config.MOTION_CONFIG_NAME
            size = {"width": 640, "height": 1152}
            for value in ("640x1152", size):
                with self.subTest(value=value):
                    write_json(path, {"h3_size": value})
                    self.assertEqual(config.motion_config(self.film).get("h3_size"), size)
            os.environ["REPLICA_H3_SIZE"] = "invalid"
            self.assertEqual(config.motion_config(self.film).get("h3_size"), size)

    def test_h3_size_rejects_invalid_overrides(self):
        path = self.film / config.MOTION_CONFIG_NAME
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "576x1024"}):
            for value in ("", "480x853", "0x864", "480x2080", "864x480", "480x480", None,
                          {"width": 480}, {"width": "480", "height": 864}, {"width": 480.0, "height": 864},
                          {"width": True, "height": 864}, {"width": 480, "height": 864, "other": 1}):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "h3_size"):
                    write_json(path, {"h3_size": value})
                    config.motion_config(self.film)
        path.unlink()
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": ""}):
            with self.assertRaisesRegex(ValueError, "REPLICA_H3_SIZE"):
                config.motion_config(self.film)

    def test_motion_payload_separates_sources_from_product_and_limits_pictures(self):
        self._assets()
        self._mode("motion")
        clean = []
        for i in range(5):
            name = f"clean-{i}.jpg"
            (self.film / name).write_bytes(name.encode())
            clean.append(name)
        write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": clean, "size_diagram": "diagram.jpg"})

        def clip(_film, _row, path, **kwargs):
            path.write_bytes(b"motion")
            return path

        write_json(self.film / config.MOTION_CONFIG_NAME, {"h3_size": "640x1152"})
        with mock.patch.object(h3_submit, "prepare_reference_clip", side_effect=clip):
            payload, meta = h3_submit.build_payload(self.film, "S01", 4)
        self.assertEqual((payload["width"], payload["height"]), (640, 1152))
        self.assertEqual(meta["h3_size"], {"width": 640, "height": 1152})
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
    def test_reference_clip_masks_full_caption_bands_and_local_logos_at_their_times(self):
        source = self.film / "source.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=144x256:r=24:d=8",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
                        "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
        regions_path = self.film / "qa/source-regions.json"
        regions = json.loads(regions_path.read_text())
        regions["source_sha256"] = video_qa.file_sha256(source)
        regions["text_regions"].extend([
            {"t0": 1, "t1": 2, "box": [0.25, 0.78, 0.5, 0.05]},
            {"t0": 1, "t1": 2, "box": [0.01, 0.52, 0.12, 0.08]},
        ])
        write_json(regions_path, regions)
        write_json(self.film / config.MOTION_CONFIG_NAME, {"h3_size": "576x1024"})
        text = reference_clip.prepare_reference_clip(self.film, self.row, self.film / "text.mp4")
        write_json(self.film / config.MOTION_CONFIG_NAME, {"h3_size": "576x1024", "source_product_blur": "box"})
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
        product_box = "crop=310:350:85:342"
        self.assertGreater(pixel_distance(plain, text, 1.5, text_box), 5)
        self.assertLess(pixel_distance(plain, text, 0.5, text_box), 3)
        self.assertGreater(pixel_distance(plain, text, 0.9, text_box), 5)
        self.assertGreater(pixel_distance(plain, text, 2.1, text_box), 5)
        self.assertGreater(pixel_distance(text, both, 1.5, product_box), 5)
        for band in ("crop=576:24:0:109", "crop=576:24:0:786", "crop=576:24:0:840"):
            pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", "1.5", "-i", str(text),
                                              "-frames:v", "1", "-vf", band, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
            self.assertLessEqual(max(pixels), 5, band)
        self.assertGreater(pixel_distance(plain, text, 1.5, "crop=55:75:0:533"), 5)
        self.assertLess(pixel_distance(plain, text, 1.5, "crop=90:75:470:533"), 3)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_motion_payload_embeds_reference_at_request_size(self):
        self._assets()
        self._mode("motion")
        source = self.film / "source.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=144x256:r=24:d=8",
                        "-c:v", "libx264", str(source)], check=True)
        path = self.film / reference_clip.SOURCE_REGIONS_NAME
        write_json(path, {**json.loads(path.read_text()), "source_sha256": video_qa.file_sha256(source)})
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "480x864"}):
            payload, _ = h3_submit.build_payload(self.film, "S01", 4)
        clip = self.film / "sent-reference.mp4"
        clip.write_bytes(base64.b64decode(payload["referenceVideosBase64"][0]))
        dimensions = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                             "stream=width,height", "-of", "csv=p=0", str(clip)], text=True).strip()
        self.assertEqual(dimensions, "480,864")
        self.assertEqual((payload["width"], payload["height"]), (480, 864))

    def _mock_generation_media(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)

        def create(_source, _at, dest):
            dest.write_bytes(b"frame")
            return dest

        def sheet(_items, dest, **_kwargs):
            dest.write_bytes(b"sheet")
            return dest

        def clip(_film, _row, dest, **kwargs):
            dest.write_bytes(b"reference")
            return dest

        stack.enter_context(mock.patch.object(h3_submit, "pipeline_require"))
        stack.enter_context(mock.patch.object(h3_submit, "api_key", return_value="mock"))
        stack.enter_context(mock.patch.object(h3_submit, "prepare_reference_clip", side_effect=clip))
        stack.enter_context(mock.patch.object(h3_submit, "ffprobe_duration", return_value=4))
        stack.enter_context(mock.patch.object(h3_submit, "has_audio_stream", return_value=False))
        stack.enter_context(mock.patch.object(asr_verify, "has_audio_stream", return_value=False))
        stack.enter_context(mock.patch.object(h3_submit.subprocess, "run"))
        stack.enter_context(mock.patch.object(h3_submit.artifact_io, "validate_video_file"))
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
            # Soft action_match alone is now eligible for SOFT_ACTION keep; force a hard
            # identity miss so all MAX_ATTEMPTS takes stay rejected and assembly-blocked.
            if schema == shot_review.PAIR_SCHEMA:
                return pair_response(6), "codex:cli"
            product = product_response(6)
            product["identity_ok"] = [False] * 6
            return product, "codex:cli"

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=model))
        stack.enter_context(mock.patch.object(assemble_tools, "_encode_trimmed_clip", side_effect=AssertionError("assembled rejected shot")))
        args = argparse.Namespace(film=self.film, shot=None, seed=31, provider="auto")
        self.assertNotEqual(pipeline.cmd_generate(args), 0)
        n = h3_submit.MAX_ATTEMPTS
        self.assertEqual(submissions, [31 + 1000 * i for i in range(n)])
        path = self.film / h3_submit.FAILURES_NAME
        attempts = json.loads(path.read_text())["shots"]["S01"]
        self.assertEqual([attempt["seed"] for attempt in attempts], submissions)
        for attempt in attempts:
            self.assertTrue((self.film / attempt["candidate"]).is_file())
            self.assertTrue(any("identity" in str(issue).lower() or "frame" in str(issue).lower()
                                for issue in attempt["issues"]))
        self.assertIn("visual review failed", " ".join(pipeline.validate_h3(self.film)))
        # skip_gate bypasses acceptance gates by design; gate-on assemble must still refuse.
        with mock.patch.object(assemble_tools, "pipeline_require",
                               side_effect=ValueError("visual review failed: identity")):
            with self.assertRaisesRegex(ValueError, "visual review failed"):
                assemble_tools.assemble_film(self.film)
        self.assertFalse((self.film / "qa/assemble-check.json").is_file())
        self.assertFalse(h3_submit.generate(self.film, base_seed=31)["ok"])
        self.assertEqual(len(submissions), n)

    def _accepted_beat_with_dialogue(self):
        video = self._assets()
        self.row.update(beat={"shot_size": "medium"}, spoken="往里看。", silent=False,
                        job="Tilt the bag open as she says the scripted line.")
        self._mode("beat")
        _, _, _, meta = h3_submit._generation_inputs(self.film, self.row, beat_version=8)
        sid = self.row["id"]
        asr = self.film / "qa/asr" / f"{sid}.json"
        write_json(asr, {"words": []})
        asr_sha, video_sha = map(video_qa.file_sha256, (asr, video))
        task = self.film / "tasks" / f"{sid}.task.json"
        write_json(task, {**meta, "task_id": "accepted-take", "state": "DOWNLOADED", "acceptance": "PASS",
                          "technical_decode": "PASS", "sha256": video_sha, "acceptance_asr_sha256": asr_sha,
                          "duration_requested": self.row["sec"]})
        write_json(self.film / "qa/H3-MEANING.json", {"shots": {sid: {
            "asr_path": str(asr.relative_to(self.film)), "expected_spoken": self.row["spoken"], "verdict": "PASS",
            "asr_sha256": asr_sha, "video_sha256": video_sha}}})
        self.row["job"] = "Tilt the bag open as she says 「往里看。」."
        write_json(self.plan, {"shots": [self.row]})
        return task, meta

    def _reviewed_accepted_beat(self, *, recognized=None):
        task, _ = self._accepted_beat_with_dialogue()
        sid = self.row["id"]
        self.row.update(beat={"shot_size": "medium", "t0": 0, "t1": 4, "product_visible": True},
                        closeness="other", adaptation_reason="")
        write_json(self.plan, {"shots": [self.row]})
        write_json(self.film / "qa/PERSON-LOCK.json", {"shots": {}})
        asr = self.film / "qa/asr" / f"{sid}.json"
        write_json(asr, {"text": self.row["spoken"] if recognized is None else recognized})
        meaning = asr_verify.verify_shot_meaning(self.film, sid, asr_path=asr)
        write_json(task, {**json.loads(task.read_text()), "acceptance_asr_sha256": meaning["asr_sha256"]})
        voice = self.film / "qa/voice-lock/S01-voice.wav"
        voice.parent.mkdir()
        voice.write_bytes(b"voice bank")
        write_json(self.film / "qa/VOICE-LOCK.json", {
            "source_shot": sid, "source_sha256": meaning["video_sha256"], "wav_sha256": video_qa.file_sha256(voice),
        })

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(h3_submit, "pipeline_require"))
        stack.enter_context(mock.patch.object(h3_submit, "_run", side_effect=AssertionError("unexpected H3 run")))
        stack.enter_context(mock.patch.object(shot_review, "ffprobe_duration", return_value=self.row["sec"]))
        video = self.film / "shots" / f"{sid}.mp4"
        inputs = shot_review._beat_inputs(self.film, self.row, video, *shot_review._beat_refs(self.film, sid))
        review_id, provider = "a" * 32, "codex:test"
        sheet = shot_review._sheet_path(self.film, sid, review_id, "beat")
        sheet.parent.mkdir(parents=True)
        sheet.write_bytes(b"review sheet")
        inputs["beat_sheet_sha256"] = video_qa.file_sha256(sheet)
        response = {
            **product_response(6), **dict.fromkeys(shot_review.BEAT_FLAGS, True),
            "opening_composition_match": True, "shot_size_delta": 0, "product_visible": [True] * 6,
        }
        raw = vlm_review.save_raw(self.film, sid, review_id, "beat", response, provider, inputs)
        entry = {**inputs, **shot_review.beat_decision(response, inputs), "review_id": review_id,
                 "provider": provider, "raw": {"beat": raw}}
        shot_review.record_shot_review(self.film, sid, entry)
        if recognized is None:
            self.assertEqual(h3_submit.accepted_shot_errors(self.film, self.row), [])
        return entry

    def test_resume_rebinds_accepted_beat_after_shared_lock_changes(self):
        entry = self._reviewed_accepted_beat()
        sid = self.row["id"]
        size, person = (self.film / "qa" / name for name in ("SIZE-LOCK.json", "PERSON-LOCK.json"))
        for repair, locks in ((True, (size, person)), (False, (size,)), (False, (person,))):
            with self.subTest(repair=repair, locks=[lock.name for lock in locks]):
                state = {"vo_pronunciation_repair": {"accepted": [sid]}} if repair else {}
                write_json(self.film / h3_submit.beats.STATE, state)
                for lock in locks:
                    data = json.loads(lock.read_text())
                    data["shots"] = {"S08": {"status": "PASS", "revision": entry["review_id"]}}
                    write_json(lock, data)
                self.assertEqual(h3_submit.accepted_shot_errors(self.film, self.row), [
                    f"H3-VISUAL-LOCK.json: {sid} beat review inputs changed",
                ])

                result = h3_submit.generate(self.film)

                self.assertTrue(result["complete"])
                self.assertEqual(result["skipped"], [sid])
                rebound = h3_submit._visual_lock(self.film)["shots"][sid]
                self.assertEqual(rebound["previous_review_id"], entry["review_id"])
                self.assertEqual(rebound["shot_sha256"], entry["shot_sha256"])
                self.assertEqual(rebound["size_lock_sha256"], video_qa.file_sha256(size))
                self.assertEqual(rebound["person_lock_sha256"], video_qa.file_sha256(person))
                self.assertEqual(shot_review.checked_review(self.film, self.row, rebound), ("PASS", []))
                entry = rebound

    def test_resume_restores_failed_meaning_for_unchanged_accepted_beat(self):
        self._reviewed_accepted_beat()
        sid = self.row["id"]
        lock = self.film / "qa/H3-MEANING.json"
        document = json.loads(lock.read_text())
        original = dict(document["shots"][sid])
        document["shots"][sid].update(verdict="FAIL", issues=["number or negation changed"])
        write_json(lock, document)
        self.assertEqual(h3_submit.accepted_shot_errors(self.film, self.row), [f"{sid}: meaning PASS required"])

        with mock.patch.object(asr_verify, "_transcribe", side_effect=AssertionError("unexpected transcription")):
            result = h3_submit.generate(self.film)

        self.assertTrue(result["complete"])
        self.assertEqual(result["skipped"], [sid])
        self.assertEqual(json.loads(lock.read_text())["shots"][sid], original)
        self.assertEqual(h3_submit.accepted_shot_errors(self.film, self.row), [])

    def test_resume_keeps_current_meaning_failure_for_accepted_beat(self):
        self._reviewed_accepted_beat(recognized="都往里看。")
        sid = self.row["id"]
        lock = self.film / "qa/H3-MEANING.json"
        document = json.loads(lock.read_text())
        document["shots"][sid]["issues"] = ["number or negation changed"]
        write_json(lock, document)

        with self.assertRaisesRegex(ValueError, f"{sid}: meaning PASS required"):
            h3_submit.generate(self.film)

        refreshed = json.loads(lock.read_text())["shots"][sid]
        self.assertEqual(refreshed["verdict"], "FAIL")
        self.assertEqual(refreshed["issues"], ["added spoken words: 都"])

    def test_resume_rejects_accepted_beat_when_video_or_review_inputs_changed(self):
        entry = self._reviewed_accepted_beat()
        sid = self.row["id"]
        write_json(self.film / h3_submit.beats.STATE, {"vo_pronunciation_repair": {"accepted": [sid]}})
        write_json(self.film / "qa/PERSON-LOCK.json", {"shots": {"S08": {"status": "PASS"}}})
        video = self.film / "shots" / f"{sid}.mp4"
        diagram = self.film / "diagram.jpg"
        for changed, message in (
            ("video", "accepted video, dialogue or ASR changed"),
            ("job", "beat review inputs changed"),
            ("reference", "beat review inputs changed"),
        ):
            with self.subTest(changed=changed):
                video.write_bytes(b"new video" if changed == "video" else b"video")
                diagram.write_bytes(b"new diagram" if changed == "reference" else b"diagram")
                row = dict(self.row)
                if changed == "job":
                    row["job"] = "Tilt the bag open as she says the scripted line."
                write_json(self.plan, {"shots": [row]})

                with self.assertRaisesRegex(ValueError, message):
                    h3_submit.generate(self.film)
                self.assertEqual(h3_submit._visual_lock(self.film)["shots"][sid], entry)

    def test_english_beat_with_quoted_dialogue_rebinds_without_direction_file(self):
        _, saved = self._accepted_beat_with_dialogue()
        self.assertNotIn("direction_sha256", saved)
        with (
            mock.patch.object(h3_submit, "_direction_path", wraps=h3_submit._direction_path) as path,
            mock.patch.object(h3_submit, "invoke_vlm", side_effect=AssertionError("unexpected translation")),
            mock.patch.object(h3_submit, "validate_visual_lock_data", return_value=[]),
            mock.patch.object(h3_submit, "validate_meaning_lock_data", return_value=[]),
            mock.patch.object(h3_submit, "verify_shot_meaning") as meaning,
            mock.patch.object(h3_submit, "voice_requirements", return_value=("HOST", self.row["id"], self.still)),
        ):
            prompt, _, _, inputs = h3_submit._generation_inputs(self.film, self.row, beat_version=8)
            self.assertEqual(inputs, saved)
            self.assertEqual(prompt.count(self.row["spoken"]), 1)
            h3_submit._rebind_passed_beat(self.film, self.row)
            meaning.assert_called_once()
            path.assert_not_called()
        self.assertFalse((self.film / "qa/h3-directions").exists())

    def test_generation_inputs_prepare_missing_translation_bound_to_current_job(self):
        self._assets()
        self.row.update(beat={"shot_size": "medium"}, spoken="往里看。", silent=False,
                        job="Tilt the bag open as she says 「往里看。」. 展示内袋。")
        self._mode("beat")
        directory = self.film / "qa/h3-directions"
        self.assertFalse(directory.exists())
        directions = "Tilt the bag open and show the inside pocket."

        def translate(*args, **kwargs):
            self.assertTrue(directory.is_dir())
            return {"directions": directions}, "codex:test"

        with mock.patch.object(h3_submit, "invoke_vlm", side_effect=translate) as invoke:
            prompt, _, _, meta = h3_submit._generation_inputs(self.film, self.row)
            self.assertEqual(h3_submit._generation_inputs(self.film, self.row)[3], meta)
            stamp = h3_submit._direction_path(self.film, self.row)
            raw = vlm_review.bound_raw_path(self.film, script_lint.read_strict_json(stamp))
            self.assertEqual(meta["direction_sha256"], video_qa.file_sha256(raw))
            self.assertEqual(script_lint.read_strict_json(raw)["inputs"], {"job": self.row["job"]})
            self.assertIn(directions, prompt)
            original_stamp = stamp.read_bytes()
            task = self.film / "tasks/saved-direction.task.json"
            _, _, _, bound = h3_submit._generation_inputs(self.film, self.row, replay_binding=True)
            error = "Show the zipper pull without moving the bag."
            # Soft beat_action now ACTION_DEGRADEs on first miss; use a hard identity miss so
            # _visual_retry_prompt keeps the literal correction append contract under test.
            vlm_review.write_json(task, {**bound, "acceptance": "FAIL", "task_id": "directions-original",
                                        "acceptance_error": error, "failure_categories": ["identity"]})
            item = {**bound, "task": str(task.relative_to(self.film)), "task_id": "directions-original", "seed": 83,
                    "failure_categories": ["identity"]}
            version, revised, revised_meta = h3_submit._visual_retry_prompt(
                self.film, self.row, [item], 83, h3_submit.BEAT_PROMPT_VERSION, prompt, bound)
            revision = h3_submit._direction_revision_path(self.film, self.row, revised_meta["direction_revision"])
            self.assertTrue(revision.is_file())
            self.assertEqual(revision.parent, stamp.parent)
            self.assertEqual(stamp.read_bytes(), original_stamp)
            self.assertEqual(revised, h3_submit._corrected_prompt(prompt, [error]))
            self.assertEqual(h3_submit._generation_inputs(self.film, self.row)[0], prompt)
            restored, _, _, restored_meta = h3_submit._generation_inputs(
                self.film, self.row, beat_version=version, replay_binding=True, retry_corrections=[error],
                direction_revision=revised_meta["direction_revision"])
            self.assertEqual((restored, restored_meta), (revised, revised_meta))
            legacy, _, _, legacy_meta = h3_submit._generation_inputs(
                self.film, self.row, beat_version=version, replay_binding=True, retry_corrections=[error])
            self.assertEqual(legacy, revised)
            self.assertEqual(legacy_meta["prompt_sha256"], revised_meta["prompt_sha256"])
            changed = {**self.row, "job": "展示拉链。"}
            shutil.copyfile(stamp, h3_submit._direction_path(self.film, changed))
            with self.assertRaisesRegex(ValueError, "differ from the locked beat plan"):
                h3_submit._generation_inputs(self.film, changed)
            invoke.assert_called_once()

    def test_second_vo_repair_keeps_an_accepted_take_even_if_its_prompt_changes(self):
        task, _ = self._accepted_beat_with_dialogue()
        original = task.read_bytes()
        sid = self.row["id"]
        self.row["job"] += " Pan across the lining."
        write_json(self.plan, {"shots": [self.row]})
        write_json(self.film / h3_submit.beats.STATE, {"vo_pronunciation_repair": {
            "accepted": [sid], "second_repair_shot_id": "S23",
        }})

        with (mock.patch.object(h3_submit, "pipeline_require"),
              mock.patch.object(h3_submit, "accepted_shot_errors", return_value=["stale prompt"]),
              mock.patch.object(h3_submit, "_run", side_effect=AssertionError("unexpected reroll"))):
            with self.assertRaisesRegex(h3_submit.BeatPromptOrFrameChanged, "generation inputs changed"):
                h3_submit.generate(self.film)

        self.assertEqual(task.read_bytes(), original)
        self.assertEqual((self.film / "shots" / f"{sid}.mp4").read_bytes(), b"video")

    def test_second_vo_repair_keeps_the_still_for_an_accepted_take(self):
        self._accepted_beat_with_dialogue()
        sid = self.row["id"]
        write_json(self.film / h3_submit.beats.STATE, {"vo_pronunciation_repair": {
            "accepted": [sid], "second_repair_shot_id": "S23",
        }})
        original = self.still.read_bytes()
        with (mock.patch.object(automation, "_init_person"),
              mock.patch.object(automation.beats, "script_film", return_value=False),
              mock.patch.object(automation, "_draw_still", side_effect=AssertionError("unexpected redraw"))):
            with self.assertRaisesRegex(automation.StageFailure, f"missing reusable stills: {sid}"):
                automation.make_stills(self.film)
        self.assertEqual(self.still.read_bytes(), original)

    def test_resume_rerolls_protected_beat_when_prompt_hash_changed(self):
        task, saved = self._accepted_beat_with_dialogue()
        sid = self.row["id"]
        self.row["job"] += " Pan across the lining."
        write_json(self.plan, {"shots": [self.row]})
        write_json(self.film / h3_submit.beats.STATE, {"vo_pronunciation_repair": {"accepted": [sid]}})

        def submit(_film, shot, *, submission, **kwargs):
            self.assertEqual(shot, sid)
            self.assertFalse(task.exists())
            self.assertNotEqual(submission[2]["prompt_sha256"], saved["prompt_sha256"])
            self.assertIn("Pan across the lining.", submission[1])

        with (
            mock.patch.object(h3_submit, "pipeline_require"),
            mock.patch.object(h3_submit, "accepted_shot_errors", side_effect=[["stale prompt"], []]),
            mock.patch.object(h3_submit, "invoke_vlm", side_effect=AssertionError("unexpected translation")),
            mock.patch.object(h3_submit, "verify_shot_meaning") as meaning,
            mock.patch.object(h3_submit, "_run", side_effect=submit) as run,
        ):
            result = h3_submit.generate(self.film)
        self.assertEqual(result["skipped"], [])
        self.assertTrue(result["complete"])
        run.assert_called_once()
        meaning.assert_not_called()
        archived, = h3_submit.load_candidates(self.film)["shots"][sid]["items"]
        self.assertEqual(archived["prompt_sha256"], saved["prompt_sha256"])
        self.assertEqual((self.film / archived["video"]).read_bytes(), b"video")

    def test_resume_rerolls_protected_beat_when_only_first_frame_changed(self):
        task, saved = self._accepted_beat_with_dialogue()
        sid = self.row["id"]
        video = self.film / "shots" / f"{sid}.mp4"
        write_json(self.film / h3_submit.beats.STATE, {"vo_pronunciation_repair": {"accepted": [sid]}})
        self.still.write_bytes(b"new first frame")
        with (
            mock.patch.object(h3_submit, "pipeline_require"),
            mock.patch.object(h3_submit, "api_key", return_value="mock"),
            mock.patch.object(h3_submit, "validate_visual_lock_data", return_value=[]),
            mock.patch.object(h3_submit, "validate_meaning_lock_data", return_value=[]),
            mock.patch.object(h3_submit, "_normalize_beat_download", return_value={}),
            mock.patch.object(h3_submit, "_accept_attempt"),
            mock.patch.object(h3_submit.artifact_io, "validate_video_file"),
            mock.patch.object(h3_submit, "req", side_effect=[
                b'{"taskId":"replacement"}', b'{"status":"SUCCEEDED"}', b"replacement video",
            ]) as request,
        ):
            self.assertIn("generation inputs changed", " ".join(h3_submit.accepted_shot_errors(self.film, self.row)))
            result = h3_submit.generate(self.film)

        self.assertTrue(result["ok"])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["complete"])
        post, = [call for call in request.call_args_list if call.args[1] == "/v1/videos"]
        self.assertEqual(post.args[2], "POST")
        self.assertEqual([base64.b64decode(image) for image in post.args[3]["referenceImagesBase64"]],
                         [b"new first frame", b"product"])
        current = json.loads(task.read_text())
        self.assertEqual(current["task_id"], "replacement")
        self.assertEqual(current["state"], "NEEDS_ACCEPTANCE")
        self.assertNotEqual(current.get("acceptance"), "PASS")
        self.assertTrue(current["generic_carry"])
        self.assertNotEqual(current["prompt_sha256"], saved["prompt_sha256"])
        self.assertEqual(current["frame_sha256"], video_qa.file_sha256(self.still))
        self.assertEqual(current["image_sha256"], [current["frame_sha256"], *saved["image_sha256"][1:]])
        self.assertEqual(video.read_bytes(), b"replacement video")
        archived, = [item for item in h3_submit.load_candidates(self.film)["shots"][sid]["items"]
                     if item["task_id"] == "accepted-take"]
        self.assertEqual(archived["frame_sha256"], saved["frame_sha256"])
        self.assertEqual((self.film / archived["video"]).read_bytes(), b"video")

    def test_resume_does_not_archive_protected_beat_with_other_input_changes(self):
        write_json(self.film / config.MOTION_CONFIG_NAME, {"h3_size": "576x1024"})
        task, saved = self._accepted_beat_with_dialogue()
        sid = self.row["id"]
        video = self.film / "shots" / f"{sid}.mp4"
        # Lock accepted takes (second_repair) so input drift raises instead of archive/reroll.
        write_json(self.film / h3_submit.beats.STATE, {
            "vo_pronunciation_repair": {"accepted": [sid], "second_repair_shot_id": "S99"},
        })
        original_task = json.loads(task.read_text())
        old_size = {"width": 480, "height": 864}
        old_voice = {"voice_ref": "qa/voice-lock/old.wav", "voice_sha256": "a" * 64}
        old_product = [saved["frame_sha256"], "b" * 64]
        for name, old_inputs, change_prompt, change_frame in (
            ("size", {"h3_size": old_size}, False, False),
            ("voice", old_voice, False, False),
            ("size with prompt change", {"h3_size": old_size}, True, False),
            ("voice with first-frame change", old_voice, False, True),
            ("product with first-frame change", {"image_sha256": old_product}, False, True),
            ("duration with prompt change", {"duration_requested": 3}, True, False),
            ("generation mode with prompt change", {"generation_mode": {"mode": "motion"}}, True, False),
        ):
            with self.subTest(name=name):
                row = {**self.row, "job": self.row["job"] + (" Pan across the lining." if change_prompt else "")}
                write_json(self.plan, {"shots": [row]})
                self.still.write_bytes(b"new first frame" if change_frame else b"first")
                write_json(task, {**original_task, **old_inputs})
                with (
                    mock.patch.object(h3_submit, "pipeline_require"),
                    mock.patch.object(h3_submit, "archive_current_shot", side_effect=AssertionError("unexpected archive")),
                    mock.patch.object(h3_submit, "_run", side_effect=AssertionError("unexpected reroll")),
                    self.assertRaisesRegex(ValueError, "generation inputs changed since submission; archive before reroll"),
                ):
                    h3_submit.generate(self.film)
                self.assertEqual(json.loads(task.read_text()), {**original_task, **old_inputs})
                self.assertEqual(video.read_bytes(), b"video")
                self.assertNotIn(sid, h3_submit.load_candidates(self.film)["shots"])

    def test_opening_crops_append_evidence_with_one_four_attempt_budget(self):
        self._assets().unlink()
        self.row.update(beat={"shot_size": "medium", "t0": 0, "t1": 4}, closeness="other",
                        job="She immediately lifts the bag clear of the table.",
                        silent=False, spoken="你看这个包。", speech_pace="fast")
        self._mode("beat")
        base_seed = 20281148
        original, _, _, _ = h3_submit._generation_inputs(self.film, self.row, beat_version=8, generic_carry=True)
        issues = ["0.000s: the bag is cropped.", "The bag is cut off at the left edge."]

        stack = self._mock_generation_media()
        submissions = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                submissions.append(body)
                return json.dumps({"taskId": f"retry-{len(submissions)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        def reject(_film, _shot, _video, state, *_args, **_kwargs):
            attempt = state["generation"]["attempt"]
            raise h3_submit.AttemptFailed(issues[attempt % 2], "beat_intent")

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(h3_submit, "_check_downloaded_shot", side_effect=reject))
        result = h3_submit.generate(self.film, base_seed=base_seed)
        self.assertFalse(result["ok"])
        n = h3_submit.MAX_ATTEMPTS
        self.assertEqual([body["seed"] for body in submissions], [base_seed + 1000 * i for i in range(n)])
        self.assertEqual(submissions[0]["prompt"], original)
        # Soft beat_intent crops now trigger ACTION_DEGRADE (stable single-step showcase)
        # instead of repeatedly appending the raw crop evidence string.
        self.assertIn("Simplify to one stable showcase action", submissions[1]["prompt"])
        for body in submissions[1:]:
            self.assertNotEqual(body["prompt"], original)
            self.assertIn("Change only the defect identified by this failed check", body["prompt"])
        items = candidates.load_candidates(self.film)["shots"]["S01"]["items"]
        self.assertEqual([item["candidate"] for item in result["attempts"]], [item["video"] for item in items])
        saved_tasks = {item["task"]: (self.film / item["task"]).read_bytes() for item in items}
        self.assertEqual(len({item["prompt_sha256"] for item in items}), n)
        self.assertEqual(result["prompt_sha256"], items[-1]["prompt_sha256"])
        for item in items:
            h3_submit._validate_task_inputs(self.film, "S01", json.loads(saved_tasks[item["task"]]))

        self.assertEqual(h3_submit.generate(self.film, base_seed=base_seed), result)
        self.assertEqual(len(submissions), n)
        self.assertEqual({path: (self.film / path).read_bytes() for path in saved_tasks}, saved_tasks)

    def test_completion_retry_requires_two_distinct_table_action_failures_and_defers_to_existing_rules(self):
        row = {"beat": {}, "sec": 1.0, "spoken": "往里看。"}
        digest = "a" * 64
        first = {"task_id": "first", "video_sha256": "b" * 64, "prompt_sha256": digest,
                 "failure_categories": ["beat_action"], "issues": ["The brush stays on the table."]}
        second = {**first, "task_id": "second", "video_sha256": "c" * 64}
        for issue in ("The brush is left on the table.", "The brush is still on the TABLETOP.", "长柄刷留在桌面上。"):
            with self.subTest(issue=issue):
                takes = [first, {**second, "issues": [issue]}]
                self.assertEqual(h3_submit._beat_retry_version(row, takes, digest), 14)

        cases = {
            "one take": [first],
            "duplicate task": [first, {**second, "task_id": "first"}],
            "different prompt": [first, {**second, "prompt_sha256": "d" * 64}],
            "missing video": [first, {**second, "video_sha256": None}],
            "other category": [first, {**second, "failure_categories": ["beat_intent"]}],
            "other issue": [first, {**second, "issues": ["The cloth falls out."]}],
        }
        for reason, takes in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(h3_submit._beat_retry_version(row, takes, digest), 8)

        for category, issue, expected in (("asr_meaning", "The line is wrong.", 9),
                                           ("beat_intent", "The product is cropped in the opening frame.", 10)):
            with self.subTest(category=category):
                takes = [{**take, "failure_categories": ["beat_action", category],
                          "issues": [*take["issues"], issue]} for take in (first, second)]
                self.assertEqual(h3_submit._beat_retry_version(row, takes, digest), expected)

    def test_legacy_visual_exhaustion_does_not_get_a_new_prompt_budget(self):
        video = self._assets()
        spoken = "往里看。"
        job = "Make a quick cut as she places the cloth and the long-handled brush into the compartment."
        self.row.update(beat={"shot_size": "medium", "t0": 0, "t1": 1}, closeness="other", sec=1, t1=1,
                        job=job, silent=False, spoken=spoken, speech_pace="fast")
        self._mode("beat")
        base_seed = 83
        n = h3_submit.MAX_ATTEMPTS
        seeds = [base_seed + 1000 * attempt for attempt in range(n)]
        task = self.film / "tasks/S01.task.json"
        _, _, _, original = h3_submit._generation_inputs(self.film, self.row, beat_version=8)
        table_issue = "The cloth goes inside, but the long-handled brush stays on the table."
        asr_issue = "The spoken line is wrong."
        # Exhaust the tightened MAX_ATTEMPTS budget with distinct visual failures.
        original_failures = [(table_issue, ["beat_action", "beat_intent"])] * (n - 1) + [(asr_issue, ["asr_meaning"])]
        for attempt, seed in enumerate(seeds):
            issue, categories = original_failures[attempt]
            video.write_bytes(f"original {attempt}".encode())
            write_json(task, {
                **original, "state": "NEEDS_ACCEPTANCE", "task_id": f"original-{attempt}",
                "download_sha256": video_qa.file_sha256(video), "duration_requested": 1, "seed": seed,
                "generation": {"base_seed": base_seed, "attempt": attempt}, "failure_categories": categories,
            })
            candidates.archive_current_shot(self.film, "S01", issues=[issue], clear_active=attempt < n - 1)

        stack = self._mock_generation_media()

        def reject(_film, _shot, _video, state, *_args, **_kwargs):
            issue, categories = original_failures[state["generation"]["attempt"]]
            raise h3_submit.AttemptFailed(issue, *categories)

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=AssertionError("unexpected H3 submission")))
        stack.enter_context(mock.patch.object(h3_submit, "_check_downloaded_shot", side_effect=reject))
        result = h3_submit.generate(self.film, base_seed=base_seed)
        items = candidates.load_candidates(self.film)["shots"]["S01"]["items"]
        self.assertFalse(result["ok"])
        self.assertEqual(result["prompt_sha256"], original["prompt_sha256"])
        self.assertEqual([item["candidate"] for item in result["attempts"]], [item["video"] for item in items])
        self.assertEqual(len(items), n)
        self.assertEqual(h3_submit.generate(self.film, base_seed=base_seed), result)

    def test_audio_retry_requires_two_distinct_matching_takes_with_spoken_dialogue(self):
        row = {"beat": {}, "sec": 5.4, "spoken": "肩带长短能调，蝴蝶结也挺俏皮。"}
        digest = "a" * 64
        first = {"task_id": "one", "video_sha256": "b" * 64, "prompt_sha256": digest,
                 "failure_categories": ["audio"]}
        second = {**first, "task_id": "two", "video_sha256": "c" * 64,
                  "failure_categories": ["audio", "beat_intent"]}
        cases = (
            ("two audio failures", row, [first, second], 9),
            ("one audio failure", row, [first], 8),
            ("duplicate task", row, [first, {**second, "task_id": "one"}], 8),
            ("other prompt", row, [first, {**second, "prompt_sha256": "d" * 64}], 8),
            ("missing video hash", row, [first, {**second, "video_sha256": None}], 8),
            ("mixed categories", row, [first, {**second, "failure_categories": ["asr_meaning"]}], 8),
            ("empty dialogue", {**row, "spoken": ""}, [first, second], 8),
        )
        for reason, shot, takes, expected in cases:
            with self.subTest(reason=reason):
                self.assertEqual(h3_submit._beat_retry_version(shot, takes, digest, version=8), expected)

    def test_audio_retry_submission_keeps_dialogue_and_changes_delivery(self):
        self._assets()
        spoken = "肩带长短能调，蝴蝶结也挺俏皮。"
        # Polyphone normalize rewrites 肩带…能调 → 肩带可调节 in dialogue payloads.
        expected_dialogue = spoken_normalize.normalize_spoken(spoken)
        self.row.update(beat={"shot_size": "medium"}, sec=5.4, t1=5.4, silent=False, spoken=spoken)
        self._mode("beat")
        _, _, _, original = h3_submit._generation_inputs(self.film, self.row, beat_version=8)
        items = [{"task_id": task, "video_sha256": digest, "prompt_sha256": original["prompt_sha256"],
                  "failure_categories": ["audio"]} for task, digest in (("one", "a" * 64), ("two", "b" * 64))]

        version, prompt, meta = h3_submit._submission_inputs(self.film, self.row, items, "auto")

        self.assertEqual((version, meta["generation_version"]), (9, 9))
        self.assertNotEqual(meta["prompt_sha256"], original["prompt_sha256"])
        self.assertEqual(script_lint.extract_dialogue_segments(prompt), [expected_dialogue])
        self.assertIn("Use the punctuation as phrase breaks", prompt)
        self.assertIn("distribute the words evenly across the shot", prompt)
        self.assertIn("enunciate each syllable of the final phrase", prompt)
        self.assertNotIn("natural phrase pauses brief", prompt)

    def test_repeated_audio_failures_start_four_attempts_on_version_nine(self):
        self._assets().unlink()
        self.row.update(beat={"shot_size": "medium", "t0": 0, "t1": 4}, closeness="other",
                        silent=False, spoken="你看这个包。")
        self._mode("beat")
        stack = self._mock_generation_media()
        seeds = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                seeds.append(body["seed"])
                return json.dumps({"taskId": f"audio-{len(seeds)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(h3_submit, "_check_downloaded_shot",
                                              side_effect=h3_submit.AttemptFailed("Long speech pause", "audio")))
        result = h3_submit.generate(self.film)

        self.assertFalse(result["ok"])
        # Shot-level hard cap (MAX_ATTEMPTS=3) applies across speech-ladder prompt versions.
        self.assertEqual(seeds, [83, 1083, 83])
        items = candidates.load_candidates(self.film)["shots"]["S01"]["items"]
        tasks = [json.loads((self.film / item["task"]).read_text()) for item in items]
        self.assertEqual([task["generation_version"] for task in tasks], [8, 8, 9])
        self.assertEqual(len(items), h3_submit.MAX_ATTEMPTS)
        base_hash, retry_hash = items[0]["prompt_sha256"], items[2]["prompt_sha256"]
        self.assertNotEqual(base_hash, retry_hash)
        self.assertEqual([item["prompt_sha256"] for item in items], [base_hash] * 2 + [retry_hash])
        self.assertLessEqual(h3_submit.video_attempts_used(self.film, "S01", items),
                             h3_submit.VIDEO_HARD_CAP)

    def test_repeated_added_speech_stops_before_prompt_retry_and_survives_recheck(self):
        self._assets().unlink()
        spoken = "看看包面。"
        self.row.update(
            sec=.9, t0=5, t1=5.9, silent=False, spoken=spoken, closeness="other", adaptation_reason="",
            job="In the studio, show the backpack on both shoulders.",
            beat={"t0": 5, "t1": 5.9, "shot_size": "medium", "subject": "背包",
                  "intent": "展示背包上身", "action_category": "上身展示",
                  "presenter_visible": True, "product_visible": True},
        )
        self._mode("beat")
        stack = self._mock_generation_media()
        stack.enter_context(mock.patch.object(h3_submit, "ffprobe_duration", return_value=.9))
        stack.enter_context(mock.patch.object(shot_review, "ffprobe_duration", return_value=.9))
        stack.enter_context(mock.patch.object(asr_verify, "_transcribe", side_effect=lambda _f, _s, video, asr, _l:
                            write_json(asr, {"text": "都看看包面。", "video_sha256": video_qa.file_sha256(video)})))
        # Hard identity miss (not soft beat_intent): soft-action keep would PASS the take and
        # exclude it from VO pronunciation repair via the accepted-shot filter.
        product = product_response(6)
        product["identity_ok"] = [False] * 6
        response = {
            **product, **dict.fromkeys(shot_review.BEAT_FLAGS, True),
            "beat_intent_shown": True, "opening_composition_match": True, "shot_size_delta": 0,
            "product_visible": [True] * 6,
            "issues": [shot_review.review_policy.issue("identity", "Product identity does not match.",
                                                       "Match the locked product still.", "blocking")],
        }
        invoke = stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", return_value=(response, "codex:test")))
        submissions = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                submissions.append(body)
                return json.dumps({"taskId": f"added-{len(submissions)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        result = h3_submit.generate(self.film)

        self.assertFalse(result["ok"])
        items = candidates.load_candidates(self.film)["shots"]["S01"]["items"]
        states = [json.loads((self.film / item["task"]).read_text()) for item in items]
        self.assertTrue(result["repeated_speech"])
        self.assertEqual([state["generation_version"] for state in states], [8, 8])
        self.assertEqual(len(submissions), 2)
        for attempt in result["attempts"]:
            self.assertIn("asr_meaning", attempt["failure_categories"])
            self.assertIn("identity", attempt["failure_categories"])
            self.assertIn("added spoken words: 都", " ".join(attempt["issues"]))
            self.assertEqual(attempt["speech_failure"]["errors"][0]["fragment"], "都")
        self.assertEqual(states[-1]["acceptance"], "FAIL")
        expected = [{"id": "S01", "prior_line": spoken, "repeated_misread": [], "repeated_added_word": "都"}]
        self.assertEqual(automation._pronunciation_feedback(self.film), expected)

        stage_state = {"closeness": "other", "locks": {}, "stages": {
            stage: {"status": "fail" if stage == "5_h3" else "pass"} for stage in pipeline.STAGE_ORDER
        }}
        self.assertFalse(automation._prepare_silent_speech_repair(self.film, stage_state, 83))
        own_state = {**stage_state, "closeness": "own"}
        self.assertEqual(automation._prepare_vo_repair(self.film, own_state, 83), 83)
        self.assertNotIn("vo_pronunciation_repair", own_state)
        old_feedback = {"id": "S01", "prior_line": "翻开包看一下。", "repeated_misread": ["翻开"]}
        provider = "codex:test"
        raw = vlm_review.save_raw(self.film, "FILM", "a" * 64, "vo-adapt",
                                  {"shots": [{"id": "S01", "spoken": spoken}]}, provider,
                                  {"review_kind": "vo-adapt", "h3_pronunciation_feedback": [old_feedback]})
        write_json(self.film / "qa/vo-density.json", {"raw": raw, "provider": provider, "review": {"verdict": "PASS"}})
        recorded = {"feedback": [old_feedback]}
        for item in (old_feedback, expected[0]):
            self.assertTrue(automation._spent_whole_shot_pronunciation(self.film, item, recorded))
        self.assertFalse(automation._spent_whole_shot_pronunciation(
            self.film, {**expected[0], "prior_line": "这是另一句。"}, recorded))
        already_revised = {**stage_state, "vo_pronunciation_repair": recorded}
        self.assertEqual(automation._prepare_vo_repair(self.film, already_revised, 83), 83)
        self.assertEqual(already_revised["vo_pronunciation_repair"], recorded)

        self.assertEqual(automation._prepare_vo_repair(self.film, stage_state, 83), 83 + 9973)
        self.assertEqual(stage_state["vo_pronunciation_repair"]["feedback"], expected)
        self.assertEqual(stage_state["stages"]["5_h3"]["status"], "pending")

        invoke.return_value = ({**response, "beat_intent_shown": True, "issues": []}, "codex:test")
        resumed = h3_submit.generate(self.film)
        self.assertFalse(resumed["ok"])
        self.assertEqual(resumed["attempts"], result["attempts"])
        self.assertEqual(len(submissions), 2)
        second_video = self.film / result["attempts"][1]["candidate"]
        second_video.write_bytes(b"changed archived video")
        self.assertEqual(automation._pronunciation_feedback(self.film), [])

    def test_approved_pronunciation_uses_whole_shot_i2v_and_reuses_acceptance(self):
        self._check_approved_pronunciation_i2v(visual_pass=True)

    def test_approved_pronunciation_i2v_still_requires_visual_acceptance(self):
        self._check_approved_pronunciation_i2v(visual_pass=False)

    def _check_approved_pronunciation_i2v(self, *, visual_pass):
        self._assets().unlink()
        spoken = "看看包面。"
        self.row.update(
            spoken=spoken, silent=False, closeness="other", adaptation_reason="",
            job="Show the backpack on both shoulders.",
            beat={"t0": 0, "t1": 4, "shot_size": "medium", "subject": "背包",
                  "intent": "展示背包上身", "action_category": "上身展示",
                  "presenter_visible": True, "product_visible": True},
        )
        self._mode("beat")
        feedback = {"id": "S01", "prior_line": "展示包面。", "repeated_misread": ["展示"]}
        repair = {"feedback": [feedback]}
        raw = vlm_review.save_raw(
            self.film, "FILM", "a" * 64, "vo-adapt", {"shots": [{"id": "S01", "spoken": spoken}]},
            "codex:test", {"review_kind": "vo-adapt", "h3_pronunciation_feedback": [feedback]})
        write_json(self.film / pipeline.PIPELINE_NAME, {"vo_pronunciation_repair": repair})
        write_json(self.film / "qa/vo-density.json", {"raw": raw, "provider": "codex:test", "review": {"verdict": "PASS"}})
        stack = self._mock_generation_media()
        stack.enter_context(mock.patch.object(h3_submit, "voice_requirements",
                                              return_value=("HOST", "S01", Path("bank.wav"))))
        stack.enter_context(mock.patch.object(h3_submit, "has_audio_stream", return_value=True))
        stack.enter_context(mock.patch.object(h3_submit, "scan_audio_glitches", return_value={"segments": [1]}))
        bank = stack.enter_context(mock.patch.object(h3_submit, "ensure_voice_lock"))
        revise = stack.enter_context(mock.patch.object(automation, "_prepare_vo_repair", autospec=True))
        posts = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                posts.append(body)
                return json.dumps({"taskId": f"approved-{len(posts)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        def transcribe(_film, _shot, video, asr, _language):
            text = spoken if posts[-1]["mode"] == "i2v" else "都" + spoken
            write_json(asr, {"text": text, "video_sha256": video_qa.file_sha256(video)})

        def review(_images, _prompt, _schema, **_kwargs):
            passes = visual_pass or posts[-1]["mode"] != "i2v"
            # Hard identity miss (not soft beat_intent) so visual_pass=False stays rejected.
            product = product_response(6)
            if not passes:
                product["identity_ok"] = [False] * 6
            issues = [] if passes else [shot_review.review_policy.issue(
                "identity", "Product identity does not match the locked still.", "Match the product.", "blocking")]
            return {**product, **dict.fromkeys(shot_review.BEAT_FLAGS, True),
                    "opening_composition_match": True, "shot_size_delta": 0, "product_visible": [True] * 6,
                    "beat_intent_shown": True, "issues": issues}, "codex:test"

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(asr_verify, "_transcribe", side_effect=transcribe))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=review))
        result = h3_submit.generate(self.film)
        self.assertEqual(result["ok"], visual_pass)
        self.assertEqual([post["mode"] for post in posts], ["ref2v", "ref2v", "i2v"])
        self.assertEqual(set(posts[-1]), {"mode", "prompt", "width", "height", "durationSeconds",
                                          "seed", "firstFrameBase64"})
        self.assertEqual(script_lint.extract_dialogue_segments(posts[-1]["prompt"]), [spoken])
        self.assertEqual(json.loads(self.plan.read_text())["shots"][0]["spoken"], spoken)
        resumed = h3_submit.generate(self.film, base_seed=654)
        self.assertEqual(len(posts), 3)
        revise.assert_not_called()
        if visual_pass:
            self.assertTrue(result["complete"])
            self.assertEqual(resumed["skipped"], ["S01"])
            self.assertEqual(pipeline.validate_h3(self.film), [])
            bank.assert_called_once()
            archived = candidates.archive_current_shot(self.film, "S01", clear_active=True)
            promoted = h3_submit.generate(self.film, base_seed=999)
            self.assertEqual(promoted["reused"], {"S01": archived["candidate_id"]})
            self.assertTrue(promoted["complete"])
            self.assertEqual(len(posts), 3)
        else:
            self.assertEqual(result["attempts"], resumed["attempts"])
            self.assertEqual(result["attempts"][0]["failure_categories"], ["identity"])
            self.assertEqual(automation._pronunciation_feedback(self.film), [])
            bank.assert_not_called()

    def test_tight_dialogue_escalates_to_brisk_prompt_after_two_changed_word_takes(self):
        self._assets()
        spoken = "你看这里，轻轻一按，就能打开。"
        self.row.update(beat={"shot_size": "medium"}, sec=3.3, t1=3.3, silent=False, spoken=spoken, speech_pace="normal")
        self._mode("beat")
        normal_sec = script_lint.estimate_zh_speech(spoken, pace="normal")["estimated_sec"]
        self.assertGreaterEqual(normal_sec, 0.8 * self.row["sec"])
        base_hash = h3_submit._generation_inputs(self.film, self.row)[3]["prompt_sha256"]
        changed_words = {"video_sha256": "a" * 64, "failure_categories": ["asr_meaning"],
                         "issues": ["ASR meaning failed: changed words: 打开 → 打卡"]}
        items = [{**changed_words, "task_id": f"base-{i}", "prompt_sha256": base_hash} for i in range(2)]
        version, _, steady = h3_submit._submission_inputs(self.film, self.row, items, "auto")
        self.assertEqual(version, h3_submit.BEAT_RETRY_VERSION)
        items.extend({**changed_words, "task_id": f"steady-{i}", "prompt_sha256": steady["prompt_sha256"]}
                     for i in range(2))

        version, prompt, brisk = h3_submit._submission_inputs(self.film, self.row, items, "auto")

        self.assertEqual((version, brisk["generation_version"]), (16, 16))
        self.assertEqual(version, h3_submit.BEAT_BRISK_RETRY_VERSION)
        self.assertEqual(script_lint.extract_dialogue_segments(prompt), [spoken])
        self.assertIn("Begin speaking immediately on the opening frame with minimal pauses between phrases. "
                      "Speak briskly and clearly at full volume so the final words finish cleanly before the shot ends.",
                      prompt)
        self.assertIn("Speak briskly and naturally.", prompt)
        self.assertIn("Keep the product the same physical size relative to the presenter and the set as in <Picture 1>.",
                      prompt)
        state = {**brisk, "duration_requested": self.row["sec"]}
        self.assertEqual(h3_submit._validate_task_inputs(self.film, "S01", state, candidate=True), {})
        items.extend({**changed_words, "task_id": f"brisk-{i}", "prompt_sha256": brisk["prompt_sha256"]}
                     for i in range(2))
        self.assertEqual(h3_submit._submission_inputs(self.film, self.row, items, "auto"), (version, prompt, brisk))

    def test_brisk_retry_requires_tight_non_fast_dialogue_and_matching_changed_word_takes(self):
        row = {**self.row, "beat": {"shot_size": "medium"}, "spoken": "你看这里，轻轻一按，就能打开。", "sec": 3.3}
        digest = "a" * 64
        first = {"task_id": "one", "video_sha256": "b" * 64, "prompt_sha256": digest,
                 "failure_categories": ["asr_meaning"], "issues": ["changed words: 打开 → 打卡"]}
        second = {**first, "task_id": "two"}
        cases = (
            ("loose timing", {"sec": 4}, second),
            ("already fast", {"speech_pace": "fast"}, second),
            ("single syllable", {"sec": 0.25, "spoken": "从"}, second),
            ("duplicate task", {}, first),
            ("different prompt", {}, {**second, "prompt_sha256": "c" * 64}),
            ("no video", {}, {**second, "video_sha256": None}),
            ("different failure category", {}, {**second, "failure_categories": ["audio"]}),
            ("different ASR issue", {}, {**second, "issues": ["low ordered speech coverage"]}),
        )
        for reason, overrides, take in cases:
            with self.subTest(reason=reason):
                version = h3_submit._beat_retry_version({**row, **overrides}, [first, take], digest, version=9)
                self.assertEqual(version, h3_submit.BEAT_RETRY_VERSION)

    def test_candidate_recheck_retains_changed_word_evidence_alongside_visual_failure(self):
        self._assets()
        self.row.update(beat={"shot_size": "medium"}, silent=False, spoken="你看这里，轻轻一按，就能打开。")
        self._mode("beat")
        candidate = self._archive_attempt(b"candidate video", 0)
        failure = "S01: ASR meaning failed: changed words: 打开 → 打卡; VLM video review failed: product is obscured"

        def failed_check(_film, _shot, _video, state, _role, _provider, **_kwargs):
            state["visual_issues"] = ["product is obscured"]
            raise h3_submit.AttemptFailed(failure, "asr_meaning", "beat_intent")

        with (mock.patch.object(h3_submit, "pipeline_require"),
              mock.patch.object(h3_submit, "_check_downloaded_shot", side_effect=failed_check)):
            result = h3_submit.recheck_candidates(self.film)

        self.assertFalse(result["ok"])
        self.assertIn(failure, result["shots"]["S01"]["failures"][candidate["candidate_id"]])
        item = candidates.load_candidates(self.film)["shots"]["S01"]["items"][0]
        self.assertIn(failure, item["issues"])
        self.assertEqual(item["visual_status"], "FAIL")

    def test_syllable_retry_requires_two_distinct_low_coverage_takes_on_version_nine(self):
        self._assets()
        self.row.update(beat={"shot_size": "medium"}, sec=0.367, silent=False, spoken="从")
        self._mode("beat")
        low_coverage = "ASR meaning failed: low ordered speech coverage"
        cases = (
            ("one take", {}, [("one", 9, low_coverage)]),
            ("duplicate task", {}, [("one", 9, low_coverage)] * 2),
            ("other prompt", {}, [("one", 9, low_coverage), ("two", 8, low_coverage)]),
            ("changed words", {}, [("one", 9, low_coverage), ("two", 9, "ASR meaning failed: changed words")]),
            ("longer line", {"spoken": "从这里看"}, [("one", 9, low_coverage), ("two", 9, low_coverage)]),
            ("one second", {"sec": 1.0}, [("one", 9, low_coverage), ("two", 9, low_coverage)]),
        )
        for reason, overrides, retry_takes in cases:
            with self.subTest(reason=reason):
                row = {**self.row, **overrides}
                hashes = {v: h3_submit._generation_inputs(self.film, row, beat_version=v)[3]["prompt_sha256"]
                          for v in (8, 9)}
                takes = [("base-0", 8, low_coverage), ("base-1", 8, low_coverage), *retry_takes]
                items = [{"task_id": task, "video_sha256": "a" * 64, "prompt_sha256": hashes[version],
                          "failure_categories": ["asr_meaning"], "issues": [issue]}
                         for task, version, issue in takes]
                version, _, _ = h3_submit._submission_inputs(self.film, row, items, "auto")
                self.assertEqual(version, 9)

    def test_syllable_novoice_retry_requires_two_distinct_asr_failures_on_version_twelve(self):
        self._assets()
        self.row.update(beat={"shot_size": "medium"}, sec=0.367, silent=False, spoken="从")
        self._mode("beat")
        prompt_hash = "a" * 64
        first = {"task_id": "one", "video_sha256": "b" * 64, "prompt_sha256": prompt_hash,
                 "failure_categories": ["asr_meaning"]}
        second = {**first, "task_id": "two"}
        cases = (
            ("two ASR failures", {}, [first, second], 13),
            ("duplicate task", {}, [first, first], 12),
            ("other prompt", {}, [first, {**second, "prompt_sha256": "c" * 64}], 12),
            ("other category", {}, [first, {**second, "failure_categories": ["audio"]}], 12),
            ("two audio failures", {}, [{**take, "failure_categories": ["audio"]} for take in (first, second)], 12),
            ("longer line", {"spoken": "从这里看"}, [first, second], 12),
            ("one second", {"sec": 1.0}, [first, second], 12),
        )
        for reason, overrides, takes, expected in cases:
            with self.subTest(reason=reason):
                row = {**self.row, **overrides}
                self.assertEqual(h3_submit._beat_retry_version(row, takes, prompt_hash, version=12), expected)

    def test_exhausted_single_syllable_retries_start_four_attempts_without_voice(self):
        video = self._assets().rename(self.film / "shots/S02.mp4")
        write_json(self.film / "qa/BRIEF-RULES.json", {"product_name": "Backpack"})
        self.still.rename(self.still.with_name("S02-first.jpg"))
        self.row.update(id="S02", beat={"shot_size": "medium", "t0": 0, "t1": 0.367}, closeness="other",
                        sec=0.367, t1=0.367, job="把包举到镜头前。", silent=False, spoken="从", speech_pace="fast")
        self._mode("beat")
        write_json(self.plan, {"shots": [{"id": "S01", "spoken": "看这个包"}, self.row]})
        bootstrap = self.film / "shots/S01.mp4"
        bootstrap.write_bytes(b"bootstrap video")
        voice = self.film / "qa/S01-voice.wav"
        import wave

        with wave.open(str(voice), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(32000))
        write_json(self.film / "qa/VOICE-LOCK.json", {
            "source_shot": "S01", "source_sha256": video_qa.file_sha256(bootstrap),
            "wav": "qa/S01-voice.wav", "wav_sha256": video_qa.file_sha256(voice), "trim_start_sec": 0,
        })
        directions = "Hold the bag in front of the camera."
        with mock.patch.object(h3_submit, "invoke_vlm", return_value=({"directions": directions}, "codex:test")):
            h3_submit._ensure_english_directions(self.film, self.row, "codex")
        base_seed = 83
        task = self.film / "tasks/S02.task.json"
        low_coverage = "S02: ASR meaning failed: low ordered speech coverage"
        asr_failure = "S02: ASR meaning failed: changed words"
        for version, attempts in ((8, range(2)), (9, range(3, 7)), (12, range(7, 11))):
            previous_prompt, _, previous_voice, meta = h3_submit._generation_inputs(self.film, self.row, beat_version=version)
            for attempt in attempts:
                video.write_bytes(f"version {version}, attempt {attempt}".encode())
                write_json(task, {
                    **meta, "state": "NEEDS_ACCEPTANCE", "task_id": f"v{version}-{attempt}",
                    "download_sha256": video_qa.file_sha256(video), "duration_requested": self.row["sec"],
                    "seed": base_seed + 1000 * attempt,
                    "generation": {"base_seed": base_seed, "attempt": attempt}, "failure_categories": ["asr_meaning"],
                })
                issue = asr_failure if version == 12 else low_coverage
                candidates.archive_current_shot(self.film, "S02", issues=[issue], clear_active=(version, attempt) != (12, 10))

        items = candidates.load_candidates(self.film)["shots"]["S02"]["items"]
        version, _, _ = h3_submit._submission_inputs(self.film, self.row, items[:4], "codex")
        self.assertEqual(version, 12)
        self.assertEqual(previous_voice, voice)
        self.assertIn("<Audio 1>", previous_prompt)
        novoice_submission = h3_submit._submission_inputs(self.film, self.row, items, "codex")
        self.assertEqual(novoice_submission[0], h3_submit.BEAT_SYLLABLE_NOVOICE_VERSION)
        syllable_meta = meta

        # Prior ladder history already exceeds the shot-level hard cap — no more H3 burns.
        stack = self._mock_generation_media()
        submissions = []

        def request(_key, path, method="GET", body=None, **_kwargs):
            if method == "POST":
                submissions.append(body)
                return json.dumps({"taskId": f"retry-{len(submissions)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=request))
        stack.enter_context(mock.patch.object(h3_submit, "_check_downloaded_shot",
                                             side_effect=h3_submit.AttemptFailed(asr_failure, "asr_meaning")))
        capped = h3_submit.generate(self.film, shots=["S02"], base_seed=base_seed)
        self.assertFalse(capped["ok"])
        self.assertEqual(submissions, [])
        self.assertGreaterEqual(h3_submit.video_attempts_used(self.film, "S02", items),
                                h3_submit.MAX_ATTEMPTS)

        # Fresh shot quota: novoice still gets a full regular round (≤ MAX_ATTEMPTS) without voice.
        ledger = candidates.load_candidates(self.film)
        ledger["shots"]["S02"] = {"items": [], "active": None}
        candidates.save_candidates(self.film, ledger)
        if task.is_file():
            task.unlink()
        if video.is_file():
            video.unlink()
        seeds = [base_seed + 1000 * attempt for attempt in range(h3_submit.MAX_ATTEMPTS)]
        submissions.clear()
        submit_log = stack.enter_context(mock.patch.object(h3_submit, "log"))
        stack.enter_context(mock.patch.object(h3_submit, "_submission_inputs", return_value=novoice_submission))
        result = h3_submit.generate(self.film, shots=["S02"], base_seed=base_seed)
        self.assertEqual([body["seed"] for body in submissions], seeds)
        self.assertFalse(any("<Audio 1>" in str(call.args) for call in submit_log.call_args_list))
        state = json.loads(task.read_text())
        self.assertEqual(state["generation_version"], 13)
        self.assertIsNone(state["voice_ref"])
        self.assertIsNone(state["voice_sha256"])
        self.assertNotEqual(state["prompt_sha256"], syllable_meta["prompt_sha256"])
        self.assertEqual(state["direction_sha256"], syllable_meta["direction_sha256"])
        self.assertEqual(state["image_sha256"], syllable_meta["image_sha256"])
        prompt = submissions[0]["prompt"]
        self.assertEqual([body["prompt"] for body in submissions], [prompt] * h3_submit.MAX_ATTEMPTS)
        expected, _, _, _ = h3_submit._generation_inputs(
            self.film, self.row, beat_version=h3_submit.BEAT_SYLLABLE_NOVOICE_VERSION, generic_carry=True)
        self.assertEqual(prompt, expected)
        for body in submissions:
            self.assertNotIn("referenceAudiosBase64", body)
            self.assertEqual([base64.b64decode(image) for image in body["referenceImagesBase64"]], [b"first", b"product"])
        self.assertIn(directions, prompt)
        self.assertIn("Follow the described action and opening pose", prompt)
        self.assertIn("Maintain the specified shot size throughout.", prompt)
        self.assertIn("Speak only that single tagged syllable, immediately and alone, and do not add any other word.", prompt)
        self.assertEqual(script_lint.extract_dialogue_segments(prompt), ["从"])
        self.assertEqual(prompt.count("从"), 1)
        self.assertNotIn("distribute the words evenly", prompt)
        self.assertNotIn("enunciate each syllable", prompt)
        self.assertFalse(result["ok"])
        self.assertEqual([attempt["seed"] for attempt in result["attempts"]], seeds)
        items = candidates.load_candidates(self.film)["shots"]["S02"]["items"]
        n = h3_submit.MAX_ATTEMPTS
        self.assertEqual([item["prompt_sha256"] for item in items[-n:]], [state["prompt_sha256"]] * n)
        self.assertEqual([item["generation"]["attempt"] for item in items[-n:]], list(range(n)))
        self.assertLessEqual(h3_submit.video_attempts_used(self.film, "S02", items),
                             h3_submit.MAX_ATTEMPTS)
        self.assertFalse(h3_submit.generate(self.film, shots=["S02"], base_seed=base_seed)["ok"])
        self.assertEqual(len(submissions), n)

        stack.enter_context(mock.patch.object(h3_submit, "validate_visual_lock_data", return_value=[]))
        stack.enter_context(mock.patch.object(h3_submit, "validate_meaning_lock_data", return_value=[]))
        write_json(self.film / "qa/H3-MEANING.json", {"shots": {"S02": {"asr_sha256": "verified"}}})
        write_json(task, {**state, "state": "DOWNLOADED", "acceptance": "PASS", "technical_decode": "PASS",
                          "sha256": state["download_sha256"], "acceptance_asr_sha256": "verified"})
        self.assertEqual(h3_submit.accepted_shot_errors(self.film, self.row), [])

    def test_identical_submission_rejections_are_archived_per_prompt(self):
        self._assets().unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        n = h3_submit.MAX_ATTEMPTS
        responses = [HTTPError("/v1/videos", 400, "Rejected", {}, io.BytesIO(b"rejected")) for _ in range(n * 2)]
        request = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=responses))
        first = h3_submit.generate(self.film)
        self.row["job"] = "Show the product in the presenter's hands."
        self._mode("motion")
        second = h3_submit.generate(self.film)
        self.assertFalse(first["ok"])
        self.assertFalse(second["ok"])
        self.assertEqual(request.call_count, n * 2)
        self.assertEqual([item["seed"] for item in second["attempts"]], [83 + 1000 * i for i in range(n)])
        self.assertEqual(len({item["candidate"] for result in (first, second) for item in result["attempts"]}), n * 2)
        self.assertFalse(h3_submit.generate(self.film)["ok"])
        self.assertEqual(request.call_count, n * 2)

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

    def test_generation_size_change_requires_archiving_active_task(self):
        self._assets()
        self._mode("motion")
        stack = self._mock_generation_media()
        request = stack.enter_context(mock.patch.object(h3_submit, "req"))
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "576x1024"}):
            self._archive_attempt(b"old movie", 0, clear=False)
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "480x864"}):
            with self.assertRaisesRegex(ValueError, "generation inputs changed"):
                h3_submit.run(self.film, "S01")
        request.assert_not_called()

    def _archive_attempt(self, content, attempt, *, clear=True, legacy=False):
        video = self.film / "shots/S01.mp4"
        video.write_bytes(content)
        meta = h3_submit._generation_inputs(self.film, self.row)[3]
        if legacy:
            meta.pop("generation_version", None)
            meta.pop("h3_size", None)
            meta["prompt_sha256"] = "0" * 64
        write_json(self.film / "tasks/S01.task.json", {
            **meta, "state": "NEEDS_ACCEPTANCE", "task_id": f"old-{attempt}",
            "download_sha256": video_qa.file_sha256(video), "duration_requested": 4,
            "seed": 83 + 1000 * attempt, "generation": {"base_seed": 83, "attempt": attempt},
        })
        return candidates.archive_current_shot(self.film, "S01", clear_active=clear, issues=["old issue"])

    def test_recheck_accepts_candidates_at_historical_sizes(self):
        self._assets()
        self._mode("motion")
        stack = self._mock_generation_media()
        request = stack.enter_context(mock.patch.object(h3_submit, "req"))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli"),
        ] * 2))
        for old_task in (False, True):
            with self.subTest(old_task=old_task):
                with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "576x1024"}):
                    candidate = self._archive_attempt(f"old movie {old_task}".encode(), int(old_task))
                task_path = self.film / candidate["task"]
                if old_task:
                    task = json.loads(task_path.read_text())
                    task.pop("h3_size", None)
                    write_json(task_path, {**task, "generation_version": 2})
                    index = candidates.load_candidates(self.film)
                    index["shots"]["S01"]["items"][-1].pop("h3_size", None)
                    candidates.save_candidates(self.film, index)
                with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "480x864"}):
                    result = h3_submit.recheck_candidates(self.film)
                    self.assertTrue(result["complete"], result)
                    self.assertEqual(result["shots"]["S01"]["candidate_id"], candidate["candidate_id"])
                active = json.loads((self.film / "tasks/S01.task.json").read_text())
                self.assertEqual(active.get("h3_size"), None if old_task else {"width": 576, "height": 1024})
                self.assertEqual(active["rechecked_h3_size"], {"width": 480, "height": 864})
                self.assertTrue((self.film / candidate["video"]).is_file())
        self.still.write_bytes(b"changed still")
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "480x864"}):
            result = h3_submit.recheck_candidates(self.film)
            self.assertFalse(result["ok"])
            self.assertEqual(result["shots"]["S01"]["failures"], {})
            for item in candidates.load_candidates(self.film)["shots"]["S01"]["items"]:
                explicit = h3_submit.recheck_candidates(self.film, candidate=item["candidate_id"])
                issues, = explicit["shots"]["S01"]["failures"].values()
                self.assertIn("generation inputs changed", issues[0])
        request.assert_not_called()

    def test_generate_does_not_reset_attempts_after_size_change(self):
        self._assets()
        self._mode("motion")
        stack = self._mock_generation_media()
        request = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=[
            b'{"taskId":"new-size"}', b'{"status":"SUCCEEDED"}', b'new movie',
        ]))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli"),
        ]))
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "576x1024"}):
            for attempt in range(h3_submit.MAX_ATTEMPTS):
                self._archive_attempt(f"old movie {attempt}".encode(), attempt)
        with mock.patch.dict(os.environ, {"REPLICA_H3_SIZE": "480x864"}):
            result = h3_submit.generate(self.film)
        self.assertFalse(result["ok"])
        request.assert_not_called()
        self.assertGreaterEqual(
            h3_submit.video_attempts_used(
                self.film, "S01", candidates.load_candidates(self.film)["shots"]["S01"]["items"]),
            h3_submit.MAX_ATTEMPTS)
        self.assertFalse(result.get("complete"))

    def test_recheck_promotes_first_passing_candidate_through_normal_gates(self):
        video = self._assets()
        self._mode("motion")
        self.row.update(silent=False, spoken="看中这一只。")
        write_json(self.plan, {"shots": [self.row]})
        older = self._archive_attempt(b"older", 0, legacy=True)
        newer = self._archive_attempt(b"newer", 1)
        latest = self._archive_attempt(b"latest", 2)
        write_json((self.film / newer["video"]).with_name("asr.json"), {"text": "看重这一纸。"})
        write_json((self.film / latest["video"]).with_name("asr.json"), {"text": "看中这两只。"})
        stack = self._mock_generation_media()
        stack.enter_context(mock.patch.object(h3_submit, "has_audio_stream", return_value=True))
        stack.enter_context(mock.patch.object(h3_submit, "scan_audio_glitches", return_value={"segments": [1]}))
        bank = stack.enter_context(mock.patch.object(h3_submit, "ensure_voice_lock", return_value={}))
        stack.enter_context(mock.patch.object(h3_submit, "voice_requirements", return_value=("HOST", "S01", Path("bank.wav"))))
        request = stack.enter_context(mock.patch.object(h3_submit, "req"))

        def transcribe(_film, _shot, archived_video, dest, _language):
            self.assertEqual(archived_video, (self.film / older["video"]).resolve())
            write_json(dest, {"text": "看重这一纸。"})

        transcriber = stack.enter_context(mock.patch.object(asr_verify, "_transcribe", side_effect=transcribe))
        # Recheck order reviews newer first then older. Soft action_match alone is
        # SOFT_ACTION-eligible; pin a hard identity miss on the failing take.
        bad_product = product_response(6)
        bad_product["identity_ok"] = [False] * 6
        model = stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6, good=False), "codex:cli"), (bad_product, "codex:cli"),
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli"),
        ]))
        stage = stack.enter_context(mock.patch.object(pipeline, "cmd_set", return_value=0))
        stack.enter_context(mock.patch("sys.argv", ["replica_pipeline", "recheck-candidates", str(self.film), "--shot", "S01"]))
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(video.read_bytes(), b"older")
        self.assertEqual(pipeline.validate_h3(self.film), [])
        self.assertTrue((self.film / older["video"]).with_name("asr.json").is_file())
        task = json.loads((self.film / "tasks/S01.task.json").read_text())
        self.assertEqual((task["state"], task["task_id"]), ("DOWNLOADED", "old-0"))
        self.assertEqual(task["prompt_sha256"], "0" * 64)
        self.assertEqual(json.loads((self.film / older["task"]).read_text()), task)
        index = candidates.load_candidates(self.film)["shots"]["S01"]
        self.assertEqual(index["active"], older["candidate_id"])
        self.assertEqual(index["items"][0]["issues"], [])
        self.assertTrue(any("identity" in str(issue).lower() for issue in index["items"][1]["issues"]))
        self.assertIn("number or negation changed", index["items"][2]["issues"][0])
        self.assertEqual(model.call_count, 4)
        transcriber.assert_called_once()
        bank.assert_called_once()
        request.assert_not_called()
        self.assertEqual(stage.call_args.args[0].stage, "5_h3")

    def test_generate_reuses_candidate_from_another_seed_before_submitting(self):
        self._assets()
        self._mode("motion")
        archived = self._archive_attempt(b"reuse", 0, clear=False)
        stack = self._mock_generation_media()
        request = stack.enter_context(mock.patch.object(h3_submit, "req"))
        stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (product_response(6), "codex:cli"),
        ]))
        self.assertTrue(h3_submit.generate(self.film, base_seed=31)["complete"])
        self.assertEqual(candidates.load_candidates(self.film)["shots"]["S01"]["active"], archived["candidate_id"])
        request.assert_not_called()

    def test_failed_recheck_updates_issues_and_generate_continues_attempts(self):
        video = self._assets()
        self._mode("motion")
        first = self._archive_attempt(b"rejected", 0, clear=False)
        stack = self._mock_generation_media()
        bad_product = product_response(6)
        bad_product["identity_ok"] = [False] * 6
        model = stack.enter_context(mock.patch.object(shot_review, "invoke_vlm", side_effect=[
            (pair_response(6), "codex:cli"), (bad_product, "codex:cli"),
        ] + [(pair_response(6), "codex:cli"), (product_response(6), "codex:cli")]))
        request = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=[
            b'{"taskId":"next"}', b'{"status":"SUCCEEDED"}', b'new movie',
        ]))
        with mock.patch("sys.argv", ["replica_pipeline", "recheck-candidates", str(self.film)]):
            self.assertEqual(pipeline.main(), 2)
        entry = candidates.load_candidates(self.film)["shots"]["S01"]["items"][0]
        self.assertTrue(any("identity" in str(issue).lower() for issue in entry["issues"]))
        self.assertEqual(video.read_bytes(), b"rejected")
        self.assertFalse((self.film / "qa/H3-VISUAL-LOCK.json").exists())
        self.assertTrue(h3_submit.generate(self.film)["complete"])
        index = candidates.load_candidates(self.film)["shots"]["S01"]
        self.assertEqual([row["attempt"] for row in index["items"]], [1, 2])
        self.assertEqual(index["items"][0]["candidate_id"], first["candidate_id"])
        self.assertEqual(index["active"], "S01-attempt002")
        self.assertEqual(request.call_args_list[0].args[3]["seed"], 1083)
        self.assertEqual(model.call_count, 4)

    def test_recovered_comfy_output_enters_normal_acceptance(self):
        video = self._assets()
        video.unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        req = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=[
            b'{"taskId":"job"}',
            b'{"status":"FAILED","engineTaskId":"engine","error":{"message":"reference_video_abc.mp4"}}',
        ]))
        history = {"engine": {"status": {"status_str": "success"}, "outputs": {"node": {"gifs": [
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
        with mock.patch.object(h3_submit, "log") as log:
            self.assertTrue(h3_submit.generate(self.film)["complete"])
        log.assert_any_call("S01", "recovered job from ComfyUI")
        self.assertEqual(req.call_count, 2)
        self.assertTrue(comfy.call_args_list[0].args[0].endswith("/history/engine"))
        self.assertIn("filename=render.mp4&subfolder=jobs&type=output", comfy.call_args_list[1].args[0])
        self.assertEqual(video.read_bytes(), b"recovered mp4")
        state = json.loads((self.film / "tasks/S01.task.json").read_text())
        self.assertTrue(state["recovered_from_comfy"])
        self.assertEqual(state["acceptance"], "PASS")

    def test_missing_hypit_project_does_not_resubmit_motion_shot(self):
        video = self._assets()
        video.unlink()
        self._mode("motion")
        stack = self._mock_generation_media()
        stack.enter_context(mock.patch.object(h3_submit, "has_audio_stream", return_value=True))
        stack.enter_context(mock.patch.object(shutil, "which", return_value="/mock/bin/hypit"))
        stack.enter_context(mock.patch.object(Path, "cwd", return_value=self.film.resolve()))
        stack.enter_context(mock.patch.dict(os.environ, {"REPLICA_HYPIT_PROJECT": ""}))
        request = stack.enter_context(mock.patch.object(h3_submit, "req", side_effect=[
            b'{"taskId":"keep-this-task"}', b'{"status":"SUCCEEDED"}', b'movie',
            ValueError("unexpected second H3 submission"),
        ]))

        def run(command, **kwargs):
            if Path(command[0]).name == "hypit":
                raise subprocess.CalledProcessError(1, command, stderr="CLI_ERROR No Hypit project was found")

        h3_submit.subprocess.run.side_effect = run
        with self.assertRaisesRegex(ValueError, "No Hypit project.*REPLICA_HYPIT_PROJECT"):
            h3_submit.generate(self.film)
        self.assertEqual([call.args[1] for call in request.call_args_list], [
            "/v1/videos", "/v1/videos/keep-this-task", "/v1/videos/keep-this-task/file",
        ])
        self.assertEqual([Path(call.args[0][0]).name for call in h3_submit.subprocess.run.call_args_list], ["ffmpeg"])
        state = json.loads((self.film / "tasks/S01.task.json").read_text())
        self.assertEqual((state["state"], state["task_id"]), ("NEEDS_ACCEPTANCE", "keep-this-task"))
        self.assertIn("REPLICA_HYPIT_PROJECT", state["acceptance_error"])
        self.assertEqual(video.read_bytes(), b"movie")

    def test_failed_visual_review_cannot_be_overridden(self):
        self._assets()
        entry = self._review()
        write_json(self.film / "qa/HUMAN-OVERRIDE.json", {"shots": {"S01": {
            "shot_sha256": entry["shot_sha256"], "review_id": entry["review_id"], "reason": "Allowed by human"
        }}})
        self.assertEqual(entry["status"], "FAIL")
        self.assertIn("visual review failed", self._visual_errors()[0])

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
        self.assertEqual(h3_submit.active_task_guard(task.parent, task.with_name("S02.task.json")), task)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_stage_gates_accept_a_mock_render_using_canon_scale(self):
        from replica_pipeline import person_lock, size_lock

        video = self._assets()
        source = self.film / "source.mp4"
        clip = self.film / "mock-h3.mp4"
        for path, color, size, duration in ((source, "red", "144x256", 8), (clip, "blue", "480x864", 4)):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            f"color={color}:s={size}:r=24:d={duration}", "-c:v", "libx264", str(path)], check=True)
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
        write_json(self.film / "qa/SIZE-LOCK.json", {"source": "first_frame"})
        adaptation = {"t0": 0, "t1": 0.5, "source_action": "Fold soft bag",
                      "replacement_action": "Hold rigid bag", "reason": "Rigid shell"}
        self.assertEqual(self._propose([adaptation])[0], 0)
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
        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        lock_response = {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS +
                                         ("framing_match", "no_captions"), True),
                         "scale": scale, "issues": [], "note": ""}
        with mock.patch.object(automation, "invoke_vlm", return_value=(lock_response, "codex:cli")):
            automation._write_still_reviews(self.film, self.row, "auto")
        still_response = {**dict.fromkeys(vlm_review.STILL_FLAGS, True), "clean_refs_ok": [True],
                          "product_box": [0.1, 0.3, 0.6, 0.6], "issues": [], "scale": scale}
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
        archived = candidates.archive_current_shot(self.film, "S01", clear_active=True)
        with (
            mock.patch.object(h3_submit, "req", side_effect=AssertionError("unexpected H3 request")),
            mock.patch.object(shot_review, "invoke_vlm", side_effect=[
                (pair_response(6), "codex:cli"), (product_response(6), "codex:cli")
            ]),
        ):
            args = argparse.Namespace(film=self.film, shot=["S01"], provider="auto", candidate=archived["candidate_id"])
            self.assertEqual(pipeline.cmd_recheck_candidates(args), 0)
        self.assertEqual(pipeline.cmd_gate_check(argparse.Namespace(film=self.film, stage="5_h3")), 0)
        result = assemble_tools.assemble_film(self.film, allow_uncaptioned=True, width=144, height=256)
        self.assertEqual(result["action_adaptations"], {"S01": [adaptation]})
        self.assertTrue(Path(result["captioned"]).is_file())
        self.assertEqual(assemble_tools.validate_assemble_data(self.film, strict=True), [])
        write_json(self.film / "qa/assemble-check.json", {**result["assemble_check"], "action_adaptations": {}})
        self.assertIn("stale action adaptations", " ".join(assemble_tools.validate_assemble_data(self.film, strict=True)))
