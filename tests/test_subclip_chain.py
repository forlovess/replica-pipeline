import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import asr_verify, automation, beats, h3_submit, pipeline, shot_review, still_qa, subclip_plan, vlm_review
from replica_pipeline import recovery
from replica_pipeline.config import MOTION_CONFIG_NAME
from replica_pipeline.script_lint import estimate_zh_speech, lint_prompt, read_strict_json
from replica_pipeline.video_qa import ffprobe_duration, file_sha256


class SubclipChainTests(unittest.TestCase):
    I2V_COMPLETION_DIRECTION = (
        "Finish every action described in the directions cleanly so the completed state remains clearly visible "
        "at the end without cutting or reverting to an unfinished state."
    )
    PARENT_REPAIR = {
        "job": "Start with the lamp positioned toward camera. Switch it on and turn the visible dial.",
        "adaptation_reason": "提前摆好灯，让开关和旋钮在同一角度清晰可见。",
    }
    PARENT_ALIGNMENT = {
        "job": "Begin with the lamp lit and its dial facing camera. Turn the dial and hold the changed light level.",
        "adaptation_reason": "从已经亮起的状态开始，清楚展示旋钮调节。",
    }

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.film = Path(directory.name).resolve()
        self.row = {
            "id": "S01", "sec": 8, "spoken": "先把灯打开。接着转动旋钮。", "silent": False,
            "job": "Turn on the lamp, then turn its dial.", "adaptation_reason": "",
            "t0": 0, "t1": 8, "closeness": "other", "generation_mode": beats.SCRIPT_STILL_MODE,
            "beat": {"t0": 0, "t1": 8, "shot_size": "close_up", "presenter_visible": True,
                     "product_visible": True, "visual_hook_type": "", "action_category": "demonstration",
                     "intent": "Show the controls", "kind": "content", "subject": "lamp"},
        }
        self.parts = [
            {"sec": 4, "spoken": "先把灯打开。", "job": "Turn on the lamp."},
            {"sec": 4, "spoken": "接着转动旋钮。", "job": "With the lamp lit, turn its dial."},
        ]
        self.plan = self.film / automation.PLAN_NAME
        self.splits = self.film / "qa/SUBCLIP-PLANS.json"
        self.still = self.film / "first-frames/h3/S01-first.jpg"
        self.still.parent.mkdir(parents=True)
        self.still.write_bytes(b"opening")
        self.enterContext(patch.object(automation, "_kit_presenter",
                                       return_value=({"outfit": "Plain linen shirt", "gender": "female", "apparent_age": "adult", "hair": "Brown curls"}, "Daylit studio")))
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.failure = {"ok": False, "shot": "S01", "attempts": []}
        self.state = pipeline.blank_state(self.film.name)
        self.state["closeness"] = "other"
        for stage in pipeline.STAGE_ORDER[:4]:
            self.state["stages"][stage].update(status="pass", fixture=stage)
        self.state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, self.state)

    def prepare(self, parts=None):
        with patch.object(automation, "invoke_vlm", return_value=(
                {"parts": self.parts if parts is None else parts}, "codex:test")) as model:
            prepared = automation._prepare_subclip_split(self.film, self.state, self.failure, provider="codex")
        return prepared, model

    def locked_voice(self):
        voice = self.film / "qa/voice-lock/S01-voice.wav"
        voice.parent.mkdir()
        voice.write_bytes(b"locked voice")
        return voice

    def test_split_archives_only_failed_shot_and_resets_h3_onward(self):
        task = self.film / "tasks/S01.task.json"
        other = self.film / "tasks/S02.task.json"
        script_lock = self.film / "qa/SCRIPT-LOCK.json"
        vlm_review.write_json(task, {"state": "NEEDS_ACCEPTANCE", "acceptance": "FAIL"})
        vlm_review.write_json(other, {"state": "DOWNLOADED", "acceptance": "PASS"})
        script_lock.write_bytes(b"script lock")
        immutable = {path: path.read_bytes() for path in (self.plan, self.still, other, script_lock)}
        stages = copy.deepcopy(self.state["stages"])
        prepared, model = self.prepare()
        self.assertTrue(prepared)
        self.assertEqual(model.call_args.args[0], [self.still])
        prompt = model.call_args.args[1]
        for detail in ("<Picture 1>", "under 40 words", "1–2 short plain sentences", "observable action",
                       "end state", "fingertip-level", "numeric timestamps", "4.0s",
                       "distinct hand or upper-body interaction", "hold/display/static"):
            self.assertIn(detail, prompt)
        entry = read_strict_json(self.splits)["shots"]["S01"]
        self.assertEqual(entry["parts"], self.parts)
        self.assertEqual(entry["frame_sha256"], file_sha256(self.still))
        self.assertEqual(entry["beat_plan_sha256"], file_sha256(self.plan))
        self.assertFalse(task.exists())
        self.assertTrue((self.film / "shots/candidates/S01/attempt-001/S01.task.json").is_file())
        self.assertEqual({path: path.read_bytes() for path in immutable}, immutable)
        updated = pipeline.load(self.film)["stages"]
        for stage in pipeline.STAGE_ORDER[:4]:
            self.assertEqual(updated[stage], stages[stage])
        self.assertEqual(updated["5_h3"]["status"], "pending")
        self.assertEqual(updated["6_assemble"]["status"], "pending")
        self.state["stages"]["5_h3"]["status"] = "fail"
        prepared, model = self.prepare()
        self.assertFalse(prepared)
        model.assert_not_called()

    def test_stale_split_plan_versions_are_ignored_and_replaced_once(self):
        self.assertTrue(self.prepare()[0])
        original = read_strict_json(self.splits)["shots"]["S01"]
        for version in (None, 1, 2):
            with self.subTest(version=version):
                stale = {key: value for key, value in original.items() if key != "plan_version"}
                if version is not None:
                    stale["plan_version"] = version
                vlm_review.write_json(self.splits, {"shots": {"S01": stale}})
                self.assertIsNone(subclip_plan.current(self.film, self.row))

                self.state["stages"]["5_h3"]["status"] = "fail"
                prepared, model = self.prepare()
                self.assertTrue(prepared)
                model.assert_called_once()
                refreshed = subclip_plan.current(self.film, self.row)
                self.assertEqual(refreshed["plan_version"], subclip_plan.SUBCLIP_PLAN_VERSION)
                self.assertEqual(refreshed["parts"], self.parts)
                raw = read_strict_json(self.film / refreshed["raw"]["raw"]["path"])
                self.assertEqual(raw["inputs"]["plan_version"], refreshed["plan_version"])

                self.state["stages"]["5_h3"]["status"] = "fail"
                prepared, model = self.prepare()
                self.assertFalse(prepared)
                model.assert_not_called()

    def test_split_becomes_stale_when_only_parent_job_changes(self):
        self.assertTrue(self.prepare()[0])
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual(entry.get("job"), self.row["job"])
        changed = {**self.row, "job": "Keep the controls facing the camera."}
        self.assertIsNone(subclip_plan.current(self.film, changed))

        # Older entries already bound the parent job in their hashed raw response.
        legacy = {key: value for key, value in entry.items() if key != "job"}
        vlm_review.write_json(self.splits, {"shots": {"S01": legacy}})
        self.assertEqual(subclip_plan.current(self.film, self.row), legacy)
        self.assertIsNone(subclip_plan.current(self.film, changed))

    def test_rejects_invalid_parts_without_archiving_or_resetting(self):
        task = self.film / "tasks/S01.task.json"
        vlm_review.write_json(task, {"state": "FAILED", "task_id": "old"})
        original = pipeline.film_pipeline(self.film).read_bytes()
        cases = [
            ("spoken", "先打开。"),
            ("sec", 2),
            ("sec", 4.5),
            ("sec", float("nan")),
            ("sec", True),
            ("job", "Turn on the lamp 开关."),
            ("job", "Cut to the lit lamp."),
            ("job", "Turn on <Picture 1>."),
            ("spoken", "  "),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                edited = [{**self.parts[0], key: value}, self.parts[1]]
                self.assertFalse(self.prepare(edited)[0])
        self.assertFalse(self.prepare(self.parts[:1])[0])
        self.row["spoken"] = "把灯打开" * 10 + "。接着转动旋钮。"
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertFalse(self.prepare([
            {**self.parts[0], "sec": 2.5, "spoken": "把灯打开" * 10 + "。"},
            {**self.parts[1], "sec": 4.0},
        ])[0])
        self.assertFalse(self.splits.exists())
        self.assertTrue(task.exists())
        self.assertEqual(pipeline.film_pipeline(self.film).read_bytes(), original)

    def test_pending_or_passed_task_stops_split_before_vlm(self):
        for state in ({"state": "SUBMITTED", "task_id": "pending"}, {"state": "PENDING"}, {"acceptance": "PASS"}):
            with self.subTest(state=state):
                vlm_review.write_json(self.film / "tasks/S01.task.json", state)
                prepared, model = self.prepare()
                self.assertFalse(prepared)
                model.assert_not_called()

    def test_autorun_resumes_at_h3_after_split_for_own(self):
        self.state["closeness"] = self.row["closeness"] = "own"
        pipeline.save(self.film, self.state)
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "stage_observations", return_value={}), \
                patch.object(automation, "generate", side_effect=[
                    self.failure, {"ok": True, "complete": True}]) as generate, \
                patch.object(automation, "invoke_vlm", return_value=({"parts": self.parts}, "codex:test")):
            result = automation.autorun(self.film, resume_after=4, provider="codex")
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(self.splits.is_file())

    def failed_visual_take(self, take, *, part=2, categories=None, checks="job_achieved", has_sheet=True):
        candidate = f"shots/candidates/{self.row['id']}/subclips/part-{part}/scope/take-{take:02d}"
        sheet = self.film / candidate / "review.jpg"
        if has_sheet:
            sheet.parent.mkdir(parents=True, exist_ok=True)
            sheet.write_bytes(f"review {part}/{take}".encode())
        return {"part": part, "candidate": candidate, "failure_categories": categories or ["subclip_visual"],
                "issues": [f"subclip visual review failed: {checks}"]}, sheet

    def test_subclip_review_checks_for_unsupported_objects(self):
        _, sheet = self.failed_visual_take(1, part=1)
        take = sheet.parent
        (take / "part-1-last.jpg").write_bytes(b"last frame")
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        state = {"part": 1, "download_sha256": "video", "image_sha256": ["opening"]}
        with patch.object(h3_submit, "write_jpeg"), patch.object(h3_submit, "extract_review_frame"), \
                patch.object(h3_submit, "build_review_sheet"), \
                patch.object(h3_submit, "invoke_vlm", return_value=(
                    dict(h3_submit.SUBCLIP_VISUAL_FLAGS, job_gap=""), "codex:test")) as model:
            h3_submit._review_subclip(self.film, self.row, self.parts[0], take, [self.still], state, 4, "codex")
        self.assertIn(
            "Check for impossible contact such as intersection with hands or props, or unsupported objects "
            "floating, levitating, or sliding on their own without visible hand grip or physical support. ",
            model.call_args.args[1],
        )

    def test_live_subclip_review_requires_gap_consistent_with_job_flag(self):
        _, sheet = self.failed_visual_take(1)
        take = sheet.parent
        (take / "part-2-last.jpg").write_bytes(b"last frame")
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        flags = subclip_plan.SUBCLIP_VISUAL_FLAGS
        gap = "The dial should reach a new position, but the frames show it staying still."
        cases = (
            (dict(flags, job_achieved=False), "invalid structured response"),
            (dict(flags, job_achieved=False, job_gap="  "), "invalid structured response"),
            (dict(flags, job_gap=gap), "invalid structured response"),
            (dict(flags, job_achieved=False, job_gap=gap), f"job_achieved: {gap}"),
            (dict(flags, job_gap=""), None),
        )
        with patch.object(h3_submit, "write_jpeg"), patch.object(h3_submit, "extract_review_frame"), \
                patch.object(h3_submit, "build_review_sheet"), patch.object(h3_submit, "invoke_vlm") as model:
            for response, issue in cases:
                with self.subTest(response=response):
                    model.return_value = response, "codex:test"
                    state = {"part": 2, "download_sha256": "video", "image_sha256": ["opening"]}
                    args = (self.film, self.row, self.parts[1], take, [self.still], state, 4, "codex")
                    if issue is None:
                        h3_submit._review_subclip(*args)
                    elif issue == "invalid structured response":
                        with self.assertRaisesRegex(h3_submit.ReviewSchemaError, "invalid structured subclip review"):
                            h3_submit._review_subclip(*args)
                    else:
                        with self.assertRaises(h3_submit.AttemptFailed) as caught:
                            h3_submit._review_subclip(*args)
                        self.assertEqual(str(caught.exception), f"subclip visual review failed: {issue}")
                        self.assertEqual(caught.exception.categories, ["subclip_visual"])
            model.return_value = (dict(flags, job_gap="", size_out_of_tolerance=True,
                                       size_evidence="GEN 1: too wide against the visible palm."), "codex:test")
            with self.assertRaisesRegex(h3_submit.AttemptFailed, "size_out_of_tolerance: GEN 1") as caught:
                h3_submit._review_subclip(*args)
            self.assertIn("size_out_of_tolerance", caught.exception.categories)

    def test_accepted_take_replays_legacy_flag_only_review(self):
        _, sheet = self.failed_visual_take(1, part=1)
        take = sheet.parent
        state = {"part": 1, "state": "DOWNLOADED", "acceptance": "PASS", "technical_decode": "PASS",
                 "image_sha256": [file_sha256(self.still)]}
        last = take / "part-1-last.jpg"
        for name, key in (("video.mp4", "download_sha256"), (last.name, "last_frame_sha256"),
                          ("asr.json", "asr_sha256")):
            artifact = take / name
            artifact.write_text(name)
            state[key] = file_sha256(artifact)
        part = self.parts[0]
        flags = subclip_plan.SUBCLIP_VISUAL_FLAGS
        state["review"] = {"provider": "codex:test", "raw": vlm_review.save_raw(
            self.film, "S01", "a" * 12, "subclip-review", flags, "codex:test",
            subclip_plan.review_inputs(take, state, part))}
        with patch.object(h3_submit, "_subclip_asr", return_value={"verdict": "PASS"}):
            self.assertEqual(h3_submit._checked_subclip_take(
                self.film, self.row, part, take, state, {"part": 1}), last)
        self.assertTrue(subclip_plan.valid_visual_response(dict(flags, job_gap="")))
        self.assertFalse(subclip_plan.valid_visual_response(dict(flags, job_gap="Unexpected gap.")))
        self.assertFalse(subclip_plan.valid_visual_response(dict(flags, job_gap="", extra=True)))

    @contextmanager
    def stitched_chain_fixture(self, error, *, visual_issues=None):
        self.row.update(id="S35", sec=8, t1=8, beat={**self.row["beat"], "t1": 8})
        self.failure["shot"] = "S35"
        self.still = self.still.with_name("S35-first.jpg")
        self.still.write_bytes(b"opening")
        self.parts = [{**part, "sec": 4.0} for part in self.parts]
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertTrue(self.prepare()[0])
        meta = {"mode": "ref2v", "h3_size": {"width": 64, "height": 96}}

        def generate_part(film, row, part, index, plan_sha, images, voice, meta, seed, provider, *, part_mode):
            _, inputs = h3_submit._subclip_take_inputs(
                film, row, part, index, 0, plan_sha, images, voice, meta, seed, part_mode=part_mode)
            take = h3_submit._subclip_folder(film, row["id"], index, inputs) / "take-01"
            take.mkdir(parents=True, exist_ok=True)
            for name in ("review.jpg", "video.mp4", f"part-{index}-last.jpg"):
                (take / name).write_text(part["job"])
            task = take / "take.task.json"
            vlm_review.write_json(task, inputs)
            return {"attempt": 0, "task_sha256": file_sha256(task)}, []

        def stitch(videos, output, _sec, _size, *, planned_parts, asr_passed=None, retryable=None):
            output.write_bytes(b"\n".join(video.read_bytes() for video in videos))

        def check(_film, _shot, _video, task, _role, _provider, **_kwargs):
            if subclip_plan.current(self.film, self.row)["parts"] == self.parts:
                if visual_issues is not None:
                    task["visual_issues"] = visual_issues
                raise error
            return {}, {}

        with patch.object(h3_submit, "pipeline_require"), \
                patch.object(h3_submit, "_generation_inputs",
                             side_effect=lambda *args, **kwargs: ("", [self.still], None, meta)), \
                patch.object(h3_submit, "_generate_subclip_part", side_effect=generate_part), \
                patch.object(h3_submit, "_checked_subclip_take",
                             side_effect=lambda film, row, part, take, state, inputs:
                             take / f"part-{inputs['part']}-last.jpg"), \
                patch.object(h3_submit, "_stitch_subclips", side_effect=stitch), \
                patch.object(h3_submit, "voice_requirements", return_value=("", "S00", None)), \
                patch.object(h3_submit, "accepted_shot_errors", return_value=[]), \
                patch.object(h3_submit, "_check_downloaded_shot", side_effect=check) as acceptance:
            yield acceptance

    def generate_stitched_chain(self):
        entry = subclip_plan.current(self.film, self.row)
        return h3_submit._generate_subclip_chain(self.film, self.row, entry, 83, "codex")

    def assert_stitched_visual_failure(self, failures, part, categories):
        attempt, = failures
        self.assertEqual(attempt.get("part"), part)
        self.assertEqual(attempt["failure_categories"], categories)
        self.assertEqual(attempt["stitched_candidate"], "shots/S35.mp4")
        take, = (self.film / f"shots/candidates/S35/subclips/part-{part}").glob("*/take-01")
        self.assertTrue((take / "review.jpg").is_file())
        self.assertEqual(attempt["candidate"], str(take.relative_to(self.film)))

    def test_stitched_visual_failure_attributes_part_on_fresh_and_cached_acceptance(self):
        error = h3_submit.AttemptFailed(
            "S35: VLM video review failed: At 2.016 seconds, the prop rises without support... at 8.064 seconds.",
            "impossible_contact",
        )
        with self.stitched_chain_fixture(error) as acceptance:
            for replay in (False, True):
                with self.subTest(replay=replay):
                    self.assert_stitched_visual_failure(
                        self.generate_stitched_chain(), 1, ["impossible_contact", "subclip_visual"])
            self.assertEqual(read_strict_json(self.film / "tasks/S35.task.json")["acceptance"], "FAIL")
            acceptance.assert_called_once()

    def test_stitched_visual_failure_uses_earliest_saved_evidence_timestamp(self):
        error = h3_submit.AttemptFailed("VLM video review failed at 8.064 seconds.", "job_achieved")
        issues = [{"check": "job_achieved", "evidence": "The action is already incomplete at 2.016."}]
        with self.stitched_chain_fixture(error, visual_issues=issues):
            for replay in (False, True):
                with self.subTest(replay=replay):
                    self.assert_stitched_visual_failure(
                        self.generate_stitched_chain(), 1, ["job_achieved", "subclip_visual"])

    def test_stitched_visual_failure_at_part_boundary_replays_the_second_take(self):
        error = h3_submit.AttemptFailed("VLM video review failed at 4.500s.", "asr_meaning",
                                        "subclip_visual", "job_achieved", "subclip_visual")
        with self.stitched_chain_fixture(error) as acceptance:
            for replay in (False, True):
                with self.subTest(replay=replay):
                    self.assert_stitched_visual_failure(
                        self.generate_stitched_chain(), 2, ["asr_meaning", "subclip_visual", "job_achieved"])
            acceptance.assert_called_once()

    def test_stitched_visual_failure_without_timestamp_uses_anchor_then_repair_budget(self):
        entry = {"parts": self.parts, "visual_repairs": [{"part": 1}] * subclip_plan.MAX_VISUAL_REPAIRS}
        for issue, part in (("The first frame changes.", 1), ("The final pose changes.", 2),
                            ("The subject disappears.", 2), ("The subject disappears at -1s.", 1),
                            ("The subject disappears at 99 seconds.", 2)):
            with self.subTest(issue=issue):
                self.assertEqual(h3_submit._stitched_subclip_failure_part(entry, {}, issue), part)
        entry["visual_repairs"] += [{"part": 2}] * subclip_plan.MAX_VISUAL_REPAIRS
        self.assertEqual(h3_submit._stitched_subclip_failure_part(entry, {}, "The subject disappears."), 1)

    def test_stitched_visual_failure_without_timestamp_uses_i2v_fallback_budget(self):
        entry = {"parts": self.parts, "part_modes": {"1": {"mode": "i2v"}},
                 "visual_repairs": [{"part": 1}] * 3}
        issue = "The subject disappears."
        for count, expected_part in enumerate((1, 1, 2)):
            with self.subTest(i2v_repairs=count):
                pending = {**entry, "visual_repairs": entry["visual_repairs"] + [{"part": 1, "mode": "i2v"}] * count}
                self.assertEqual(h3_submit._stitched_subclip_failure_part(pending, {}, issue), expected_part)

    def test_stitch_retimes_only_the_outlier_and_preserves_duration_gates(self):
        videos = [self.film / name for name in ("first.mp4", "second.mp4")]
        out = self.film / "stitched.mp4"
        size = {"width": 64, "height": 96}
        for durations, valid in (([4, 4.4, 8], True), ([4, 4.8], False), ([4, 4.4, 8.2], False)):
            with (self.subTest(durations=durations),
                  patch.object(h3_submit, "ffprobe_duration", side_effect=durations),
                  patch.object(h3_submit.subprocess, "run") as encode):
                if valid:
                    self.assertEqual(h3_submit._stitch_subclips(videos, out, 8, size, planned_parts=[4, 4]), [4, 4])
                else:
                    with self.assertRaises(h3_submit.StitchDurationError) as caught:
                        h3_submit._stitch_subclips(videos, out, 8, size, planned_parts=[4, 4])
                    self.assertEqual(caught.exception.part, 2)
                    self.assertEqual(caught.exception.categories, ["duration"])
                if len(durations) == 2:
                    encode.assert_not_called()
                else:
                    args = encode.call_args.args[0]
                    graph = args[args.index("-filter_complex") + 1]
                    self.assertEqual(graph.count("atempo="), 1)
                    self.assertNotIn("atempo=", next(stage for stage in graph.split(";") if stage.startswith("[0:a:0]")))
                    self.assertIn("atempo=", next(stage for stage in graph.split(";") if stage.startswith("[1:a:0]")))

    def test_stitched_asr_failure_keeps_non_visual_record(self):
        error = h3_submit.AttemptFailed("S35: ASR meaning failed at 5.016 seconds.", "asr_meaning")
        with self.stitched_chain_fixture(error) as acceptance:
            self.assertEqual(self.generate_stitched_chain(), [{
                "candidate": "shots/S35.mp4",
                "task_id": read_strict_json(self.film / "tasks/S35.task.json")["task_id"],
                "issues": [str(error)],
                "failure_categories": ["asr_meaning"],
                "part": 2,
                "part_retry_pending": True,
            }])
            root = self.film / "shots/candidates/S35/subclips"
            self.assertEqual(list((root / "part-1").glob("*/take-*/stitch-rejection.json")), [])
            marker, = (root / "part-2").glob("*/take-*/stitch-rejection.json")
            self.assertEqual(read_strict_json(marker)["task_sha256"], file_sha256(marker.with_name("take.task.json")))
            acceptance.assert_called_once()

    def test_stitched_asr_failure_without_timestamp_does_not_guess_a_part(self):
        error = h3_submit.AttemptFailed("S35: ASR meaning failed.", "asr_meaning")
        with self.stitched_chain_fixture(error) as acceptance:
            for _ in range(2):
                self.assertEqual(self.generate_stitched_chain(), [{
                    "candidate": "shots/S35.mp4",
                    "task_id": read_strict_json(self.film / "tasks/S35.task.json")["task_id"],
                    "issues": [str(error)],
                    "failure_categories": ["asr_meaning"],
                }])
            acceptance.assert_called_once()

    def test_cached_stitched_visual_failure_repairs_part_one_and_regenerates(self):
        error = h3_submit.AttemptFailed(
            "VLM video review failed: At 2.016s, the prop rises without support.", "impossible_contact")
        video, task = self.film / "shots/S35.mp4", self.film / "tasks/S35.task.json"
        job = "Keep the lamp on the table, press its switch, and hold the lit lamp in view."
        with self.stitched_chain_fixture(error) as acceptance:
            self.generate_stitched_chain()
            rejected_video, rejected_task = video.read_bytes(), task.read_bytes()
            failure = {**self.failure, "subclip_chain": True, "attempts": self.generate_stitched_chain()}
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.state["stages"]["6_assemble"]["status"] = "pass"
            with patch.object(automation, "invoke_vlm", return_value=({"job": job}, "codex:test")) as model:
                self.assertTrue(automation._prepare_subclip_visual_repair(
                    self.film, self.state, failure, provider="codex"))
            self.assertIn(
                "Do not allow hands or held props to disappear or leave an object floating or moving without "
                "visible physical support. ",
                model.call_args.args[1],
            )
            self.assertFalse(video.exists())
            self.assertFalse(task.exists())
            archive = self.film / "shots/candidates/S35/attempt-001"
            self.assertEqual((archive / "S35.mp4").read_bytes(), rejected_video)
            self.assertEqual((archive / "S35.task.json").read_bytes(), rejected_task)
            self.assertEqual([self.state["stages"][stage]["status"] for stage in ("5_h3", "6_assemble")],
                             ["pending", "pending"])
            entry = subclip_plan.current(self.film, self.row)
            self.assertEqual(entry["parts"], [{**self.parts[0], "job": job}, self.parts[1]])
            self.assertEqual([repair["part"] for repair in entry["visual_repairs"]], [1])
            self.assertEqual(self.generate_stitched_chain(), [])
            self.assertEqual(read_strict_json(task)["acceptance"], "PASS")
            self.assertEqual(video.read_text(), f"{job}\n{self.parts[1]['job']}")
            self.assertEqual(acceptance.call_count, 2)

    def test_visual_repair_uses_best_sheet_and_updates_only_failed_part(self):
        self.assertTrue(self.prepare()[0])
        self.state["stages"]["5_h3"]["status"] = "fail"
        attempts = [
            self.failed_visual_take(1, categories=["subclip_visual", "asr_meaning"])[0],
            self.failed_visual_take(2, checks="job_achieved, impossible_contact")[0],
            self.failed_visual_take(3, has_sheet=False)[0],
        ]
        best, best_sheet = self.failed_visual_take(4, checks="impossible_contact")
        attempts += [best, self.failed_visual_take(5, categories=["tool_error"])[0]]
        failure = {**self.failure, "subclip_chain": True, "attempts": attempts}
        task = self.film / "tasks/S01.task.json"
        vlm_review.write_json(task, {"state": "FAILED", "task_id": "old"})
        original = read_strict_json(self.splits)
        original["shots"]["S02"] = {"unrelated": True}
        vlm_review.write_json(self.splits, original)
        self.state["stages"]["6_assemble"]["status"] = "pass"
        earlier = copy.deepcopy(self.state["stages"])
        job = "The presenter rotates the exposed dial and holds it at its new setting."
        with patch.object(automation, "invoke_vlm", return_value=({"job": job}, "codex:test")) as model:
            self.assertTrue(automation._prepare_subclip_visual_repair(
                self.film, self.state, failure, provider="codex"))
            self.assertEqual(model.call_args.args[0], [best_sheet])
            self.assertEqual(model.call_args.kwargs["kind"], "subclip-visual-repair")
            prompt = model.call_args.args[1]
            for detail in ("OPENING ANCHOR", "<Picture 1>", "close_up", "4s", self.parts[1]["spoken"],
                           self.parts[1]["job"], "impossible_contact", "under 40 words", "1–2 short sentences",
                           "primary observable action", "steady ending hold", "six sampled frames",
                           "fingertip-level", "decimal timestamps", "occluded interiors", "visible physical support"):
                self.assertIn(detail, prompt)
            self.assert_repair_preserves_spoken_feature(prompt)
            self.assertNotIn("under 30 words", prompt)
            model.assert_called_once()
        updated = read_strict_json(self.splits)
        self.assertEqual(updated["shots"]["S02"], original["shots"]["S02"])
        entry = updated["shots"]["S01"]
        self.assertEqual(subclip_plan.current(self.film, self.row), entry)
        self.assertEqual(entry["parts"], [self.parts[0], {**self.parts[1], "job": job}])
        for key in ("spoken", "sec", "raw", "frame_sha256", "beat_plan_sha256"):
            self.assertEqual(entry[key], original["shots"]["S01"][key])
        self.assertEqual(len(entry["visual_repairs"]), 1)
        self.assertEqual(entry["visual_repairs"][0]["part"], 2)
        self.assertEqual(pipeline.load(self.film)["stages"]["5_h3"]["status"], "pending")
        self.assertEqual(pipeline.load(self.film)["stages"]["6_assemble"]["status"], "pending")
        self.assertEqual({s: self.state["stages"][s] for s in pipeline.STAGE_ORDER[:4]},
                         {s: earlier[s] for s in pipeline.STAGE_ORDER[:4]})
        self.assertTrue(self.state["locks"]["h3_submit"])
        self.assertFalse(self.state["locks"]["assemble"])
        self.assertFalse(task.exists())
        self.assertTrue((self.film / "shots/candidates/S01/attempt-001/S01.task.json").is_file())

    def test_visual_repair_falls_back_to_existing_sheet_for_each_part(self):
        self.row["sec"] = 12
        self.row["spoken"] += "最后指向刻度。"
        self.parts = [{**part, "sec": 4} for part in self.parts] + [
            {"sec": 4, "spoken": "最后指向刻度。", "job": "Point to the scale."},
        ]
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertTrue(self.prepare()[0])
        repair_jobs = {
            1: "Demonstrate the visible control.",
            2: "Turn the dial until a clear change is visible.",
            3: "Point at the scale marking so it reads clearly.",
        }
        for part in (1, 2, 3):
            with self.subTest(part=part):
                fallback, sheet = self.failed_visual_take(1, part=part, categories=["tool_error"])
                missing, _ = self.failed_visual_take(2, part=part, has_sheet=False)
                failure = {**self.failure, "subclip_chain": True, "attempts": [fallback, missing]}
                self.state["stages"]["5_h3"]["status"] = "fail"
                with patch.object(automation, "invoke_vlm", return_value=(
                        {"job": repair_jobs[part]}, "codex:test")) as model:
                    self.assertTrue(automation._prepare_subclip_visual_repair(
                        self.film, self.state, failure, provider="codex"))
                self.assertEqual(model.call_args.args[0], [sheet])
                self.assertIn("under 40 words in 1–2 short sentences", model.call_args.args[1])
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual([repair["part"] for repair in entry["visual_repairs"]], [1, 2, 3])

    def test_visual_repair_rejects_invalid_job_and_active_or_passed_tasks(self):
        self.assertTrue(self.prepare()[0])
        self.state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, self.state)
        attempt, _ = self.failed_visual_take(1)
        failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
        task = self.film / "tasks/S01.task.json"
        original = self.splits.read_bytes()
        with patch.object(automation, "invoke_vlm", return_value=(
                {"job": "Cut to <Picture 1>."}, "codex:test")) as model:
            for task_state in ({"state": "SUBMITTED", "task_id": "pending"}, {"state": "PENDING"},
                               {"acceptance": "PASS"}):
                with self.subTest(task_state=task_state):
                    vlm_review.write_json(task, task_state)
                    self.assertFalse(automation._prepare_subclip_visual_repair(
                        self.film, self.state, failure, provider="codex"))
            model.assert_not_called()
            vlm_review.write_json(task, {"state": "FAILED"})
            self.assertFalse(automation._prepare_subclip_visual_repair(
                self.film, self.state, failure, provider="codex"))
            model.assert_called_once()
        self.assertTrue(task.exists())
        self.assertEqual(self.splits.read_bytes(), original)
        self.assertEqual(pipeline.load(self.film)["stages"]["5_h3"]["status"], "fail")

    def test_autorun_stops_after_three_visual_repairs_on_an_own_shot(self):
        self.state["closeness"] = self.row["closeness"] = "own"
        pipeline.save(self.film, self.state)
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertTrue(self.prepare()[0])
        failures = [{**self.failure, "subclip_chain": True, "attempts": [self.failed_visual_take(take)[0]]}
                    for take in (1, 2, 3, 4)]
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "generate", side_effect=failures) as generate, \
                patch.object(automation, "invoke_vlm", side_effect=[
                    ({"job": "Turn the exposed dial and hold it in place."}, "codex:test"),
                    ({"job": "Turn the dial and hold."}, "codex:test"),
                    ({"job": "Move the cord aside, then turn the dial and hold."}, "codex:test"),
                ]) as model:
            result = automation.autorun(self.film, resume_after=4, provider="codex")
        self.assertEqual(result["verdict"], "FAIL", result)
        self.assertEqual(result["failure_category"], "subclip_visual")
        self.assertEqual(result["stages"]["5_h3"]["attempts"], 4)
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(model.call_count, 3)
        self.assertEqual(subclip_plan.MAX_VISUAL_REPAIRS, 3)
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual([repair["part"] for repair in entry["visual_repairs"]], [2, 2, 2])
        for repair in entry["visual_repairs"]:
            self.assertEqual(set(repair), {"part", "review_sheet", "raw"})
            raw = read_strict_json(self.film / repair["raw"]["raw"]["path"])
            self.assertNotIn("mode", raw["inputs"])
        state = pipeline.load(self.film)
        self.assertEqual(state["stages"]["5_h3"]["status"], "fail")
        original = self.splits.read_bytes()
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(automation._prepare_subclip_visual_repair(
                self.film, state, failures[-1], provider="codex"))
            model.assert_not_called()
        self.assertEqual(self.splits.read_bytes(), original)
        self.assertEqual(pipeline.load(self.film), state)

    def parent_repair_fixture(self):
        self.failure["shot"] = "S02"
        self.still = self.still.with_name("S02-first.jpg")
        self.still.write_bytes(b"closed opening")
        self.row.update(id="S02", t0=3, t1=11,
                        beat={**self.row["beat"], "t0": 3, "t1": 11})
        earlier = {**self.row, "id": "S01", "sec": 3, "t0": 0, "t1": 3, "spoken": "看看这盏灯。",
                   "beat": {**self.row["beat"], "t0": 0, "t1": 3},
                   "job": "Hold the stationary lamp in view."}
        rows = [earlier, self.row]
        for row in rows:
            row["beat"]["source_line"] = row["spoken"]
        base = {"source_basis": "beat sheet", "closeness": "other", "shots": [
            {k: row[k] for k in ("id", "sec", "t0", "t1", "closeness", "beat")} for row in rows
        ]}
        vlm_review.write_json(self.film / beats.SHEET, {"beats": [row["beat"] for row in rows]})
        product = self.film / "product.jpg"
        product.write_bytes(b"product")
        vlm_review.write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": [product.name]})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        (self.film / "qa/VO-REMAKE.md").write_text("\n".join(f"{row['id']}: {row['spoken']}" for row in rows))
        jobs = [{k: row[k] for k in ("id", "job", "adaptation_reason")} for row in rows]
        inputs = {**automation._beat_job_inputs(self.film, rows), "image_sha256": [file_sha256(product)]}
        raw = vlm_review.save_raw(self.film, "FILM", "original", "beat-jobs", {"shots": jobs}, "codex:test", inputs)
        vlm_review.write_json(self.plan, {**base, "shots": rows,
                                        "beat_plan_evidence": {"provider": "codex:test", "raw": raw}})
        accepted = self.film / "tasks/S01.task.json"
        vlm_review.write_json(accepted, {"state": "DOWNLOADED", "acceptance": "PASS"})
        self.assertTrue(self.prepare()[0])
        attempts = [
            self.failed_visual_take(1, checks="job_achieved, impossible_contact")[0],
            self.failed_visual_take(2, checks="job_achieved")[0],
            self.failed_visual_take(3, categories=["asr_meaning"])[0],
        ]
        failure = {**self.failure, "subclip_chain": True, "attempts": attempts}
        self.exhaust_visual_repair_budget(self.state, failure)
        return base, failure

    def exhaust_visual_repair_budget(self, state, failure):
        for job in ("Turn the exposed dial and hold it in place.", "Turn the dial and hold.",
                    "Move the cord aside, then turn the dial and hold."):
            state["stages"]["5_h3"]["status"] = "fail"
            with patch.object(automation, "invoke_vlm", return_value=({"job": job}, "codex:test")):
                self.assertTrue(automation._prepare_subclip_visual_repair(
                    self.film, state, failure, provider="codex"))
        state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, state)

    def test_visible_outcome_repair_checks_budget_and_closeness(self):
        self.assertTrue(self.prepare()[0])
        attempt, _ = self.failed_visual_take(1)
        failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
        self.state["stages"]["5_h3"]["status"] = "fail"
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(automation._prepare_visible_outcome_repair(
                self.film, self.state, failure, provider="codex"))
            self.exhaust_visual_repair_budget(self.state, failure)
            self.assertFalse(automation._prepare_visible_outcome_repair(
                self.film, self.state, {**failure, "attempts": [
                    {**attempt, "failure_categories": ["asr_meaning"], "issues": ["ASR mismatch"]},
                ]}, provider="codex"))
            self.state["closeness"] = "own"
            self.assertFalse(automation._prepare_visible_outcome_repair(
                self.film, self.state, failure, provider="codex"))
            model.assert_not_called()

    def visible_outcome_fixture(self):
        base, failure = self.parent_repair_fixture()
        visual, sheet = self.failed_visual_take(4, checks="job_achieved: The dial never turns.")
        return base, {**failure, "attempts": [visual]}, sheet

    def approve_visible_outcome_fixture_vo(self, base):
        original = read_strict_json(self.plan)
        source = self.film / "source.mp4"
        source.write_bytes(b"source evidence")
        vlm_review.write_json(self.film / "qa/source.json", {"path": source.name, "duration": 11})
        vlm_review.write_json(self.film / "qa/source-asr.json", {"segments": []})
        vlm_review.write_json(self.film / "qa/BRIEF-RULES.json", {"allowed_claims": ["灯可以打开"]})
        proposal = {"shots": [
            {"id": row["id"], "spoken": row["spoken"], "role": "HOST", "hook": "看看这盏灯", "hook_reason": "",
             "clause_mapping": [{"source_clause": row["spoken"], "remake_clause": row["spoken"],
                                 "status": "kept", "reason": ""}]}
            for row in original["shots"]
        ], "facts_exhausted": False, "density_reason": ""}
        reviewed = {**dict.fromkeys(("structure_match", "rhythm_match", "facts_supported",
                                    "hook_kept", "cta_kept", "own_changes_necessary"), True),
                    "reason": "", "issues": []}
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(automation, "extract_review_frame", return_value=source), \
                patch.object(automation, "invoke_vlm", side_effect=[(proposal, "codex:test"), (reviewed, "codex:test")]):
            automation.vo_adapt(self.film)
        accepted_vo = read_strict_json(self.plan)["shots"]
        original["shots"] = [{**row, **vo} for row, vo in zip(original["shots"], accepted_vo)]
        # The revised fixture brief is also part of the original beat-job inputs.
        jobs = [{k: row[k] for k in ("id", "job", "adaptation_reason")} for row in original["shots"]]
        inputs = {**automation._beat_job_inputs(self.film, original["shots"]),
                  "image_sha256": [file_sha256(self.film / "product.jpg")]}
        raw = vlm_review.save_raw(self.film, "FILM", "vo-baseline", "beat-jobs", {"shots": jobs}, "codex:test", inputs)
        original["beat_plan_evidence"] = {"provider": "codex:test", "raw": raw}
        vlm_review.write_json(self.plan, original)

    def test_visible_outcome_repair_changes_only_failed_shot_and_binds_receipt(self):
        base, failure, sheet = self.visible_outcome_fixture()
        self.approve_visible_outcome_fixture_vo(base)
        neighbor = self.film / "tasks/S01.task.json"
        accepted_bytes = neighbor.read_bytes()
        active = self.film / "shots/S02.mp4"
        active.write_bytes(b"failed video")
        original = read_strict_json(self.plan)
        response = {
            "spoken": "先把灯打开。亮起来就看得清了。",
            "job": "Switch on the lamp and hold it steady with the light visible.",
            "adaptation_reason": "旋钮转动没拍清楚，改成展示灯亮起的状态。",
        }
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(automation, "invoke_vlm", side_effect=[
                    ({**response, "spoken": original["shots"][1]["spoken"]}, "codex:test"),
                    (response, "codex:test"),
                ]) as model:
            self.assertTrue(automation._prepare_visible_outcome_repair(
                self.film, self.state, failure, provider="codex"))
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.assertFalse(automation._prepare_visible_outcome_repair(
                self.film, self.state, failure, provider="codex"))
            self.assertEqual(model.call_count, 2)
            first_prompt, second_prompt = (call.args[1] for call in model.call_args_list)
            self.assertNotIn("Visible outcome repair requires a new line", first_prompt)
            self.assertIn("Visible outcome repair requires a new line and job in the current language", second_prompt)
        state = pipeline.load(self.film)
        self.assertEqual(state["stages"]["2_vo_adapt"]["status"], "pending")
        repaired = read_strict_json(self.plan)
        self.assertEqual(repaired["shots"][0], original["shots"][0])
        self.assertEqual(neighbor.read_bytes(), accepted_bytes)
        self.assertFalse(active.exists())
        self.assertEqual(list((self.film / "shots/candidates/S02").glob("attempt-*/*mp4"))[0].read_bytes(),
                         b"failed video")
        self.assertNotIn("S02", subclip_plan.load(self.film)["shots"])
        row = repaired["shots"][1]
        self.assertEqual({key: row[key] for key in response}, response)
        for key in ("sec", "t0", "t1", "beat", "generation_mode"):
            self.assertEqual(row[key], self.row[key])
        receipt = state["visible_outcome_repairs"]["S02"]
        self.assertEqual(state["visible_outcome_repairs"], {"S02": receipt})
        self.assertEqual(list((self.film / receipt["raw"]["path"]).parent.glob(
            "S02-*-visible-outcome-repair.json")), [self.film / receipt["raw"]["path"]])
        self.assertEqual(receipt["inputs"]["prompt_sha256"], hashlib.sha256(second_prompt.encode()).hexdigest())
        self.assertEqual(receipt["inputs"]["job_gap"], "The dial never turns.")
        self.assertEqual(receipt["inputs"]["image_sha256"], [file_sha256(sheet)])
        with patch.object(beats, "film_plan_base", return_value=base):
            self.assertEqual(pipeline.artifacts_present(self.film, "2_vo_adapt"), (True, []))
            pipeline._generated_evidence(self.film, "2_vo_adapt")
            automation.validate_beat_jobs(self.film, repaired)
            receipt["inputs"]["job_gap"] = "Changed."
            pipeline.save(self.film, state)
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                automation.validate_beat_jobs(self.film, repaired)

    def test_visible_outcome_replacement_gets_one_pronunciation_pass(self):
        base, visual_failure, _ = self.visible_outcome_fixture()
        self.approve_visible_outcome_fixture_vo(base)
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "invoke_vlm", return_value=(self.PARENT_REPAIR, "codex:test")):
            self.assertTrue(automation._prepare_subclip_parent_repair(
                self.film, self.state, visual_failure, provider="codex"))
        original = read_strict_json(self.plan)["shots"][1]
        self.state["stages"]["5_h3"]["status"] = "fail"
        self.assertTrue(self.prepare()[0])
        self.exhaust_visual_repair_budget(self.state, visual_failure)
        draft = automation._prior_vo_response(self.film)
        source = self.film / "source.mp4"
        neighbor = self.film / "tasks/S01.task.json"
        accepted_bytes = neighbor.read_bytes()
        seed = 83
        self.state["vo_pronunciation_repair"] = {
            "base_seed": seed, "seed": seed + 9973, "subclip_repaired_shot_ids": ["S02"],
            "feedback": [{"id": "S02", "prior_line": original["spoken"], "repeated_misread": ["转"]}],
        }

        def exhaust(fragment):
            self.state["stages"]["5_h3"]["status"] = "fail"
            attempts = [{"part": 1, "task_id": f"take-{i}", "issues": [f"changed words: {fragment} → 等"],
                         "failure_categories": ["asr_meaning"]} for i in range(h3_submit.MAX_ATTEMPTS)]
            vlm_review.write_json(self.film / h3_submit.FAILURES_NAME, {"shots": {"S02": attempts}})
            return {**self.failure, "shot": "S02", "subclip_chain": True, "attempts": attempts}

        exhaust(original["spoken"][0])
        self.assertEqual(automation._prepare_vo_repair(self.film, self.state, seed, subclip_shot="S02"), seed + 9973)
        outcome = {"spoken": "先把灯打开。亮起来就看得清了。",
                   "job": "Switch on the lamp and hold it steady with the light visible.",
                   "adaptation_reason": "旋钮转动没拍清楚，改成展示灯亮起的状态。"}
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(automation, "invoke_vlm", return_value=(outcome, "codex:test")):
            self.assertTrue(automation._prepare_visible_outcome_repair(
                self.film, self.state, visual_failure, provider="codex"))
        self.state.pop("visible_outcome_still_shot")
        for stage in pipeline.STAGE_ORDER[:4]:
            self.state["stages"][stage]["status"] = "pass"
        failure = exhaust("打开")
        pipeline.save(self.film, self.state)
        saved = read_strict_json(self.plan)["shots"]
        parent_receipt = original["subclip_job_repair"]
        self.assertEqual(self.state["visible_outcome_repairs"]["S02"]["inputs"]["previous"]["subclip_job_repair"],
                         parent_receipt)
        revised = "先点亮台灯。这样就看得清了。"
        draft["shots"][1].update(spoken=revised, clause_mapping=[{
            "source_clause": original["beat"]["source_line"], "remake_clause": revised,
            "status": "substituted", "reason": "context_not_applicable",
        }])
        reviewed = {**dict.fromkeys(("structure_match", "rhythm_match", "facts_supported",
                                    "hook_kept", "cta_kept", "own_changes_necessary"), True),
                    "reason": "", "issues": []}
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(beats, "film_plan_base", side_effect=lambda _: copy.deepcopy(base)), \
                patch.object(automation, "extract_review_frame", return_value=source), \
                patch.object(automation, "lint_film_prompts", return_value={"ok": True}), \
                patch.object(automation, "_split_repaired_parent_shots"), \
                patch.object(automation, "make_stills", return_value={"total_attempts": {}}), \
                patch.object(automation, "generate", side_effect=[failure, {"ok": True, "complete": True}]), \
                patch.object(automation, "invoke_vlm", side_effect=[
                    (draft, "codex:test"), (reviewed, "codex:test"),
                ]) as model:
            result = automation.autorun(self.film, resume_after=4, provider="codex", seed=seed)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(model.call_count, 2)
        repaired = read_strict_json(self.plan)
        row = repaired["shots"][1]
        self.assertEqual(row["spoken"], revised)
        self.assertEqual(repaired["shots"][0], saved[0])
        for key in ("job", "adaptation_reason", "sec", "t0", "t1", "beat", "generation_mode", "visible_outcome_repair"):
            self.assertEqual(row[key], saved[1][key])
        with patch.object(beats, "film_plan_base", side_effect=lambda _: copy.deepcopy(base)):
            self.assertEqual(pipeline.artifacts_present(self.film, "2_vo_adapt"), (True, []))
            pipeline._generated_evidence(self.film, "2_vo_adapt")
            automation.validate_beat_jobs(self.film, repaired)
        tampered = [{**row, "spoken": "再改一次。"} if row["id"] == "S02" else row for row in repaired["shots"]]
        with self.assertRaisesRegex(ValueError, "differs from the visible outcome receipt"):
            automation.visible_outcome_prior_rows(self.film, tampered)
        self.state = pipeline.load(self.film)
        failure = exhaust("点亮")
        pipeline.save(self.film, self.state)
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "_split_repaired_parent_shots"), \
                patch.object(automation, "generate", return_value=failure), \
                patch.object(automation, "invoke_vlm") as model:
            result = automation.autorun(self.film, resume_after=1, provider="codex", seed=seed)
        self.assertEqual(result["failure_category"], "asr_meaning", result)
        model.assert_not_called()
        self.assertEqual(neighbor.read_bytes(), accepted_bytes)

    def test_autorun_resumes_at_vo_after_visible_outcome_repair(self):
        base, failure, _ = self.visible_outcome_fixture()
        neighbor = self.film / "tasks/S01.task.json"
        accepted_bytes = neighbor.read_bytes()
        response = {
            "spoken": "先把灯打开。亮起来就看得清了。",
            "job": "Switch on the lamp and hold it steady with the light visible.",
            "adaptation_reason": "旋钮转动没拍清楚，改成展示灯亮起的状态。",
        }
        new_parts = [
            {"sec": 4, "spoken": "先把灯打开。", "job": "Switch on the lamp."},
            {"sec": 4, "spoken": "亮起来就看得清了。", "job": "Hold the lit lamp steady."},
        ]

        def make_stills(film, **kwargs):
            self.assertEqual(pipeline.load(film)["visible_outcome_still_shot"], "S02")
            self.assertEqual(neighbor.read_bytes(), accepted_bytes)
            automation.validate_beat_jobs(film, read_strict_json(self.plan))
            return {"total_attempts": {"S02": {"first": 1}}}

        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(automation, "_prepare_subclip_parent_repair", return_value=False), \
                patch.object(automation, "lint_film_prompts", return_value={"ok": True}), \
                patch.object(automation, "make_stills", side_effect=make_stills) as stills, \
                patch.object(automation, "generate", side_effect=[failure, {"ok": True, "complete": True}]) as gen, \
                patch.object(automation, "invoke_vlm", side_effect=[
                    (response, "codex:test"), ({"parts": new_parts}, "codex:test"),
                ]) as model:
            result = automation.autorun(self.film, resume_after=4, provider="codex", allow_action_swap=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(result["stages"]["2_vo_adapt"]["attempts"], 1)
        self.assertEqual(result["stages"]["3_beat_plan"]["attempts"], 1)
        self.assertEqual(gen.call_count, 2)
        self.assertEqual(model.call_count, 2)
        stills.assert_called_once()
        self.assertEqual(neighbor.read_bytes(), accepted_bytes)
        self.assertNotIn("visible_outcome_still_shot", pipeline.load(self.film))
        updated = read_strict_json(self.plan)["shots"][1]
        self.assertEqual(subclip_plan.current(self.film, updated)["parts"], new_parts)

    def test_visible_outcome_repair_rejects_unchanged_banned_or_overlong_line_without_writes(self):
        _, failure, _ = self.visible_outcome_fixture()
        rules_path = self.film / "qa/BRIEF-RULES.json"
        vlm_review.write_json(rules_path, {"banned_terms": ["绝对第一"]})
        before = {path: path.read_bytes() for path in self.film.rglob("*") if path.is_file()}
        for line in (self.row["spoken"] + " ", "这盏灯绝对第一。", "看这盏灯亮起来了。" * 30):
            with self.subTest(line=line[:25]), patch.object(automation, "invoke_vlm", return_value=({
                "spoken": line,
                "job": "Switch on the lamp and hold the visible glow.",
                "adaptation_reason": "改成展示灯亮起的状态。",
            }, "codex:test")) as model:
                self.assertFalse(automation._prepare_visible_outcome_repair(
                    self.film, self.state, failure, provider="codex"))
                self.assertEqual(model.call_count, 3)
            self.assertNotIn("visible_outcome_repairs", self.state)
            self.assertEqual({path: path.read_bytes() for path in self.film.rglob("*") if path.is_file()}, before)

    def handoff_fixture(self, *, third_part=False):
        if third_part:
            self.row.update(sec=12, t1=12, spoken=self.row["spoken"] + "最后指向刻度。")
            self.parts = [{**part, "sec": 4} for part in self.parts]
            self.parts.append({"sec": 4, "spoken": "最后指向刻度。", "job": "Point to the scale marking."})
            vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertTrue(self.prepare()[0])
        attempt, sheet = self.failed_visual_take(1)
        failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
        self.exhaust_visual_repair_budget(self.state, failure)
        parts = subclip_plan.current(self.film, self.row)["parts"]
        _, previous_sheet = self.failed_visual_take(1, part=1)
        frame = previous_sheet.with_name("part-1-last.jpg")
        frame.write_bytes(b"accepted previous frame")
        anchor = file_sha256(frame)
        vlm_review.write_json(frame.with_name("take.task.json"), {
            "shot": "S01", "part": 1, "acceptance": "PASS", "last_frame_sha256": anchor,
            "part_sha256": subclip_plan.digest(parts[0])})
        take = {"shot": "S01", "part": 2, "mode": "i2v", "acceptance": "FAIL",
                "frame_sha256": anchor, "image_sha256": [anchor], "part_sha256": subclip_plan.digest(parts[1]),
                "download_sha256": "video", "last_frame_sha256": "failed last frame"}
        flags = dict(subclip_plan.SUBCLIP_VISUAL_FLAGS, job_achieved=False,
                     job_gap="The dial should reach a new position, but the frames show it staying still.")
        take["review"] = {"provider": "codex:test", "raw": vlm_review.save_raw(
            self.film, "S01", "b" * 12, "subclip-review", flags, "codex:test",
            subclip_plan.review_inputs(sheet.parent, take, parts[1]))}
        vlm_review.write_json(sheet.with_name("take.task.json"), take)
        return failure, parts, sheet, frame

    def test_autorun_repairs_spent_part_two_handoff_once(self):
        failure, before, sheet, frame = self.handoff_fixture(third_part=True)
        response = {"previous_job": "Switch on the lamp and finish with the dial facing camera.",
                    "failed_job": "Turn the visible dial and hold its new position."}
        still_sha = file_sha256(self.still)
        plan_sha = file_sha256(self.plan)
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "_prepare_subclip_parent_repair", return_value=False) as parent, \
                patch.object(automation, "generate", side_effect=[failure, failure]) as generate, \
                patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")) as model:
            result = automation.autorun(self.film, resume_after=4, provider="codex")
        self.assertEqual(result["verdict"], "FAIL", result)
        self.assertEqual(parent.call_count, 2)
        self.assertEqual(generate.call_count, 2)
        model.assert_called_once()
        self.assertEqual(model.call_args.args[0], [sheet, frame])
        self.assertEqual(model.call_args.kwargs["kind"], "subclip-handoff-repair")
        self.assertEqual(file_sha256(self.still), still_sha)
        self.assertEqual(file_sha256(self.plan), plan_sha)
        self.assertEqual(pipeline.load(self.film)["stages"]["4_stills"], self.state["stages"]["4_stills"])
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual(entry["parts"], [
            {**before[0], "job": response["previous_job"]}, {**before[1], "job": response["failed_job"]},
            before[2]])
        self.assertEqual(subclip_plan.part_mode(entry, 2, "ref2v"), "i2v")
        repair, = entry["handoff_repairs"]
        raw = vlm_review.bound_raw_path(self.film, repair["raw"])
        inputs = read_strict_json(raw)["inputs"]
        self.assertEqual(inputs["image_sha256"], [file_sha256(sheet), file_sha256(frame)])
        self.assertEqual(inputs["previous_part"], before[0])
        self.assertEqual(inputs["failed_part"], before[1])
        self.assertEqual(inputs["prompt_sha256"], hashlib.sha256(model.call_args.args[1].encode()).hexdigest())
        for artifact in (sheet, frame, raw):
            with self.subTest(artifact=artifact.name):
                original = artifact.read_bytes()
                artifact.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    subclip_plan.current(self.film, self.row)
                artifact.write_bytes(original)
        plans = subclip_plan.load(self.film)
        plans["shots"]["S01"]["parts"][0]["job"] = "Different job."
        vlm_review.write_json(self.splits, plans)
        with self.assertRaises(ValueError):
            subclip_plan.current(self.film, self.row)

    def test_handoff_noop_and_unchanged_previous_part_keep_evidence(self):
        failure, parts, _, frame = self.handoff_fixture()
        original = self.splits.read_bytes()
        raw_files = set((self.film / vlm_review.RAW_DIR).iterdir())
        response = {"previous_job": f" {parts[0]['job']} ", "failed_job": f" {parts[1]['job']} "}
        with patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")) as model:
            self.assertFalse(automation._prepare_subclip_handoff_repair(
                self.film, self.state, failure, provider="codex"))
            model.assert_called_once()
        self.assertEqual(self.splits.read_bytes(), original)
        self.assertEqual(set((self.film / vlm_review.RAW_DIR).iterdir()), raw_files)
        frame_bytes = frame.read_bytes()
        frame.unlink()
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(automation._prepare_subclip_handoff_repair(
                self.film, self.state, failure, provider="codex"))
            model.assert_not_called()
        frame.write_bytes(frame_bytes)
        response["failed_job"] = "Turn the visible dial and hold its new position."
        with patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")):
            self.assertTrue(automation._prepare_subclip_handoff_repair(
                self.film, self.state, failure, provider="codex"))
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual(subclip_plan.digest(entry["parts"][0]), subclip_plan.digest(parts[0]))
        self.assertEqual(frame.read_bytes(), frame_bytes)

    def test_handoff_budget_stays_spent_after_replacing_the_split(self):
        failure, parts, _, _ = self.handoff_fixture()
        with patch.object(automation, "invoke_vlm", return_value=(
                {"previous_job": parts[0]["job"], "failed_job": "Turn the dial and hold the new setting."},
                "codex:test")):
            self.assertTrue(automation._prepare_subclip_handoff_repair(
                self.film, self.state, failure, provider="codex"))
        original = subclip_plan.current(self.film, self.row)["handoff_repairs"]
        self.still.write_bytes(b"replacement opening")
        self.state["stages"]["5_h3"]["status"] = "fail"
        self.assertTrue(self.prepare()[0])
        self.assertEqual(subclip_plan.load(self.film)["retired_handoff_repairs"]["S01"], original)
        self.exhaust_visual_repair_budget(self.state, failure)
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(automation._prepare_subclip_handoff_repair(
                self.film, self.state, failure, provider="codex"))
            model.assert_not_called()

    def part1_i2v_fallback_fixture(self, *, exhaust_ref2v=False):
        self.assertTrue(self.prepare()[0])
        attempt, sheet = self.failed_visual_take(1, part=1, checks="opening_continuity")
        failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
        if exhaust_ref2v:
            self.exhaust_visual_repair_budget(self.state, failure)
        entry = subclip_plan.current(self.film, self.row)
        part = entry["parts"][0]
        take = {"shot": "S01", "part": 1, "mode": "ref2v", "acceptance": "FAIL",
                "frame_sha256": entry["frame_sha256"], "part_sha256": subclip_plan.digest(part),
                "download_sha256": "video", "image_sha256": [entry["frame_sha256"]],
                "last_frame_sha256": "last frame"}
        flags = {**subclip_plan.SUBCLIP_VISUAL_FLAGS, "opening_continuity": False}
        take["review"] = {"provider": "codex:test", "raw": vlm_review.save_raw(
            self.film, "S01", "a" * 12, "subclip-review", flags, "codex:test",
            subclip_plan.review_inputs(sheet.parent, take, part))}
        vlm_review.write_json(sheet.with_name("take.task.json"), take)
        self.state["stages"]["5_h3"]["status"] = "fail"
        self.assertTrue(automation._prepare_subclip_part1_i2v_fallback(self.film, self.state, failure))
        return subclip_plan.current(self.film, self.row)

    def test_part1_i2v_fallback_grants_two_repairs_after_ref2v_exhaustion(self):
        original = self.part1_i2v_fallback_fixture(exhaust_ref2v=True)
        self.assertEqual(original["part_modes"]["1"]["mode"], "i2v")
        self.assertEqual(len(original["visual_repairs"]), 3)
        jobs = ("Press the switch with the lamp steady in frame.", "Keep the lamp steady and hold the switch in view.")
        with patch.object(automation, "invoke_vlm", side_effect=[({"job": job}, "codex:test") for job in jobs]) as model:
            for take, job in enumerate(jobs, 2):
                attempt, sheet = self.failed_visual_take(take, part=1)
                failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
                self.state["stages"]["5_h3"]["status"] = "fail"
                self.assertTrue(automation._prepare_subclip_visual_repair(
                    self.film, self.state, failure, provider="codex"))
                self.assertEqual(model.call_args.args[0], [sheet])
                prompt = model.call_args.args[1]
                for detail in ("i2v mode locked strictly to OPENING ANCHOR as Frame 0", "GEN 1 through GEN LAST",
                               "actual pose, camera crop, and object positions", "easily achieved physical placement"):
                    self.assertIn(detail, prompt)
                entry = subclip_plan.current(self.film, self.row)
                self.assertEqual(entry["parts"][0]["job"], job)
                repair = entry["visual_repairs"][-1]
                self.assertEqual(repair["mode"], "i2v")
                raw = read_strict_json(self.film / repair["raw"]["raw"]["path"])
                self.assertEqual(raw["inputs"]["mode"], "i2v")
            before = self.splits.read_bytes()
            attempt, _ = self.failed_visual_take(4, part=1)
            failure["attempts"] = [attempt]
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.assertFalse(automation._prepare_subclip_visual_repair(
                self.film, self.state, failure, provider="codex"))
            self.assertEqual(subclip_plan.MAX_I2V_VISUAL_REPAIRS, 2)
            self.assertEqual(model.call_count, 2)
        self.assertEqual(self.splits.read_bytes(), before)
        self.assertEqual(entry["visual_repairs"][:3], original["visual_repairs"])
        self.assertEqual([repair["mode"] for repair in entry["visual_repairs"][3:]], ["i2v", "i2v"])

        part_two_attempt, _ = self.failed_visual_take(1, part=2)
        self.exhaust_visual_repair_budget(self.state, {**failure, "attempts": [part_two_attempt]})
        full = subclip_plan.current(self.film, self.row)
        self.assertEqual(full["visual_repairs"][:5], entry["visual_repairs"])
        self.assertEqual([repair["part"] for repair in full["visual_repairs"][5:]], [2, 2, 2])

    def exhausted_part1_i2v(self):
        self.part1_i2v_fallback_fixture()
        attempt, _ = self.failed_visual_take(2, part=1, checks="The opening hides the switch.")
        failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
        for job in ("Press the switch with the lamp steady in frame.", "Keep the exposed switch visible while pressing it."):
            self.state["stages"]["5_h3"]["status"] = "fail"
            with patch.object(automation, "invoke_vlm", return_value=({"job": job}, "codex:test")):
                self.assertTrue(automation._prepare_subclip_visual_repair(
                    self.film, self.state, failure, provider="codex"))
        self.state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, self.state)
        return failure

    def still_review_fixture(self):
        (self.film / "source.mp4").write_bytes(b"source")
        (self.film / "product.jpg").write_bytes(b"product")
        vlm_review.write_json(self.film / "qa/source.json", {"path": "source.mp4", "duration": 8})
        vlm_review.write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"]})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {"source": "first_frame", "shots": {}})
        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        lock = {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS + ("no_captions",), True),
                "scale": scale, "issues": [], "note": "", "shot_size_delta": 0}
        review = {**dict.fromkeys(vlm_review.STILL_FLAGS + ("opening_composition_match",), True), "scale": scale,
                  "clean_refs_ok": [True], "product_box": [0.1, 0.3, 0.6, 0.6], "shot_size_delta": 0, "issues": []}
        return lock, review

    def test_beat_still_review_calls_out_blocking_opening_action(self):
        _, review = self.still_review_fixture()
        issue = {"check": "action_match", "severity": "blocking", "evidence": "The switch is cropped out.",
                 "fix": "Keep the switch and the hand visible in the opening."}
        with patch.object(vlm_review, "invoke_vlm", return_value=({**review, "issues": [issue]}, "codex:test")) as model:
            result = vlm_review._review_still(self.film, "S01", "first", "codex")
        self.assertEqual(result["blocking_issues"], [issue])
        self.assertEqual(result["verdict"], "FAIL")
        prompt = model.call_args.args[1]
        for detail in ("check='action_match'", "blocking", "worn vs held vs placed", "turned-away", "missing/clipped",
                       "frame 0", "Target visual plan"):
            self.assertIn(detail, prompt)

    def test_autorun_redraws_exhausted_part1_opening_and_retains_other_still_bindings(self):
        self.row["job"] = "Face the lamp toward camera with the switch and both hands visible. Turn it on and turn its dial."
        other = {**copy.deepcopy(self.row), "id": "S02"}
        vlm_review.write_json(self.plan, {"shots": [self.row, other]})
        lock, review = self.still_review_fixture()
        advisory = {"check": "framing", "severity": "minor", "evidence": "The opening clips the switch.",
                    "fix": "Widen just enough to keep the switch in view."}
        initial = True
        events = []
        redraw_state = {}

        def draw(film, row, kind, feedback, *, provider, parent=None):
            sid = row["id"]
            if not initial:
                self.assertIsNone(parent)
                redraw_state.update(pipeline.load(film))
                self.assertFalse(redraw_state["locks"]["h3_submit"])
                self.assertEqual(redraw_state["stages"]["5_h3"]["status"], "pending")
                for detail in (advisory["evidence"], advisory["fix"], failure["attempts"][0]["issues"][0], self.row["job"]):
                    self.assertIn(detail, feedback)
                events.append(("draw", sid, kind))
            content = f"{sid} {'initial' if initial else 'fresh'}".encode()
            archive = film / f"qa/still-candidates/{sid}/{kind}-{initial}.jpg"
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(content)
            (self.still.parent / f"{sid}-{kind}.jpg").write_bytes(content)
            return {"archive_path": str(archive.relative_to(film)), "still_sha256": file_sha256(archive)}

        def still_model(images, prompt, schema, *, provider):
            return ({**review, "issues": [advisory]} if initial and images[-1] == self.still else review, "codex:test")

        def stage_model(images, prompt, schema, *, provider, **kwargs):
            if schema is automation.SUBCLIP_SPLIT_SCHEMA:
                events.append(("split", images[0].read_bytes()))
                return {"parts": self.parts}, "codex:test"
            return lock, "codex:test"

        def generate(*args, **kwargs):
            events.append(("generate", file_sha256(self.still)))
            entry = subclip_plan.current(self.film, self.row)
            if entry.get("part_modes"):
                return failure
            return {"ok": True, "complete": True}

        with patch.object(automation, "_draw_still", side_effect=draw) as drawing, \
                patch.object(automation, "check_still_geometry", return_value=(True, {}, [])), \
                patch.object(still_qa, "check_still_geometry", return_value=(True, {}, [])), \
                patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                patch.object(vlm_review, "invoke_vlm", side_effect=still_model) as reviewing:
            with patch.object(automation, "invoke_vlm", return_value=(lock, "codex:test")):
                automation.make_stills(self.film, provider="codex")
            old_sha = file_sha256(self.still)
            other_still = self.still.with_name("S02-first.jpg")
            other_sha = file_sha256(other_still)
            failed_task = self.film / "tasks/S01.task.json"
            accepted_task = self.film / "tasks/S02.task.json"
            vlm_review.write_json(failed_task, {"state": "NEEDS_ACCEPTANCE", "acceptance": "FAIL"})
            vlm_review.write_json(accepted_task, {"state": "DOWNLOADED", "acceptance": "PASS"})
            accepted = accepted_task.read_bytes()
            failure = self.exhausted_part1_i2v()
            vlm_review.write_json(failed_task, {"state": "NEEDS_ACCEPTANCE", "acceptance": "FAIL"})
            initial = False
            drawing.reset_mock()
            reviewing.reset_mock()
            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(pipeline, "cmd_require", return_value=0), \
                    patch.object(automation, "lint_film_prompts", return_value={"ok": True}), \
                    patch.object(automation, "generate", side_effect=generate), \
                    patch.object(automation, "invoke_vlm", side_effect=stage_model):
                result = automation.autorun(self.film, resume_after=4, provider="codex")

        self.assertEqual(result["verdict"], "PASS", result)
        new_sha = file_sha256(self.still)
        self.assertNotEqual(old_sha, new_sha)
        self.assertEqual(events, [("generate", old_sha), ("draw", "S01", "first"),
                                  ("split", b"S01 fresh"), ("generate", new_sha)])
        self.assertEqual(drawing.call_count, 1)
        self.assertEqual(reviewing.call_count, 1)
        self.assertEqual(file_sha256(other_still), other_sha)
        self.assertEqual(accepted_task.read_bytes(), accepted)
        self.assertFalse(failed_task.exists())
        candidates = read_strict_json(self.film / "qa/CANDIDATES.json")["shots"]["S01"]["items"]
        self.assertEqual(candidates[-1]["note"], "archived before subclip still redraw")
        saved_reviews = read_strict_json(self.film / vlm_review.VLM_STILL_LOCK_NAME)
        self.assertEqual(vlm_review.validate_vlm_still_review_data(saved_reviews, self.film, [self.row, other]), [])
        state = pipeline.load(self.film)
        self.assertEqual(state["placement_repair_accepted"], {"shots": ["S02"],
                         "presenter": h3_submit.beat_review_presenter(self.film)})
        self.assertFalse(state.get("subclip_still_redraw"))
        self.assertEqual(state["subclip_still_redraw_history"], [
            {"shot": "S01", "job_sha256": hashlib.sha256(self.row["job"].encode()).hexdigest(),
             "stale_still_sha256": old_sha, "still_sha256": new_sha},
        ])
        # Simulate stopping after MAKE-STILLS saved its passing review and before the pipeline state was saved.
        pipeline.save(self.film, redraw_state)
        with patch.object(automation, "_draw_still") as drawing, \
                patch.object(vlm_review, "invoke_vlm") as reviewing, \
                patch.object(automation, "inspect_film_stills", return_value={"ok": True}):
            automation.make_stills(self.film, provider="codex")
        drawing.assert_not_called()
        reviewing.assert_not_called()
        recovered = pipeline.load(self.film)
        self.assertFalse(recovered.get("subclip_still_redraw"))
        self.assertEqual(recovered["subclip_still_redraw_history"], state["subclip_still_redraw_history"])

    def test_autorun_routes_size_after_part1_asr_fallback(self):
        for frame in (1, 2):
            with self.subTest(frame=frame), TemporaryDirectory() as directory:
                film = Path(directory).resolve()
                current_still = film / self.still.relative_to(self.film)
                current_still.parent.mkdir(parents=True)
                current_still.write_bytes(b"opening")
                vlm_review.write_json(film / automation.PLAN_NAME, {"shots": [self.row]})
                entry = {"part_modes": {"1": {"mode": "i2v", "asr_sha256": "spent"}}, "parts": self.parts,
                         "raw": {"raw": {"sha256": "split"}}}
                vlm_review.write_json(film / subclip_plan.SUBCLIP_PLANS_NAME,
                                     {"shots": {"S01": entry}, "part1_asr_fallback_shots": ["S01"]})
                state = copy.deepcopy(self.state)
                pipeline.save(film, state)
                sheet = film / "shots/candidates/S01/size-failure/review.jpg"
                sheet.parent.mkdir(parents=True)
                sheet.write_bytes(b"failed review")
                attempt = {"part": 1, "candidate": str(sheet.parent.relative_to(film)),
                           "issues": [f"frame {frame}: width/palm_width: observed 3, expected 2"],
                           "failure_categories": ["size_out_of_tolerance", "subclip_visual"]}
                failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
                calls = []

                def run(film, stage, **kwargs):
                    calls.append(stage)
                    if stage == "4_stills":
                        state = pipeline.load(film)
                        pending = state["subclip_still_redraw"].pop("S01")
                        self.assertIn("SIZE-LOCK physical size", pending["feedback"])
                        self.assertIn("same anthropometric cue", pending["feedback"])
                        self.assertEqual(pending["still_sha256"], file_sha256(current_still))
                        # Model a completed redraw that produced the same bytes.
                        pipeline.save(film, state)
                        return None
                    if frame == 2 and calls.count("5_h3") == 2:
                        return None
                    raise automation.StageFailure("size mismatch", *attempt["failure_categories"],
                                                  evidence={"h3_exhaustion": failure})

                diagnostic = ({"return_value": None} if frame == 1
                              else {"wraps": automation._subclip_repair_review})
                with patch.object(pipeline, "_validate_stage", return_value=[]), \
                        patch.object(automation, "_split_repaired_parent_shots"), \
                        patch.object(automation, "_run_stage", side_effect=run), \
                        patch.object(subclip_plan, "current", return_value=entry), \
                        patch.object(automation, "invoke_vlm", return_value=(
                            {"job": "Keep the lamp steady while turning on its switch."}, "codex:test")), \
                        patch.object(automation, "_subclip_repair_review", **diagnostic), \
                        patch.object(h3_submit, "beat_review_presenter", return_value={}), \
                        patch.object(h3_submit, "archive_current_shot") as archive:
                    result = automation.autorun(film, resume_after=4, provider="codex")
                self.assertNotIn("repair_error", result)
                if frame == 1:
                    self.assertEqual(result["verdict"], "FAIL", result)
                    self.assertEqual(calls, ["5_h3", "4_stills", "5_h3"])
                    archive.assert_called_once()
                    saved = pipeline.load(film)
                    self.assertEqual(saved["subclip_size_redraw_shas"], {"S01": [file_sha256(current_still)]})
                    self.assertFalse(saved.get("subclip_still_redraw_history"))
                else:
                    self.assertEqual(result["verdict"], "PASS", result)
                    self.assertEqual(calls, ["5_h3", "5_h3"])
                    repaired = subclip_plan.load(film)["shots"]["S01"]
                    self.assertEqual(len(repaired["visual_repairs"]), 1)
                    self.assertNotIn("subclip_size_redraw_shas", pipeline.load(film))

    def test_subclip_still_redraw_guards_exhaustion_and_repeat_bindings(self):
        failure = self.exhausted_part1_i2v()
        shot = self.row["id"]
        history = {"shot": shot, "job_sha256": hashlib.sha256(self.row["job"].encode()).hexdigest(),
                   "stale_still_sha256": file_sha256(self.still), "still_sha256": "a" * 64}
        with patch.object(h3_submit, "archive_current_shot") as archive:
            for attempts in ([], [{"part": 2}], [{"part": True}]):
                self.assertFalse(automation._prepare_subclip_still_redraw(
                    self.film, self.state, {**failure, "attempts": attempts}))
            task = self.film / "tasks/S01.task.json"
            for protected in ({"state": "PENDING"}, {"acceptance": "PASS"}):
                vlm_review.write_json(task, protected)
                self.assertFalse(automation._prepare_subclip_still_redraw(self.film, self.state, failure))
            task.unlink()
            entry = subclip_plan.current(self.film, self.row)
            with patch.object(subclip_plan, "current", return_value={**entry, "visual_repairs": entry["visual_repairs"][:-1]}):
                self.assertFalse(automation._prepare_subclip_still_redraw(self.film, self.state, failure))
            for histories in ([history], [{**history, "stale_still_sha256": digest * 64} for digest in ("b", "c")]):
                self.state["subclip_still_redraw_history"] = histories
                self.assertFalse(automation._prepare_subclip_still_redraw(self.film, self.state, failure))
            archive.assert_not_called()
            self.state["subclip_still_redraw_history"] = [{**history, "stale_still_sha256": "b" * 64}]
            self.assertTrue(automation._prepare_subclip_still_redraw(self.film, self.state, failure))
            archive.assert_called_once_with(self.film, shot, note="archived before subclip still redraw", clear_active=True)

    def test_subclip_replay_validates_fallback_repair_mode_and_budget(self):
        entry = self.part1_i2v_fallback_fixture()
        _, sheet = self.failed_visual_take(2, part=1)
        repair = {"part": 1, "review_sheet": sheet.relative_to(self.film).as_posix(), "mode": "i2v"}
        inputs = {**subclip_plan.visual_repair_inputs(self.row, entry, repair, entry["parts"][0]),
                  "mode": "i2v", "prompt_sha256": "a" * 64, "image_sha256": [file_sha256(sheet)]}
        repair["raw"] = {"provider": "codex:test", "raw": vlm_review.save_raw(
            self.film, "S01", "b" * 12, "subclip-visual-repair", {"job": entry["parts"][0]["job"]},
            "codex:test", inputs)}
        valid = {**entry, "visual_repairs": [repair, repair]}
        vlm_review.write_json(self.splits, {"shots": {"S01": valid}})
        self.assertEqual(subclip_plan.current(self.film, self.row), valid)

        untagged = {key: value for key, value in repair.items() if key != "mode"}
        invalid_mode = "invalid subclip visual repair mode"
        invalid_history = "invalid subclip visual repair history"
        bad_evidence = "subclip visual repair evidence differs"
        for case, invalid, error in (
            ("no fallback", {**valid, "part_modes": {}}, invalid_mode),
            ("wrong mode", {**valid, "visual_repairs": [{**repair, "mode": "ref2v"}]}, invalid_mode),
            ("null mode", {**valid, "visual_repairs": [{**repair, "mode": None}]}, invalid_mode),
            ("unknown key", {**valid, "visual_repairs": [{**repair, "extra": True}]}, invalid_history),
            ("over budget", {**valid, "visual_repairs": [repair] * 3}, invalid_history),
            ("removed mode tag", {**valid, "visual_repairs": [untagged]}, bad_evidence),
        ):
            with self.subTest(case=case):
                vlm_review.write_json(self.splits, {"shots": {"S01": invalid}})
                with self.assertRaisesRegex(ValueError, error):
                    subclip_plan.current(self.film, self.row)

        raw_path = self.film / repair["raw"]["raw"]["path"]
        raw = read_strict_json(raw_path)
        del raw["inputs"]["mode"]
        vlm_review.write_json(raw_path, raw)
        repair["raw"]["raw"]["sha256"] = file_sha256(raw_path)
        vlm_review.write_json(self.splits, {"shots": {"S01": valid}})
        with self.assertRaisesRegex(ValueError, bad_evidence):
            subclip_plan.current(self.film, self.row)
        legacy = {**valid, "part_modes": {}, "visual_repairs": [untagged] * 3}
        vlm_review.write_json(self.splits, {"shots": {"S01": legacy}})
        self.assertEqual(subclip_plan.current(self.film, self.row), legacy)
        legacy["visual_repairs"].append(untagged)
        vlm_review.write_json(self.splits, {"shots": {"S01": legacy}})
        with self.assertRaisesRegex(ValueError, invalid_history):
            subclip_plan.current(self.film, self.row)

    def test_autorun_recovers_parent_job_after_visual_repair_budget(self):
        base, failure = self.parent_repair_fixture()
        response = self.PARENT_REPAIR
        parts = [{**self.parts[0], "job": "Switch on the lamp with its controls facing camera."}, self.parts[1]]
        original = read_strict_json(self.plan)
        split_before = subclip_plan.current(self.film, self.row)
        task = self.film / "tasks/S01.task.json"
        accepted = task.read_bytes()
        target_task = self.film / "tasks/S02.task.json"
        vlm_review.write_json(target_task, {"state": "FAILED", "acceptance": "FAIL", "task_id": "old"})
        validate_stage, run_stage = pipeline._validate_stage, automation._run_stage
        generated = []
        events = []

        def validate(film, stage, **kwargs):
            return validate_stage(film, stage, **kwargs) if stage == "3_beat_plan" else []

        def run(film, stage, **kwargs):
            if stage == "4_stills":
                events.append(stage)
                state = pipeline.load(film)
                self.assertEqual(state["stages"]["3_beat_plan"]["status"], "pass")
                self.assertFalse(state["locks"]["h3_submit"])
                self.assertEqual(state["placement_repair_accepted"]["shots"], ["S01"])
                plan = read_strict_json(self.plan)
                self.assertEqual(plan["shots"][0], original["shots"][0])
                row = plan["shots"][1]
                self.assertEqual({k: row[k] for k in response}, response)
                self.assertEqual(row["spoken"], self.row["spoken"])
                self.assertIsNone(subclip_plan.current(film, row))
                automation.validate_beat_jobs(film, plan)
                self.assertIn(response["job"], (film / "prompts/S02.txt").read_text())
                self.assertFalse(target_task.exists())
                self.assertTrue((film / "shots/candidates/S02/attempt-001/S02.task.json").is_file())
                self.still.write_bytes(b"ready-to-show opening")
                return {"total_attempts": {"S01": 0, "S02": 1}}
            return run_stage(film, stage, **kwargs)

        def generate_chain(film, row, entry, *_args):
            self.assertEqual(row["id"], "S02")
            generated.append(entry)
            if len(generated) == 1:
                return failure["attempts"]
            vlm_review.write_json(target_task, {"state": "DOWNLOADED", "acceptance": "PASS"})
            return []

        def accepted_shot_errors(film, row):
            taskf = film / "tasks" / f"{row['id']}.task.json"
            return [] if taskf.is_file() and read_strict_json(taskf)["acceptance"] == "PASS" else ["missing"]

        def model(images, prompt, _schema, *, provider, kind, **_kwargs):
            events.append(kind)
            if kind == "subclip-parent-repair":
                self.assertEqual(images, [self.still, self.film / failure["attempts"][1]["candidate"] / "review.jpg"])
                for detail in (self.row["spoken"], self.row["job"], "failed_checks", "job_achieved"):
                    self.assertIn(detail, prompt)
                return response, "codex:test"
            self.assertEqual(kind, "subclip-split")
            self.assertEqual(images[0].read_bytes(), b"ready-to-show opening")
            self.assertIn(response["job"], prompt)
            return {"parts": parts}, "codex:test"

        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(pipeline, "_validate_stage", side_effect=validate), \
                patch.object(automation, "_run_stage", side_effect=run), \
                patch.object(automation, "invoke_vlm", side_effect=model), \
                patch.object(h3_submit, "pipeline_require"), \
                patch.object(h3_submit, "accepted_shot_errors", side_effect=accepted_shot_errors), \
                patch.object(h3_submit, "_generate_subclip_chain", side_effect=generate_chain), \
                patch.object(h3_submit, "_recheck_shot", side_effect=AssertionError("single-shot generation")):
            state = pipeline.load(self.film)
            self.assertEqual(validate_stage(self.film, "3_beat_plan", record=True,
                                            state=state["stages"]["3_beat_plan"]), [])
            pipeline.save(self.film, state)
            result = automation.autorun(self.film, resume_after=4, provider="codex")
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(events, ["subclip-parent-repair", "4_stills", "subclip-split"])
            self.assertEqual(len(generated), 2)
            self.assertEqual(generated[0], split_before)
            self.assertEqual(generated[1]["parts"], parts)
            self.assertEqual(generated[1]["frame_sha256"], file_sha256(self.still))
            self.assertEqual(task.read_bytes(), accepted)
            self.assertEqual(pipeline.load(self.film)["placement_repair_accepted"]["shots"], ["S01"])
            state = pipeline.load(self.film)
            target_task.unlink()
            self.exhaust_visual_repair_budget(state, failure)
            self.assertFalse(automation._prepare_subclip_parent_repair(
                self.film, state, failure, provider="codex"))
            repaired = read_strict_json(self.plan)
            automation.validate_beat_jobs(self.film, repaired)
            for key, value in (("job", "Unapproved job."), ("adaptation_reason", "不同理由。"),
                               ("subclip_job_repair", original["beat_plan_evidence"])):
                tampered = copy.deepcopy(repaired)
                tampered["shots"][1][key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    automation.validate_beat_jobs(self.film, tampered)
            receipt = repaired["shots"][1]["subclip_job_repair"]["raw"]
            raw = self.film / receipt["path"]
            doc = read_strict_json(raw)
            doc["inputs"]["prompt_sha256"] = "0" * 64
            vlm_review.write_json(raw, doc)
            receipt["sha256"] = file_sha256(raw)
            with self.assertRaisesRegex(ValueError, "stale subclip parent repair prompt"):
                automation.validate_beat_jobs(self.film, repaired)

    @contextmanager
    def parent_alignment_fixture(self):
        base, failure = self.parent_repair_fixture()
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(pipeline, "_validate_stage", return_value=[]):
            with patch.object(automation, "invoke_vlm", return_value=(self.PARENT_REPAIR, "codex:test")):
                self.assertTrue(automation._prepare_subclip_parent_repair(
                    self.film, self.state, failure, provider="codex"))
            prior_plan = read_strict_json(self.plan)
            prior_row = prior_plan["shots"][1]
            self.assertNotIn("subclip_job_repair_history", prior_row)
            self.still.write_bytes(b"lamp already lit")
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.assertTrue(self.prepare()[0])
            self.state["stages"]["4_stills"]["status"] = "pass"
            self.state["stages"]["5_h3"]["status"] = "fail"
            pipeline.save(self.film, self.state)
            attempt, sheet = self.failed_visual_take(
                4, part=1, categories=["beat_intent", "subclip_visual"],
                checks="the opening frame already shows the lamp lit")
            attempt["stitched_candidate"] = "shots/S02.mp4"
            yield prior_plan, {**failure, "attempts": [attempt]}, sheet

    def repair_parent_alignment(self, failure):
        with patch.object(automation, "invoke_vlm", return_value=(self.PARENT_ALIGNMENT, "codex:test")) as model:
            self.assertTrue(automation._prepare_subclip_parent_repair(
                self.film, self.state, failure, provider="codex"))
        return model

    def test_stitched_beat_intent_failure_aligns_parent_job_again(self):
        with self.parent_alignment_fixture() as (prior, failure, sheet):
            model = self.repair_parent_alignment(failure)
            self.assertEqual(model.call_args.args[0], [self.still, sheet])
            prompt = model.call_args.args[1]
            for detail in (self.PARENT_REPAIR["job"], self.row["spoken"], failure["attempts"][0]["issues"][0],
                           "Stage 4", "Stage 5", "0.0s", "one-way"):
                self.assertIn(detail, prompt)
            plan = read_strict_json(self.plan)
            row = plan["shots"][1]
            self.assertEqual(row["subclip_job_repair_history"], [prior["shots"][1]["subclip_job_repair"]])
            self.assertNotEqual(row["subclip_job_repair"], row["subclip_job_repair_history"][0])
            self.assertEqual({key: row[key] for key in self.PARENT_ALIGNMENT}, self.PARENT_ALIGNMENT)
            automation.validate_beat_jobs(self.film, plan)

    def test_stitched_beat_intent_followup_runs_before_another_part_repair(self):
        with self.parent_alignment_fixture() as (_, failure, _):
            run_stage = automation._run_stage

            def run(film, stage, **kwargs):
                if stage == "4_stills":
                    return {"total_attempts": {"S01": 0, "S02": 1}}
                return run_stage(film, stage, **kwargs)

            with patch.object(automation, "_run_stage", side_effect=run), \
                    patch.object(automation, "generate", side_effect=[failure, {"ok": True, "complete": True}]), \
                    patch.object(automation, "invoke_vlm", side_effect=[
                        (self.PARENT_ALIGNMENT, "codex:test"), ({"parts": self.parts}, "codex:test")]) as model:
                result = automation.autorun(self.film, resume_after=4, provider="codex")
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual([call.kwargs["kind"] for call in model.call_args_list],
                             ["subclip-parent-repair", "subclip-split"])

    def test_stitched_beat_intent_parent_repair_stops_after_two(self):
        with self.parent_alignment_fixture() as (_, failure, _):
            self.repair_parent_alignment(failure)
            self.assertEqual(automation.MAX_SUBCLIP_PARENT_REPAIRS, 2)
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.assertTrue(self.prepare()[0])
            self.state["stages"]["5_h3"]["status"] = "fail"
            before = self.plan.read_bytes()
            with patch.object(automation, "invoke_vlm") as model:
                self.assertFalse(automation._prepare_subclip_parent_repair(
                    self.film, self.state, failure, provider="codex"))
                model.assert_not_called()
            self.assertEqual(self.plan.read_bytes(), before)

    def test_parent_alignment_requires_stitched_beat_intent_and_no_placement_repair(self):
        with self.parent_alignment_fixture() as (prior, failure, _):
            for update in ({"stitched_candidate": None}, {"failure_categories": ["beat_action", "subclip_visual"]}):
                ordinary = {**failure, "attempts": [{**failure["attempts"][0], **update}]}
                with self.subTest(update=update), patch.object(automation, "invoke_vlm") as model:
                    self.assertFalse(automation._prepare_subclip_parent_repair(
                        self.film, self.state, ordinary, provider="codex"))
                    model.assert_not_called()
            prior["shots"][1]["placement_repair"] = {}
            vlm_review.write_json(self.plan, prior)
            self.assertFalse(automation._prepare_subclip_parent_repair(
                self.film, self.state, failure, provider="codex"))

    def test_beat_jobs_reject_tampered_parent_repair_history(self):
        with self.parent_alignment_fixture() as (prior, failure, _):
            self.repair_parent_alignment(failure)
            plan = read_strict_json(self.plan)
            row = plan["shots"][1]
            history = row["subclip_job_repair_history"]
            for invalid in (None, {}, [], [None], [{"provider": "codex:test", "raw": {}}],
                            [*history, *history], [row["subclip_job_repair"]],
                            [{**history[0], "raw": {**history[0]["raw"], "sha256": "0" * 64}}]):
                with self.subTest(history=invalid), self.assertRaises(ValueError):
                    row["subclip_job_repair_history"] = invalid
                    automation.validate_beat_jobs(self.film, plan)
            prior_row = prior["shots"][1]
            prior_row["subclip_job_repair_history"] = [prior_row.pop("subclip_job_repair")]
            with self.assertRaises(ValueError):
                automation.validate_beat_jobs(self.film, prior)
            row["subclip_job_repair_history"] = history
            for receipt in [*history, row["subclip_job_repair"]]:
                binding = receipt["raw"]
                raw = self.film / binding["path"]
                original = raw.read_bytes()
                doc = read_strict_json(raw)
                for key, value, error in (
                    ("beat_sheet_sha256", "0" * 64, "stale subclip parent repair evidence"),
                    ("prompt_sha256", "0" * 64, "stale subclip parent repair prompt"),
                ):
                    tampered = copy.deepcopy(doc)
                    tampered["inputs"][key] = value
                    vlm_review.write_json(raw, tampered)
                    binding["sha256"] = file_sha256(raw)
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                        automation.validate_beat_jobs(self.film, plan)
                raw.write_bytes(original)
                binding["sha256"] = file_sha256(raw)

    def test_parent_receipt_replays_after_recorded_pronunciation(self):
        with self.parent_alignment_fixture() as (_, failure, _):
            self.repair_parent_alignment(failure)
            plan = read_strict_json(self.plan)
            row = plan["shots"][1]
            original_line = row["spoken"]
            row["spoken"] = "先点亮台灯。接着转动旋钮。"
            record = plan["beat_plan_evidence"]
            raw = self.film / record["raw"]["path"]
            doc = read_strict_json(raw)
            doc["inputs"]["shots"][1]["spoken"] = row["spoken"]
            doc["response"]["shots"][1] = {"id": row["id"], **self.PARENT_ALIGNMENT}
            new_raw = vlm_review.save_raw(self.film, "FILM", "speech-revised", "beat-jobs", doc["response"],
                                          "codex:test", doc["inputs"])
            plan["beat_plan_evidence"] = {"provider": "codex:test", "raw": new_raw}
            with self.assertRaisesRegex(ValueError, "stale subclip parent repair evidence"):
                automation.validate_beat_jobs(self.film, plan)
            feedback = {"id": row["id"], "prior_line": original_line, "repeated_misread": ["打开"]}
            self.state["vo_pronunciation_repair"] = {
                "repair_history": {row["id"]: {"count": 1, "feedback": feedback}},
            }
            density = vlm_review.save_raw(
                self.film, "FILM", "speech-revised", "vo-adapt",
                {"shots": [{"id": row["id"], "spoken": row["spoken"]}]}, "codex:test",
                {"review_kind": "vo-adapt", "h3_pronunciation_feedback": [feedback]},
            )
            vlm_review.write_json(self.film / "qa/vo-density.json", {"provider": "codex:test", "raw": density})
            pipeline.save(self.film, self.state)
            automation.validate_beat_jobs(self.film, plan)
            self.assertEqual({key: row[key] for key in self.PARENT_ALIGNMENT}, self.PARENT_ALIGNMENT)

    def test_still_and_beat_reviews_bind_parent_repair_history(self):
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        vlm_review.write_json(self.film / "qa/source.json", {"path": source.name, "duration": 8})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        self.row["subclip_job_repair"] = {"provider": "codex:test", "raw": {}}
        vlm_review.write_json(self.plan, {"shots": [self.row]})

        def review_inputs():
            with patch.object(shot_review, "ffprobe_duration", return_value=8):
                return (vlm_review._still_inputs(self.film, "S01", self.still, [], end=False),
                        shot_review._beat_inputs(self.film, self.row, source, [], {}))

        single = review_inputs()
        history = [{"provider": "codex:test", "raw": {"path": "first-repair.json"}}]
        self.row["subclip_job_repair_history"] = history
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.assertEqual(review_inputs(), tuple({**item, "subclip_job_repair_history": history} for item in single))

    def test_parent_repair_rolls_back_if_state_save_fails_after_archiving(self):
        base, failure = self.parent_repair_fixture()
        task = self.film / "tasks/S02.task.json"
        video = self.film / "shots/S02.mp4"
        vlm_review.write_json(task, {"state": "FAILED", "task_id": "old"})
        video.parent.mkdir(exist_ok=True)
        video.write_bytes(b"failed take")
        state_file = pipeline.film_pipeline(self.film)
        expected = {artifact: artifact.read_bytes() for artifact in (task, video, self.plan, self.splits, state_file)}
        state = pipeline.load(self.film)
        save = pipeline.save

        def fail_after_save(film, updated):
            self.assertFalse(task.exists())
            self.assertFalse(video.exists())
            save(film, updated)
            raise OSError("state save failed")

        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(automation, "invoke_vlm", return_value=(self.PARENT_REPAIR, "codex:test")), \
                patch.object(pipeline, "save", side_effect=fail_after_save):
            with self.assertRaisesRegex(OSError, "state save failed"):
                automation._prepare_subclip_parent_repair(self.film, state, failure, provider="codex")
        self.assertEqual({artifact: artifact.read_bytes() for artifact in expected}, expected)
        self.assertEqual(pipeline.load(self.film), state)
        for artifact in ("qa/SCRIPT-LOCK.json", "qa/CANDIDATES.json", "prompts/S02.txt",
                         "shots/candidates/S02/attempt-001"):
            self.assertFalse((self.film / artifact).exists(), artifact)

    def test_autorun_repairs_subclip_pronunciation_after_two_vo_repairs(self):
        self.parts[0]["spoken"] = "先把台灯放稳。"
        self.row.update(role="HOST", spoken="".join(part["spoken"] for part in self.parts))
        vlm_review.write_json(self.film / "qa/BRIEF-RULES.json", {"allowed_claims": ["台灯"]})
        base, visual_failure = self.parent_repair_fixture()
        validate_stage = pipeline._validate_stage
        with patch.object(beats, "film_plan_base", return_value=base), \
                patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "invoke_vlm", return_value=(self.PARENT_REPAIR, "codex:test")):
            self.assertTrue(automation._prepare_subclip_parent_repair(
                self.film, self.state, visual_failure, provider="codex"))
        original = read_strict_json(self.plan)
        original_row = original["shots"][1]
        self.assertIn("subclip_job_repair", original_row)
        jobs = [{key: row[key] for key in ("id", "job", "adaptation_reason")} for row in original["shots"]]
        vo_rows = [
            {"id": row["id"], "spoken": row["spoken"], "hook": row["spoken"] if row["id"] == "S01" else "",
             "hook_reason": "保留原句的开场语气。" if row["id"] == "S01" else "", "role": "HOST",
             "clause_mapping": [{"source_clause": row["spoken"], "remake_clause": row["spoken"],
                                 "status": "kept", "reason": ""}]}
            for row in original["shots"]
        ]
        draft = {"shots": vo_rows, "facts_exhausted": False, "density_reason": ""}
        reviewed_plan = copy.deepcopy(base)
        lines = [row["spoken"] for row in vo_rows]
        automation._vo_draft(reviewed_plan, draft, lines, automation.load_brief_rules(self.film),
                             sum(len(automation.speech_chars(line)) for line in lines))
        for row, reviewed_row in zip(original["shots"], reviewed_plan["shots"]):
            row.update(reviewed_row)
        vlm_review.write_json(self.plan, original)
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        vlm_review.write_json(self.film / "qa/source.json", {"path": source.name, "duration": 11})
        vlm_review.write_json(self.film / "qa/source-asr.json",
                              {"text": "".join(row["spoken"] for row in vo_rows)})
        raw = vlm_review.save_raw(self.film, "FILM", "prior-vo", "vo-adapt", draft, "codex:test", {})
        vlm_review.write_json(self.film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})
        with patch.object(automation, "invoke_vlm", return_value=({"parts": self.parts}, "codex:test")):
            self.assertTrue(automation._split_subclip_shot(self.film, self.state, original_row, provider="codex"))
        old_split = subclip_plan.current(self.film, original_row)

        seed = 83
        active_seed = seed + 2 * 9973
        prior_feedback = {"id": "S02", "prior_line": "把台灯搁稳。接着转动旋钮。", "repeated_misread": ["搁"]}
        prior_repair = {
            "seed": active_seed, "base_seed": seed, "followup": True, "repaired_shot_ids": ["S02"],
            "feedback": [prior_feedback], "accepted": ["S01"], "protected_vo": [vo_rows[0]], "visual_jobs": jobs,
            "repair_history": {"S02": {"count": 2, "feedback": prior_feedback, "avoid_fragments": ["摆", "搁"]}},
            "subclip_repaired_shot_ids": ["S02"],
            "subclip_pronunciation_lines": {"S02": [automation.speech_chars(prior_feedback["prior_line"])]},
        }
        self.state["vo_pronunciation_repair"] = prior_repair
        self.state["stages"]["4_stills"]["status"] = "pass"
        pipeline.save(self.film, self.state)
        accepted_task = self.film / "tasks/S01.task.json"
        accepted = accepted_task.read_bytes()
        target_task = self.film / "tasks/S02.task.json"
        new_parts = [{**self.parts[0], "spoken": "先让台灯立稳。"}, self.parts[1]]
        new_line = "".join(part["spoken"] for part in new_parts)
        edited_vo = {**vo_rows[1], "spoken": new_line,
                     "clause_mapping": [{**vo_rows[1]["clause_mapping"][0], "remake_clause": new_line}]}
        passed_review = dict(structure_match=True, cta_kept=True, rhythm_match=True, facts_supported=True,
                             hook_kept=True, own_changes_necessary=True, reason="", issues=[])
        events = []
        generated = []
        exhaust_rewrite = False

        def validate(film, stage, **kwargs):
            if stage in {"2_vo_adapt", "3_beat_plan"} and read_strict_json(self.plan)["shots"][1]["spoken"] == new_line:
                return validate_stage(film, stage, **kwargs)
            return []

        def make_stills(film, **kwargs):
            events.append("4_stills")
            self.still.write_bytes(b"refreshed opening")
            return {"total_attempts": {"S01": 0, "S02": 1}}

        def generate_chain(film, row, entry, generation_seed, _provider):
            self.assertEqual(row["id"], "S02")
            generated.append((entry, generation_seed))
            events.append("5_h3")
            if row["spoken"] == new_line and not exhaust_rewrite:
                vlm_review.write_json(target_task, {"state": "DOWNLOADED", "acceptance": "PASS"})
                return []
            part = 2 if exhaust_rewrite else 1
            spoken = entry["parts"][part - 1]["spoken"]
            # Use a non-mild swap; keep the fragment out of the rewritten VO line.
            fragment, heard = ("转", "念") if exhaust_rewrite else ("放", "拿")
            self.assertIn(fragment, spoken)
            comparison = asr_verify.compare_meaning(spoken, spoken.replace(fragment, heard), strict_additions=True)
            self.assertIn(f"changed words: {fragment} → {heard}", comparison["issues"])
            return [{"part": part, "task_id": f"failed-{index}", "issues": comparison["issues"],
                     "failure_categories": ["asr_meaning"]} for index in range(h3_submit.MAX_ATTEMPTS)]

        def accepted_shot_errors(film, row):
            task = film / "tasks" / f"{row['id']}.task.json"
            return [] if task.is_file() and read_strict_json(task)["acceptance"] == "PASS" else ["missing"]

        def model(images, prompt, _schema, *, kind, **kwargs):
            events.append(kind)
            if kind == "vo-adapt":
                self.assertIn('"avoid_fragments": ["摆", "搁", "放"]', prompt)
                return {**draft, "shots": [vo_rows[0], edited_vo]}, "codex:test"
            if kind == "vo-review":
                return passed_review, "codex:test"
            self.assertEqual(kind, "subclip-split")
            self.assertEqual(images[0].read_bytes(), b"refreshed opening")
            self.assertIn(new_line, prompt)
            return {"parts": new_parts}, "codex:test"

        with patch.object(beats, "film_plan_base", side_effect=lambda _film: copy.deepcopy(base)), \
                patch.object(pipeline, "_validate_stage", side_effect=validate), \
                patch.object(automation, "extract_review_frame", return_value=source), \
                patch.object(automation, "make_stills", side_effect=make_stills), \
                patch.object(automation, "invoke_vlm", side_effect=model), \
                patch.object(h3_submit, "pipeline_require"), \
                patch.object(h3_submit, "accepted_shot_errors", side_effect=accepted_shot_errors), \
                patch.object(h3_submit, "_generate_subclip_chain", side_effect=generate_chain), \
                patch.object(h3_submit, "_recheck_shot", side_effect=AssertionError("single-shot generation")):
            result = automation.autorun(self.film, resume_after=1, provider="codex", seed=seed)
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(events, ["5_h3", "vo-adapt", "vo-review", "4_stills", "subclip-split", "5_h3"])
            self.assertEqual(result["stages"]["5_h3"]["attempts"], 2)
            repair = pipeline.load(self.film)["vo_pronunciation_repair"]
            self.assertEqual(repair["subclip_repaired_shot_ids"], ["S02"])
            self.assertEqual(repair["second_repair_shot_id"], "S02")
            self.assertEqual(repair["accepted"], ["S01"])
            self.assertEqual(repair["protected_vo"], [vo_rows[0]])
            self.assertEqual(repair["visual_jobs"], jobs)
            revised_plan = read_strict_json(self.plan)
            revised_row = revised_plan["shots"][1]
            self.assertEqual(revised_row["subclip_job_repair"], original_row["subclip_job_repair"])
            self.assertEqual(revised_row["job"], original_row["job"])
            automation.validate_beat_jobs(self.film, revised_plan)
            self.assertEqual(repair["repair_history"]["S02"]["count"], 3)
            self.assertEqual(repair["repair_history"]["S02"]["avoid_fragments"], ["摆", "搁", "放"])
            self.assertEqual(generated[0], (old_split, active_seed))
            self.assertEqual(generated[1][0]["parts"], new_parts)
            self.assertEqual(generated[1][1], active_seed + 9973)
            self.assertEqual(accepted_task.read_bytes(), accepted)

            # Exercise the same exhaustion path on the rewritten shot with a different misread.
            target_task.unlink()
            exhaust_rewrite = True
            events.clear()
            state = pipeline.load(self.film)
            state["stages"]["5_h3"]["status"] = "pending"
            pipeline.save(self.film, state)
            result = automation.autorun(self.film, resume_after=1, provider="codex", seed=seed)
            self.assertEqual(result["verdict"], "FAIL", result)
            self.assertEqual(result["failure_category"], "asr_meaning")
            self.assertEqual(events, ["5_h3"])
            self.assertEqual(pipeline.load(self.film)["vo_pronunciation_repair"], repair)
            self.assertEqual(accepted_task.read_bytes(), accepted)

    def test_resumed_subclip_exhaustion_uses_subclip_repair_budget(self):
        self.assertTrue(self.prepare()[0])
        self.state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, self.state)
        attempts = [{"part": 1, "task_id": f"take-{index}", "issues": ["changed words: 开 → 刊"],
                     "failure_categories": ["asr_meaning"]} for index in range(h3_submit.MAX_ATTEMPTS)]
        vlm_review.write_json(self.film / h3_submit.FAILURES_NAME, {"shots": {"S01": attempts}})
        failure = {**self.failure, "subclip_chain": True, "attempts": attempts}

        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "generate", return_value=failure) as generate, \
                patch.object(automation, "vo_adapt", side_effect=automation.StageFailure("stop at VO", "vo_adapt")):
            result = automation.autorun(self.film, resume_after=1, provider="codex")
        self.assertEqual(result["failure_stage"], "2_vo_adapt", result)
        generate.assert_called_once()
        repair = pipeline.load(self.film)["vo_pronunciation_repair"]
        self.assertEqual(repair["subclip_repaired_shot_ids"], ["S01"])
        self.assertEqual(repair["repair_history"]["S01"]["count"], 1)

    def test_later_single_shot_repair_keeps_spent_subclip_budget(self):
        other = {**self.row, "id": "S02", "sec": 3, "spoken": "看看这盏灯。"}
        vlm_review.write_json(self.plan, {"shots": [self.row, other]})
        vlm_review.write_json(self.film / "tasks/S01.task.json", {"acceptance": "PASS"})
        vlm_review.write_json(self.film / h3_submit.FAILURES_NAME, {"shots": {
            "S02": [{"issues": ["changed words: 灯 → 等"], "failure_categories": ["asr_meaning"]}] * 2,
        }})
        prior = {"base_seed": 83, "seed": 10056, "subclip_repaired_shot_ids": ["S01"]}
        self.state["vo_pronunciation_repair"] = prior
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "_prior_vo_response", return_value={"shots": [self.row, other]}):
            seed = automation._prepare_vo_repair(self.film, self.state, 83)
        self.assertEqual(seed, prior["seed"] + 9973)
        repair = self.state["vo_pronunciation_repair"]
        self.assertEqual(repair["subclip_repaired_shot_ids"], ["S01"])
        self.assertEqual([item["id"] for item in repair["feedback"]], ["S02"])

    def test_autorun_does_not_repair_subclip_exhaustion_without_repeated_misreads(self):
        self.assertTrue(self.prepare()[0])
        original = self.splits.read_bytes()
        for category in ("asr_meaning", "tool_error"):
            with self.subTest(category=category):
                attempt, _ = self.failed_visual_take(1, categories=[category])
                if category == "asr_meaning":
                    attempt["issues"] = ["changed words: 开 → 刊"]
                failure = {**self.failure, "subclip_chain": True, "attempts": [attempt]}
                vlm_review.write_json(self.film / h3_submit.FAILURES_NAME, {"shots": {"S01": [attempt]}})
                with patch.object(pipeline, "_validate_stage", return_value=[]), \
                        patch.object(automation, "generate", return_value=failure) as generate, \
                        patch.object(automation, "invoke_vlm") as model:
                    result = automation.autorun(self.film, resume_after=1, provider="codex")
                self.assertEqual(result["verdict"], "FAIL", result)
                self.assertEqual(result["failure_category"], category)
                generate.assert_called_once()
                model.assert_not_called()
                self.assertEqual(self.splits.read_bytes(), original)

    def test_part_exhaustion_is_bounded_and_reuses_failure_records(self):
        self.assertTrue(self.prepare()[0])
        product = self.film / "product.jpg"
        product.write_bytes(b"product")
        vlm_review.write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": [product.name]})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        prompts = []

        def reject(_key, _endpoint, method="GET", body=None, **_kwargs):
            if method == "POST":
                prompts.append(body["prompt"])
                return json.dumps({"id": f"rejected-{len(prompts)}"})
            return json.dumps({"status": "REJECTED"})

        with patch.object(h3_submit, "pipeline_require"), patch.object(h3_submit, "api_key", return_value="fake"), \
                patch.object(h3_submit, "req", side_effect=reject), \
                patch.object(h3_submit, "accept_downloaded_shot") as accept:
            result = h3_submit.generate(self.film, provider="codex")
            self.assertEqual(h3_submit.generate(self.film, provider="codex"), result)
        self.assertFalse(result["ok"])
        self.assertEqual(result["shot"], "S01")
        self.assertEqual(len(result["attempts"]), h3_submit.MAX_ATTEMPTS)
        self.assertEqual(len(prompts), h3_submit.MAX_ATTEMPTS)
        self.assertEqual(len(set(prompts)), h3_submit.MAX_ATTEMPTS)
        self.assertTrue(all(attempt["part"] == 1 for attempt in result["attempts"]))
        accept.assert_not_called()
        self.assertFalse((self.film / "shots/S01.mp4").exists())

    def test_dense_subclip_uses_fast_pace_for_all_prompts_and_lint(self):
        row = {**self.row, "speech_pace": "normal"}
        meta = {"mode": "ref2v", "generation_mode": beats.SCRIPT_STILL_MODE, "role": "HOST",
                "h3_size": {"width": 64, "height": 96}}
        spoken = "先把灯打开，再慢慢转动旋钮调整亮度。"
        normal_sec = estimate_zh_speech(spoken)["estimated_sec"]
        # Cover both prompt formats and the inclusive 80% threshold.
        for index, sec in ((1, 4), (2, 4.55)):
            with self.subTest(index=index, sec=sec):
                part = {**self.parts[0], "sec": sec, "spoken": spoken}
                self.assertLessEqual(sec * 0.80, normal_sec)
                self.assertLessEqual(normal_sec, sec)
                with patch.object(h3_submit, "lint_prompt", wraps=lint_prompt) as lint, \
                        patch.object(h3_submit, "_submit_and_download",
                                     side_effect=h3_submit.AttemptFailed("rejected")) as submit:
                    receipt, attempts = h3_submit._generate_subclip_part(
                        self.film, row, part, index, "a" * 64, [self.still], None, meta, 83, "codex")
                self.assertIsNone(receipt)
                self.assertEqual(submit.call_count, h3_submit.MAX_ATTEMPTS)
                self.assertEqual(lint.call_count, 2 * h3_submit.MAX_ATTEMPTS - 1)
                self.assertEqual([call.kwargs["pace"] for call in lint.call_args_list],
                                 ["fast"] * lint.call_count)
                prompts = [call.args[-1]["prompt"] for call in submit.call_args_list]
                self.assertEqual([call.args[0] for call in lint.call_args_list[::2]], prompts)
                self.assertEqual(len(set(prompts)), h3_submit.MAX_ATTEMPTS)
                self.assertIn("Speak briskly and naturally.", prompts[0])
                for previous, current in zip(prompts, prompts[1:]):
                    self.assertEqual(current, previous + '\nChange only the defect identified by this failed check: "rejected".')
                takes = [read_strict_json(self.film / attempt["candidate"] / "take.task.json")
                         for attempt in attempts]
                self.assertEqual([take.get("speech_pace") for take in takes], ["fast"] * h3_submit.MAX_ATTEMPTS)
                self.assertEqual([take["generation_version"] for take in takes],
                                 [h3_submit.BEAT_PROMPT_VERSION] * h3_submit.MAX_ATTEMPTS)

    def test_sparse_subclip_replays_saved_normal_pace_and_phrase_break_prompt(self):
        row = {**self.row, "speech_pace": "normal"}
        part = self.parts[0]
        self.assertLess(estimate_zh_speech(part["spoken"])["estimated_sec"], part["sec"] * 0.80)
        prompt, inputs = h3_submit._subclip_take_inputs(
            self.film, row, part, 1, 1, "a" * 64, [self.still], None, {"mode": "ref2v", "role": "HOST"}, 83,
            saved_version=h3_submit.BEAT_RETRY_VERSION)
        self.assertEqual(inputs.get("speech_pace"), "normal")
        self.assertEqual(inputs["generation_version"], h3_submit.BEAT_RETRY_VERSION)
        self.assertIn("Use the punctuation as phrase breaks", prompt)
        self.assertNotIn("Speak briskly and naturally.", prompt)

    def test_first_part_preserves_ref2v_payload_and_cache_binding(self):
        product = self.film / "product.jpg"
        product.write_bytes(b"product")
        images = [self.still, product]
        meta = {"mode": "ref2v", "generation_mode": beats.SCRIPT_STILL_MODE, "role": "HOST",
                "h3_size": {"width": 64, "height": 96}}
        part = self.parts[0]
        prompt, inputs = h3_submit._subclip_take_inputs(
            self.film, self.row, part, 1, 0, "a" * 64, images, None, meta, 83)
        payload = h3_submit._ref2v_payload(prompt, images, None, inputs, part["sec"], inputs["seed"])
        self.assertEqual(payload, {
            "mode": "ref2v", "prompt": prompt, "width": 64, "height": 96, "durationSeconds": 4, "seed": 83,
            "referenceImagesBase64": [base64.b64encode(image.read_bytes()).decode() for image in images],
            "useReferenceVideoAudio": False,
        })
        # The cache scope binds the part and the exact generation inputs.
        self.assertEqual(inputs["part_sha256"], subclip_plan.digest(part))
        self.assertEqual(inputs["prompt_sha256"], "ed539967830fec04f0e67f7e0417a9b1d361b940c99c80e0c12e39e59e26729e")
        self.assertEqual(h3_submit._subclip_folder(self.film, self.row["id"], 1, inputs).name,
                         "9cce98253242ec1619c0cb956fbe60e58a5127aa1e1a8bead7a45e0f20f883f7")

        voice = self.locked_voice()
        # Use a stable fixture path so the digest is independent of the temp directory.
        voice_meta = {"voice_ref": voice.relative_to(self.film).as_posix(), "voice_sha256": file_sha256(voice)}
        prompt, inputs = h3_submit._subclip_take_inputs(
            self.film, self.row, part, 1, 0, "a" * 64, images, voice, {**meta, **voice_meta}, 83)
        payload = h3_submit._ref2v_payload(prompt, images, voice, inputs, part["sec"], inputs["seed"])
        self.assertEqual(payload, {
            "mode": "ref2v", "prompt": prompt, "width": 64, "height": 96, "durationSeconds": 4, "seed": 83,
            "referenceImagesBase64": [base64.b64encode(image.read_bytes()).decode() for image in images],
            "referenceAudiosBase64": [base64.b64encode(voice.read_bytes()).decode()],
            "useReferenceVideoAudio": False,
        })
        self.assertIn("<Audio 1>", payload["prompt"])
        self.assertEqual({key: inputs[key] for key in voice_meta}, voice_meta)
        self.assertEqual(inputs["prompt_sha256"], "66166598f2c772aff213189ddb404d280b15b9598f7d617ec1a0e03548e9ef46")
        self.assertEqual(h3_submit._subclip_folder(self.film, self.row["id"], 1, inputs).name,
                         "d9a4006f9759717c2c4543ddba940e5da8d22c4a186deebf64807b84f21d176d")

    def test_continuation_payload_uses_only_handoff_frame_with_voice_lock(self):
        voice = self.locked_voice()
        product = self.film / "product.jpg"
        product.write_bytes(b"product")
        meta = {"mode": "ref2v", "generation_mode": beats.SCRIPT_STILL_MODE, "role": "HOST",
                "h3_size": {"width": 64, "height": 96},
                "voice_ref": str(voice), "voice_sha256": file_sha256(voice)}
        part = self.parts[1]
        for index in (2, 3):
            with self.subTest(index=index):
                handoff = self.film / f"part-{index - 1}-last.jpg"
                handoff.write_bytes(f"handoff to part {index}".encode())
                images = [handoff, product]
                prompt, inputs = h3_submit._subclip_take_inputs(
                    self.film, self.row, part, index, 0, "a" * 64, images, voice, meta, 83)
                payload = h3_submit._ref2v_payload(prompt, images, voice, inputs, part["sec"], inputs["seed"])
                self.assertEqual(payload, {
                    "mode": "i2v", "prompt": prompt, "width": 64, "height": 96,
                    "durationSeconds": part["sec"], "seed": inputs["seed"],
                    "firstFrameBase64": base64.b64encode(handoff.read_bytes()).decode(),
                })
                self.assertEqual(inputs["image_sha256"], [file_sha256(image) for image in images])
                self.assertEqual(inputs["frame_sha256"], file_sha256(handoff))
                self.assertIsNone(inputs["voice_ref"])
                self.assertIsNone(inputs["voice_sha256"])
                self.assertNotIn("<Audio 1>", payload["prompt"])
                lint = lint_prompt(prompt, shot_id=self.row["id"], shot_sec=part["sec"], mode="beat",
                                   expect_audio_tag=inputs["mode"] != "i2v")
                self.assertTrue(lint["ok"], lint)
                self.assertEqual(lint["warnings"], [])
        self.assertEqual(meta["mode"], "ref2v")
        self.assertEqual(meta["voice_ref"], str(voice))
        self.assertEqual(meta["voice_sha256"], file_sha256(voice))

    def test_saved_continuation_prompt_versions_preserve_dialogue_directions(self):
        part = self.parts[1]
        row = {**self.row, "speech_pace": "fast"}
        meta = {"mode": "ref2v", "role": "HOST"}
        directions = ("Start speaking promptly", "Begin speaking immediately",
                      "Say only the exact tagged words once", "Start speaking promptly")
        versions = (h3_submit.BEAT_PROMPT_VERSION, h3_submit.BEAT_BRISK_RETRY_VERSION,
                    h3_submit.BEAT_EXACT_DIALOGUE_VERSION, h3_submit.BEAT_COMPLETION_VERSION)
        for attempt, (direction, version) in enumerate(zip(directions, versions)):
            with self.subTest(attempt=attempt):
                prompt, _ = h3_submit._subclip_take_inputs(
                    self.film, row, part, 2, attempt, "a" * 64, [self.still], None, meta, 83,
                    saved_version=version)
                self.assertIn(direction, prompt)
                self.assertIn("Speak briskly and naturally.", prompt)
                self.assertIn("exactly once in Mandarin Chinese", prompt)
                self.assertIn(f"(S1) says: <d>{part['spoken']}</d>", prompt)
                self.assertIn("overall_soundscape: Clear dialogue from (S1) and soft room tone.", prompt)
                lint = lint_prompt(prompt, shot_id=row["id"], shot_sec=part["sec"], mode="beat",
                                   pace="fast", expect_audio_tag=False)
                self.assertTrue(lint["ok"], lint)

    def test_i2v_completion_retry_adds_visual_direction_inside_description(self):
        row = {**self.row, **self.parts[1]}
        for version in (h3_submit.BEAT_PROMPT_VERSION, h3_submit.BEAT_COMPLETION_VERSION):
            with self.subTest(version=version):
                prompt = h3_submit._i2v_subclip_prompt(self.film, row, version=version)
                description = prompt.split("\n\n")[1]
                self.assertTrue(description.startswith("integrated_multimodal_description:"))
                self.assertEqual(self.I2V_COMPLETION_DIRECTION in description,
                                 version == h3_submit.BEAT_COMPLETION_VERSION)

    def test_continuation_reuses_saved_legacy_completion_retry(self):
        row = {**self.row, "speech_pace": "fast"}
        part = self.parts[1]
        meta = {"mode": "ref2v", "role": "HOST", "h3_size": {"width": 64, "height": 96}}
        args = (self.film, row, part, 2, "a" * 64, [self.still], None, meta, 83, "codex")
        with patch.object(h3_submit, "_submit_and_download", side_effect=h3_submit.AttemptFailed("rejected")):
            receipt, attempts = h3_submit._generate_subclip_part(*args)
        self.assertIsNone(receipt)
        task = self.film / attempts[-1]["candidate"] / "take.task.json"
        state = read_strict_json(task)
        version = h3_submit.BEAT_COMPLETION_VERSION
        legacy_prompt = h3_submit._i2v_subclip_prompt(
            self.film, {**row, **part}, version=version, legacy_completion=True)
        state.pop("retry_corrections")
        state.update(generation_version=version, prompt_sha256=hashlib.sha256(legacy_prompt.encode()).hexdigest())
        vlm_review.write_json(task, state)
        original = task.read_bytes()
        with patch.object(h3_submit, "_submit_and_download") as submit:
            self.assertEqual(h3_submit._generate_subclip_part(*args), (None, attempts))
            submit.assert_not_called()
        self.assertEqual(task.read_bytes(), original)
        vlm_review.write_json(task, {**read_strict_json(task), "prompt_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "saved subclip submission inputs changed"):
            h3_submit._generate_subclip_part(*args)

    def test_continuation_prompt_preserves_single_syllable_guard(self):
        row = {**self.row, "spoken": "好！", "speech_pace": "fast"}
        for version in (h3_submit.BEAT_SYLLABLE_VERSION, h3_submit.BEAT_SYLLABLE_NOVOICE_VERSION):
            with self.subTest(version=version):
                prompt = h3_submit._i2v_subclip_prompt(self.film, row, version=version)
                self.assertIn("Speak only that single tagged syllable, immediately and alone", prompt)
                self.assertIn("(S1) says: <d>好！</d>", prompt)
                self.assertNotIn("Speak briskly and naturally.", prompt)

    def test_silent_continuation_prompt_passes_beat_lint(self):
        part = {**self.parts[1], "spoken": ""}
        voice = self.locked_voice()
        meta = {"mode": "ref2v", "role": "HOST", "voice_ref": str(voice), "voice_sha256": file_sha256(voice)}
        prompt, inputs = h3_submit._subclip_take_inputs(
            self.film, {**self.row, "silent": True}, part, 2, 0, "a" * 64, [self.still], voice, meta, 83)
        self.assertNotIn("<Audio 1>", prompt)
        self.assertNotIn("<d>", prompt)
        self.assertIn("overall_soundscape: Dialogue: none. No dialogue, no voice, no speech; ambient sound only.", prompt)
        self.assertIn("non_diegetic_music: None.", prompt)
        lint = lint_prompt(prompt, shot_id=self.row["id"], shot_sec=part["sec"], mode="beat",
                           silent=True, expect_audio_tag=inputs["mode"] != "i2v")
        self.assertTrue(lint["ok"], lint)
        self.assertEqual(lint["warnings"], [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_generate_hands_off_last_frame_retries_one_part_and_validates_full_shot(self):
        self.row["job"] = "Hold the lamp, press the switch on the back panel, then turn its dial."
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.exercise_subclip_generation(visual_repair=False)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_stitched_asr_retry_reuses_passed_part_one(self):
        self.row["job"] = "Hold the lamp, press the switch on the back panel, then turn its dial."
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.exercise_subclip_generation(visual_repair=False, stitched_retry=True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_autorun_repairs_each_part_three_times_and_reuses_passed_part_one(self):
        self.exercise_subclip_generation(visual_repair=True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_autorun_falls_back_to_i2v_after_part_one_opening_continuity_exhaustion(self):
        self.state["closeness"] = self.row["closeness"] = "own"
        self.row["beat"]["opening_composition"] = "The lamp and its controls are centered."
        self.row["speech_pace"] = "fast"
        pipeline.save(self.film, self.state)
        vlm_review.write_json(self.plan, {"shots": [self.row]})
        self.exercise_subclip_generation(visual_repair=False, opening_fallback=True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_autorun_uses_part1_asr_fallback_once(self):
        self.state["vo_pronunciation_repair"] = {
            "subclip_pronunciation_lines": {"S01": [automation.speech_chars(self.row["spoken"])]},
        }
        pipeline.save(self.film, self.state)
        self.exercise_subclip_generation(visual_repair=False, asr_fallback=True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_autorun_uses_part1_asr_fallback_after_redraw(self):
        self.state["vo_pronunciation_repair"] = {
            "subclip_pronunciation_lines": {"S01": [automation.speech_chars(self.row["spoken"])]},
        }
        pipeline.save(self.film, self.state)
        self.assertTrue(self.prepare()[0])
        plans = read_strict_json(self.splits)
        old_frame = plans["shots"]["S01"]["frame_sha256"]
        history = ["S01", {"shot": "S01", "frame_sha256": old_frame}]
        plans["part1_asr_fallback_shots"] = history
        vlm_review.write_json(self.splits, plans)
        self.state["stages"]["5_h3"]["status"] = "fail"

        self.exercise_subclip_generation(visual_repair=False, asr_fallback=True)

        plans = read_strict_json(self.splits)
        new_frame = plans["shots"]["S01"]["frame_sha256"]
        self.assertNotEqual(new_frame, old_frame)
        self.assertEqual(plans["part1_asr_fallback_shots"],
                         [*history, {"shot": "S01", "frame_sha256": new_frame}])
        ledger = recovery.load_ledger(self.film)
        signature = recovery.failure_signature(
            "5_h3", "S01", recovery.plan_identity(new_frame, self.row["spoken"]), ["asr_meaning"])
        self.assertEqual([use for use in ledger["uses"] if use["verdict"] == "pass"],
                         [{"signature": signature, "action": "part1_asr_i2v", "verdict": "pass"}])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_part1_asr_fallback_requires_spent_pronunciation(self):
        self.exercise_subclip_generation(visual_repair=False, asr_fallback=True, pronunciation_spent=False)

    def exercise_subclip_generation(self, *, visual_repair, opening_fallback=False,
                                    asr_fallback=False, pronunciation_spent=True, stitched_retry=False):
        # The first take changes from red to green on its last decoded frame.
        clips = []
        for index, color in enumerate(("red", "blue")):
            clip = self.film / f"take-{index}.mp4"
            tail = "lime" if index == 0 else "yellow"
            vf = ["-vf", f"drawbox=color={tail}:t=fill:enable='eq(n,95)'"]
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=48x64:r=24",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                            *vf, "-t", "4", "-c:v", "libx264", "-c:a", "aac", str(clip)], check=True)
            clips.append(clip)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clips[0]), "-frames:v", "1", str(self.still)],
                       check=True)
        product = self.film / "product.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(clips[1]), "-frames:v", "1", str(product)], check=True)
        vlm_review.write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": [product.name]})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        vlm_review.write_json(self.film / MOTION_CONFIG_NAME, {"h3_size": {"width": 64, "height": 96}})
        self.assertTrue(self.prepare()[0])
        voice = self.locked_voice()
        payloads = []
        events = []
        jobs = (("Press the switch with the lamp in view and hold the lit lamp steady.",
                 "Switch on the lamp and hold it steady.",
                 "Face the switch toward the camera, then turn on the lamp and hold it steady."),
                ("Lower the cord to expose the dial. Rotate the dial and hold it at its new setting.",
                 "Move the cord below the dial, then turn the dial and hold it steady.",
                 "Ease the cord down to reveal the dial. Turn the dial and hold the new setting in view."))
        rejected_jobs = [job for part, repairs in zip(self.parts, jobs, strict=True)
                         for job in (part["job"], *repairs[:-1])]

        def request(_key, endpoint, method="GET", body=None, **_kwargs):
            if method == "POST":
                payloads.append(body)
                events.append(f"submit-{len(payloads)}")
                return json.dumps({"id": f"take-{len(payloads)}"})
            if endpoint.endswith("/file"):
                index = int(endpoint.split("/")[-2].removeprefix("take-")) - 1
                return clips[self.parts[1]["spoken"] in payloads[index]["prompt"]].read_bytes()
            return json.dumps({"status": "SUCCEEDED"})

        def transcribe(_film, shot, video, output, _language):
            events.append(f"asr-{shot}")
            spoken = self.row["spoken"]
            if video.name == "video.mp4":
                spoken = self.parts[0 if "part-1" in video.parts else 1]["spoken"]
            if asr_fallback:
                spoken = "天气很好我们一起去公园散步吧。"
            vlm_review.write_json(output, {"text": spoken, "video_sha256": file_sha256(video)})

        part_reviews = 0
        def review_part(_images, prompt, schema, **_kwargs):
            nonlocal part_reviews
            part_reviews += 1
            events.append(f"visual-part-{part_reviews}")
            if not visual_repair and not opening_fallback and payloads[-1]["mode"] == "i2v":
                self.assertIn("no baked captions, watermarks or newly invented attached tags absent from "
                              "OPENING ANCHOR and PRODUCT REF", prompt)
                self.assertIn("Reject any newly added price tags, stickers or hangtags.", prompt)
            response = dict.fromkeys(schema["properties"], True)
            reject = any(job in prompt for job in rejected_jobs) if visual_repair else (
                not opening_fallback and part_reviews == 2)
            response.update(impossible_contact=False, size_out_of_tolerance=False, low_motion_loop=False,
                            structure_hallucination=False, size_evidence="",
                            job_achieved=not (visual_repair and reject),
                            job_gap=("The dial never changes position, and the lamp remains still."
                                     if visual_repair and reject else ""),
                            no_hallucinated_tags=visual_repair or not reject,
                            opening_continuity=not opening_fallback or payloads[-1]["mode"] == "i2v")
            return response, "codex:test"

        def review_full(*args, **kwargs):
            events.append("visual-full")
            count = max(6, math.ceil(ffprobe_duration(self.film / "shots/S01.mp4")))
            return {
                **dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
                "opening_composition_match": True, "shot_size_delta": 0,
                "identity_ok": [True] * count, "product_visible": [True] * count, "issues": [],
                "scale": [{"mode": "detail", "carry": "not_worn", "measurements": [],
                           "bottom_above_waist": None}] * count,
            }, "codex:test"

        with patch.object(h3_submit, "pipeline_require"), patch.object(h3_submit, "api_key", return_value="fake"), \
                patch.object(h3_submit, "voice_requirements", return_value=("HOST", "S00", voice)), \
                patch.object(h3_submit, "lint_prompt", wraps=lint_prompt) as lint, \
                patch.object(h3_submit, "req", side_effect=request), \
                patch.object(asr_verify, "_transcribe", side_effect=transcribe), \
                patch.object(h3_submit, "invoke_vlm", side_effect=review_part), \
                patch.object(h3_submit, "build_review_sheet", wraps=h3_submit.build_review_sheet) as review_sheet, \
                patch.object(shot_review, "_beat_refs", return_value=([("OPENING", self.still)], {})), \
                patch.object(shot_review, "invoke_vlm", side_effect=review_full):
            if asr_fallback:
                self.assert_asr_fallback_stops(payloads, pronunciation_spent)
                return
            if opening_fallback:
                self.assert_opening_fallback_passes(jobs[0], payloads)
                return
            if visual_repair:
                self.assert_repaired_chain_passes(jobs, rejected_jobs, payloads)
                return
            if stitched_retry:
                # Part-trusted stitch keeps whole-shot ASR advisory; do not reburn a part for it.
                with patch.object(h3_submit, "_check_downloaded_shot", side_effect=[
                        h3_submit.AttemptFailed("ASR meaning failed at 5 seconds.", "asr_meaning")]):
                    result = h3_submit.generate(self.film, provider="codex")
                self.assertTrue(result.get("complete"), result)
                task = read_strict_json(self.film / "tasks/S01.task.json")
                self.assertEqual(task["acceptance"], "PASS")
                self.assertTrue(task.get("part_trusted_stitch"))
                self.assertEqual(pipeline.validate_h3(self.film), [])
                return
            result = h3_submit.generate(self.film, provider="codex")
            self.assertTrue(result.get("complete"), result)
            self.assertEqual(pipeline.validate_h3(self.film), [])
            self.assertEqual(len(payloads), 3)
            self.assertEqual(payloads[0]["mode"], "ref2v")
            self.assertEqual([base64.b64decode(image) for image in payloads[0]["referenceImagesBase64"]],
                             [self.still.read_bytes(), product.read_bytes()])
            self.assertEqual([base64.b64decode(audio) for audio in payloads[0]["referenceAudiosBase64"]],
                             [voice.read_bytes()])
            self.assertIs(payloads[0]["useReferenceVideoAudio"], False)
            self.assertIn("<Audio 1>", payloads[0]["prompt"])
            final_image = next((self.film / "shots/candidates/S01/subclips/part-1").rglob("part-1-last.jpg"))
            self.assertGreater(self.pixel(final_image)[1], 200)
            for payload, sheet in zip(payloads[1:], review_sheet.call_args_list[1:], strict=True):
                refs = [(label, path.resolve()) for label, path in sheet.args[0][:2]]
                self.assertEqual(refs, [("OPENING ANCHOR", final_image.resolve()), ("PRODUCT REF", product.resolve())])
                self.assertEqual(payload["mode"], "i2v")
                self.assertEqual(base64.b64decode(payload["firstFrameBase64"]), final_image.read_bytes())
                self.assertNotIn("referenceImagesBase64", payload)
                self.assertNotIn("referenceAudiosBase64", payload)
                self.assertNotIn("useReferenceVideoAudio", payload)
                prompt = payload["prompt"]
                self.assertNotIn("<Audio 1>", prompt)
                self.assertEqual(prompt.splitlines()[0],
                                 "For the target video, at 0.00 seconds into the target video, "
                                 "<Picture 1> (from [Shot 1]) is fully referenced.")
                self.assertIn("integrated_multimodal_description: [Shot 1] Live-action, cinematic,", prompt)
                self.assertIn(self.parts[1]["job"], prompt)
                self.assertNotIn("<Picture 2>", prompt)
            self.assertEqual([call.kwargs["expect_audio_tag"] for call in lint.call_args_list], [True, False, False, False])
            self.assertEqual([call.kwargs["is_first_shot"] for call in lint.call_args_list], [False, True, True, True])
            self.assertLess(events.index("visual-part-1"), events.index("submit-2"))
            self.assertIn("asr-S01", events)
            task = read_strict_json(self.film / "tasks/S01.task.json")
            self.assertEqual(task["acceptance"], "PASS")
            # Part-trusted stitch skips secondary whole-shot VLM when every part already PASS.
            if task.get("part_trusted_stitch"):
                self.assertNotIn("visual-full", events)
            else:
                self.assertIn("visual-full", events)
            legacy_meta = h3_submit._generation_inputs(self.film, self.row, legacy_back_noun=True)[3]
            self.assertNotEqual(task["prompt_sha256"], legacy_meta["prompt_sha256"])
            legacy_task = {**task, "prompt_sha256": legacy_meta["prompt_sha256"]}
            task_path = self.film / "tasks/S01.task.json"
            vlm_review.write_json(task_path, legacy_task)
            self.assertTrue(task["generic_carry"])
            self.assertTrue(pipeline.validate_h3(self.film))
            with self.assertRaisesRegex(ValueError, "subclip shot generation inputs changed"):
                h3_submit._validate_task_inputs(self.film, "S01", legacy_task, candidate=True)
            vlm_review.write_json(task_path, task)
            chain = task["subclip_chain"]["parts"]
            self.assertEqual(len(chain), 2)
            self.assertEqual(chain[1]["attempt"], 1)
            rejected_take = next((self.film / "shots/candidates/S01/subclips/part-2").glob("*/take-01/take.task.json"))
            self.assertIn("no_hallucinated_tags", read_strict_json(rejected_take)["acceptance_error"])
            video = self.film / "shots/S01.mp4"
            red, green, blue = self.pixel(video, select="select=eq(n\\,191),")
            self.assertGreater(min(red, green), 200)
            self.assertLess(blue, 40)
            streams = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]))["streams"]
            self.assertEqual([streams[0][key] for key in ("width", "height", "avg_frame_rate")],
                             [64, 96, "24/1"])
            self.assertEqual([streams[1][key] for key in ("codec_name", "sample_rate", "channels")],
                             ["aac", "48000", 2])
            self.assertIn("S01", h3_submit.generate(self.film, provider="codex")["skipped"])
            original = self.splits.read_bytes()
            data = read_strict_json(self.splits)
            data["shots"]["S02"] = {"unrelated": True}
            vlm_review.write_json(self.splits, data)
            self.assertEqual(pipeline.validate_h3(self.film), [])
            data["shots"]["S01"]["parts"][1]["job"] = "Tilt the lamp."
            vlm_review.write_json(self.splits, data)
            self.assertTrue(any("subclip" in error for error in pipeline.validate_h3(self.film)))
            self.splits.write_bytes(original)
            evidence = read_strict_json(self.splits)["shots"]["S01"]["raw"]["raw"]
            (self.film / evidence["path"]).write_text("{}")
            self.assertTrue(pipeline.validate_h3(self.film))

    def assert_asr_fallback_stops(self, payloads, pronunciation_spent):
        original = subclip_plan.current(self.film, self.row)
        with patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(automation, "invoke_vlm") as repair:
            result = automation.autorun(self.film, resume_after=4, provider="codex")
            repair.assert_not_called()
        self.assertEqual(result["verdict"], "FAIL", result)
        self.assertNotIn("repair_error", result)
        self.assertEqual(result["failure_category"], "asr_meaning")
        signature = recovery.failure_signature(
            "5_h3", "S01", recovery.plan_identity(original["frame_sha256"], self.row["spoken"]), ["asr_meaning"])
        ledger = read_strict_json(self.film / recovery.RECOVERY_NAME)
        self.assertIn({"signature": signature, "action": "part1_asr_i2v", "verdict": "fail"}, ledger["uses"])
        modes = ["ref2v"] + (["i2v"] if pronunciation_spent else [])
        self.assertEqual([payload["mode"] for payload in payloads],
                         [mode for mode in modes for _ in range(h3_submit.MAX_ATTEMPTS)], result)
        self.assertIn("referenceAudiosBase64", payloads[0])
        self.assertTrue(all("referenceAudiosBase64" not in payload
                            for payload in payloads[h3_submit.MAX_ATTEMPTS:]))
        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual(entry["parts"], original["parts"])
        if not pronunciation_spent:
            self.assertEqual(entry, original)
            return
        receipt = entry["part_modes"]["1"]
        self.assertEqual(receipt["mode"], "i2v")
        take = self.film / receipt["take_task"]
        task = read_strict_json(take)
        self.assertEqual(task["failure_categories"], ["asr_meaning"])
        transcript = take.with_name("asr.json")
        saved = {path: path.read_bytes() for path in (self.splits, take, transcript)}
        transcript.write_bytes(saved[transcript] + b"\n")
        with self.assertRaisesRegex(ValueError, "bound transcript"):
            subclip_plan.current(self.film, self.row)

        vlm_review.write_json(transcript, {"text": self.parts[0]["spoken"], "video_sha256": task["download_sha256"]})
        plans = read_strict_json(self.splits)
        receipt = plans["shots"]["S01"]["part_modes"]["1"]
        receipt["asr_sha256"] = task["asr_sha256"] = file_sha256(transcript)
        vlm_review.write_json(take, task)
        receipt["take_sha256"] = file_sha256(take)
        vlm_review.write_json(self.splits, plans)
        with self.assertRaisesRegex(ValueError, "failed ASR meaning comparison"):
            subclip_plan.current(self.film, self.row)
        for path, contents in saved.items():
            path.write_bytes(contents)

        failure = {**self.failure, "subclip_chain": True, "attempts": [
            {"part": 1, "candidate": take.parent.relative_to(self.film).as_posix(),
             "failure_categories": ["asr_meaning"]},
        ]}
        state = pipeline.load(self.film)
        self.assertEqual(state["stages"]["5_h3"]["status"], "fail")
        plans = read_strict_json(self.splits)
        plans.pop("part1_asr_fallback_shots")
        vlm_review.write_json(self.splits, plans)
        self.assertFalse(automation._prepare_subclip_part1_i2v_fallback(
            self.film, state, failure, asr_exhaustion=True))

        # The ledger still blocks a regenerated split with the same frame
        # when the split history contains only a legacy shot-id marker.
        plans["shots"]["S01"] = original
        plans["part1_asr_fallback_shots"] = ["S01"]
        vlm_review.write_json(self.splits, plans)
        self.assertFalse(automation._prepare_subclip_part1_i2v_fallback(
            self.film, state, failure, asr_exhaustion=True))
        self.splits.write_bytes(saved[self.splits])

    def assert_opening_fallback_passes(self, repair_jobs, payloads):
        prior = pipeline.load(self.film)["stages"]
        original = read_strict_json(self.splits)["shots"]["S01"]
        validate_stage = pipeline._validate_stage

        def stage_validator(film, stage, **kwargs):
            return validate_stage(film, stage, **kwargs) if stage == "5_h3" else []

        with patch.object(pipeline, "_validate_stage", side_effect=stage_validator), \
                patch.object(automation, "invoke_vlm", side_effect=[
                    ({"job": job}, "codex:test") for job in repair_jobs
                ]) as repair:
            result = automation.autorun(self.film, resume_after=4, provider="codex")
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(repair.call_count, subclip_plan.MAX_VISUAL_REPAIRS)
        self.assertEqual(result["stages"]["5_h3"]["attempts"], 5)
        state = pipeline.load(self.film)
        self.assertEqual([state["stages"][stage] for stage in pipeline.STAGE_ORDER[:4]],
                         [prior[stage] for stage in pipeline.STAGE_ORDER[:4]])
        self.assertEqual(state["stages"]["5_h3"]["status"], "pass")
        self.assertEqual([payload["mode"] for payload in payloads], ["ref2v"] * (4 * h3_submit.MAX_ATTEMPTS)
                         + ["i2v", "i2v"])
        first = payloads[-2]
        self.assertEqual(base64.b64decode(first["firstFrameBase64"]), self.still.read_bytes())
        self.assertTrue({"referenceImagesBase64", "referenceAudiosBase64", "useReferenceVideoAudio"}.isdisjoint(first))
        for line in ("Speak briskly and naturally.", "Do not add any word or syllable before,",
                     self.parts[0]["spoken"], repair_jobs[-1]):
            self.assertIn(line, first["prompt"])
        self.assertEqual(pipeline.validate_h3(self.film), [])

        entry = subclip_plan.current(self.film, self.row)
        self.assertEqual(entry["raw"], original["raw"])
        self.assertEqual(entry["parts"], [{**self.parts[0], "job": repair_jobs[-1]}, self.parts[1]])
        mode = entry["part_modes"]["1"]
        task = self.film / mode["take_task"]
        sheet = self.film / mode["review_sheet"]
        raw = self.film / mode["review_raw"]["raw"]["path"]
        saved_task, saved_sheet, saved_raw, saved_plan = (
            path.read_bytes() for path in (task, sheet, raw, self.splits)
        )
        data = read_strict_json(self.splits)
        self.assertEqual(mode["take_sha256"], file_sha256(task))
        self.assertEqual(read_strict_json(task)["review"], mode["review_raw"])
        self.assertIs(read_strict_json(raw)["response"]["opening_continuity"], False)

        accepted = self.film / "tasks/S01.task.json"
        asr = self.film / "qa/asr/S01.json"
        meaning = self.film / "qa/H3-MEANING.json"
        parts = sorted((self.film / "shots/candidates/S01/subclips").rglob("take.task.json"))
        paths = [accepted, asr, meaning, task, sheet, raw, self.splits, *parts]
        saved = {path: path.read_bytes() for path in paths}
        self.assertNotIn("beat_input_binding", read_strict_json(accepted))
        with (patch.object(h3_submit, "req") as request,
              patch.object(h3_submit, "crop_speech_reference") as select):
            replay = h3_submit.generate(self.film, provider="codex")
            self.assertTrue(replay["complete"], replay)
            self.assertEqual(replay["skipped"], ["S01"])
            request.assert_not_called()
            select.assert_not_called()
        self.assertEqual({path: path.read_bytes() for path in paths}, saved)

        for path in (task, sheet, raw):
            with self.subTest(tampered=path.name):
                saved = path.read_bytes()
                path.write_bytes(saved + b"\n")
                with self.assertRaisesRegex(ValueError, "invalid subclip split evidence"):
                    subclip_plan.current(self.film, self.row)
                path.write_bytes(saved)

        doc = read_strict_json(raw)
        doc["response"]["opening_continuity"] = True
        vlm_review.write_json(raw, doc)
        receipt = data["shots"]["S01"]["part_modes"]["1"]
        receipt["review_raw"]["raw"]["sha256"] = file_sha256(raw)
        take = read_strict_json(task)
        take["review"] = receipt["review_raw"]
        vlm_review.write_json(task, take)
        receipt["take_sha256"] = file_sha256(task)
        vlm_review.write_json(self.splits, data)
        self.assertTrue(any("opening continuity" in error for error in pipeline.validate_h3(self.film)))
        for path, saved in zip((task, sheet, raw, self.splits), (saved_task, saved_sheet, saved_raw, saved_plan)):
            path.write_bytes(saved)
        self.assertEqual(pipeline.validate_h3(self.film), [])

        h3_submit.archive_current_shot(self.film, "S01", clear_active=True)
        state["stages"]["5_h3"]["status"] = "fail"
        failure = {**self.failure, "subclip_chain": True, "attempts": [
            {"part": 1, "candidate": task.parent.relative_to(self.film).as_posix()},
        ]}
        self.assertFalse(automation._prepare_subclip_part1_i2v_fallback(self.film, state, failure))
        self.assertEqual(self.splits.read_bytes(), saved_plan)

    def assert_repaired_chain_passes(self, jobs, rejected_jobs, payloads):
        prior = pipeline.load(self.film)["stages"]
        original = read_strict_json(self.splits)["shots"]["S01"]
        validate_stage = pipeline._validate_stage
        part_one = self.film / "shots/candidates/S01/subclips/part-1"
        passed_takes = []
        repair_jobs = iter(job for part_jobs in jobs for job in part_jobs)

        def stage_validator(film, stage, **kwargs):
            if stage == "5_h3":
                return validate_stage(film, stage, **kwargs)
            return []

        def repair_part(*_args, **_kwargs):
            takes = {task: file_sha256(task) for task in part_one.glob("*/take-01/take.task.json")
                     if read_strict_json(task)["acceptance"] == "PASS"}
            passed_takes.append(takes)
            return {"job": next(repair_jobs)}, "codex:test"

        with patch.object(pipeline, "_validate_stage", side_effect=stage_validator), \
                patch.object(automation, "invoke_vlm", side_effect=repair_part) as repair:
            result = automation.autorun(self.film, resume_after=4, provider="codex")
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(result["stages"]["5_h3"]["attempts"], 7)
        stages = pipeline.load(self.film)["stages"]
        self.assertEqual(stages["5_h3"]["status"], "pass")
        self.assertEqual([stages[s] for s in pipeline.STAGE_ORDER[:4]],
                         [prior[s] for s in pipeline.STAGE_ORDER[:4]])
        submissions_per_part = 3 * h3_submit.MAX_ATTEMPTS + 1
        self.assertEqual([payload["mode"] for payload in payloads],
                         ["ref2v"] * submissions_per_part + ["i2v"] * submissions_per_part)
        self.assertIn(jobs[0][-1], payloads[submissions_per_part - 1]["prompt"])
        self.assertIn(jobs[1][-1], payloads[-1]["prompt"])
        self.assertEqual(repair.call_count, 6)
        self.assertEqual(passed_takes[:3], [{}, {}, {}])
        self.assertEqual(len(passed_takes[3]), 1)
        self.assertEqual(passed_takes[3:], [passed_takes[3]] * 3)
        for task, task_sha in passed_takes[3].items():
            self.assertEqual(file_sha256(task), task_sha)
        chain = read_strict_json(self.film / "tasks/S01.task.json")["subclip_chain"]
        self.assertEqual(chain["parts"][0]["attempt"], 0)
        self.assertEqual(chain["parts"][0]["task_sha256"], next(iter(passed_takes[3].values())))
        for index, (part, part_jobs) in enumerate(zip(self.parts, jobs, strict=True)):
            calls = repair.call_args_list[index * 3:(index + 1) * 3]
            for repair_index, (call, previous_job) in enumerate(zip(calls, (part["job"], *part_jobs[:-1]), strict=True)):
                with self.subTest(part=index + 1, repair=repair_index + 1):
                    prompt = call.args[1]
                    for detail in ("under 40 words in 1–2 short sentences", "OPENING ANCHOR", part["spoken"], previous_job):
                        self.assertIn(detail, prompt)
                    self.assertNotIn("under 30 words", prompt)
                    self.assertEqual("Do not drop a necessary setup action" in prompt, repair_index > 0)
                    if repair_index > 0:
                        self.assertIn("The previous job failed visual review in GEN 1 through GEN LAST.", prompt)
                    self.assert_repair_preserves_spoken_feature(prompt)
        self.assertEqual(pipeline.validate_h3(self.film), [])
        data = read_strict_json(self.splits)
        entry = data["shots"]["S01"]
        self.assertEqual(chain["plan_sha256"], subclip_plan.digest(entry))
        self.assertEqual(entry["parts"], [{**part, "job": part_jobs[-1]}
                                          for part, part_jobs in zip(original["parts"], jobs, strict=True)])
        self.assertEqual(entry["raw"], original["raw"])
        repairs = entry["visual_repairs"]
        self.assertEqual(len(repairs), subclip_plan.MAX_VISUAL_REPAIRS * len(entry["parts"]))
        self.assertEqual([record["part"] for record in repairs], [1, 1, 1, 2, 2, 2])
        for record, previous_job in zip(repairs, rejected_jobs, strict=True):
            raw = read_strict_json(self.film / record["raw"]["raw"]["path"])
            self.assertEqual(raw["inputs"]["original_part"], {**self.parts[record["part"] - 1], "job": previous_job})
        saved = self.splits.read_bytes()
        for index, part in enumerate(entry["parts"]):
            with self.subTest(tampered_part=index + 1):
                entry["parts"][index] = {**part, "job": "Unapproved rewrite."}
                vlm_review.write_json(self.splits, data)
                self.assertTrue(any("invalid subclip split evidence" in error
                                    for error in pipeline.validate_h3(self.film)))
                entry["parts"][index] = part

        # A valid earlier repair still cannot replace the full plan bound to the stitched shot.
        entry["parts"][1]["job"] = jobs[1][-2]
        entry["visual_repairs"] = repairs[:-1]
        vlm_review.write_json(self.splits, data)
        self.assertEqual(subclip_plan.current(self.film, self.row), entry)
        self.assertTrue(any("changed subclip plan binding" in error for error in pipeline.validate_h3(self.film)))
        entry["parts"][1]["job"] = jobs[1][-1]
        entry["visual_repairs"] = repairs[::-1]
        vlm_review.write_json(self.splits, data)
        self.assertTrue(any("evidence differs from the original part" in error
                            for error in pipeline.validate_h3(self.film)))
        excess_histories = {
            "part 1": [*repairs[:3], repairs[0]],
            "part 2": [*repairs[3:], repairs[3]],
            "total": [*repairs, repairs[0]],
        }
        for limit, history in excess_histories.items():
            with self.subTest(limit=limit):
                entry["visual_repairs"] = history
                vlm_review.write_json(self.splits, data)
                self.assertTrue(any("invalid subclip visual repair history" in error
                                    for error in pipeline.validate_h3(self.film)))
        self.splits.write_bytes(saved)
        for index, record in enumerate(repairs, 1):
            reviewed = self.film / record["review_sheet"]
            raw_path = self.film / record["raw"]["raw"]["path"]
            with self.subTest(repair=index, evidence="review sheet"):
                original_sheet = reviewed.read_bytes()
                reviewed.write_bytes(b"tampered review")
                self.assertTrue(any("review sheet" in error for error in pipeline.validate_h3(self.film)))
                reviewed.write_bytes(original_sheet)
            with self.subTest(repair=index, evidence="raw prompt hash"):
                original_raw = raw_path.read_bytes()
                raw = read_strict_json(raw_path)
                raw["inputs"]["prompt_sha256"] = "0" * 64
                vlm_review.write_json(raw_path, raw)
                self.assertTrue(any("raw evidence binding changed" in error for error in pipeline.validate_h3(self.film)))
                raw_path.write_bytes(original_raw)
        self.assertEqual(pipeline.validate_h3(self.film), [])

    def assert_repair_preserves_spoken_feature(self, prompt):
        context = json.loads(prompt[prompt.index('{"part":'):])
        self.assertEqual(context.get("parent_job"), self.row["job"])
        for detail in ("core product feature or action", "part.spoken", "parent_job",
                       "closing or reversing the whole product",
                       "unless part.spoken explicitly calls for that action"):
            self.assertIn(detail, prompt)

    @staticmethod
    def pixel(video, *, select=""):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"{select}scale=1:1,format=rgb24",
            "-frames:v", "1", "-f", "rawvideo", "-",
        ])
