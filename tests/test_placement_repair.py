import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import automation, beats, h3_submit, pipeline, shot_review, vlm_review


SPOKEN = "往里看。"
QUOTED_RESPONSE = {
    "job": "In the same window-lit close-up in the light-gray studio, the presenter says “往里看。” as she lowers "
           "the folded black cloth from just above the open backpack into the main compartment until it sits fully "
           "below the rim. The long-handled brush stays in its opening position on the light wood table.",
    "adaptation_reason": "镜头只有 1 秒，来不及完成第二次放入动作，长柄刷留在开场时桌面上的原位。",
}


class PlacementRepairTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.film = Path(directory.name)
        self.plan_path = self.film / automation.PLAN_NAME
        self.state = pipeline.blank_state(self.film.name)
        self.state.update(closeness="other", vo_pronunciation_repair={"base_seed": 83, "seed": 10056, "followup": True})
        for stage in pipeline.STAGE_ORDER[:4]:
            self.state["stages"][stage]["status"] = "pass"
        self.state["stages"]["5_h3"]["status"] = "fail"
        pipeline.save(self.film, self.state)
        self.response = {
            "job": "In close-up at the wooden table, slip the cloth fully into the main compartment.",
            "adaptation_reason": "镜头仅一秒，来不及完成第二次放置，长柄刷留在开场的桌面原位。",
        }
        self.issue = "The cloth goes inside the bag, but the long-handled brush stays on the table."
        self.attempts = [{"failure_categories": ["beat_intent", "beat_action"],
                          "issues": [self.issue], "candidate": f"take-{n}.mp4"} for n in range(4)]
        self.failure = {"ok": False, "shot": "S08", "attempts": self.attempts, "prompt_sha256": "a" * 64}
        (self.film / "product.jpg").write_bytes(b"product")
        vlm_review.write_json(self.film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"]})
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        vlm_review.write_json(self.film / "tasks/S01.task.json", {"acceptance": "PASS"})
        (self.film / "qa/VO-REMAKE.md").write_text(f"S01: 看这个包。\nS08: {SPOKEN}\n")
        self.make_plan(1)

    def make_plan(self, duration):
        details = {"shot_size": "close_up", "kind": "content", "presenter_visible": True,
                   "product_visible": True, "visual_hook_type": "", "subject": "主仓"}
        self.base = {"source_basis": "beat sheet", "closeness": "other", "shots": [
            {"id": "S01", "sec": 3, "t0": 0, "t1": 3, "closeness": "other",
             "beat": {**details, "t0": 0, "t1": 3, "intent": "展示主仓", "action_category": "展示"}},
            {"id": "S08", "sec": duration, "t0": 3, "t1": 3 + duration, "closeness": "other",
             "beat": {**details, "t0": 3, "t1": 3 + duration, "action_category": "混合装载",
                      "intent": "让观众看见同一主仓可继续容纳软物与长柄装备"}},
        ]}
        vlm_review.write_json(self.film / beats.SHEET, {"beats": [r["beat"] for r in self.base["shots"]]})
        self.original = copy.deepcopy(self.base)
        for row, spoken, job in zip(self.original["shots"], ("看这个包。", SPOKEN), (
            "Show the open bag at the wooden table.",
            "In close-up at the wooden table, slip the cloth into the bag, then with a quick cut slide in the brush.",
        )):
            row.update(spoken=spoken, job=job, adaptation_reason="", generation_mode=beats.SCRIPT_STILL_MODE)
        inputs = automation._beat_job_inputs(self.film, self.original["shots"])
        inputs["image_sha256"] = [vlm_review.file_sha256(self.film / "product.jpg")]
        jobs = [{k: row[k] for k in ("id", "job", "adaptation_reason")} for row in self.original["shots"]]
        raw = vlm_review.save_raw(self.film, "FILM", "original", "beat-jobs", {"shots": jobs}, "codex:test", inputs)
        self.original["beat_plan_evidence"] = {"provider": "codex:test", "raw": raw}
        vlm_review.write_json(self.plan_path, self.original)

    def read_plan(self):
        return automation.read_strict_json(self.plan_path)

    def repair(self):
        return automation._prepare_placement_repair(self.film, self.state, self.failure, provider="codex")

    def save_repair_receipt(self, name, response, *, prompt_sha256=None):
        row = self.original["shots"][1]
        original = {key: row[key] for key in ("id", "job", "adaptation_reason")}
        provider = "codex:test"
        inputs = {**automation._placement_inputs(self.film, row, original, self.original["beat_plan_evidence"]),
                  "exhausted_prompt_sha256": prompt_sha256 or self.failure["prompt_sha256"],
                  "attempts": self.attempts, "prompt_sha256": "c" * 64, "image_sha256": []}
        raw = vlm_review.save_raw(self.film, row["id"], name, "placement-repair", response, provider, inputs)
        self.state["placement_repair_attempted"] = [row["id"]]
        pipeline.save(self.film, self.state)
        self.state = pipeline.load(self.film)
        return {"provider": provider, "raw": raw}

    def test_job_accepts_exact_shot_dialogue_with_or_without_quotes(self):
        for quoted in (f"“{SPOKEN}”", f'"{SPOKEN}"', f"「{SPOKEN}」", SPOKEN):
            with self.subTest(quoted=quoted):
                response = {**QUOTED_RESPONSE, "job": QUOTED_RESPONSE["job"].replace(f"“{SPOKEN}”", quoted)}
                self.assertEqual(automation._placement_job(response, spoken=SPOKEN), response)

    def test_job_rejects_other_cjk_cuts_and_missing_chinese_reason(self):
        for response, spoken in (
            (QUOTED_RESPONSE, "看看这里。"),
            (QUOTED_RESPONSE, ""),
            ({**QUOTED_RESPONSE, "job": QUOTED_RESPONSE["job"] + " 把刷子放进包里"}, SPOKEN),
            ({**QUOTED_RESPONSE, "job": QUOTED_RESPONSE["job"] + " 가방"}, SPOKEN),
            ({**QUOTED_RESPONSE, "job": QUOTED_RESPONSE["job"] + " Cut."}, SPOKEN),
            ({**QUOTED_RESPONSE, "adaptation_reason": "The shot is too short."}, SPOKEN),
        ):
            with self.subTest(response=response, spoken=spoken):
                with self.assertRaisesRegex(ValueError, "plain English job"):
                    automation._placement_job(response, spoken=spoken)

    def test_consumed_repair_replays_matching_valid_receipt_and_archives_active_shot(self):
        self.save_repair_receipt("01-invalid", {**QUOTED_RESPONSE, "job": "Put in the cloth. Then insert the brush."})
        self.save_repair_receipt("02-stale", QUOTED_RESPONSE, prompt_sha256="b" * 64)
        evidence = self.save_repair_receipt("03-passing", QUOTED_RESPONSE)
        active_task = self.film / "tasks/S08.task.json"
        active_video = self.film / "shots/S08.mp4"
        active_video.parent.mkdir()
        active_video.write_bytes(b"old active video")
        vlm_review.write_json(active_task, {"acceptance": "FAIL"})

        with patch.object(beats, "film_plan_base", return_value=self.base), patch.object(automation, "ask") as ask:
            self.assertTrue(self.repair())
            ask.assert_not_called()
            plan = self.read_plan()
            automation.validate_beat_jobs(self.film, plan)

        expected = copy.deepcopy(self.original)
        expected["shots"][1].update(QUOTED_RESPONSE, placement_repair=evidence)
        self.assertEqual(plan, expected)
        state = pipeline.load(self.film)
        self.assertEqual(state["placement_repair_attempted"], ["S08"])
        self.assertEqual([state["stages"][s]["status"] for s in pipeline.STAGE_ORDER[:5]],
                         ["pass", "pass", "pass", "pending", "pending"])
        prompt = (self.film / "prompts/S08.txt").read_text()
        self.assertIn(f"<d>{SPOKEN}</d>", prompt)
        self.assertIn("as she lowers the folded black cloth", prompt)
        self.assertEqual(prompt.count(SPOKEN), 1)
        self.assertFalse(active_task.exists())
        self.assertFalse(active_video.exists())
        archived = h3_submit.load_candidates(self.film)["shots"]["S08"]["items"][0]
        self.assertEqual((self.film / archived["video"]).read_bytes(), b"old active video")
        self.assertEqual(automation.read_strict_json(self.film / archived["task"]), {"acceptance": "FAIL"})

    def test_consumed_repair_with_only_invalid_or_stale_receipts_makes_no_writes(self):
        self.save_repair_receipt("invalid", {**QUOTED_RESPONSE, "job": "Put the cloth in. 把刷子放进包里"})
        self.save_repair_receipt("stale", QUOTED_RESPONSE, prompt_sha256="b" * 64)
        before = self.plan_path.read_bytes()

        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "ask") as ask, patch.object(automation, "write_json") as write:
            self.assertFalse(self.repair())
            ask.assert_not_called()
            write.assert_not_called()

        self.assertEqual(self.plan_path.read_bytes(), before)
        self.assertEqual(pipeline.load(self.film)["placement_repair_attempted"], ["S08"])
        self.assertFalse((self.film / "prompts/S08.txt").exists())

    def test_repaired_job_dialogue_needs_no_translation_for_h3_submission(self):
        row = {**self.original["shots"][1], **QUOTED_RESPONSE, "placement_repair": {}}
        still = self.film / "first-frames/h3/S08-first.jpg"
        still.parent.mkdir(parents=True)
        still.write_bytes(b"first frame")
        with patch.object(h3_submit, "voice_requirements", return_value=("HOST", "S01", None)), \
                patch.object(h3_submit, "invoke_vlm") as model:
            _, prompt, meta = h3_submit._submission_inputs(self.film, row, [], "codex")
            model.assert_not_called()
        self.assertIn("as she lowers the folded black cloth", prompt)
        self.assertEqual(prompt.count(SPOKEN), 1)
        self.assertNotIn("direction_sha256", meta)

    def test_autorun_retries_stills_and_h3_after_followup_vo_declines(self):
        self.run_autorun_placement_repair()

    def test_autorun_reuses_saved_placement_repair(self):
        evidence = self.save_repair_receipt("passing", QUOTED_RESPONSE)
        self.run_autorun_placement_repair(evidence=evidence)

    def test_autorun_reuses_saved_placement_repair_after_review_wording_changes(self):
        evidence = self.save_repair_receipt("passing", QUOTED_RESPONSE)
        issues = [
            "The folded black cloth passes below the main compartment rim, while the long-handled brush "
            "stays on the table through the final frame.",
            "黑色软物滑入主仓后，长柄刷仍留在桌面。观众没有看到两件物品同时容纳在同一主仓内。",
        ]
        self.failure["attempts"] = [{**attempt, "issues": issues} for attempt in self.attempts]
        self.assertFalse(automation._placement_issues(self.failure["attempts"]))

        self.run_autorun_placement_repair(evidence=evidence)

    def run_autorun_placement_repair(self, *, evidence=None):
        run_stage = automation._run_stage
        submissions = 0

        def generate(*_args, **_kwargs):
            nonlocal submissions
            submissions += 1
            return self.failure if submissions == 1 else {"ok": True, "complete": True}

        def run(film, stage, **kwargs):
            if stage == "4_stills":
                plan = self.read_plan()
                for name in pipeline.STAGE_ORDER[:3]:
                    self.assertEqual(pipeline.load(film)["stages"][name]["status"], "pass")
                self.assertEqual(pipeline.load(film)["stages"]["5_h3"]["status"], "pending")
                self.assertEqual(plan["shots"][0], self.original["shots"][0])
                row = plan["shots"][1]
                self.assertEqual({k: row[k] for k in QUOTED_RESPONSE}, QUOTED_RESPONSE)
                self.assertEqual({k: v for k, v in row.items() if k not in {*QUOTED_RESPONSE, "placement_repair"}},
                                 {k: v for k, v in self.original["shots"][1].items() if k not in QUOTED_RESPONSE})
                if evidence is not None:
                    self.assertEqual(row["placement_repair"], evidence)
                self.assertEqual(automation.read_strict_json(film / "tasks/S01.task.json"), {"acceptance": "PASS"})
                return {"total_attempts": {"S01": 0, "S08": 1}}
            self.assertEqual(stage, "5_h3")
            return run_stage(film, stage, **kwargs)

        real_validate = pipeline._validate_stage

        def validate(film, stage, **kwargs):
            return real_validate(film, stage, **kwargs) if stage == "3_beat_plan" else []

        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(pipeline, "_validate_stage", side_effect=validate), \
                patch.object(automation, "_run_stage", side_effect=run), \
                patch.object(automation, "generate", side_effect=generate), \
                patch.object(automation, "generation_attempt_counts", return_value={}), \
                patch.object(automation, "invoke_vlm", return_value=(QUOTED_RESPONSE, "codex:test")) as model:
            prior = pipeline.load(self.film)
            self.assertEqual(real_validate(self.film, "3_beat_plan", record=True,
                                           state=prior["stages"]["3_beat_plan"]), [])
            pipeline.save(self.film, prior)
            result = automation.autorun(self.film, resume_after=4)
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(submissions, 2)
            if evidence is None:
                model.assert_called_once()
                prompt = model.call_args.args[1]
                self.assertIn(self.issue, prompt)
                self.assertNotIn(self.original["shots"][0]["job"], prompt)
            else:
                model.assert_not_called()

    def test_bound_repair_changes_only_the_target_and_is_single_use(self):
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=(self.response, "codex:test")) as model:
            self.assertTrue(self.repair())
            self.assertEqual([self.state["stages"][s]["status"] for s in pipeline.STAGE_ORDER[:5]],
                             ["pass", "pass", "pass", "pending", "pending"])
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.assertFalse(self.repair())
            model.assert_called_once()
            plan = self.read_plan()
            automation.validate_beat_jobs(self.film, plan)
            row = plan["shots"][1]
            self.assertNotIn("cut", row["job"])
            self.assertNotIn("brush", row["job"])
            row["job"] += " Add the brush."
            with self.assertRaisesRegex(ValueError, "jobs differ"):
                automation.validate_beat_jobs(self.film, plan)
            row["job"] = self.response["job"]
            del row["placement_repair"]
            with self.assertRaisesRegex(ValueError, "jobs differ"):
                automation.validate_beat_jobs(self.film, plan)

    def test_three_seconds_does_not_repair(self):
        self.make_plan(3)
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(self.repair())
            self.save_repair_receipt("passing", QUOTED_RESPONSE)
            self.assertFalse(self.repair())
            model.assert_not_called()
        self.assertEqual(self.read_plan(), self.original)

    def test_repair_with_a_second_insertion_is_rejected_without_a_second_call(self):
        response = {**self.response, "job": self.response["job"] + " Then insert the brush beside it."}
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")) as model:
            with self.assertRaisesRegex(ValueError, "single object placement"):
                self.repair()
            self.state = pipeline.load(self.film)
            self.assertEqual(self.state["placement_repair_attempted"], ["S08"])
            self.assertFalse(self.repair())
            model.assert_called_once()
        self.assertEqual(self.read_plan(), self.original)

    def test_planning_instructs_one_continuous_placement_for_short_shots(self):
        jobs = [{k: row[k] for k in ("id", "job", "adaptation_reason")} for row in self.original["shots"]]
        jobs[-1].update(self.response)
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=({"shots": jobs}, "codex:test")) as model:
            automation._script_beat_plan(self.film, "codex")
        prompt = model.call_args.args[1]
        self.assertIn("under 2 seconds", prompt)
        self.assertIn("one continuous placement with no cut", prompt)
        self.assertIn("Omit any second placement", prompt)

    def test_requires_an_object_inside_and_skips_accepted_shots(self):
        with patch.object(automation, "invoke_vlm") as model:
            for issue in ("The brush stays on the table.",
                          "The cloth does not go inside; the brush is on the tabletop.",
                          "The cloth goes inside, but the cloth remains on the table."):
                for attempt in self.attempts:
                    attempt["issues"] = [issue]
                self.assertFalse(self.repair())
            for attempt in self.attempts:
                attempt["issues"] = [self.issue]
            vlm_review.write_json(self.film / "tasks/S08.task.json", {"acceptance": "PASS"})
            self.assertFalse(self.repair())
            model.assert_not_called()

    def test_review_uses_repaired_job_as_required_result(self):
        row = {**self.original["shots"][1], **self.response, "placement_repair": {"raw": {}}}
        plan = self.read_plan()
        plan["shots"][1] = row
        vlm_review.write_json(self.plan_path, plan)
        video = self.film / "shot.mp4"
        video.write_bytes(b"video")
        with patch.object(shot_review, "ffprobe_duration", return_value=1), \
                patch.object(shot_review, "_beat_refs", return_value=([], {})), \
                patch.object(shot_review, "extract_review_frame"), \
                patch.object(shot_review, "build_review_sheet", side_effect=self.review_sheet), \
                patch.object(shot_review, "invoke_vlm", return_value=(self.review_response(), "codex:test")) as model:
            entry = shot_review._review_beat(self.film, row, video, "codex", record=False)
            prompt = model.call_args.args[1]
            response = {**self.review_response(), "beat_intent_shown": False, "action_category_present": False}
            model.return_value = (response, "codex:test")
            failed = shot_review._review_beat(self.film, row, video, "codex", record=False)
        self.assertEqual(entry["status"], "PASS")
        self.assertEqual(failed["status"], "FAIL")
        self.assertTrue({"beat_intent", "beat_action"}.issubset(failed["failure_categories"]))
        self.assertIn(vlm_review.placement_result_prompt(row), prompt)
        rule = vlm_review.still_substitution_prompt(row)
        self.assertIn("Judge beat_intent and beat_action against the repaired job", rule)
        self.assertIn("required visible result", rule)
        self.assertIn("stays in place", rule)
        self.assertIn("Fail if a result required by the repaired job is missing", rule)

    @staticmethod
    def review_sheet(_frames, dest, **_kwargs):
        dest.write_bytes(b"review sheet")
        return dest

    @staticmethod
    def review_response():
        return {
            **dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
            "opening_composition_match": True, "shot_size_delta": 0,
            "identity_ok": [True] * 6, "product_visible": [True] * 6, "issues": [],
            "scale": [{"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}] * 6,
        }

    def test_accepted_h3_review_rebinds_after_another_shots_still_lock_changes(self):
        row = self.original["shots"][0]
        video = self.film / "shots/S01.mp4"
        video.parent.mkdir()
        video.write_bytes(b"accepted")
        with patch.object(shot_review, "ffprobe_duration", return_value=3), \
                patch.object(shot_review, "_beat_refs", return_value=([], {})), \
                patch.object(shot_review, "extract_review_frame"), \
                patch.object(shot_review, "build_review_sheet", side_effect=self.review_sheet), \
                patch.object(shot_review, "invoke_vlm", return_value=(self.review_response(), "codex:test")) as model:
            entry = shot_review._review_beat(self.film, row, video, "codex", record=True)
            size = self.film / "qa/SIZE-LOCK.json"
            vlm_review.write_json(size, {"shots": {"S08": {"status": "PASS"}}})
            shot_review.rebind_beat_review(self.film, row, entry)
            rebound = automation.read_strict_json(self.film / "qa/H3-VISUAL-LOCK.json")["shots"]["S01"]
            self.assertEqual(shot_review.checked_review(self.film, row, rebound), ("PASS", []))
            self.assertEqual(rebound["shot_sha256"], entry["shot_sha256"])
            self.assertEqual(rebound["size_lock_sha256"], vlm_review.file_sha256(size))
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                shot_review.rebind_beat_review(self.film, {**row, "job": "Show a different feature."}, entry)
            model.assert_called_once()
