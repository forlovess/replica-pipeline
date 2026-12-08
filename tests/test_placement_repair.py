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
S21_JOB = ("In the close-up at the wooden table, slide the dark pouch into the remaining gap in the open "
           "main compartment until it settles below the rim beside the pale fabric.")
S21_REPAIRED = {
    "job": "Keep the same close-up at the wooden table. The dark pouch stays in its opening position in the "
           "presenter's hand beside the open bag, with the pale fabric visible inside the main compartment.",
    "adaptation_reason": "镜头只有 0.4 秒，来不及完成放入动作，深色小袋留在开场时手中的原位。",
}
S21_SAVED_RESPONSE = {
    "job": "Close-up in the naturally window-lit, light-gray studio. The pink backpack stands open on the light "
           "wood table, with pale fabric visible inside. The presenter steadies the backpack with one hand and "
           "holds the small dark fabric pouch at the same angle over the opening, above the front rim, throughout "
           "the shot.",
    "adaptation_reason": "镜头只有 0.4 秒，来不及完成放入动作，因此深色布袋全程由出镜者握住，保持在包口前沿上方的起始位置。",
}
S21_ISSUES = (
    "The dark pouch moves partway into the main compartment. In the last sampled frame it still protrudes above "
    "the front rim and remains in the presenter's grasp.",
    "The dark pouch moves into the open main compartment, but in the last frame the presenter is still gripping "
    "it and part of it remains above the front rim.",
    "The presenter lowers the dark pouch toward the open main compartment. In the last frame, she still grips "
    "it and much of the pouch remains above the rim. The sequence ends before it settles beside the pale fabric.",
    "The pouch moves partway into the open main compartment beside the pale fabric. In the final sampled frame, "
    "the presenter still grips it and part of it remains above the opening.",
)
S28_ISSUES = (
    "The black bundle visibly passes partway through the bag opening and is raised above it again by the last "
    "frame. No long-handled item appears, so the sequence never shows a second item sliding in beside the "
    "bundle and settling below the rim.",
    "In the final frame at 1.092 s, the brush reaches the opening while its pink handle still projects above "
    "the rim. No frame shows it settling below the rim beside the bundle.",
    "The black bundle goes through the bag opening, but the final frame shows only a narrow pink strip "
    "matching the bag trim. No identifiable long-handled item is shown settling below the rim., The sequence "
    "shows one identifiable item being loaded. The final hand motion does not visibly load a second kind of item.",
    "The black bundle reaches partly through the opening and is above the rim again in the final frame. "
    "No long-handled brush appears or settles below the rim.",
)
S27_RESPONSE = {
    "job": "Close-up in a light-gray studio lit by natural window light. The open pink backpack fills "
           "the lower part of the frame on the light wood table, with both bottle caps visible inside. "
           "The presenter steadies the rim with one hand and holds the folded cream umbrella in its "
           "opening position throughout the shot. The handle stays at the upper right, the umbrella "
           "angles down toward the right side of the bag opening, and the wrist loop hangs beside the "
           "handle. She says “包口。”",
    "adaptation_reason": "镜头太短，来不及放入折叠伞，因此折叠伞全程保持在开场位置。",
}
SHORT_INTENT_ISSUES = (
    "There is no clearly discernible swing in the white lace.",
    "The frames do not clearly show the brief swing beneath the front pocket.",
)
SHORT_INTENT_RESPONSE = {
    "job": "In the same close-up at the wooden table, turn the bag slightly until its front faces the camera.",
    "adaptation_reason": "镜头只有 0.767 秒，细微摆动难以辨认，因此简化为转正包身以展示正面。",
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
        self.enterContext(patch.object(automation, "_kit_presenter",
                                       return_value=({"outfit": "Plain linen shirt", "gender": "female", "apparent_age": "adult", "hair": "Brown curls"}, "Daylit studio")))
        vlm_review.write_json(self.film / "qa/SIZE-LOCK.json", {})
        vlm_review.write_json(self.film / "tasks/S01.task.json", {"acceptance": "PASS"})
        (self.film / "qa/VO-REMAKE.md").write_text(f"S01: 看这个包。\nS08: {SPOKEN}\n")
        self.make_plan(1)

    def make_plan(self, duration, *, target="S08", spoken=SPOKEN, job=None, beat=None):
        details = {"shot_size": "close_up", "kind": "content", "presenter_visible": True,
                   "product_visible": True, "visual_hook_type": "", "subject": "主仓"}
        self.base = {"source_basis": "beat sheet", "closeness": "other", "shots": [
            {"id": "S01", "sec": 3, "t0": 0, "t1": 3, "closeness": "other",
             "beat": {**details, "t0": 0, "t1": 3, "intent": "展示主仓", "action_category": "展示"}},
            {"id": target, "sec": duration, "t0": 3, "t1": 3 + duration, "closeness": "other",
             "beat": {**details, "t0": 3, "t1": 3 + duration, "action_category": "混合装载",
                      "intent": "让观众看见同一主仓可继续容纳软物与长柄装备", **(beat or {})}},
        ]}
        vlm_review.write_json(self.film / beats.SHEET, {"beats": [r["beat"] for r in self.base["shots"]]})
        self.original = copy.deepcopy(self.base)
        for row, line, directions in zip(self.original["shots"], ("看这个包。", spoken), (
            "Show the open bag at the wooden table.",
            job or "In close-up at the wooden table, slip the cloth into the bag, then with a quick cut slide in the brush.",
        )):
            row.update(spoken=line, job=directions, adaptation_reason="", generation_mode=beats.SCRIPT_STILL_MODE)
            if not line:
                row["silent"] = True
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

    def make_s21(self, duration=0.4):
        self.make_plan(duration, target="S21", spoken="", job=S21_JOB)
        (self.film / "qa/VO-REMAKE.md").write_text("S01: 看这个包。\n")
        self.attempts = [{"task_id": f"h3-{n}", "candidate": f"take-{n}.mp4", "seed": 83 + 1000 * n,
                          "failure_categories": ["beat_intent"], "issues": [issue]}
                         for n, issue in enumerate(S21_ISSUES)]
        self.failure.update(shot="S21", attempts=self.attempts)

    def make_short_intent(self, duration=0.767):
        spoken = "看正面。"
        self.make_plan(duration, target="S33", spoken=spoken,
                       job="In close-up at the wooden table, turn the bag front toward the camera, leaving a brief "
                           "swing in the white lace beneath the front pocket.",
                       beat={"intent": "展示包的正面", "action_category": "展示", "subject": "正面"})
        (self.film / "qa/VO-REMAKE.md").write_text(f"S01: 看这个包。\nS33: {spoken}\n")
        self.attempts = [{"task_id": f"h3-{n}", "failure_categories": ["beat_intent"],
                          "issues": [issue]} for n, issue in enumerate(SHORT_INTENT_ISSUES)]
        self.failure.update(shot="S33", attempts=self.attempts)

    def test_short_intent_repair_rewrites_job_and_replays_bound_receipt(self):
        self.make_short_intent()
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=(SHORT_INTENT_RESPONSE, "codex:test")) as model:
            self.assertTrue(self.repair())
            self.assertEqual(automation._short_intent_repair_issues(self.attempts), list(SHORT_INTENT_ISSUES))
            plan = self.read_plan()
            automation.validate_beat_jobs(self.film, plan)
            evidence = plan["shots"][1]["placement_repair"]
            self.assertIs(evidence["simplify_short_intent"], True)
            self.assertNotIn("keep_opening_position", evidence)
            raw = self.film / evidence["raw"]["path"]
            self.assertIs(automation.read_strict_json(raw)["inputs"]["simplify_short_intent"], True)
            expected = copy.deepcopy(self.original)
            expected["shots"][1].update(SHORT_INTENT_RESPONSE, placement_repair=evidence)
            self.assertEqual(plan, expected)
            prompt = model.call_args.args[1]
            self.assertIn("0.767s", prompt)
            self.assertIn("Keep the same opening setup, shot size, setting and dialogue", prompt)
            for issue in SHORT_INTENT_ISSUES:
                self.assertIn(issue, prompt)

            for edits in ({"simplify_short_intent": False}, {"keep_opening_position": True}):
                with self.subTest(edits=edits):
                    tampered = copy.deepcopy(plan)
                    tampered["shots"][1]["placement_repair"].update(edits)
                    with self.assertRaisesRegex(ValueError, "stale placement repair evidence"):
                        automation.validate_beat_jobs(self.film, tampered)

            # Simulate a restart after the raw review was saved and before the plan update.
            vlm_review.write_json(self.plan_path, self.original)
            self.state["stages"]["5_h3"]["status"] = "fail"
            self.failure["attempts"] = []
            doc = automation.read_strict_json(raw)
            del doc["inputs"]["simplify_short_intent"]
            vlm_review.write_json(raw, doc)
            self.assertFalse(self.repair())
            doc["inputs"]["simplify_short_intent"] = True
            vlm_review.write_json(raw, doc)
            self.assertTrue(self.repair())
            self.assertEqual(self.read_plan(), expected)
            automation.validate_beat_jobs(self.film, self.read_plan())
            model.assert_called_once()

    def test_short_intent_repair_requires_two_distinct_tasks_with_observability_failures(self):
        self.make_short_intent()
        first, second = self.attempts
        with patch.object(automation, "invoke_vlm") as model:
            for attempts in ([first], [first, {**second, "task_id": first["task_id"]}],
                             [first, {**second, "issues": ["The expected action is missing."]}],
                             [first, {**second, "failure_categories": ["beat_intent", "beat_action"]}]):
                with self.subTest(attempts=attempts):
                    self.failure["attempts"] = attempts
                    self.assertFalse(self.repair())
                    self.assertEqual(automation._short_intent_repair_issues(attempts), [])
            self.make_short_intent(duration=2)
            self.assertFalse(self.repair())
            model.assert_not_called()
        self.assertEqual(self.read_plan(), self.original)

    def test_short_intent_job_rejects_non_english_directions_cuts_and_invalid_reasons(self):
        for edits in ({"job": "把包转正。"}, {"job": "Turn the bag. Cut to a close-up."},
                      {"job": "Turn the bag <now>."}, {"adaptation_reason": "Too short."},
                      {"adaptation_reason": "很好看。"}, {"adaptation_reason": ""}):
            with self.subTest(edits=edits):
                with self.assertRaises(ValueError):
                    automation._placement_job({**SHORT_INTENT_RESPONSE, **edits}, simplify_short_intent=True)

    def test_short_intent_repair_rejects_unchanged_job(self):
        self.make_short_intent()
        response = {**SHORT_INTENT_RESPONSE, "job": self.original["shots"][1]["job"]}
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")):
            with self.assertRaisesRegex(ValueError, "must change the job"):
                self.repair()
        self.assertEqual(self.read_plan(), self.original)

    def run_s21_autorun(self, response):
        real_validate = pipeline._validate_stage

        def validate(film, stage, **kwargs):
            return real_validate(film, stage, **kwargs) if stage == "3_beat_plan" else []

        def redraw(film, **_kwargs):
            row = self.read_plan()["shots"][1]
            self.assertEqual(row["job"], response["job"])
            self.assertEqual(row["adaptation_reason"], response["adaptation_reason"])
            self.assertEqual(pipeline.load(film)["stages"]["5_h3"]["status"], "pending")
            return {"total_attempts": {"S01": 0, "S21": 1}}

        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(pipeline, "_validate_stage", side_effect=validate), \
                patch.object(automation, "make_stills", side_effect=redraw) as stills, \
                patch.object(automation, "lint_film_prompts", return_value={"ok": True}), \
                patch.object(automation, "generate", side_effect=[self.failure, {"ok": True, "complete": True}]) as h3, \
                patch.object(automation, "generation_attempt_counts", return_value={}), \
                patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")) as model:
            self.assertEqual(real_validate(self.film, "3_beat_plan", record=True,
                                           state=self.state["stages"]["3_beat_plan"]), [])
            pipeline.save(self.film, self.state)
            result = automation.autorun(self.film, resume_after=4)
        return result, stills, h3, model

    def test_autorun_keeps_s21_pouch_in_its_opening_position(self):
        self.make_s21()
        task = self.film / "tasks/S21.task.json"
        vlm_review.write_json(task, {"task_id": "h3-3", "acceptance": "FAIL", "state": "DOWNLOADED"})
        video = self.film / "shots/S21.mp4"
        video.parent.mkdir()
        video.write_bytes(b"failed S21 take")

        result, stills, h3, model = self.run_s21_autorun(S21_REPAIRED)

        self.assertEqual(result["verdict"], "PASS", result)
        model.assert_called_once()
        prompt = model.call_args.args[1]
        instructions = prompt.split("\n", 1)[0]
        self.assertIn("Repair only this shot", instructions)
        self.assertIn("Keep the same opening setup, shot size, setting and dialogue", instructions)
        self.assertIn("keep it in its opening position", instructions)
        self.assertIn("Drop any cut or unshown later item from the original job, and keep each shown object "
                      "in its opening position throughout the shot.", instructions)
        self.assertNotIn("two distinct objects", instructions)
        self.assertNotIn(self.original["shots"][0]["job"], prompt)
        for issue in S21_ISSUES:
            self.assertIn(issue, prompt)
        stills.assert_called_once()
        self.assertEqual(h3.call_count, 2)
        plan = self.read_plan()
        evidence = plan["shots"][1]["placement_repair"]
        expected = copy.deepcopy(self.original)
        expected["shots"][1].update(S21_REPAIRED, placement_repair=evidence)
        self.assertEqual(plan, expected)
        still_rule = vlm_review.still_substitution_prompt(plan["shots"][1])
        self.assertIn("Judge beat_intent and beat_action against the repaired job", still_rule)
        self.assertNotIn("The placement may occur", still_rule)
        self.assertEqual(automation.read_strict_json(self.film / "tasks/S01.task.json"), {"acceptance": "PASS"})
        self.assertFalse(task.exists())
        self.assertFalse(video.exists())
        archive = h3_submit.load_candidates(self.film)["shots"]["S21"]["items"][0]
        self.assertEqual((self.film / archive["video"]).read_bytes(), b"failed S21 take")
        self.assertEqual(automation.read_strict_json(self.film / archive["task"])["acceptance"], "FAIL")

    def test_s21_repaired_job_remains_subject_to_both_visual_review_checks(self):
        self.make_s21()
        self.save_repair_receipt("valid", S21_REPAIRED)
        with patch.object(beats, "film_plan_base", return_value=self.base):
            self.assertTrue(self.repair())
        row = self.read_plan()["shots"][1]
        video = self.film / "new-take.mp4"
        video.write_bytes(b"new S21 take")
        bad_review = {**self.review_response(), "beat_intent_shown": False, "action_category_present": False}
        with patch.object(shot_review, "ffprobe_duration", return_value=0.4), \
                patch.object(shot_review, "_beat_refs", return_value=([], {})), \
                patch.object(shot_review, "extract_review_frame"), \
                patch.object(shot_review, "build_review_sheet", side_effect=self.review_sheet), \
                patch.object(shot_review, "invoke_vlm", return_value=(bad_review, "codex:test")) as model:
            reviewed = shot_review._review_beat(self.film, row, video, "codex", record=False)
        self.assertEqual(reviewed["status"], "FAIL")
        self.assertTrue({"beat_intent", "beat_action"}.issubset(reviewed["failure_categories"]))
        prompt = model.call_args.args[1]
        self.assertIn(S21_REPAIRED["job"], prompt)
        self.assertIn("Judge beat_intent and beat_action against the repaired job", prompt)
        self.assertNotIn(S21_JOB, prompt)

    def test_autorun_rejects_a_short_placement_repair_that_still_inserts_the_pouch(self):
        self.make_s21()
        before = self.plan_path.read_bytes()
        response = {**S21_REPAIRED, "job": S21_REPAIRED["job"] + " Then slide the pouch into the bag."}

        result, stills, h3, model = self.run_s21_autorun(response)

        self.assertEqual(result["verdict"], "FAIL", result)
        self.assertEqual(result["failure_stage"], "5_h3")
        self.assertIn("opening position", result["repair_error"])
        self.assertEqual(self.plan_path.read_bytes(), before)
        self.assertFalse((self.film / "prompts/S21.txt").exists())
        model.assert_called_once()
        stills.assert_not_called()
        h3.assert_called_once()

    def test_short_placement_requires_two_distinct_tasks_with_matching_review_evidence(self):
        self.make_s21()
        review_without_evidence = {**self.attempts[1], "issues": ["The expected action is missing."]}
        wrong_category = {**self.attempts[1], "failure_categories": ["product_identity"]}
        duplicate_task = {**self.attempts[1], "task_id": self.attempts[0]["task_id"]}
        with patch.object(automation, "invoke_vlm") as model:
            for attempts in (self.attempts[:1], [self.attempts[0], duplicate_task],
                             [self.attempts[0], review_without_evidence], [self.attempts[0], wrong_category]):
                with self.subTest(attempts=attempts):
                    self.failure["attempts"] = attempts
                    self.assertFalse(self.repair())
            self.make_s21(duration=2)
            self.assertFalse(self.repair())
            model.assert_not_called()
        self.assertEqual(self.read_plan(), self.original)

    def test_s28_reviews_report_unfinished_placement_in_all_four_attempts(self):
        categories = ("beat_intent", "beat_intent", "beat_action", "beat_intent")
        attempts = [{"task_id": f"h3-{n}", "failure_categories": [category], "issues": [issue]}
                    for n, (issue, category) in enumerate(zip(S28_ISSUES, categories))]

        self.assertEqual(automation._placement_repair_issues(attempts), (list(S28_ISSUES), True))

    def test_unfinished_placement_matches_final_frame_and_missing_second_item_wording(self):
        for issue in ("The brush is above the bag opening by the final sampled frame.",
                      "The final hand motion does not visibly load a second kind of item."):
            with self.subTest(issue=issue):
                self.assertRegex(issue, automation.UNFINISHED_PLACEMENT)

    def test_generic_missing_action_reviews_do_not_trigger_placement_repair(self):
        issue = "The expected action is missing."
        attempts = [{"task_id": f"h3-{n}", "failure_categories": ["beat_action"], "issues": [issue]}
                    for n in range(2)]

        self.assertNotRegex(issue, automation.UNFINISHED_PLACEMENT)
        self.assertEqual(automation._placement_repair_issues(attempts), ([], False))

    def test_short_placement_rejects_a_below_rim_result_even_in_a_saved_receipt(self):
        self.make_s21()
        response = {**S21_REPAIRED, "job": S21_REPAIRED["job"] + " The pouch ends up below the front rim."}
        self.save_repair_receipt("invalid", response)
        with patch.object(automation, "invoke_vlm") as model:
            self.assertFalse(self.repair())
            model.assert_not_called()
        self.assertEqual(self.read_plan(), self.original)

    def test_short_placement_replays_a_valid_receipt_with_mixed_review_categories(self):
        self.make_s21()
        self.attempts[:] = [
            {**self.attempts[0], "issues": ["In the last frame the presenter is still holding the dark pouch."]},
            {**self.attempts[1], "failure_categories": ["beat_action"],
             "issues": ["The clip ends before the dark pouch comes to rest beside the fabric."]},
        ]
        self.save_repair_receipt("valid", S21_REPAIRED)
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm") as model:
            self.assertTrue(self.repair())
            automation.validate_beat_jobs(self.film, self.read_plan())
            model.assert_not_called()

    def test_autorun_replays_s21_saved_above_rim_job_without_asking_again(self):
        self.make_s21()
        evidence = self.save_repair_receipt("acdfc6b683e6", S21_SAVED_RESPONSE)

        result, stills, h3, model = self.run_s21_autorun(S21_SAVED_RESPONSE)

        self.assertEqual(result["verdict"], "PASS", result)
        model.assert_not_called()
        stills.assert_called_once()
        self.assertEqual(h3.call_count, 2)
        self.assertEqual(self.read_plan()["shots"][1]["placement_repair"],
                         {**evidence, "keep_opening_position": True})
        self.assertEqual(pipeline.load(self.film)["placement_repair_attempted"], ["S21"])

    def test_autorun_rejects_s21_saved_job_for_a_different_exhausted_prompt(self):
        self.make_s21()
        self.save_repair_receipt("stale", S21_SAVED_RESPONSE, prompt_sha256="b" * 64)

        result, stills, h3, model = self.run_s21_autorun(S21_SAVED_RESPONSE)

        self.assertEqual(result["verdict"], "FAIL", result)
        self.assertEqual(result["failure_stage"], "5_h3")
        self.assertEqual(self.read_plan(), self.original)
        self.assertFalse((self.film / "prompts/S21.txt").exists())
        model.assert_not_called()
        stills.assert_not_called()
        h3.assert_called_once()

    def test_short_placement_accepts_holding_or_staying_above_the_opening(self):
        for job in (S21_SAVED_RESPONSE["job"], "The pouch is held over the bag opening.",
                    "The pouch remains above the front rim.",
                    "The pouch is above the rim for the entire shot.",
                    "Throughout the shot, the pouch is above the bag opening."):
            with self.subTest(job=job):
                response = {**S21_SAVED_RESPONSE, "job": job}
                self.assertEqual(automation._placement_job(response, keep_opening_position=True), response)

    def test_short_placement_accepts_s27_job_with_bottle_caps_visible_inside(self):
        self.assertEqual(automation._placement_job(S27_RESPONSE, "包口。", keep_opening_position=True), S27_RESPONSE)

    def test_short_placement_accepts_s28_job_above_the_open_backpack(self):
        response = {
            "job": "Close-up at the light wood table in the naturally window-lit light-gray studio. "
                   "The presenter says “还想看哪儿？” while holding the soft black bundle in the upper-left "
                   "foreground, directly above the open pink checked backpack, with its lower edge at the rim. "
                   "She keeps the bundle at that same height and angle throughout the shot, with her other hand "
                   "holding the bag mouth open. The backpack stays upright in the same spot on the table.",
            "adaptation_reason": "镜头太短，来不及放入布包，因此全程保持开场时的高度和角度。",
        }
        self.assertEqual(automation._placement_job(response, "还想看哪儿？", keep_opening_position=True), response)

    def test_short_placement_accepts_keeping_the_same_height_or_pose(self):
        for job in ("She keeps the bundle at that same height and angle throughout the shot.",
                    "The bundle stays in that same pose throughout the shot."):
            with self.subTest(job=job):
                response = {**S21_SAVED_RESPONSE, "job": job}
                self.assertEqual(automation._placement_job(response, keep_opening_position=True), response)

    def test_short_placement_accepts_holding_the_object_above_an_open_container(self):
        for job in ("The pouch is held over the open box.",
                    "The bundle remains directly above the open small pink checked travel storage backpack."):
            with self.subTest(job=job):
                response = {**S21_SAVED_RESPONSE, "job": job}
                self.assertEqual(automation._placement_job(response, keep_opening_position=True), response)

    def test_short_placement_accepts_stationary_descriptions_near_inside(self):
        for detail in (
            "The lower of the two bottle caps sits inside the bag.",
            "The bag fills the frame's lower half, with both bottle caps inside.",
            "The umbrella stays in place above the rim, with both bottle caps visible inside.",
            "The umbrella stays in place above the rim, with both bottle caps inside.",
            "She moves her free hand along the rim, with both bottle caps visible inside.",
        ):
            with self.subTest(detail=detail):
                response = {**S27_RESPONSE, "job": f"The umbrella stays in its opening position. {detail}"}
                self.assertEqual(automation._placement_job(response, keep_opening_position=True), response)

    def test_short_placement_above_the_opening_still_rejects_insertion_or_below_rim(self):
        for ending in ("The pouch slips into the compartment.", "It ends up below the rim.",
                       "It enters the compartment.", "It rests beneath the rim.", "It comes to rest inside.",
                       "The pouch slides in.", "The pouch slips through the opening.",
                       "Place the pouch in the opening.", "It rests below the backpack’s front rim."):
            with self.subTest(ending=ending), self.assertRaisesRegex(ValueError, "opening position"):
                response = {**S21_SAVED_RESPONSE, "job": f"{S21_SAVED_RESPONSE['job']} {ending}"}
                automation._placement_job(response, keep_opening_position=True)

    def test_short_placement_rejects_completion_with_bottle_caps_visible_inside(self):
        for action in (
            "She lowers the umbrella inside",
            "It slides into the opening",
            "She places it inside the pocket",
            "She tucks it below the rim",
            "It is fully inside",
            "She inserts the umbrella",
            "It enters the bag",
        ):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "without inserting it"):
                response = {**S27_RESPONSE, "job": "The umbrella starts in its opening position. "
                            f"{action}, with both bottle caps visible inside."}
                automation._placement_job(response, keep_opening_position=True)

    def test_short_placement_requires_a_job_that_keeps_the_object_in_position(self):
        with self.assertRaisesRegex(ValueError, "plain English job"):
            automation._placement_job({**S21_SAVED_RESPONSE, "job": ""}, keep_opening_position=True)
        for job in ("Show the open backpack on the table.", "The pouch is above the rim.",
                    "The presenter holds the backpack. The pouch is above the rim.",
                    "The pouch is above the open pink checked backpack.",
                    "The presenter holds the backpack. The pouch is above the open pink checked backpack.",
                    "The pouch remains above the closed backpack."):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "opening position"):
                automation._placement_job({**S21_SAVED_RESPONSE, "job": job}, keep_opening_position=True)

    def test_short_placement_above_the_opening_requires_a_chinese_duration_reason(self):
        response = {**S21_SAVED_RESPONSE, "adaptation_reason": "深色布袋由出镜者握住。"}
        with self.assertRaisesRegex(ValueError, "shot is too short"):
            automation._placement_job(response, keep_opening_position=True)

    def test_short_placement_validation_allows_fabric_already_inside_but_rejects_entry(self):
        response = {**S21_REPAIRED, "job": "In close-up at the wooden table, for the rest of the shot the dark "
                    "pouch stays where it starts beside the open bag, with pale fabric inside the bag."}
        self.assertEqual(automation._placement_job(response, keep_opening_position=True), response)
        for ending in ("The dark pouch enters the main compartment.", "The dark pouch rests beneath the front rim.",
                       "Guide the dark pouch into the bag."):
            with self.subTest(ending=ending), self.assertRaisesRegex(ValueError, "opening position"):
                automation._placement_job({**response, "job": f"{response['job']} {ending}"},
                                          keep_opening_position=True)

    def test_exhausted_tasks_are_reported_and_old_takes_are_skipped_after_s21_repair(self):
        self.make_s21()
        row = self.original["shots"][1]
        video = self.film / "shots/S21.mp4"
        video.parent.mkdir()
        still = self.film / "first-frames/h3/S21-first.jpg"
        still.parent.mkdir(parents=True)
        still.write_bytes(b"opening frame")
        with patch.object(h3_submit, "voice_requirements", return_value=(None, None, None)), \
                patch.object(h3_submit, "pipeline_require"), \
                patch.object(h3_submit, "_run", side_effect=AssertionError("unexpected H3 submission")):
            version, _, meta = h3_submit._submission_inputs(self.film, row, [], "codex")
            self.assertEqual(version, 8)
            for n, attempt in enumerate(self.attempts):
                video.write_bytes(f"failed take {n}".encode())
                vlm_review.write_json(self.film / "tasks/S21.task.json", {
                    **meta, "task_id": attempt["task_id"], "seed": attempt["seed"], "state": "DOWNLOADED",
                    "acceptance": "FAIL", "failure_categories": attempt["failure_categories"],
                    "generation": {"base_seed": 83, "attempt": n},
                })
                h3_submit.archive_current_shot(self.film, "S21", issues=attempt["issues"], clear_active=True)
            failures = [h3_submit.AttemptFailed(issue, "beat_intent") for issue in reversed(S21_ISSUES)]
            with patch.object(h3_submit, "_check_downloaded_shot", side_effect=failures):
                self.failure = h3_submit.generate(self.film, shots=["S21"], provider="codex")
            self.assertFalse(self.failure["ok"])
            self.assertEqual([attempt["task_id"] for attempt in self.failure["attempts"]],
                             [attempt["task_id"] for attempt in self.attempts])
            self.assertEqual(self.failure["prompt_sha256"], meta["prompt_sha256"])

            result, _, _, _ = self.run_s21_autorun(S21_REPAIRED)
            self.assertEqual(result["verdict"], "PASS", result)
            still.write_bytes(b"redrawn opening frame")
            repaired = self.read_plan()["shots"][1]
            with patch.object(h3_submit, "_check_downloaded_shot") as review:
                rechecked = h3_submit._recheck_shot(self.film, repaired, "codex")
            review.assert_not_called()
            self.assertIsNone(rechecked["candidate_id"])
            self.assertFalse(video.exists())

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
        plan = self.read_plan()
        del plan["beat_plan_evidence"]
        vlm_review.write_json(self.plan_path, plan)
        with patch.object(beats, "film_plan_base", return_value=self.base), \
                patch.object(automation, "invoke_vlm", return_value=({"shots": jobs}, "codex:test")) as model:
            automation._script_beat_plan(self.film, "codex")
        prompt = model.call_args.args[1]
        self.assertIn("under 2 seconds", prompt)
        self.assertIn("one continuous placement with no cut", prompt)
        self.assertIn("Omit any second placement", prompt)

    def test_script_planning_repairs_only_missing_or_invalid_jobs(self):
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        vlm_review.write_json(self.film / "qa/source.json", {"path": source.name, "duration": 4})
        original = self.read_plan()
        del original["beat_plan_evidence"]
        jobs = [{key: row[key] for key in ("id", "job", "adaptation_reason")} for row in original["shots"]]
        repaired = {"job": self.response["job"], "product_conflict_note": "", "source_internal_cut": False,
                    "source_internal_cut_times": []}
        for response in ({"shots": [jobs[0], {**jobs[1], "job": "<d>"}]}, {"shots": jobs[:1]}):
            with self.subTest(response=response):
                vlm_review.write_json(self.plan_path, original)
                with patch.object(beats, "film_plan_base", return_value=self.base), \
                        patch.object(automation, "invoke_vlm", side_effect=[
                            (response, "codex:test"), (repaired, "codex:test")]) as model:
                    evidence = automation._script_beat_plan(self.film, "codex")
                    self.assertEqual(automation._script_beat_plan(self.film, "codex"), evidence)
                    automation.validate_beat_jobs(self.film, self.read_plan())
                self.assertEqual([call.kwargs["kind"] for call in model.call_args_list], ["beat-jobs", "beat-plan"])
                self.assertIn("Change only the named shot S08", model.call_args.args[1])
                self.assertEqual(self.read_plan()["shots"][0], original["shots"][0])
                self.assertEqual(self.read_plan()["shots"][1]["job"], repaired["job"])

    def test_script_planning_resumes_partial_jobs_from_disk(self):
        source = self.film / "source.mp4"
        source.write_bytes(b"source")
        vlm_review.write_json(self.film / "qa/source.json", {"path": source.name, "duration": 4})
        plan = self.read_plan()
        original = plan["shots"][0]
        job = {key: original[key] for key in ("id", "job", "adaptation_reason")}
        del plan["beat_plan_evidence"]
        vlm_review.write_json(self.plan_path, plan)
        repaired = {"job": self.response["job"], "product_conflict_note": "",
                    "source_internal_cut": False, "source_internal_cut_times": []}
        with patch.object(beats, "film_plan_base", return_value=self.base):
            with patch.object(automation, "invoke_vlm", side_effect=[
                ({"shots": [job]}, "codex:test"), ValueError("repair interrupted"),
            ]):
                with self.assertRaisesRegex(automation.StageFailure, "repair interrupted"):
                    automation._script_beat_plan(self.film, "codex")
            with patch.object(automation, "invoke_vlm", return_value=(repaired, "codex:test")) as model:
                automation._script_beat_plan(self.film, "codex")
                model.assert_called_once()
                self.assertEqual(model.call_args.kwargs["kind"], "beat-plan")
            self.assertEqual(self.read_plan()["shots"][0], original)
            automation.validate_beat_jobs(self.film, self.read_plan())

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
