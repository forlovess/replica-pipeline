"""Autorun preflight, shot ledger, failure routing, and card-aware cut merges."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import automation, h3_submit, pipeline
from replica_pipeline.script_lint import lint_prompt
from replica_pipeline.vlm_review import write_json


def _failure(shot, category="tool_error"):
    return {
        "ok": False, "shot": shot, "shot_stopped": True,
        "attempts": [{"issues": [f"{shot} stopped"], "failure_categories": [category], "shot_stopped": True}],
    }


class AutorunControlTests(unittest.TestCase):
    def test_missing_presenter_fails_preflight_with_exit_code_2(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": True})
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"):
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.preflight_check(film, script=True)
            self.assertEqual(caught.exception.categories, ["missing_presenter"])
            self.assertEqual(caught.exception.evidence["stage"], "preflight")

            args = argparse.Namespace(
                cmd="autorun", film=str(film), source=None, product_kit=None, provider="codex",
                seed=83, assemble=False, closeness="other", through_stage=1, allow_action_swap=False,
            )
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch("builtins.print"):
                code = pipeline.cmd_automation(args)
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            self.assertEqual(code, 2)
            self.assertEqual(report["verdict"], "FAIL")
            self.assertEqual(report["stage"], "preflight")
            self.assertEqual(report["stop_reason"], "missing presenter traits and place")
            self.assertFalse((film / "qa/PRESENTER-PLACE.json").exists())

    def test_person_lock_missing_presenter_place_fails_preflight_with_exit_code_2(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": True})
            canon = film / "first-frames/h3/S01-first.jpg"
            canon.parent.mkdir(parents=True, exist_ok=True)
            canon.write_bytes(b"canon")
            write_json(film / "qa/PERSON-LOCK.json", {
                "traits": {"gender": "女", "apparent_age": "青年", "hair": "黑短发", "outfit": "素色上衣"},
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
            })
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"):
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.preflight_check(film, script=True)
            self.assertEqual(caught.exception.categories, ["missing_presenter"])
            self.assertEqual(caught.exception.evidence["stage"], "preflight")
            self.assertIn("presenter-place.md", caught.exception.evidence["stop_reason"])

            args = argparse.Namespace(
                cmd="autorun", film=str(film), source=None, product_kit=None, provider="codex",
                seed=83, assemble=False, closeness="other", through_stage=1, allow_action_swap=False,
            )
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch("builtins.print"):
                code = pipeline.cmd_automation(args)
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            self.assertEqual(code, 2)
            self.assertEqual(report["verdict"], "FAIL")
            self.assertEqual(report["stage"], "preflight")
            self.assertIn("presenter-place.md", report["stop_reason"])

    def test_person_lock_missing_canon_still_fails_preflight_with_exit_code_2(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": True})
            place = film / "qa/presenter-place.md"
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_text("presenter place\n", encoding="utf-8")
            write_json(film / "qa/PERSON-LOCK.json", {
                "traits": {"gender": "女", "apparent_age": "青年", "hair": "黑短发", "outfit": "素色上衣"},
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
            })
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"):
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.preflight_check(film, script=True)
            self.assertEqual(caught.exception.categories, ["missing_presenter"])
            self.assertEqual(caught.exception.evidence["stage"], "preflight")
            self.assertIn("first-frames/h3/S01-first.jpg", caught.exception.evidence["stop_reason"])

            args = argparse.Namespace(
                cmd="autorun", film=str(film), source=None, product_kit=None, provider="codex",
                seed=83, assemble=False, closeness="other", through_stage=1, allow_action_swap=False,
            )
            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch("builtins.print"):
                code = pipeline.cmd_automation(args)
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            self.assertEqual(code, 2)
            self.assertEqual(report["verdict"], "FAIL")
            self.assertEqual(report["stage"], "preflight")
            self.assertIn("first-frames/h3/S01-first.jpg", report["stop_reason"])

    def test_seed_and_frame_changes_do_not_reset_attempt_or_rollback_quota(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            items = [
                {"task_id": f"task-{index}", "seed": 83 + index * 1000, "frame_sha256": f"frame-{index}",
                 "h3_size": {"width": 480 + index * 32, "height": 864}, "issues": ["crop"]}
                for index in range(h3_submit.MAX_ATTEMPTS)
            ]
            write_json(film / automation.REPORT_NAME, {"shots": {"S01": {
                "status": "running", "stage": "h3_video", "still_attempts": 0, "still_rollback_used": False,
                "video_attempts": h3_submit.MAX_ATTEMPTS, "video_rollback_used": False, "used_rollbacks": [],
                "last_failure_category": "", "stop_reason": "",
            }}})
            self.assertEqual(h3_submit.video_attempts_used(film, "S01", items), h3_submit.MAX_ATTEMPTS)
            self.assertEqual(h3_submit.video_attempt_cap(film, "S01"), h3_submit.MAX_ATTEMPTS)
            self.assertGreaterEqual(h3_submit.video_attempts_used(film, "S01", items),
                                    h3_submit.video_attempt_cap(film, "S01"))

            state = automation.read_strict_json(film / automation.REPORT_NAME)["shots"]["S01"]
            rollback = automation.route_shot_failure(state, "visual", categories=["identity"])
            self.assertEqual(rollback["action"], "rollback")
            self.assertEqual(rollback["rollback"], "still_redraw")
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            automation.note_shot_rollback(report, "S01", "still_redraw", video=True)
            report["shots"]["S01"]["video_attempts"] = h3_submit.MAX_ATTEMPTS
            write_json(film / automation.REPORT_NAME, report)

            self.assertEqual(h3_submit.video_attempt_cap(film, "S01"), h3_submit.VIDEO_HARD_CAP)
            self.assertLess(h3_submit.video_attempts_used(film, "S01", items), h3_submit.video_attempt_cap(film, "S01"))
            items.append({"task_id": "verify", "seed": 99999, "frame_sha256": "other-frame",
                          "h3_size": {"width": 320, "height": 576}, "issues": ["still bad"]})
            report["shots"]["S01"]["video_attempts"] = h3_submit.VIDEO_HARD_CAP
            write_json(film / automation.REPORT_NAME, report)
            stopped = automation.route_shot_failure(report["shots"]["S01"], "visual", categories=["identity"])
            self.assertEqual(stopped["action"], "stop")
            self.assertGreaterEqual(h3_submit.video_attempts_used(film, "S01", items),
                                    h3_submit.video_attempt_cap(film, "S01"))

    def test_speech_ladder_prompt_versions_still_honor_shot_video_hard_cap(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            # Two speech-ladder prompt versions × 4 would be 8 without a shot-level hard cap.
            items = []
            for version, digest in ((8, "a" * 64), (9, "b" * 64)):
                for attempt in range(h3_submit.MAX_ATTEMPTS):
                    items.append({
                        "task_id": f"v{version}-a{attempt}", "seed": 83 + attempt * 1000,
                        "prompt_sha256": digest, "h3_size": {"width": 480, "height": 864},
                        "issues": ["ASR meaning failed: excessive speech edit distance"],
                        "failure_categories": ["asr_meaning"],
                        "generation": {"base_seed": 83, "attempt": attempt},
                    })
            write_json(film / automation.REPORT_NAME, {"shots": {"S01": {
                **automation.blank_shot_state(), "stage": "h3_video",
                "video_attempts": len(items[:h3_submit.MAX_ATTEMPTS]),
            }}})
            capped = items[:h3_submit.MAX_ATTEMPTS]
            self.assertEqual(h3_submit.video_attempts_used(film, "S01", capped), h3_submit.MAX_ATTEMPTS)
            self.assertEqual(h3_submit.video_attempt_cap(film, "S01"), h3_submit.MAX_ATTEMPTS)
            self.assertGreaterEqual(h3_submit.video_attempts_used(film, "S01", capped),
                                    h3_submit.video_attempt_cap(film, "S01"))
            # Even if more version-hopping candidates appear, used count must not unlock beyond hard cap
            # until the single vo_words rollback raises the ceiling to VIDEO_HARD_CAP.
            self.assertEqual(h3_submit.video_attempts_used(film, "S01", items), len(items))
            self.assertGreater(h3_submit.video_attempts_used(film, "S01", items), h3_submit.VIDEO_HARD_CAP)
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            decision = automation.route_shot_failure(
                report["shots"]["S01"], "speech_asr", closeness="other", categories=["asr_meaning"])
            self.assertEqual(decision["rollback"], "vo_words")
            automation.note_shot_rollback(report, "S01", "vo_words", video=True)
            report["shots"]["S01"]["video_attempts"] = h3_submit.MAX_ATTEMPTS
            write_json(film / automation.REPORT_NAME, report)
            self.assertEqual(report["shots"]["S01"]["used_rollbacks"], ["vo_words"])
            self.assertEqual(h3_submit.video_attempt_cap(film, "S01"), h3_submit.VIDEO_HARD_CAP)
            report["shots"]["S01"]["video_attempts"] = h3_submit.VIDEO_HARD_CAP
            write_json(film / automation.REPORT_NAME, report)
            stopped = automation.route_shot_failure(
                report["shots"]["S01"], "speech_asr", closeness="other", categories=["asr_meaning"])
            self.assertEqual(stopped["action"], "stop")
            self.assertIn(stopped["reason"], {
                "speech rollback already used", "video hard cap reached",
            })

    def test_other_asr_exhaustion_triggers_one_vo_words_rollback(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["closeness"] = "other"
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            state["stages"]["5_h3"]["status"] = "fail"
            pipeline.save(film, state)
            spoken = "看这款粉格双肩包，日常出门用，打开有分区。"
            write_json(film / automation.PLAN_NAME, {"shots": [
                {"id": "S01", "sec": 4, "spoken": spoken, "silent": False, "job": "Show the bag."},
            ]})
            write_json(film / automation.REPORT_NAME, {"shots": {"S01": {
                **automation.blank_shot_state(), "stage": "h3_video",
                "video_attempts": h3_submit.MAX_ATTEMPTS,
            }}})
            write_json(film / h3_submit.FAILURES_NAME, {"shots": {"S01": [
                {"issues": [f"S01: ASR meaning failed: {h3_submit.ADDED_SPEECH_CUE}: 案 實 上 勝"],
                 "failure_categories": ["asr_meaning"], "task_id": f"t{index}"}
                for index in range(h3_submit.MAX_ATTEMPTS)
            ]}})
            # Passing VO draft so partial vo_words repair can protect other rows.
            write_json(film / "qa/vo-density.json", {
                "provider": "codex:test",
                "raw": {"path": "qa/vlm-raw/vo-pass.json", "sha256": "a" * 64},
            })
            (film / "qa/vlm-raw").mkdir(parents=True)
            write_json(film / "qa/vlm-raw/vo-pass.json", {"response": {"shots": [
                {"id": "S01", "spoken": spoken, "hook": "", "hook_reason": "", "role": "HOST",
                 "clause_mapping": [{"source_clause": spoken, "remake_clause": spoken,
                                     "status": "kept", "reason": ""}]},
            ], "facts_exhausted": False, "density_reason": ""}})

            report = automation.read_strict_json(film / automation.REPORT_NAME)
            decision = automation.route_shot_failure(
                report["shots"]["S01"], "speech_asr", closeness="other", categories=["asr_meaning"])
            self.assertEqual(decision["action"], "rollback")
            self.assertEqual(decision["rollback"], "vo_words")
            seed = automation._prepare_vo_words_rollback(film, state, 83, "S01")
            self.assertNotEqual(seed, 83)
            self.assertIn("vo_pronunciation_repair", state)
            self.assertEqual(state["vo_pronunciation_repair"]["feedback"][0]["id"], "S01")
            automation.note_shot_rollback(report, "S01", "vo_words", video=True)
            write_json(film / automation.REPORT_NAME, report)
            self.assertEqual(report["shots"]["S01"]["used_rollbacks"], ["vo_words"])
            self.assertTrue(report["shots"]["S01"]["video_rollback_used"])
            self.assertEqual(h3_submit.video_attempt_cap(film, "S01"), h3_submit.VIDEO_HARD_CAP)

            again = automation.route_shot_failure(
                report["shots"]["S01"], "speech_asr", closeness="other", categories=["asr_meaning"])
            self.assertEqual(again["action"], "stop")
            self.assertEqual(again["reason"], "speech rollback already used")
            own = automation.route_shot_failure(
                {**report["shots"]["S01"], "used_rollbacks": [], "video_rollback_used": False},
                "speech_asr", closeness="own", categories=["asr_meaning"])
            self.assertEqual(own["action"], "stop")
            self.assertIsNone(own["rollback"])

    def test_failure_routes_do_not_cross_speech_and_picture_or_swap_actions_by_default(self):
        speech = automation.route_shot_failure(
            automation.blank_shot_state(), "speech_asr", closeness="other", categories=["asr_meaning"])
        own = automation.route_shot_failure(
            automation.blank_shot_state(), "speech_asr", closeness="own", categories=["asr_meaning"])
        visual = automation.route_shot_failure(
            automation.blank_shot_state(), "visual", categories=["identity"])
        swapped = automation.route_shot_failure(
            automation.blank_shot_state(), "visible_outcome", allow_action_swap=False)
        explicit = automation.route_shot_failure(
            automation.blank_shot_state(), "visible_outcome", allow_action_swap=True)
        self.assertEqual(speech["rollback"], "vo_words")
        self.assertNotEqual(speech["rollback"], "still_redraw")
        self.assertEqual(own["action"], "stop")
        self.assertIsNone(own["rollback"])
        self.assertEqual(visual["rollback"], "still_redraw")
        self.assertNotEqual(visual["rollback"], "vo_words")
        self.assertEqual(swapped["action"], "stop")
        self.assertEqual(explicit["rollback"], "visible_outcome")

    def test_default_autorun_does_not_swap_the_action(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["closeness"] = "other"
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01", "sec": 4, "job": "Turn the dial."}]})
            failure = {"ok": False, "shot": "S01", "subclip_chain": True, "attempts": [{
                "part": 1, "failure_categories": ["subclip_visual"], "issues": ["job_achieved"],
            }]}
            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", return_value=failure), \
                    patch.object(automation, "_opening_size_findings", return_value=[]), \
                    patch.object(automation, "_prepare_subclip_parent_repair", return_value=False), \
                    patch.object(automation, "_prepare_subclip_visual_repair", return_value=False), \
                    patch.object(automation, "_prepare_subclip_handoff_repair", return_value=False), \
                    patch.object(automation, "_prepare_subclip_part1_i2v_fallback", return_value=False), \
                    patch.object(automation, "_prepare_subclip_still_redraw", return_value=False), \
                    patch.object(automation, "_prepare_vo_repair", return_value=83), \
                    patch.object(automation, "_prepare_visible_outcome_repair", return_value=True) as swap, \
                    patch.object(automation.subclip_plan, "shot_binding", side_effect=ValueError("stop")):
                result = automation.autorun(film, resume_after=4, provider="codex")
            self.assertEqual(result["verdict"], "FAIL")
            swap.assert_not_called()

    def test_illegal_base_prompt_rollback_removes_forbidden_text(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["closeness"] = "other"
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)
            banned = "正品"
            illegal = "加字幕"
            write_json(film / "qa/BRIEF-RULES.json", {"banned_terms": [banned], "allowed_claims": ["包型"]})
            write_json(film / "qa/SIZE-LOCK.json", {})
            write_json(film / automation.PLAN_NAME, {"shots": [{
                "id": "S01", "sec": 4, "generation_mode": {"mode": "first_frame"},
                "job": f"Hold the {banned} bag steady and {illegal} across the frame.",
            }]})
            failure = {"ok": False, "shot": "S01", "shot_stopped": True, "attempts": [{
                "issues": [f"S01: forbidden claim/term matched: '{banned}'"],
                "failure_categories": ["prompt_lint"], "shot_stopped": True,
            }]}
            calls = []

            def generate(film, **_kwargs):
                calls.append(1)
                row = automation.read_strict_json(film / automation.PLAN_NAME)["shots"][0]
                if len(calls) == 1:
                    self.assertIn(banned, row["job"])
                    return failure
                prompt = h3_submit.shot_prompt(film, row, "first_frame", 1)
                self.assertNotIn(banned, row["job"])
                self.assertNotIn(illegal, row["job"])
                self.assertNotIn("Rewrite the action so the prompt stays legal", row["job"])
                self.assertNotIn(banned, prompt)
                self.assertNotIn(illegal, prompt)
                lint = lint_prompt(prompt, shot_id="S01", shot_sec=4, mode="first_frame", silent=True,
                                   rules={"banned_terms": [banned]}, expect_audio_tag=False)
                self.assertTrue(lint["ok"], lint["errors"])
                return {"ok": True, "complete": True}

            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", side_effect=generate), \
                    patch.object(automation, "invoke_vlm", side_effect=AssertionError("model rewrite was not required")):
                result = automation.autorun(film, resume_after=4, provider="codex")
            self.assertEqual(calls, [1, 1])
            self.assertEqual(result["verdict"], "PASS")
            saved = automation.read_strict_json(film / automation.PLAN_NAME)["shots"][0]
            self.assertTrue(saved["prompt_action_rollback"])
            self.assertNotIn(banned, saved["job"])
            self.assertNotIn(illegal, saved["job"])

    def test_failed_shot_does_not_stop_the_next_shot_or_assemble(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["closeness"] = "other"
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01"}, {"id": "S02"}]})
            calls = []

            def generate(*_args, **_kwargs):
                shot = "S01" if not calls else "S02"
                calls.append(shot)
                return _failure(shot)

            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", side_effect=generate), \
                    patch.object(automation.superres, "run_superres") as upscale, \
                    patch.dict("os.environ", {"SUPERRES_BASE_URL": "https://superres.example"}):
                result = automation.autorun(film, resume_after=4, assemble=True)
            self.assertEqual(calls, ["S01", "S02"])
            self.assertEqual(result["verdict"], "FAIL")
            upscale.assert_not_called()
            self.assertFalse((film / "qa/superres-allow.json").exists())
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            self.assertEqual(set(report["shots"]), {"S01", "S02"})
            for shot_id in ("S01", "S02"):
                record = report["shots"][shot_id]
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["last_failure_category"], "infra")
                self.assertEqual(record["used_rollbacks"], [])
                self.assertTrue(record["stop_reason"])
            args = argparse.Namespace(
                cmd="autorun", film=str(film), source=None, product_kit=None, provider="codex",
                seed=83, assemble=False, closeness="other", through_stage=5, allow_action_swap=False,
            )
            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", return_value=_failure("S01")), \
                    patch("builtins.print"):
                self.assertEqual(pipeline.cmd_automation(args), 2)

    def test_accept_marks_autorun_ledger_passed_immediately(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "tasks").mkdir()
            (film / "shots").mkdir()
            write_json(film / automation.REPORT_NAME, {"shots": {"S01": {
                "status": "running", "stage": "h3_video", "still_attempts": 0, "still_rollback_used": False,
                "video_attempts": 2, "video_rollback_used": False, "used_rollbacks": [],
                "last_failure_category": "visual", "stop_reason": "retrying",
            }}})
            write_json(film / "tasks/S01.task.json", {
                "state": "DOWNLOADED", "acceptance": "PASS", "sha256": "abc", "role": "HOST",
            })
            (film / "shots/S01.mp4").write_bytes(b"fake")
            automation.mark_shot_passed(film, "S01")
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            self.assertEqual(report["shots"]["S01"]["status"], "passed")
            self.assertEqual(report["shots"]["S01"]["video_status"], "passed")
            self.assertEqual(report["shots"]["S01"]["stage"], "h3_video")
            self.assertEqual(report["shots"]["S01"]["stop_reason"], "")
            self.assertEqual(report["shots"]["S01"]["last_failure_category"], "")
            self.assertEqual(report["shots"]["S01"]["video_attempts"], 2)

            # Failed ledger rows stay failed unless the take is actually accepted on disk.
            write_json(film / automation.REPORT_NAME, {"shots": {"S02": {
                **automation.blank_shot_state(), "status": "failed", "stop_reason": "cap",
            }}})
            automation.mark_shot_passed(film, "S02")
            self.assertEqual(
                automation.read_strict_json(film / automation.REPORT_NAME)["shots"]["S02"]["status"], "failed")

            write_json(film / "tasks/S02.task.json", {"acceptance": "PASS"})
            (film / "shots/S02.mp4").write_bytes(b"fake")
            automation.mark_shot_passed(film, "S02")
            self.assertEqual(
                automation.read_strict_json(film / automation.REPORT_NAME)["shots"]["S02"]["status"], "passed")

            # Acceptance finish path must persist passed into AUTORUN.
            write_json(film / automation.REPORT_NAME, {"shots": {"S03": automation.blank_shot_state()}})
            state = {"state": "NEEDS_ACCEPTANCE", "shot": "S03"}
            with patch.object(h3_submit, "ensure_voice_lock", return_value=None), \
                    patch.object(h3_submit, "_save_task"):
                h3_submit._finish_acceptance(film, "S03", state, "", "")
            self.assertEqual(state["acceptance"], "PASS")
            self.assertEqual(
                automation.read_strict_json(film / automation.REPORT_NAME)["shots"]["S03"]["status"], "passed")
            self.assertEqual(
                automation.read_strict_json(film / automation.REPORT_NAME)["shots"]["S03"]["video_status"],
                "passed")

    def test_still_pass_does_not_mark_video_or_overall_passed(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "tasks").mkdir()
            (film / "shots").mkdir()
            (film / "first-frames/h3").mkdir(parents=True)
            write_json(film / automation.PLAN_NAME, {"shots": [
                {"id": "S01", "sec": 4},
                {"id": "S02", "sec": 4},
            ]})
            write_json(film / automation.REPORT_NAME, {"shots": {
                "S01": automation.blank_shot_state(),
                "S02": {**automation.blank_shot_state(), "video_attempts": 0},
            }})
            # S01 still passed in MAKE-STILLS history; S02 also still-passed with zero video attempts.
            write_json(film / automation.STILL_RUN, {"history": [
                {"shot": "S01", "kind": "first", "status": "pass", "attempt": 1},
                {"shot": "S02", "kind": "first", "status": "pass", "attempt": 1},
            ]})
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            automation.record_passed_shots(film, report, "4_stills")
            write_json(film / automation.REPORT_NAME, report)

            for sid in ("S01", "S02"):
                row = report["shots"][sid]
                self.assertEqual(row["still_status"], "passed")
                self.assertEqual(row["stage"], "still")
                self.assertNotEqual(row["status"], "passed")
                self.assertNotEqual(row["video_status"], "passed")
                self.assertEqual(row["status"], "running")
                self.assertEqual(row["video_status"], "running")

            # Stage-5 resume must still treat still-only passes as open for H3.
            self.assertEqual(automation.open_shot_ids(film, report), ["S01", "S02"])

            # Only true H3 acceptance flips overall + video status.
            write_json(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            (film / "shots/S01.mp4").write_bytes(b"fake")
            automation.mark_shot_passed(film, "S01")
            report = automation.read_strict_json(film / automation.REPORT_NAME)
            after = report["shots"]
            self.assertEqual(after["S01"]["status"], "passed")
            self.assertEqual(after["S01"]["video_status"], "passed")
            self.assertEqual(after["S01"]["stage"], "h3_video")
            self.assertEqual(after["S02"]["status"], "running")
            self.assertEqual(after["S02"]["video_status"], "running")
            self.assertEqual(after["S02"]["still_status"], "passed")
            self.assertEqual(automation.open_shot_ids(film, report), ["S02"])

            # record_passed_shots on 5_h3 also requires acceptance.
            automation.record_passed_shots(film, report, "5_h3")
            self.assertEqual(report["shots"]["S01"]["status"], "passed")
            self.assertEqual(report["shots"]["S01"]["video_status"], "passed")
            self.assertEqual(report["shots"]["S02"]["status"], "running")
            self.assertNotEqual(report["shots"]["S02"]["video_status"], "passed")

    def test_rewrite_shot_action_strips_cm_size_claims(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "prompts").mkdir()
            write_json(film / "qa/BRIEF-RULES.json", {
                "banned_terms": ["cm", "厘米"],
                "banned_patterns": [r"\d+\s*cm", r"\d+\s*厘米"],
                "allowed_claims": ["包型"],
            })
            write_json(film / "qa/SIZE-LOCK.json", {
                "phrase": "迷你款，正面近正方形，约 26×27×13 cm",
                "worn_rule": "手持展示，包底在腰以上。",
                "user_spec_text": "实物约 26×27×13 cm（宽×高×厚）",
            })
            write_json(film / "qa/PERSON-LOCK.json", {"traits": {"hair": "black"}, "place": "studio"})
            row = {
                "id": "S01", "sec": 4, "beat": {"shot_size": "medium", "t0": 0, "t1": 4},
                "job": "Hold the 26cm mini backpack beside the chest and show the front bow.",
                "spoken": "看看这款包。", "silent": False,
            }
            write_json(film / automation.PLAN_NAME, {"shots": [row]})
            (film / "prompts/S01.txt").write_text("HOST: 看看这款包。\n", encoding="utf-8")
            # Kit carry must not reintroduce cm or Chinese silent direction into the generate prompt.
            from replica_pipeline import beats, script_lint
            carry = beats.kit_carry_direction(row, automation.read_strict_json(film / "qa/SIZE-LOCK.json"))
            self.assertNotRegex(carry, r"(?i)\bcm\b|厘米|\d+\s*[×x]")
            self.assertEqual(script_lint.non_dialogue_cjk(carry), [])
            self.assertIn("bag bottom at or above the waist", carry)
            self.assertTrue(automation._rewrite_shot_action(film, "S01", "cm lint", provider="codex"))
            saved = automation.read_strict_json(film / automation.PLAN_NAME)["shots"][0]
            self.assertTrue(saved["prompt_action_rollback"])
            self.assertNotRegex(saved["job"], r"(?i)\bcm\b|厘米")
            prompt, lint = automation._row_submission_prompt(film, saved)
            self.assertTrue(lint["ok"], lint.get("errors"))
            self.assertNotRegex(prompt, r"(?i)\bcm\b|厘米")
            self.assertEqual(script_lint.non_dialogue_cjk(prompt), [])

    def test_removed_cards_block_short_cut_merges(self):
        for kind in ("title_card", "platform_endcard"):
            with self.subTest(kind=kind):
                segments = [
                    {"t0": 0, "t1": 1.2, "kind": "product_demo"},
                    {"t0": 1.2, "t1": 3.2, "kind": kind},
                    {"t0": 3.2, "t1": 4.4, "kind": "product_demo"},
                ]
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.cut_plan(segments)
                self.assertIn("source_cut", caught.exception.categories)
                self.assertIn("0–1.2", str(caught.exception))
                merged = automation.merge_short_intervals(
                    [segment for segment in segments if segment["kind"] != kind], 2,
                    barriers=[segment for segment in segments if segment["kind"] == kind])
                self.assertEqual([(row["t0"], row["t1"]) for row in merged], [(0, 1.2), (3.2, 4.4)])
                self.assertTrue(all(row["t1"] - row["t0"] < 2 for row in merged))

        shots = automation.cut_plan([
            {"t0": 0, "t1": 1, "kind": "product_demo"},
            {"t0": 1, "t1": 4, "kind": "product_demo"},
            {"t0": 4, "t1": 5, "kind": "product_demo"},
        ])["shots"]
        self.assertEqual([(shot["t0"], shot["t1"]) for shot in shots], [(0, 5)])


if __name__ == "__main__":
    unittest.main()
