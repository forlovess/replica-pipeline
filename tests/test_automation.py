from contextlib import ExitStack
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from replica_pipeline import action_adaptations, assemble_tools, automation, pipeline, stages, superres, vlm_review
from replica_pipeline.video_qa import file_sha256
from replica_pipeline.vlm_review import write_json


class VlmTimeoutTests(unittest.TestCase):
    def test_ask_counts_the_first_nonempty_row_sequence(self):
        shots = [{"id": f"S{i:02d}"} for i in range(1, 43)]
        cases = (
            ("beat-jobs", {"shots": shots}, len(shots)),
            ("beat-jobs", {"rows": [], "shots": shots, "source_rows": shots[:2]}, len(shots)),
            ("vo-review", {"rows": shots[:3], "shots": shots}, 3),
            ("vo-adapt", {"rows": [], "shots": (), "source_rows": shots[:2]}, 2),
            ("still-locks", {}, 0),
        )
        with TemporaryDirectory() as directory, \
                patch.object(automation, "invoke_vlm", return_value=({}, "codex:cli")) as invoke:
            for kind, inputs, count in cases:
                with self.subTest(kind=kind, count=count):
                    automation.ask(Path(directory), "FILM", kind, [], "prompt", vlm_review.object_schema(),
                                   "codex", inputs=inputs)
                    self.assertEqual(invoke.call_args.kwargs["row_count"], count)

    def test_beat_jobs_timeout_scales_for_42_shots(self):
        with patch.dict(os.environ, {"REPLICA_VLM_TIMEOUT_SEC": ""}):
            timeout = vlm_review._vlm_timeout("beat-jobs", 42)
        self.assertEqual(timeout, 376)
        self.assertGreater(timeout, vlm_review.VLM_BASE_TIMEOUT_SEC)


class AutorunTests(unittest.TestCase):
    def _run_assembled_film(self, film, env, upscale):
        def execute(film, stage, **kwargs):
            if stage == "6_assemble":
                (film / "qa/captioned.mp4").write_bytes(b"assembled video")

        kept = {"PATH": os.environ.get("PATH", "")}
        kept.update(env)
        with patch.dict(os.environ, kept, clear=True), \
                patch.object(automation, "_run_stage", side_effect=execute), \
                patch.object(automation, "generation_attempt_counts", return_value={}), \
                patch.object(pipeline, "_validate_stage", return_value=[]), \
                patch.object(superres, "run_superres", side_effect=upscale) as run:
            report = automation.autorun(film, assemble=True)
        self.assertEqual(automation.read_strict_json(film / automation.REPORT_NAME), report)
        return report, run

    def test_autorun_superres_retries_timeout_and_passes(self):
        for url_var in ("SUPERRES_BASE_URL", "H3_SUPERRES_URL"):
            with self.subTest(url_var=url_var), TemporaryDirectory() as directory:
                film = Path(directory).resolve()
                attempts = iter([TimeoutError("still processing"), None])

                def upscale(film, *, resume):
                    self.assertEqual(pipeline.load(film)["stages"]["6_assemble"]["status"], "pass")
                    self.assertEqual(automation.read_strict_json(film / "qa/superres-allow.json"),
                                     {"allow": True, "by": "autorun"})
                    error = next(attempts)
                    if error:
                        raise error
                    return {"status": "PASS"}

                report, run = self._run_assembled_film(film, {url_var: "https://superres.example"}, upscale)
                self.assertEqual(run.call_args_list, [call(film, resume=True)] * 2)
                self.assertEqual(report["verdict"], "PASS")
                self.assertEqual(report["superres"]["status"], "pass")
                self.assertEqual(report["stages"]["7_superres"]["status"], "pass")
                self.assertEqual(pipeline.load(film)["stages"]["7_superres"]["status"], "pass")

    def test_autorun_superres_failure_preserves_assemble_pass(self):
        with TemporaryDirectory() as directory:
            film = Path(directory).resolve()
            report, run = self._run_assembled_film(
                film, {"SUPERRES_BASE_URL": "https://superres.example"},
                [TimeoutError("still processing"), RuntimeError("upscale failed")],
            )
            self.assertEqual(run.call_args_list, [call(film, resume=True)] * 2)
            self.assertEqual(report["verdict"], "PASS")
            self.assertEqual(report["stages"]["6_assemble"]["status"], "pass")
            self.assertEqual(pipeline.load(film)["stages"]["6_assemble"]["status"], "pass")
            self.assertEqual(report["superres"], {"status": "fail", "reason": "upscale failed"})
            self.assertEqual((film / "qa/captioned.mp4").read_bytes(), b"assembled video")

    def test_autorun_skips_superres_without_url(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            report, run = self._run_assembled_film(film, {}, AssertionError("unexpected superres call"))
            self.assertEqual(report["verdict"], "PASS")
            self.assertNotIn("superres", report)
            self.assertNotIn("7_superres", report["stages"])
            self.assertFalse((film / "qa/superres-allow.json").exists())
            run.assert_not_called()

    def test_superres_requires_permission_from_user_or_autorun(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            for stage in pipeline.STAGE_ORDER[:6]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)
            args = argparse.Namespace(film=film, action="superres")
            with patch.object(pipeline, "_validate_stage", return_value=[]):
                self.assertEqual(pipeline.cmd_require(args), 2)
                for author in ("user", "autorun"):
                    with self.subTest(author=author):
                        write_json(film / "qa/superres-allow.json", {"allow": True, "by": author})
                        self.assertEqual(pipeline.cmd_require(args), 0)

    def test_autorun_uses_stage_order_and_stops_at_failed_gate(self):
        from replica_pipeline import automation

        with TemporaryDirectory() as directory:
            film = Path(directory)
            events = []

            def validate(film, stage, *, record=False, state=None):
                if record:
                    events.append(("gate", stage))
                    if stage == "3_beat_plan":
                        return ["invalid action proposal"]
                    state["inputs"] = {}
                return []

            def execute(film, stage, **kwargs):
                events.append(("run", stage))

            with patch.object(automation, "_run_stage", side_effect=execute), \
                    patch.object(pipeline, "_validate_stage", side_effect=validate):
                result = automation.autorun(film)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["failure_category"], "gate_error")
                self.assertIn("invalid action proposal", result["reason"])
                self.assertEqual(events, [(action, stage) for stage in stages.STAGE_ORDER[:3]
                                          for action in ("run", "gate")])
                events.clear()
                automation.autorun(film)
                self.assertEqual(events, [("run", "3_beat_plan"), ("gate", "3_beat_plan")])
            self.assertTrue((film / "qa/AUTORUN.json").is_file())
            self.assertEqual(pipeline.load(film)["stages"]["4_stills"]["status"], "pending")

    def test_beat_plan_retries_only_tool_error_once(self):
        for category, calls in (("tool_error", 2), ("beat_plan", 1)):
            with self.subTest(category=category), TemporaryDirectory() as directory:
                film = Path(directory)
                pipeline.save(film, pipeline.blank_state(film.name))
                with patch.object(automation, "beat_plan",
                                  side_effect=automation.StageFailure("same failure", category)) as plan:
                    with self.assertRaisesRegex(automation.StageFailure, "same failure"):
                        automation._run_stage(film, "3_beat_plan", source=None, kit=None,
                                              provider="codex", seed=83, assemble=False)
                self.assertEqual(plan.call_count, calls)

    def test_assembly_retries_timing_failure_without_touching_accepted_inputs(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            accepted_asr = film / "qa/asr/S01.json"
            accepted_video = film / "shots/S01.mp4"
            plan = film / automation.PLAN_NAME
            for path in (accepted_asr, accepted_video, plan):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(str(path.name).encode())
            saved = {path: file_sha256(path) for path in (accepted_asr, accepted_video, plan)}
            phrases = [{"spoken": "看看这个包", "display": "看看这个包"}]
            short = [{"text": "看看这", "start": 0, "end": 1}]
            enough = [{"text": "看看这个", "start": 0, "end": 1}]

            def assemble(film, *, _timing_asr=None):
                if _timing_asr:
                    sid, path = _timing_asr
                    self.assertEqual(sid, "S01")
                    return assemble_tools._projected_alignment(phrases, assemble_tools.asr_chars(path), shot=sid)
                return assemble_tools._projected_alignment(phrases, short, shot="S01")

            def transcribe(film, shot, video, path, language):
                self.assertEqual((shot, video, language), ("S01", accepted_video, "zh"))
                self.assertNotEqual(path, accepted_asr)
                write_json(path, {"words": enough})

            with patch.object(assemble_tools, "assemble_film", side_effect=assemble) as run, \
                    patch.object(assemble_tools, "_transcribe", side_effect=transcribe) as retry:
                self.assertEqual(assemble_tools.assemble_with_recovery(film)[0][0], phrases[0]["display"])
            self.assertEqual(run.call_count, 2)
            retry.assert_called_once()
            self.assertEqual({path: file_sha256(path) for path in saved}, saved)

    def test_assembly_recovers_with_six_second_windows_and_shot_offset(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            accepted = film / "qa/asr/S01.json"
            line = "甲乙丙丁戊己庚辛壬癸"
            write_json(accepted, {"words": [{"text": line[:7], "start": 0, "end": 4}]})
            digest = file_sha256(accepted)
            write_json(film / "qa/H3-MEANING.json", {"shots": {"S01": {
                "asr_path": "qa/asr/S01.json", "asr_sha256": digest, "expected_spoken": line,
            }}})
            write_json(film / automation.PLAN_NAME, {"shots": [
                {"id": "S02", "silent": True}, {"id": "S01", "spoken": line},
            ]})
            (film / "shots").mkdir()
            for shot in ("S02", "S01"):
                (film / "shots" / f"{shot}.mp4").touch()
            words = [
                {"text": token, "start": start + index / 2, "end": start + index / 2 + 0.2}
                for start in (0, 6) for index, token in enumerate(line[:8])
            ]

            def transcribe(film, shot, video, path, language):
                self.assertEqual(shot, "S01")
                self.assertRegex(str(path.relative_to(film)), r"^qa/asr/S01\.assembly-[0-9a-f]+\.json$")
                write_json(path, {"words": words})

            strict_align = assemble_tools.align_phrases_to_asr

            with ExitStack() as stack:
                stack.enter_context(patch.object(
                    assemble_tools, "align_phrases_to_asr",
                    side_effect=lambda *args, **kwargs: strict_align(*args, **{**kwargs, "allow_proportional": False}),
                ))
                stack.enter_context(patch.object(assemble_tools, "pipeline_require"))
                stack.enter_context(patch.object(assemble_tools, "_encode_trimmed_clip",
                                                 side_effect=lambda src, dest, *args, **kw: dest.touch()))
                stack.enter_context(patch.object(assemble_tools, "_has_audio_stream", return_value=False))
                stack.enter_context(patch.object(assemble_tools, "audio_db_bins", return_value=[]))
                stack.enter_context(patch.object(
                    assemble_tools, "ffprobe_duration", side_effect=lambda path: 10 if path.stem == "S02" else 12,
                ))
                stack.enter_context(patch.object(assemble_tools.subprocess, "run"))
                stack.enter_context(patch.object(
                    assemble_tools, "_clean_remux", side_effect=lambda src, dest: dest.touch(),
                ))
                stack.enter_context(patch.object(
                    assemble_tools, "burn_subtitles", side_effect=lambda src, cues, dest, **kwargs: dest.touch(),
                ))
                retry = stack.enter_context(patch.object(assemble_tools, "_transcribe", side_effect=transcribe))
                align = stack.enter_context(patch.object(assemble_tools, "align_tokens", side_effect=[
                    list(enumerate(range(n))) for n in (7, 7, 8, 8)
                ]))
                result = assemble_tools.assemble_with_recovery(film)

            self.assertTrue(result["ok"])
            cues = json.loads((film / "qa/captions.asr-cues.json").read_text())
            self.assertEqual([cue["start"] for cue in cues], [10, round(16 - assemble_tools.SPEECH_HEAD_PAD_SEC, 3)])
            self.assertEqual([cue["text"] for cue in cues], [line, line])
            self.assertEqual([call.args[0] for call in align.call_args_list], [list(line)] * 4)
            self.assertEqual([len(call.args[1]) for call in align.call_args_list], [7, 16, 8, 8])
            self.assertEqual(file_sha256(accepted), digest)
            retry.assert_called_once()

    def test_assembly_failed_windows_keep_original_mismatch_and_block_retranscription(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            phrases = [{"spoken": "甲乙丙丁戊己庚辛壬癸", "display": "台词"}]
            errors = [assemble_tools.ASRTimingMismatch("S01", phrases[0]["spoken"]) for _ in range(2)]
            initial_errors = iter(errors)

            def assemble(film, *, _timing_asr=None):
                if _timing_asr is None:
                    raise next(initial_errors)
                shot, timing = _timing_asr
                return assemble_tools.align_phrases_to_asr(
                    film / "shots/S01.mp4", assemble_tools.asr_chars(timing), phrases,
                    trim_t0=0, clip_dur=12, shot=shot, window_fallback=True, allow_proportional=False,
                )

            def transcribe(film, shot, video, path, language):
                write_json(path, {"words": [{"text": "甲乙丙丁戊己庚", "start": 0, "end": 4}]})

            with patch.object(assemble_tools, "assemble_film", side_effect=assemble) as run, \
                    patch.object(assemble_tools, "_transcribe", side_effect=transcribe) as retry, \
                    patch.object(assemble_tools, "audio_db_bins", return_value=[]), \
                    patch.object(assemble_tools, "ffprobe_duration", return_value=12):
                for error in errors:
                    with self.assertRaises(assemble_tools.ASRTimingMismatch) as raised:
                        assemble_tools.assemble_with_recovery(film)
                    self.assertIs(raised.exception, error)

            retry.assert_called_once()
            self.assertEqual(run.call_count, 3)
            use, = json.loads((film / "qa/RECOVERY.json").read_text())["uses"]
            self.assertEqual((use["action"], use["verdict"], use["signature"]["shot"]),
                             ("assemble_forced_align", "fail", "S01"))

    def test_assembly_stops_after_one_retry_for_missing_asr_or_subprocess(self):
        for failure in (assemble_tools.MissingAssemblyASR("S01: missing ASR JSON"),
                        subprocess.CalledProcessError(1, ["ffmpeg"]),
                        FileNotFoundError(2, "missing", "ffprobe")):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                with (patch.object(assemble_tools, "assemble_film", side_effect=failure) as run,
                      patch.object(assemble_tools, "_transcribe") as transcribe,
                      self.assertRaises(type(failure))):
                    assemble_tools.assemble_with_recovery(Path(directory))
                if isinstance(failure, assemble_tools.MissingAssemblyASR):
                    transcribe.assert_called_once()
                    self.assertEqual(transcribe.call_args.args[1], "S01")
                    self.assertEqual(run.call_count, 2)
                else:
                    transcribe.assert_not_called()
                    run.assert_called_once()

    def test_assembly_visual_lock_failure_is_not_retried(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            with patch.object(assemble_tools, "assemble_film",
                              side_effect=ValueError("S01: visual-lock mismatch")) as run, \
                    patch.object(assemble_tools, "_transcribe") as retry:
                with self.assertRaisesRegex(ValueError, "visual-lock mismatch"):
                    assemble_tools.assemble_with_recovery(film)
            run.assert_called_once()
            retry.assert_not_called()

    def test_full_run_never_submits_h3_after_still_failure(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            def execute(film, stage, **kwargs):
                if stage == "4_stills":
                    raise automation.StageFailure("wrong product", "identity")
            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "_run_stage", side_effect=execute) as run:
                result = automation.autorun(film)
            self.assertEqual(result["failure_stage"], "4_stills")
            self.assertEqual(result["stages"]["5_h3"]["status"], "pending")
            self.assertEqual([call.args[1] for call in run.call_args_list], stages.STAGE_ORDER[:4])

    def test_partial_pronunciation_repair_runs_make_stills(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["vo_pronunciation_repair"] = {"partial": True}
            pipeline.save(film, state)
            plan = film / automation.PLAN_NAME
            write_json(plan, {"shots": [{"id": "S01"}]})
            still_result = {"total_attempts": {"S01": {"first": 1, "end": 0}}}

            def make_stills(film, *, provider, **_kwargs):
                row = automation.read_strict_json(plan)["shots"][0]
                self.assertEqual(row["generation_mode"], automation.beats.SCRIPT_STILL_MODE)
                return still_result

            with patch.object(pipeline, "cmd_require", return_value=0), \
                    patch.object(automation, "lint_film_prompts", return_value={"ok": True}), \
                    patch.object(automation, "make_stills", side_effect=make_stills) as make:
                result = automation._run_stage(film, "4_stills", source=None, kit=None,
                                               provider="codex", seed=83, assemble=False)

            make.assert_called_once_with(film, provider="codex", concurrency=None)
            self.assertEqual(result, still_result)

    def test_cut_boundaries_and_word_assignment(self):
        from replica_pipeline import automation

        segments = [{"t0": 0, "t1": 3, "kind": "product_demo"},
                    {"t0": 3, "t1": 7, "kind": "product_demo"},
                    {"t0": 7, "t1": 9, "kind": "platform_endcard"}]
        rows = automation.cut_plan(segments)["shots"]
        self.assertEqual([(row["t0"], row["t1"]) for row in rows], [(0, 3), (3, 7)])
        asr = {"segments": [{"text": "轻巧。粉色。", "words": [
            {"text": "轻巧", "start": 1, "end": 2},
            {"text": "粉色", "start": 2.8, "end": 3.4}]}]}
        self.assertEqual(automation.source_lines(asr, rows), ["轻巧", "粉色"])
        with self.assertRaisesRegex(ValueError, "shorter"):
            automation.cut_plan([{"t0": 0, "t1": 1, "kind": "product_demo"}])

    def _assert_pending_stage_five_stops(self, final_result, *, progressing_task=None):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = pipeline.blank_state(film.name)
            state["closeness"] = "other"
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)
            pending = {"ok": False, "pending": True, "shot": "S01", "reason": "task still running"}
            task = film / (progressing_task or "tasks/S01.task.json")
            task.parent.mkdir(parents=True)
            write_json(task, {"state": "UNCERTAIN_SUBMIT"})
            expected_calls = 2

            def generate_step(*args, **kwargs):
                if generate.call_count == 1:
                    return pending
                self.assertLessEqual(generate.call_count, expected_calls)
                report = automation.read_strict_json(film / automation.REPORT_NAME)
                self.assertEqual(report["verdict"], "RUNNING")
                self.assertEqual(report["stages"]["5_h3"]["shot"], pending["shot"])
                self.assertEqual(report["stages"]["5_h3"]["reason"], pending["reason"])
                self.assertEqual(pipeline.load(film)["stages"]["5_h3"]["status"], "running")
                if progressing_task and generate.call_count == 2:
                    write_json(task, {"state": "SUBMITTED", "task_id": "saved", "poll_started_epoch": 1})
                    return pending.copy()
                return final_result or pending.copy()

            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {"H3_POLL_TIMEOUT_SEC": "0"}))
                stack.enter_context(patch.object(pipeline, "_validate_stage", return_value=[]))
                generate = stack.enter_context(patch.object(
                    automation, "generate", side_effect=generate_step))
                repairs = [stack.enter_context(patch.object(automation, name)) for name in dir(automation)
                           if name.startswith("_prepare_") and name.endswith(
                               ("_repair", "_redraw", "_fallback", "_split"))]

                result = automation.autorun(film, resume_after=1)
            self.assertEqual(generate.call_count, expected_calls)
            self.assertEqual(result["verdict"], "FAIL")
            self.assertEqual(result["failure_stage"], "5_h3")
            if progressing_task:
                self.assertEqual(result["failure_categories"], ["infra_poll_timeout"])
            elif final_result is None:
                self.assertEqual(result["failure_categories"], ["submit_missing_task_id"])
            else:
                self.assertEqual(result["failure_categories"], ["tool_error"])
            self.assertEqual(result["stages"]["5_h3"]["status"], "fail")
            self.assertEqual(pipeline.load(film)["stages"]["5_h3"]["status"], "fail")
            for repair in repairs:
                repair.assert_not_called()

    def test_stage_five_pending_and_tool_stop_do_not_start_repair(self):
        self._assert_pending_stage_five_stops({
            "ok": False, "shot_stopped": True, "shot": "S01",
            "attempts": [{"issues": ["task timed out"], "failure_categories": ["tool_error"]}],
        })

    def test_stage_five_identical_pending_results_stop_without_repair(self):
        self._assert_pending_stage_five_stops(None)

    def test_stage_five_resumes_when_task_contents_change(self):
        for task in ("tasks/S01.task.json",
                     "shots/candidates/S01/subclips/part-01/scope/take-01/take.task.json"):
            with self.subTest(task=task):
                self._assert_pending_stage_five_stops(None, progressing_task=task)

    def test_source_words_use_largest_overlap_and_nearest_shot(self):
        rows = [{"t0": 0, "t1": 4}, {"t0": 4, "t1": 5}, {"t0": 7, "t1": 9}]
        asr = {"segments": [{"text": "长词空档尾音", "words": [
            {"text": "长词", "start": 2, "end": 6.5},
            {"text": "空档", "start": 6.3, "end": 6.5},
            {"text": "尾音", "start": 9.1, "end": 9.2},
        ]}]}
        self.assertEqual(automation.source_lines(asr, rows), ["长词", "", "空档"])

    def test_subsecond_source_duration_preserves_the_vo_budget(self):
        row = automation.cut_plan([{"t0": 0, "t1": 3.471, "kind": "product_demo"}])["shots"][0]
        self.assertEqual(row["sec"], 3.471)
        # Sayable budget leaves ~12%+ tail cushion; keep copy under it.
        row["spoken"] = "浅粉白格就很适合日常背。"
        self.assertEqual(automation.vo_requirements([row], {}), [])
        timing = automation.vo_speech_timing(row, row["spoken"])
        self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)
        self.assertGreaterEqual(timing["headroom_sec"], 0.3)

    def test_vo_banned_term_uses_the_spoken_reading_in_context(self):
        row = {"id": "S01", "t0": 0, "t1": 6, "sec": 6}
        rules = {"banned_terms": ["元", "升"]}
        for spoken in ("远看挺素，凑近看还真有点俏。", "看看上身合不合你眼缘。", "平时出门愿不愿意背它？",
                       "这次我举远一点。", "粉格很适合穿黑白灰的姐妹。", "女生背着很好看。", "日常背着省心。",
                       "数到十九，远看挺素。"):
            with self.subTest(spoken=spoken):
                self.assertEqual(automation.vo_requirements([{**row, "spoken": spoken}], rules), [])

        for spoken, term in (("只要十九圆。", "元"), ("只要１９.９ 圓。", "元"), ("就十几圆。", "元"),
                             ("只要一百多圆。", "元"), ("容量兩生半。", "升")):
            with self.subTest(spoken=spoken):
                issues = automation.vo_requirements([{**row, "spoken": spoken}], rules)
                self.assertEqual([issue["check"] for issue in issues], ["banned_term"])
                self.assertIn(f"sounds like {term!r}", issues[0]["evidence"])

    def test_vo_banned_term_still_checks_exact_terms_patterns_and_multisyllable_matches(self):
        row = {"id": "S01", "t0": 0, "t1": 5, "sec": 5}
        for spoken, rules, evidence in (
            ("每单按元算。", {"banned_terms": ["元"]}, "forbidden claim/term matched: '元'"),
            ("容量以升为准。", {"banned_terms": ["升"]}, "forbidden claim/term matched: '升'"),
            ("这只包19元。", {"banned_patterns": [r"\d+元"]}, "forbidden claim pattern matched"),
            ("这只包19 元。", {"banned_patterns": [r"\d+\s*元"]}, "forbidden claim pattern matched"),
            ("这个包防婆水。", {"banned_terms": ["防泼水"]}, "sounds like '防泼水'"),
        ):
            with self.subTest(spoken=spoken):
                issues = automation.vo_requirements([{**row, "spoken": spoken}], rules)
                self.assertEqual([issue["check"] for issue in issues], ["banned_term"])
                self.assertIn(evidence, issues[0]["evidence"])

    def test_vo_clause_mapping_does_not_label_everyday_source_words_as_banned(self):
        line = "远看挺素，女生背着也省心。"
        mapping = [{"source_clause": line, "remake_clause": line, "status": "kept", "reason": ""}]
        self.assertEqual(automation._check_clause_mapping("S01", mapping, line, line,
                                                         {"banned_terms": ["元", "升"]}), [])

    def test_vo_clause_mapping_accepts_blank_remake_for_substituted_clauses(self):
        opening = {"source_clause": "要的", "remake_clause": "有想要的吧？", "status": "kept", "reason": ""}
        claim = {"source_clause": "百搭不出错", "remake_clause": "", "status": "substituted",
                 "reason": "unverifiable_claim"}
        closing = {"source_clause": "闭眼入就对了", "remake_clause": "喜欢就选这只。", "status": "kept", "reason": ""}
        stub = {"source_clause": "我现", "remake_clause": "", "status": "substituted", "reason": "context_not_applicable"}
        for entries, original, spoken in (
            ([opening, stub], "要的，我现", "有想要的吧？"),
            ([opening, claim, closing], "要的，百搭不出错，闭眼入就对了", "有想要的吧？喜欢就选这只。"),
        ):
            with self.subTest(entries=entries):
                self.assertEqual(automation._check_clause_mapping("S01", entries, original, spoken, {}), [])

    def test_vo_clause_mapping_keeps_order_and_full_coverage_with_omissions(self):
        first = {"source_clause": "你看这款", "remake_clause": "看看这款", "status": "kept", "reason": ""}
        omitted = {"source_clause": "百搭不出错", "remake_clause": "", "status": "substituted",
                   "reason": "unverifiable_claim"}
        last = {"source_clause": "喜欢就选它", "remake_clause": "喜欢就选这只", "status": "kept", "reason": ""}
        original = "你看这款，百搭不出错，喜欢就选它。"
        spoken = "看看这款，喜欢就选这只。"
        for description, entries, source, remake, error in (
            # Empty source + empty remake is a no-op substitution; source claim stays unmapped.
            ("empty source omission", [first, {**omitted, "source_clause": ""}, last], original, spoken,
             r"source.*unmapped text"),
            ("empty kept remake", [first, {**omitted, "status": "kept", "reason": ""}, last],
             original, spoken, r"entry 2: remake"),
            ("omission without reason", [first, {**omitted, "reason": ""}, last], original, spoken, r"entry 2: remake"),
            ("out-of-order source", [first, last, omitted], original, spoken, r"entry 2: source"),
            ("out-of-order remake", [first, omitted, last], original, "喜欢就选这只，看看这款。", r"entry 1: remake"),
            ("uncovered source", [first, omitted, last], original + "我现", spoken, r"source.*unmapped text"),
            ("uncovered remake", [first, omitted, last], original, spoken + "再看看。", r"remake.*unmapped text"),
            ("extra remake", [first, omitted, {**last, "remake_clause": "喜欢就选这只再看看"}],
             original, spoken, r"entry 3: remake"),
        ):
            with self.subTest(description=description):
                with self.assertRaisesRegex(automation.StageFailure, error):
                    automation._check_clause_mapping("S01", entries, source, remake, {})

    def test_vo_clause_mapping_allows_remake_only_substitution_with_empty_source(self):
        # Live letter-bag S02: source ASR is only "谁能想到"; model injects product claim via
        # substituted entry with empty source_clause (was: expected prefix '', got '').
        mapping = [
            {"source_clause": "谁能想到", "remake_clause": "谁能想到", "status": "kept", "reason": ""},
            {"source_clause": "", "remake_clause": "这款还自带拉链小圆包",
             "status": "substituted", "reason": "context_not_applicable"},
        ]
        original = "谁能想到"
        spoken = "谁能想到，这款还自带拉链小圆包？"
        self.assertEqual(automation._check_clause_mapping("S02", mapping, original, spoken, {}), [])

    def test_vo_and_beat_plan_generate_evidence_and_lint(self):
        from replica_pipeline import automation

        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            ref = film / "product.jpg"
            ref.write_bytes(b"product")
            write_json(film / "qa/source.json", {"path": str(source), "duration": 3})
            write_json(film / "qa/source-asr.json", {"text": "颜色呀很漂亮，我现"})
            write_json(film / "qa/cuts.json", {"cuts": []})
            (film / "qa/presenter-place.md").write_text("Presenter at a table.")
            write_json(film / "qa/PRODUCT-REFS.json", {"clean": [ref.name]})
            write_json(film / "qa/SIZE-LOCK.json", {"source": "user_spec"})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["浅粉白格"]})
            write_json(film / "qa/source-regions.json", {
                "source_sha256": file_sha256(source), "text_regions": [], "product_regions": [],
                "segments": [{"t0": 0, "t1": 3, "kind": "product_demo"}],
            })
            vo = {"shots": [{"id": "S01", "spoken": "浅粉白格真好看。", "hook": "浅粉白格",
                             "hook_reason": "", "role": "HOST", "clause_mapping": [
                                 {"source_clause": "颜色", "remake_clause": "浅粉白格", "status": "kept", "reason": ""},
                                 {"source_clause": "呀", "remake_clause": "", "status": "substituted",
                                  "reason": "context_not_applicable"},
                                 {"source_clause": "很漂亮", "remake_clause": "真好看", "status": "kept", "reason": ""},
                                 {"source_clause": "我现", "remake_clause": "", "status": "substituted",
                                  "reason": "context_not_applicable"}]}],
                  "facts_exhausted": False, "density_reason": ""}
            reviewed = {"structure_match": True, "rhythm_match": True, "facts_supported": True, "reason": "", "issues": []}
            beats = {"job": "双手托住包展示正面", "product_conflict_note": "", "source_internal_cut": False, "source_internal_cut_times": []}
            pipeline.save(film, pipeline.blank_state(film.name))
            automation._gate_stage(film, "1_read_source", "pass")
            with patch.object(automation, "extract_review_frame", return_value=ref), \
                    patch.object(automation, "build_review_sheet", return_value=ref), \
                    patch.object(automation, "invoke_vlm", side_effect=[(vo, "codex:fake"), (reviewed, "codex:fake"), (beats, "openai:fake")]), \
                    patch.object(action_adaptations, "extract_review_frame", return_value=ref), \
                    patch.object(action_adaptations, "build_review_sheet", return_value=ref), \
                    patch.object(action_adaptations, "invoke_vlm", return_value=({"action_adaptations": []}, "codex:fake")):
                automation.vo_adapt(film)
                automation._gate_stage(film, "2_vo_adapt", "pass")
                automation.beat_plan(film)
                automation._gate_stage(film, "3_beat_plan", "pass")
            self.assertEqual(pipeline.cmd_require(argparse.Namespace(film=film, action="stills")), 0)
            self.assertEqual(pipeline.validate_vo_density(film), [])
            prompt = (film / "prompts/S01.txt").read_text()
            self.assertIn("Speak only the tagged dialogue line below", prompt)
            self.assertEqual(automation.compile_shot_text(prompt)["spoken"], "浅粉白格真好看。")
            self.assertEqual(len(list((film / "qa/vlm-raw").glob("*.json"))), 4)

            density_path = film / "qa/vo-density.json"
            saved_density = density_path.read_text()
            density = json.loads(saved_density)
            raw_path = film / density["raw"]["path"]
            saved_raw = raw_path.read_text()
            for field, value, message in (
                ("source_rows", None, "source_rows"),
                ("source_rows", [{"asr": None}], "source_rows"),
                ("inputs", [], "inputs"),
            ):
                with self.subTest(field=field, value=value):
                    raw = json.loads(saved_raw)
                    if field == "inputs":
                        raw[field] = value
                    elif value is None:
                        raw["inputs"].pop(field)
                    else:
                        raw["inputs"][field] = value
                    write_json(raw_path, raw)
                    density = json.loads(saved_density)
                    density["raw"]["sha256"] = file_sha256(raw_path)
                    density["attempts"][-1]["adaptation"]["raw"] = density["raw"]
                    write_json(density_path, density)
                    with self.assertRaisesRegex(ValueError, f"vo-density.json: .*{message}.*rerun vo-adapt"):
                        automation._gate_stage(film, "2_vo_adapt", "pass")

    def test_make_stills_redraws_failed_first_and_supplies_end(self):
        from replica_pipeline import automation

        with TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S01"}
            write_json(film / "qa/REBEAT-PLAN.json", {"shots": [row]})
            good = {"verdict": "PASS"}
            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_draw_still", return_value={}) as draw, \
                    patch.object(automation, "_write_still_reviews", return_value={}) as review, \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "review_still_with_vlm", side_effect=[
                        {"verdict": "FAIL", "failure_categories": ["size"], "issues": ["model details"]},
                        {**good, "end_required": "S01-end.jpg"}, {**good, "end": good},
                    ]) as inspect:
                result = automation.make_stills(film, attempts=2)
            self.assertEqual(result["attempts"], {"S01": {"first": 2, "end": 1}})
            self.assertEqual([call.args[2] for call in draw.call_args_list], ["first", "first", "end"])
            self.assertEqual(review.call_count, 2)
            self.assertEqual([call.kwargs.get("reuse_first", False) for call in inspect.call_args_list],
                             [False, False, True])

    def test_still_tool_failure_retries_end_draw_and_keeps_feedback(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / "qa/REBEAT-PLAN.json", {"shots": [{"id": "S01"}]})
            tool_error = RuntimeError("Codex image_gen did not identify a fresh, decodable image (2 new files)")
            rejected = {"verdict": "FAIL", "issues": ["Both hands must stay at the bag opening"],
                        "failure_categories": ["action_match"]}
            good = {"verdict": "PASS"}
            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_draw_still", side_effect=[{}, {}, tool_error, {}]) as draw, \
                    patch.object(automation, "_write_still_reviews", return_value={}), \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "review_still_with_vlm", side_effect=[
                        {**good, "end_required": True}, {**good, "end": rejected}, {**good, "end": good},
                    ]):
                result = automation.make_stills(film)
            self.assertEqual(result["attempts"]["S01"]["end"], 3)
            self.assertEqual(result["history"][2]["failure_categories"], ["tool_error"])
            self.assertEqual(draw.call_args_list[2].args[3], draw.call_args_list[3].args[3])

    def test_still_redraw_archives_both_images_and_their_review_verdicts(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            write_json(film / "qa/source.json", {"path": str(source), "duration": 3})
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01", "t0": 0, "t1": 3}]})
            jpeg = b"\xff\xd8\xff"
            candidates = iter((jpeg + b"rejected candidate", jpeg + b"accepted candidate"))
            good = {"verdict": "PASS"}
            bad = {"verdict": "FAIL", "issues": ["wrong variant"], "failure_categories": ["identity"]}

            def edit(images, prompt, output, **kwargs):
                output.write_bytes(next(candidates))
                return {}, "codex:test"

            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_gather_still_refs", return_value=([], {})), \
                    patch.object(automation, "_write_still_reviews", return_value=good), \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "edit_image", side_effect=edit), \
                    patch.object(automation, "extract_video_jpeg", side_effect=lambda src, dst, **_: shutil.copyfile(src, dst)), \
                    patch.object(automation, "review_still_with_vlm", side_effect=[bad, good]):
                automation.make_stills(film)
            records = json.loads((film / automation.STILL_RUN).read_text())["history"]
            self.assertEqual([record["review"] for record in records], [bad, good])
            for record, expected in zip(records, (jpeg + b"rejected candidate", jpeg + b"accepted candidate")):
                generated = record["generation"]
                archived = film / generated["archive_path"]
                self.assertEqual(archived.read_bytes(), expected)
                self.assertEqual(file_sha256(archived), generated["still_sha256"])
                self.assertEqual(generated["source_time"], 0)
            self.assertEqual((film / "first-frames/h3/S01-first.jpg").read_bytes(), jpeg + b"accepted candidate")

    def test_reviewed_existing_tail_updates_matching_generation_attempt(self):
        for matching in (True, False):
            with self.subTest(matching=matching), TemporaryDirectory() as directory:
                film = Path(directory)
                end = film / "first-frames/h3/S01-end.jpg"
                end.parent.mkdir(parents=True)
                end.write_bytes(b"already generated end")
                write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01"}]})
                current = file_sha256(end)
                generated = {"still_sha256": current if matching else "wrong hash"}
                record = {"shot": "S01", "kind": "end", "attempt": 1, "status": "unreviewed",
                          "reason": "previous review interrupted", "generation": generated}
                write_json(film / automation.STILL_RUN,
                           {"history": [record], "total_attempts": {"S01": {"first": 0, "end": 1}}})
                verdict = {"verdict": "PASS", "still_sha256": current}
                passed = {"verdict": "PASS", "end": verdict}
                with patch.object(automation, "_init_person"), \
                        patch.object(automation, "_draw_still", return_value={}) as draw, \
                        patch.object(automation, "_write_still_reviews", return_value={}), \
                        patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                        patch.object(automation, "check_still_geometry", return_value=(True, {}, [])), \
                        patch.object(automation, "review_still_with_vlm", return_value=passed):
                    history = automation.make_stills(film)["history"]
                expected = ["first"] if matching else ["first", "end"]
                self.assertEqual([c.args[2] for c in draw.call_args_list], expected)
                chosen = [a for a in history if a["kind"] == "end"][-1]
                self.assertEqual(chosen["status"], "pass")
                self.assertEqual(chosen["review"], verdict)
                self.assertNotIn("reason", chosen)

    def test_still_attempt_limit_adds_one_draw_and_persists_the_blocking_checks(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01"}]})
            flag = {"shot": "S01", "kind": "first", "checks": ["identity"]}
            # S01 is the anchor: soft budget ANCHOR_ATTEMPTS, one recovery up to HARD_CAP.
            soft = automation.STILL_ANCHOR_ATTEMPTS
            hard = automation.STILL_ANCHOR_HARD_CAP

            def reject(*args):
                raise automation.StageFailure("S01: wrong product", "identity",
                                              evidence={"blocking_issues": [{"check": "identity"}]})

            def draw(*args, **kwargs):
                if drawing.call_count == soft + 1:
                    history = json.loads((film / automation.STILL_RUN).read_text())
                    self.assertEqual(history["attempt_limit_recoveries"], [flag])
                return {}

            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_draw_still", side_effect=draw) as drawing, \
                    patch.object(automation, "_write_still_reviews", side_effect=reject) as review:
                with self.assertRaisesRegex(automation.StageFailure, "wrong product"):
                    automation.make_stills(film)
                self.assertEqual(drawing.call_count, soft + 1)
                self.assertEqual(review.call_count, drawing.call_count)
                autorun = json.loads((film / automation.REPORT_NAME).read_text())
                self.assertEqual(autorun["shots"]["S01"]["still_attempts"], hard)
                drawing.reset_mock()
                with self.assertRaisesRegex(automation.StageFailure, "still attempt limit reached"):
                    automation.make_stills(film)
                # Cross-run ledger already at hard cap: no more draws.
                self.assertEqual(drawing.call_count, 0)

    def test_persistent_still_tool_failure_is_bounded_and_fail_closed(self):
        for budget, calls in ((5, 3), (2, 2)):
            with self.subTest(budget=budget), TemporaryDirectory() as directory:
                film = Path(directory)
                write_json(film / "qa/REBEAT-PLAN.json", {"shots": [{"id": "S01"}]})
                with patch.object(automation, "_init_person"), \
                        patch.object(automation, "_draw_still", side_effect=RuntimeError("Codex image_gen failed")) as draw, \
                        patch.object(automation, "_write_still_reviews") as review:
                    with self.assertRaises(automation.StageFailure) as error:
                        automation.make_stills(film, attempts=budget)
                self.assertEqual(error.exception.categories, ["tool_error"])
                self.assertEqual(draw.call_count, calls)
                review.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_historical_evidence_replays_at_legacy_gates(self):
        from replica_pipeline import action_adaptations, automation, h3_submit, reference_clip, shot_review, vlm_review
        from replica_pipeline.video_qa import file_sha256

        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            film, kit = root / "film", root / "kit"
            source = root / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=576x1024:r=24:d=3",
                            "-c:v", "libx264", str(source)], check=True)
            reference_clip.extract_review_frame(source, 0, root / "product.jpg")
            write_json(kit / "qa/PRODUCT-REFS.json", {"clean": [str(root / "product.jpg")]})
            write_json(kit / "qa/BRIEF-RULES.json", {"allowed_claims": ["浅粉白格"]})
            write_json(kit / "qa/SIZE-LOCK.json", {"source": "first_frame"})
            write_json(kit / "qa/PERSON-LOCK.json", {})
            harness = "black shoulder harness with buckles and torso pouches"
            product_region = {"t0": 0, "t1": .75, "box": [.129, .349, .593, .489]}

            def model(images, prompt, schema, **kwargs):
                count = 6
                scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
                responses = {
                    "traits": {"traits": {**dict.fromkeys(automation.REQUIRED_TRAITS, "not visible"),
                                          "outfit": "fitted black short-sleeve T-shirt"},
                               "place": "室内", "source_product": harness},
                    "shots": {"shots": [{"id": "S01", "spoken": "", "hook": "包身正面", "hook_reason": "",
                                         "role": "", "clause_mapping": []}], "facts_exhausted": False, "density_reason": ""},
                    "structure_match": {"structure_match": True, "rhythm_match": True, "facts_supported": True, "reason": "", "issues": []},
                    "job": {"job": "正面展示", "product_conflict_note": "", "source_internal_cut": False, "source_internal_cut_times": []},
                    "action_adaptations": {"action_adaptations": []},
                    "same_person": {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS +
                                                   ("framing_match", "no_captions"), True),
                                    "scale": scale, "issues": [], "note": ""},
                    "identity_match": {**dict.fromkeys(vlm_review.STILL_FLAGS, True), "product_box": [.1, .1, .4, .4],
                                       "clean_refs_ok": [True], "issues": [], "scale": scale},
                    "text_regions": {"text_regions": [], "product_regions": [product_region], "segment_kinds": ["product_demo"]},
                    "action_match": {"action_match": [{"earlier": False, "aligned": True, "later": False,
                                                       "reason": "Same pose"}] * count, "framing_match": True,
                                     "source_product_frames": [], "source_text_frames": [], "issues": []},
                    "identity_ok": {"identity_ok": [True] * count, "scale": [scale] * count, "issues": [],
                                    **dict.fromkeys(shot_review.PRODUCT_FLAGS, True)},
                }
                field = next(iter(schema["properties"]))
                if field == "traits":
                    self.assertIn("Exclude the source product", prompt)
                    self.assertIn("0.593", prompt)
                    self.assertEqual(len(images), 2)
                if field == "shots":
                    self.assertIn("exact spoken opening prefix", prompt)
                if field in {"same_person", "identity_match", "action_match"}:
                    self.assertIn(harness, prompt)
                if field in {"same_person", "identity_ok", "identity_match"}:
                    self.assertIn("Exclude the source product", prompt)
                if field == "identity_ok":
                    self.assertNotIn(harness, prompt)
                    self.assertIn("Judge target identity only against the labeled target references", prompt)
                if field in {"identity_ok", "identity_match"}:
                    self.assertIn("zipper pull", prompt)
                    self.assertIn("third-party logos", prompt)
                if field in {"same_person", "identity_ok", "identity_match"}:
                    self.assertIn("excluding loose straps, carry loops or detachable accessories", prompt)
                    self.assertIn("do not use a head or torso behind it", prompt)
                return responses[field], "codex:test"

            def edit(images, prompt, destination, **kwargs):
                self.assertIn(harness, prompt)
                shutil.copyfile(images[0], destination)
                return {"request_id": "fake-image"}, "openai:test"

            for module in (automation, action_adaptations, shot_review, vlm_review):
                stack.enter_context(patch.object(module, "invoke_vlm", side_effect=model))
            image_edit = stack.enter_context(patch.object(automation, "edit_image", side_effect=edit))
            stack.enter_context(patch("replica_pipeline.hypit_bridge.has_hypit", return_value=False))
            stack.enter_context(patch.object(h3_submit, "api_key", return_value="fake"))
            request = stack.enter_context(patch.object(h3_submit, "req", side_effect=[
                b'{"taskId":"fake-h3"}', b'{"status":"SUCCEEDED"}', source.read_bytes(),
            ]))
            stack.enter_context(patch.dict(os.environ))
            os.environ.pop("REPLICA_H3_SIZE", None)
            from replica_pipeline.hypit_bridge import prepare_source
            from replica_pipeline.product_kit import install_product_kit, load_product_kit

            pipeline.save(film, pipeline.blank_state(film.name))
            prepare_source(film, source, transcribe=True, project_asr=True, extract_bgm=False)
            automation.describe_source(film, "auto")
            automation._gate_stage(film, "1_read_source", "pass")
            install_product_kit(film, load_product_kit(kit))
            automation.vo_adapt(film)
            automation._gate_stage(film, "2_vo_adapt", "pass")
            automation.beat_plan(film)
            automation._gate_stage(film, "3_beat_plan", "pass")
            automation.make_stills(film)
            automation._gate_stage(film, "4_stills", "pass")
            request.assert_not_called()
            result = h3_submit.generate(film)
            self.assertTrue(result["complete"], result)
            automation._gate_stage(film, "5_h3", "pass")
            person = json.loads((film / "qa/PERSON-LOCK.json").read_text())
            self.assertEqual(person["source_product"], harness)
            self.assertEqual(person["traits"]["outfit"], "fitted black short-sleeve T-shirt")
            self.assertEqual(h3_submit.generation_attempt_counts(film, 83), {"S01": 1})
            body = request.call_args_list[0].args[3]
            self.assertEqual((body["width"], body["height"]), (576, 1024))
            self.assertEqual(request.call_count, 3)
            image_edit.assert_called_once()
            raw = json.loads((film / "qa/PRESENTER-PLACE.json").read_text())["raw"]
            (film / raw["path"]).write_text("{}")
            self.assertNotEqual(file_sha256(film / raw["path"]), raw["sha256"])
            self.assertTrue(pipeline._validate_stage(film, "1_read_source", state=pipeline.load(film)["stages"]["1_read_source"]))

    def test_cli_defaults_to_test_size(self):
        with patch.object(sys, "argv", ["replica_pipeline", "smoke", "--pool", "pool", "--product-kit", "kit",
                                        "--out", "out", "--shots", "5"]), \
                patch("replica_pipeline.smoke.run_smoke", return_value={"passed": 5}) as run:
            self.assertEqual(pipeline.main(), 0)
        self.assertEqual(run.call_args.kwargs["h3_size"], "480x864")

    def test_cli_accepts_repeatable_avoid(self):
        with patch.object(sys, "argv", ["replica_pipeline", "smoke", "--pool", "pool", "--product-kit", "kit",
                                        "--out", "out", "--shots", "5", "--avoid", "one", "--avoid", "two"]), \
                patch("replica_pipeline.smoke.run_smoke", return_value={"passed": 5}) as run:
            self.assertEqual(pipeline.main(), 0)
        self.assertEqual(list(run.call_args.kwargs["avoid_batches"]), [Path("one"), Path("two")])

    def test_cli_forwards_h3_continuation_shot_limit(self):
        with patch.object(sys, "argv", ["replica_pipeline", "smoke", "--stages", "5", "--out", "out", "--shots", "5"]), \
                patch("replica_pipeline.smoke.continue_smoke", return_value={"pending": 0, "passed": 5, "requested": 5}) as resume:
            self.assertEqual(pipeline.main(), 0)
        resume.assert_called_once_with(Path("out"), shots=5)

    def test_scan_rechecks_old_detector_and_threshold(self):
        from replica_pipeline import smoke
        from replica_pipeline.video_qa import file_sha256

        with TemporaryDirectory() as directory:
            cache = Path(directory)
            source = cache / "source.mp4"
            source.write_bytes(b"source")
            digest = file_sha256(source)
            path = cache / digest / "SCAN.json"
            write_json(path, {"duration": 6, "cuts": [], "regions": {}})
            cuts = [{"t": 3, "score": .8}]
            segments = [{"t0": start, "t1": end, "kind": "product_demo"} for start, end in ((0, 3), (3, 6))]
            classification = {"segments": segments, "source_sha256": digest, "reviews": [{"provider": "codex:test"}]}
            with patch.object(smoke, "probe_source_video", return_value={"duration": 6}), \
                    patch.object(smoke, "detect_source_boundaries", return_value=cuts) as detect, \
                    patch.object(smoke, "_classify_pool_spans", return_value=classification):
                self.assertEqual(smoke.scan_video(source, cache, "auto")["segments"], segments)
                report = json.loads(path.read_text())
                self.assertEqual(report["detector"], "ffmpeg")
                self.assertEqual(report["threshold"], 0.15)
                smoke.scan_video(source, cache, "auto")
                detect.assert_called_once()
                for stale in ({"threshold": .2}, {"detector_version": 0}, {"detector": "hypit"}):
                    write_json(path, {**report, **stale})
                    smoke.scan_video(source, cache, "auto")
                    self.assertEqual(json.loads(path.read_text()), report)
                self.assertEqual(detect.call_count, 4)

    def test_long_pool_scan_classifies_cuts_in_bounded_batches(self):
        from replica_pipeline import smoke

        with TemporaryDirectory() as directory:
            cache = Path(directory)
            source = cache / "long.mp4"
            source.write_bytes(b"source")
            spans = [(i * 7, (i + 1) * 7) for i in range(24)]
            cuts = [{"t": left} for left, _ in spans[1:]]
            response = {"segment_kinds": ["product_demo"] * 11 + ["title_card"]}
            with patch.object(smoke, "probe_source_video", return_value={"duration": 168}), \
                    patch.object(smoke, "detect_source_boundaries", return_value=cuts), \
                    patch("replica_pipeline.smoke.extract_review_frame", return_value=source), \
                    patch("replica_pipeline.smoke.build_review_sheet", return_value=source), \
                    patch.object(smoke, "invoke_vlm", return_value=(response, "codex:test")) as judge:
                report = smoke.scan_video(source, cache, "auto")
                self.assertEqual(report["segments"][-1], {"t0": 161, "t1": 168, "kind": "title_card"})
                self.assertEqual(len(report["segments"]), 24)
                self.assertEqual(judge.call_count, 2)
                self.assertTrue(all(len(call.args[0]) <= 2 for call in judge.call_args_list))
                self.assertEqual(smoke.scan_video(source, cache, "auto"), report)
                self.assertEqual(judge.call_count, 2)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_historical_cut_drift_helper_detects_a_multi_cut_clip(self):
        from replica_pipeline import automation, reference_clip

        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=black:s=144x256:r=24:d=1[b];color=white:s=144x256:r=24:d=1[w];"
                            "[b][w]concat=n=2:v=1:a=0", "-c:v", "libx264", str(source)], check=True)
            with patch("replica_pipeline.hypit_bridge.has_hypit", return_value=True), \
                    patch("replica_pipeline.hypit_bridge._run_json", return_value={"candidates": []}), \
                    patch("replica_pipeline.hypit_bridge.build_source_overview"), \
                    patch("replica_pipeline.vlm_review.invoke_vlm", return_value=(
                        {"segment_kinds": ["product_demo"] * 2, "text_regions": [], "product_regions": []},
                        "codex:test")), patch.object(automation, "describe_source") as describe:
                from replica_pipeline.hypit_bridge import prepare_source
                prepare_source(film, source, use_hypit=True, transcribe=True, project_asr=True, extract_bgm=False)
                with self.assertRaises(automation.StageFailure) as failure:
                    automation._check_expected_cuts(film, 1)
            self.assertEqual(failure.exception.categories, ["source_cut_drift"])
            self.assertEqual(len(reference_clip.load_source_regions(film)["segments"]), 2)
            describe.assert_not_called()

    def test_seeded_selection_filters_and_uses_distinct_videos(self):
        from replica_pipeline import smoke

        candidates = [{
            "source": name, "source_sha256": name, "segments": [
                {"t0": 0, "t1": 1, "kind": "product_demo"},
                {"t0": 1, "t1": 3, "kind": "platform_endcard"},
                {"t0": 3, "t1": 6, "kind": "title_card"},
                {"t0": 6, "t1": 9, "kind": "other"},
                {"t0": 9, "t1": 25, "kind": "product_demo"},
            ],
        } for name in ("a.mp4", "b.mp4", "c.mp4")]
        first, rejected = smoke.select_samples(candidates, 2, 413)
        self.assertEqual((first, rejected), smoke.select_samples(list(reversed(candidates)), 2, 413))
        self.assertEqual(len({row["source"] for row in first}), 2)
        self.assertEqual({tuple(row["span"]) for row in first}, {(6, 9)})
        self.assertEqual({row["reason"] for row in rejected},
                         {"duration_out_of_range", "platform_endcard", "title_card"})

    def test_report_uses_structured_failure_categories(self):
        from replica_pipeline import smoke

        samples = [{"source": "a.mp4", "span": [0, 3], "film": "01-shot"},
                   {"source": "b.mp4", "span": [0, 3], "film": "02-shot"}]
        with TemporaryDirectory() as directory:
            batch = Path(directory)
            write_json(batch / "01-shot/qa/AUTORUN.json", {"verdict": "PASS", "stages": {}})
            write_json(batch / "02-shot/qa/AUTORUN.json", {
                "verdict": "FAIL", "failure_categories": ["framing", "identity"],
                "failure_category": "framing", "reason": "contains misleading caption words",
                "stages": {"5_h3": {"status": "fail", "attempts": {"S01": 2}}},
            })
            result = smoke.write_report(batch, samples, [])
            self.assertEqual(result["pass_rate"], 0.5)
            self.assertEqual(result["usable_pass_rate"], 0.5)
            self.assertEqual(result["selected_pass_rate"], 0.5)
            self.assertEqual(result["failure_counts"], {"framing": 1, "identity": 1})
            self.assertIn("framing", (batch / "SMOKE-REPORT.md").read_text())

    def test_bounded_h3_continuation_keeps_the_reviewed_subset_on_resume(self):
        from replica_pipeline import smoke

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool, kit, batch = root / "pool", root / "kit", root / "out"
            pool.mkdir()
            sources = [pool / f"{name}.mp4" for name in ("a", "b", "c", "d")]
            for source in sources:
                source.touch()
            config = {"shots": 4, "seed": 83, "provider": "auto", "h3_size": "480x864"}
            kit_doc = {"kit": str(kit)}

            def scan(source, *_):
                return {"source": str(source), "source_sha256": source.name,
                        "segments": [{"t0": 1, "t1": 4, "kind": "product_demo"}]}

            def run(film, **options):
                h3 = options.get("resume_after") == 4
                upstream_pass = film.name != "01-shot"
                stages = {"4_stills": {"status": "pass" if upstream_pass else "fail", "attempts": 1}}
                if h3:
                    self.assertTrue(upstream_pass)
                    stages["5_h3"] = {"status": "pass", "attempts": 1}
                else:
                    state = pipeline.blank_state(film.name)
                    state["stages"]["4_stills"]["status"] = stages["4_stills"]["status"]
                    pipeline.save(film, state)
                write_json(film / smoke.REPORT_NAME, {"verdict": "PASS" if upstream_pass else "FAIL",
                                                     "stages": stages, "through_stage": 5 if h3 else 4})

            with patch.object(smoke, "load_product_kit", return_value=kit_doc), \
                    patch.object(smoke, "scan_video", side_effect=scan), \
                    patch.object(smoke, "_precheck_sample", return_value={"decision": "continuous", "feasibility": "feasible"}), \
                    patch.object(smoke, "_clip_sample", side_effect=lambda out, sample: out / sample["film"] / "source.mp4"), \
                    patch.object(smoke, "autorun", side_effect=run) as runner:
                smoke._run_smoke(pool, kit, batch, stages="1-4", **config)
                runner.reset_mock()
                report = smoke._continue_saved_smoke(batch, json.loads((batch / smoke.BATCH_CONFIG).read_text()), shots=2)
                self.assertEqual((report["requested"], report["selected"], report["passed"]), (2, 2, 2))
                self.assertEqual([call.args[0].name for call in runner.call_args_list], ["02-shot", "03-shot"])
                self.assertEqual([call.kwargs["resume_after"] for call in runner.call_args_list], [4, 4])
                with self.assertRaisesRegex(ValueError, "different shot limit"):
                    smoke._continue_saved_smoke(batch, json.loads((batch / smoke.BATCH_CONFIG).read_text()), shots=3)
                runner.reset_mock()
                report_again = smoke._continue_saved_smoke(batch, json.loads((batch / smoke.BATCH_CONFIG).read_text()))
                self.assertEqual(report_again["samples"], report["samples"])
                self.assertEqual([call.args[0].name for call in runner.call_args_list], ["02-shot", "03-shot"])


    def test_smoke_resume_keeps_samples_and_waits_for_active_h3(self):
        from replica_pipeline import smoke

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool, kit, batch = root / "pool", root / "kit", root / "out"
            pool.mkdir()
            for name in ("a.mp4", "b.mp4"):
                (pool / name).touch()

            def scan(source, cache, provider):
                return {"source": str(source), "source_sha256": source.name,
                        "segments": [{"t0": 1, "t1": 4, "kind": "product_demo"}]}

            def clip(batch, sample):
                return batch / sample["film"] / "source.mp4"

            def run(film, **kwargs):
                task = film / "tasks/S01.task.json"
                if not task.exists():
                    self.assertEqual(json.loads((film / smoke.MOTION_CONFIG_NAME).read_text())["h3_size"],
                                     {"width": 480, "height": 864})
                if film.name == "01-shot" and not task.exists():
                    write_json(task, {"state": "PROCESSING", "task_id": "active"})
                    write_json(film / smoke.REPORT_NAME, {"verdict": "FAIL"})
                else:
                    write_json(task, {"state": "FAILED", "task_id": "finished"})
                    write_json(film / smoke.REPORT_NAME, {"verdict": "PASS"})

            with patch.object(smoke, "load_product_kit", return_value={}), \
                    patch.object(smoke, "scan_video", side_effect=scan) as scans, \
                    patch.object(smoke, "_precheck_sample", return_value={"decision": "continuous", "feasibility": "feasible"}), \
                    patch.object(smoke, "_clip_sample", side_effect=clip), \
                    patch.object(smoke, "autorun", side_effect=run) as runner:
                options = {"shots": 2, "seed": 83, "provider": "auto", "h3_size": "480x864"}
                first = smoke._run_smoke(pool, kit, batch, **options)
                self.assertEqual([row["verdict"] for row in first["samples"]], ["FAIL", "PENDING"])
                self.assertEqual(runner.call_count, 1)
                second = smoke._run_smoke(pool, kit, batch, **options)
                self.assertEqual(second["pass_rate"], 1)
                self.assertEqual(scans.call_count, 2)
                self.assertEqual([call.args[0].name for call in runner.call_args_list],
                                 ["01-shot", "01-shot", "02-shot"])
                self.assertEqual([row["source"] for row in first["samples"]],
                                 [row["source"] for row in second["samples"]])
                plan_path = batch / smoke.BATCH_PLAN
                old_plan = json.loads(plan_path.read_text())
                del old_plan["cut_detection"]
                write_json(plan_path, old_plan)
                with self.assertRaisesRegex(ValueError, "saved smoke plan uses different cut detection"):
                    smoke._run_smoke(pool, kit, batch, **options)
                self.assertEqual(runner.call_count, 3)


if __name__ == "__main__":
    unittest.main()
