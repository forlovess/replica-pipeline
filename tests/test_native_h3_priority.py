"""Native-H3-first: spoken normalize, TTS opt-in, hard-cap best-effort accept."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import asr_verify, assemble_tools, spoken_normalize, tts_doubao, tts_fallback
from replica_pipeline.script_lint import speech_chars
from replica_pipeline.video_qa import file_sha256


def _write(path: Path, payload: dict | list | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _silent_mp4(path: Path, sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=320x560:d={sec}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        check=True,
    )


class SpokenNormalizeTests(unittest.TestCase):
    def test_polyphone_and_safety_rewrite_without_false_positives(self):
        self.assertEqual(spoken_normalize.normalize_spoken("肩带能调，长短能调"), "肩带可调节，可调节")
        self.assertEqual(spoken_normalize.normalize_spoken("背带好调"), "背带好调节")
        self.assertEqual(spoken_normalize.normalize_spoken("上学通勤都行"), "日常通勤都行")
        self.assertEqual(spoken_normalize.normalize_spoken("调节肩带，低调好看"), "调节肩带，低调好看")
        self.assertEqual(spoken_normalize.normalize_spoken("好调节了"), "好调节了")
        # Phrase rules must not rematch inside already-normalized 可调节.
        self.assertEqual(spoken_normalize.normalize_spoken("肩带可调节，长短可调节"), "肩带可调节，长短可调节")
        self.assertEqual(spoken_normalize.normalize_spoken(spoken_normalize.normalize_spoken("肩带能调")), "肩带可调节")

    def test_film_normalize_aligns_plan_and_stage6_captions(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            _write(film / "qa/REBEAT-PLAN.json", {"shots": [
                {"id": "S01", "sec": 2.0, "spoken": "肩带能调，适合上学", "vo": "肩带能调，适合上学"},
            ]})
            _write(film / "qa/VO-REMAKE.md", "# VO-REMAKE\nS01: 肩带能调，适合上学\n")
            result = spoken_normalize.normalize_film_spoken(film)
            self.assertIn("S01", result["changed_shots"])
            plan = json.loads((film / "qa/REBEAT-PLAN.json").read_text())
            self.assertEqual(plan["shots"][0]["spoken"], "肩带可调节，适合日常")
            remake = (film / "qa/VO-REMAKE.md").read_text()
            self.assertIn("肩带可调节，适合日常", remake)
            phrases = assemble_tools._default_phrases_for_shot(film, plan["shots"][0])
            caption = "".join(p["spoken"] for p in phrases)
            self.assertEqual(speech_chars(caption), speech_chars("肩带可调节，适合日常"))
            _, prompt, expected, _ = asr_verify._inputs(film, "S01")
            self.assertEqual(expected, "肩带可调节，适合日常")
            self.assertTrue(str(prompt).endswith("REBEAT-PLAN.json"))


class TtsOptInTests(unittest.TestCase):
    def tearDown(self):
        tts_fallback.set_tts_fallback_enabled(False)

    def test_default_mode_never_triggers_tts_or_say(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            meaning = {
                "cer": 0.6, "coverage": 0.3, "recognized": "中广景迷你款乱码",
                "expected_spoken": "你好", "issues": ["added spoken words: 中 广 景"],
            }
            _write(film / "qa/H3-MEANING.json", {"shots": {"S01": meaning}})
            _write(film / "qa/CANDIDATES.json", {"shots": {"S01": {"items": [
                {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["x"]},
                {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["y"]},
            ]}}})
            task = {
                "failure_categories": ["asr_meaning"],
                "candidate_visual_review": {"status": "PASS"},
                "download_sha256": "a" * 64,
            }
            self.assertFalse(tts_fallback.tts_fallback_enabled())
            self.assertFalse(tts_fallback.should_trigger_tts_fallback(film, "S01", task))
            with patch.object(tts_doubao, "configured", return_value=True):
                self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S01", used=5, cap=5))
            with self.assertRaises(tts_doubao.DoubaoTTSError) as caught:
                tts_fallback.apply_tts_fallback(film, "S01")
            self.assertIn("disabled", str(caught.exception).lower())
            forced = tts_fallback.maybe_force_host_tts(
                film, "S02", film / "shots" / "S02.mp4", {}, "HOST", "S01",
            )
            self.assertIsNone(forced)

    def test_explicit_enable_tts_fallback_unlocks_triggers(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            meaning = {
                "cer": 0.6, "coverage": 0.3, "recognized": "中广景迷你款乱码",
                "expected_spoken": "你好", "issues": ["added spoken words: 中 广 景"],
            }
            _write(film / "qa/H3-MEANING.json", {"shots": {"S01": meaning}})
            task = {
                "failure_categories": ["asr_meaning"],
                "candidate_visual_review": {"status": "PASS"},
                "download_sha256": "a" * 64,
            }
            tts_fallback.set_tts_fallback_enabled(True)
            self.assertTrue(tts_fallback.tts_fallback_enabled())
            self.assertTrue(tts_fallback.should_trigger_tts_fallback(film, "S01", task))

    def test_phoneme_hook_is_noop_by_default(self):
        self.assertEqual(tts_doubao.apply_phoneme_hints("肩带可调节"), "肩带可调节")
        wrapped = tts_doubao.apply_phoneme_hints("肩带可调节", hints={"调节": "tiao2jie2"})
        self.assertIn("<phoneme", wrapped)
        self.assertIn("调节", wrapped)


class H3BestEffortTests(unittest.TestCase):
    def tearDown(self):
        tts_fallback.set_tts_fallback_enabled(False)

    def test_hard_cap_accepts_mild_native_h3_without_tts_or_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ("shots", "tasks", "qa", "candidates/S01", "prompts"):
                (film / folder).mkdir(parents=True, exist_ok=True)
            _silent_mp4(film / "shots" / "S01.mp4", sec=1.0)
            cand = film / "candidates" / "S01" / "take-a.mp4"
            _silent_mp4(cand, sec=1.0)
            task = {
                "state": "DOWNLOADED",
                "acceptance": "FAIL",
                "download_sha256": file_sha256(cand),
                "sha256": file_sha256(cand),
                "failure_categories": ["asr_meaning"],
                "candidate_visual_review": {"status": "PASS"},
                "duration_requested": 1.0,
            }
            task_path = film / "candidates" / "S01" / "take-a.task.json"
            _write(task_path, task)
            mild = {
                "verdict": "FAIL",
                "cer": 0.08,
                "coverage": 0.92,
                "recognized": "拉链内袋",
                "expected_spoken": "拉链内袋",
                "issues": ["minor ASR drift"],
                "blocking_issues": [],
                "video_sha256": file_sha256(cand),
                "asr_sha256": "b" * 64,
                "asr_path": "qa/asr/S01.json",
            }
            _write(film / "qa/H3-MEANING.json", {"shots": {"S01": mild}})
            _write(film / "qa/asr/S01.json", {
                "segments": [{"text": "拉链内袋"}],
                "video_sha256": file_sha256(cand),
            })
            _write(film / "qa/CANDIDATES.json", {"shots": {"S01": {"items": [{
                "candidate_id": "take-a",
                "video": str(cand.relative_to(film)),
                "task": str(task_path.relative_to(film)),
                "failure_categories": ["asr_meaning"],
                "visual_status": "PASS",
                "visual_issues": [],
                "issues": ["minor ASR drift"],
                "coverage": 0.92,
                "cer": 0.08,
            }]}}})
            plan_path = film / "qa/REBEAT-PLAN.json"
            _write(plan_path, {"shots": [{
                "id": "S01", "sec": 1.0, "spoken": "拉链内袋", "role": "HOST",
                "beat": {}, "generation_mode": {"mode": "beat"},
            }]})
            _write(film / "qa/AUTORUN.json", {"film": str(film), "verdict": "RUNNING", "shots": {
                "S01": {"status": "failed", "video_status": "failed", "still_status": "passed",
                        "stage": "h3_video", "stop_reason": "attempts exhausted"},
            }, "stages": {}})
            (film / "prompts" / "S01.txt").write_text("<HOST><d>拉链内袋</d>\n", encoding="utf-8")

            def fake_verify(film_path, shot, **kwargs):
                video = film_path / "shots" / f"{shot}.mp4"
                sha = file_sha256(video)
                asr = film_path / "qa/asr" / f"{shot}.json"
                asr.parent.mkdir(parents=True, exist_ok=True)
                _write(asr, {"segments": [{"text": "拉链内袋"}], "video_sha256": sha})
                plan = film_path / "qa/REBEAT-PLAN.json"
                entry = {
                    "verdict": "FAIL",
                    "issues": ["minor ASR drift"],
                    "blocking_issues": [],
                    "minor_issues": [],
                    "unknown_checks": [],
                    "coverage": 0.92,
                    "cer": 0.08,
                    "policy_version": 1,
                    "policy_sha256": "p" * 64,
                    "asr_sha256": file_sha256(asr),
                    "video_sha256": sha,
                    "prompt_sha256": file_sha256(plan),
                    "asr_path": str(asr.relative_to(film_path)),
                    "expected_spoken": "拉链内袋",
                    "recognized": "拉链内袋",
                }
                asr_verify.write_meaning(film_path, shot, entry)
                return entry

            with patch.object(tts_fallback, "verify_shot_meaning", side_effect=fake_verify), \
                    patch.object(tts_fallback, "review_shot", return_value={
                        "status": "PASS", "issues": [], "failure_categories": [],
                        "blocking_issues": [], "minor_issues": [], "unknown_checks": [],
                        "policy_version": 1, "policy_sha256": "p" * 64,
                    }), \
                    patch.object(tts_fallback, "record_shot_review", return_value=None), \
                    patch.object(tts_fallback, "ensure_voice_lock", return_value={"wav": "qa/voice-lock/S01.wav"}), \
                    patch.object(tts_fallback, "apply_tts_fallback") as mock_tts:
                result = tts_fallback.apply_h3_best_effort(film, "S01", provider="openai")
                mock_tts.assert_not_called()

            self.assertTrue(result["ok"])
            self.assertEqual(result["audio_source"], "h3_best_effort")
            self.assertTrue(result["mild_asr_accepted"])
            meaning = json.loads((film / "qa/H3-MEANING.json").read_text())["shots"]["S01"]
            self.assertEqual(meaning["verdict"], "PASS")
            self.assertTrue(meaning["mild_asr_accepted"])
            self.assertEqual(meaning["audio_source"], "h3_best_effort")
            report = json.loads((film / "qa/AUTORUN.json").read_text())
            self.assertEqual(report["shots"]["S01"]["audio_source"], "h3_best_effort")
            self.assertTrue(report["shots"]["S01"]["mild_asr_accepted"])
            self.assertEqual(report["shots"]["S01"]["status"], "passed")
            # No VO repair / 4_stills rollback artifacts.
            self.assertFalse((film / "qa/PIPELINE.json").is_file() and
                             "vo_pronunciation_repair" in json.loads((film / "qa/PIPELINE.json").read_text()))
            errors = asr_verify.validate_meaning_lock_data(film, [{"id": "S01"}])
            self.assertEqual(errors, [])

    def test_h3_grid_duration_ok_for_short_script_shots(self):
        from replica_pipeline import beats, h3_submit, shot_review
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            video = film / "shots" / "S03.mp4"
            # Night-batch S03: planned 0.958s, H3 returned 1.625s (delta 0.667 <= 0.75).
            _silent_mp4(video, sec=1.625)
            planned = 0.958333
            self.assertTrue(h3_submit._subclip_duration_ok(
                video, 1.625, planned, spoken=True))
            # Script whole-shot path: H3 grid match is accepted even above 1.25x.
            self.assertTrue(beats.stage6_trimable(planned, 1.625))
            self.assertTrue(h3_submit._duration_matches(video, 1.625, planned))
            # VLM beat review must not hard-fail solely on that grid overrun.
            inputs = {
                "beat": {"t0": 0.0, "t1": planned, "product_visible": True,
                         "shot_size": "medium", "subject": "bag", "intent": "show",
                         "action_category": "hold", "visual_hook_type": "",
                         "presenter_visible": True, "opening_composition": ""},
                "closeness": "other", "strict_hook": False, "actual_sec": 1.625,
                "generated_times": [0.0, 0.3, 0.6, 0.9, 1.2, 1.5], "size": {},
            }
            scale = {"mode": "detail", "carry": "not_worn", "measurements": [],
                     "bottom_above_waist": None}
            evidence = {
                **dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
                "opening_composition_match": True, "shot_size_delta": 0,
                "identity_ok": [True] * 6, "scale": [scale] * 6, "issues": [],
                "product_visible": [True] * 6,
            }
            self.assertEqual(shot_review.beat_decision(evidence, inputs)["status"], "PASS")
            self.assertNotIn(
                "beat_duration",
                shot_review.beat_decision(evidence, inputs)["failure_categories"],
            )
            # Far overruns without grid/slack still fail.
            _silent_mp4(video, sec=3.0)
            self.assertFalse(h3_submit._subclip_duration_ok(
                video, 3.0, planned, spoken=True))
            self.assertFalse(beats.stage6_trimable(planned, 3.0))

    def test_mild_asr_part_does_not_lock_subclip_stitch_retiming(self):
        """mild_asr_accepted parts stay retime-eligible so stitch can hit planned duration."""
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            videos = []
            # Part1 exact; part2 mild overrun that still fits 0.85–1.15x tempo when fitted.
            for index, (sec, mild) in enumerate([(2.0, False), (3.2, True)], 1):
                take = film / f"part-{index}"
                take.mkdir(parents=True)
                video = take / "video.mp4"
                _silent_mp4(video, sec=sec)
                digest = file_sha256(video)
                _write(take / "asr.json", {"segments": [{"text": "ok"}], "video_sha256": digest})
                task = {
                    "acceptance": "PASS", "download_sha256": digest, "sha256": digest,
                    "mild_asr_accepted": mild,
                    "audio_source": "h3_best_effort" if mild else "h3",
                }
                _write(take / "take.task.json", task)
                videos.append(video)
            # Mimic _generate_subclip_chain's passed-set construction.
            passed = set()
            for i, part_video in enumerate(videos, 1):
                take_state = json.loads(part_video.with_name("take.task.json").read_text())
                mild = bool(take_state.get("mild_asr_accepted")
                            or take_state.get("audio_source") == "h3_best_effort")
                if part_video.with_name("asr.json").is_file() and not mild:
                    passed.add(i)
            self.assertEqual(passed, {1})
            out = film / "stitched.mp4"
            # If mild part stayed locked, stitch would raise "retiming would change passed ASR".
            durations = h3_submit._stitch_subclips(
                videos, out, 5.0, {"width": 480, "height": 864},
                planned_parts=[2.0, 3.0], asr_passed=passed, retryable={1, 2},
            )
            self.assertTrue(out.is_file())
            self.assertAlmostEqual(sum(durations), 5.0, places=1)
            # When every part is ASR-passed, chain-wide tempo may still retime to the plan
            # instead of hard-locking (which previously looped on "retiming would change passed ASR").
            locked = film / "locked.mp4"
            locked_durations = h3_submit._stitch_subclips(
                videos, locked, 5.0, {"width": 480, "height": 864},
                planned_parts=[2.0, 3.0], asr_passed={1, 2}, retryable={1, 2},
            )
            self.assertTrue(locked.is_file())
            self.assertAlmostEqual(sum(locked_durations), 5.0, places=1)

    def test_failed_isolate_retries_duration_keep_before_skip(self):
        """AUTORUN failed isolates must still try duration-grid keep after gate relax."""
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ("shots", "tasks", "qa"):
                (film / folder).mkdir(parents=True, exist_ok=True)
            _write(film / "qa" / "AUTORUN.json", {
                "film": str(film), "verdict": "FAIL", "shots": {
                    "S03": {"status": "failed", "video_status": "failed", "video_attempts": 4},
                },
            })
            _write(film / "qa" / "SHOT-FAILURES.json", {"shots": {}})
            video = film / "shots" / "S03.mp4"
            _silent_mp4(video, sec=1.625)
            digest = file_sha256(video)
            _write(film / "tasks" / "S03.task.json", {
                "shot": "S03", "acceptance": "FAIL", "failure_categories": ["duration"],
                "acceptance_error": "S03: decoded duration 1.625s disagrees with 0.958333s",
                "state": "NEEDS_ACCEPTANCE", "download_sha256": digest, "sha256": digest,
                "file": str(video),
            })
            row = {
                "id": "S03", "sec": 0.958333, "spoken": "开箱", "role": "HOST",
                "beat": {"t0": 0.0, "t1": 0.958333, "shot_size": "medium", "product_visible": True},
                "closeness": "other", "generation_mode": {"mode": "beat"},
            }
            with patch.object(h3_submit, "_submission_lock",
                              side_effect=lambda _film: __import__("contextlib").nullcontext()), \
                    patch.object(h3_submit, "pipeline_require", return_value=None), \
                    patch.object(h3_submit, "_plan_rows", return_value=[row]), \
                    patch.object(h3_submit, "active_task_guard", return_value=None), \
                    patch.object(h3_submit, "motion_config",
                                 return_value={"h3_size": {"width": 480, "height": 864}}), \
                    patch.object(h3_submit, "accepted_shot_errors", return_value=["duration"]), \
                    patch.object(h3_submit, "_try_accept_duration_grid_take", return_value=True) as keep, \
                    patch.object(h3_submit, "apply_h3_best_effort") as best, \
                    patch.object(h3_submit, "load_candidates", return_value={"shots": {}}), \
                    patch("replica_pipeline.automation.mark_shot_passed") as marked:
                result = h3_submit.generate(film, shots=["S03"], provider="auto")
            keep.assert_called_once()
            best.assert_not_called()
            marked.assert_called()
            self.assertTrue(result.get("ok"))

    def test_stitched_subclip_skips_secondary_vlm_asr(self):
        """After every part PASS, stitch accept must not re-run strict whole-shot VLM/ASR."""
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ("shots", "tasks", "qa/asr", "prompts"):
                (film / folder).mkdir(parents=True, exist_ok=True)
            video = film / "shots" / "S05.mp4"
            _silent_mp4(video, sec=4.0)
            digest = file_sha256(video)
            chain = {
                "plan_sha256": "p" * 64, "base_seed": 83,
                "parts": [{"attempt": 0, "task_sha256": "a" * 64},
                          {"attempt": 1, "task_sha256": "b" * 64}],
            }
            _write(film / "tasks" / "S05.task.json", {
                "shot": "S05", "acceptance": "FAIL",
                "failure_categories": ["asr_meaning", "identity"],
                "acceptance_error": "S05: ASR meaning failed: changed words: 绒 → 乳",
                "state": "NEEDS_ACCEPTANCE", "download_sha256": digest, "sha256": digest,
                "file": str(video), "subclip_chain": chain, "generation_version": 15,
                "generic_carry": True, "h3_size": {"width": 480, "height": 864},
            })
            meaning = {
                "verdict": "FAIL", "issues": ["changed words: 绒 → 乳", "added spoken words: 人"],
                "blocking_issues": [{"check": "asr_meaning", "evidence": "changed words: 绒 → 乳"}],
                "minor_issues": [], "unknown_checks": [], "coverage": 0.95, "cer": 0.05,
                "policy_version": 1, "policy_sha256": "p" * 64, "asr_sha256": "c" * 64,
                "video_sha256": digest, "expected_spoken": "毛绒", "recognized": "毛乳人",
            }
            with patch.object(h3_submit, "pipeline_require", return_value=None), \
                    patch.object(h3_submit, "voice_requirements", return_value=("HOST", "S01", None)), \
                    patch.object(h3_submit, "shot_row", return_value={
                        "id": "S05", "sec": 4.0, "spoken": "毛绒", "role": "HOST",
                        "beat": {"t0": 0, "t1": 4}, "closeness": "other",
                    }), \
                    patch.object(h3_submit, "_chain_parts_trustworthy", return_value=True), \
                    patch.object(h3_submit, "_planned_shot_sec", return_value=4.0), \
                    patch.object(h3_submit, "_duration_matches", return_value=True), \
                    patch.object(h3_submit, "has_audio_stream", return_value=True), \
                    patch.object(h3_submit, "verify_shot_meaning", return_value=meaning), \
                    patch.object(h3_submit, "review_shot") as review, \
                    patch.object(h3_submit, "_check_downloaded_shot") as strict, \
                    patch.object(h3_submit, "mark_audio_source", return_value=None), \
                    patch.object(asr_verify, "write_meaning", return_value=None), \
                    patch.object(asr_verify, "is_garble_speech_failure", return_value=False):
                    def fake_finish(film_path, shot_id, state, role, bootstrap):
                        state.update(acceptance="PASS", state="DOWNLOADED",
                                     file=str(film_path / "shots" / f"{shot_id}.mp4"))
                        h3_submit._save_task(film_path / "tasks" / f"{shot_id}.task.json", state)
                        return None

                    with patch.object(h3_submit, "_finish_acceptance", side_effect=fake_finish):
                        result = h3_submit.accept_downloaded_shot(film, "S05", vlm_provider="auto")
            review.assert_not_called()
            strict.assert_not_called()
            self.assertTrue(result["ok"])
            self.assertTrue(result.get("part_trusted"))
            accepted = json.loads((film / "tasks" / "S05.task.json").read_text())
            self.assertEqual(accepted["acceptance"], "PASS")
            self.assertEqual(accepted["audio_source"], "h3_best_effort")
            self.assertTrue(accepted["mild_asr_accepted"])
            self.assertTrue(accepted.get("part_trusted_stitch"))
            vlock = json.loads((film / "qa" / "H3-VISUAL-LOCK.json").read_text())["shots"]["S05"]
            self.assertEqual(vlock["status"], "PASS")
            self.assertTrue(vlock.get("part_trusted_stitch"))
            # Stage-5 rebind must not re-run strict VLM/ASR on part-trusted stitch.
            asr_path = film / "qa" / "asr" / "S05.json"
            _write(asr_path, {"passages": [{"text": "毛乳人"}]})
            asr_sha = file_sha256(asr_path)
            accepted["acceptance_asr_sha256"] = asr_sha
            _write(film / "tasks" / "S05.task.json", accepted)
            _write(film / "qa" / "H3-MEANING.json", {"shots": {"S05": {
                **meaning, "verdict": "PASS", "asr_path": "qa/asr/S05.json",
                "asr_sha256": asr_sha, "expected_spoken": "毛绒",
            }}})
            row = {"id": "S05", "sec": 4.0, "spoken": "毛绒", "role": "HOST",
                   "beat": {"t0": 0, "t1": 4}, "closeness": "other"}
            with patch.object(h3_submit, "_validate_task_inputs", return_value=None), \
                    patch.object(h3_submit, "rebind_beat_review") as rebind_vlm, \
                    patch.object(h3_submit, "verify_shot_meaning") as verify, \
                    patch.object(h3_submit, "accepted_shot_errors", return_value=[]):
                h3_submit._rebind_passed_beat(film, row, provider="auto")
            rebind_vlm.assert_not_called()
            verify.assert_not_called()

    def test_subclip_reuses_prior_mild_pass_across_scope_drift(self):
        """When part_modes/prompt digest drifts, still reuse a prior mild PASS take."""
        from replica_pipeline import h3_submit, subclip_plan
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots/candidates/S05/subclips/part-1").mkdir(parents=True)
            part = {"sec": 2.0, "spoken": "肩带可调", "job": "Hold product."}
            row = {
                "id": "S05", "sec": 2.0, "spoken": "肩带可调", "role": "HOST",
                "beat": {"shot_size": "medium"}, "generation_mode": {"mode": "beat"},
                "closeness": "other",
            }
            old = film / "shots/candidates/S05/subclips/part-1/old-scope/take-03"
            old.mkdir(parents=True)
            video = old / "video.mp4"
            _silent_mp4(video, sec=2.0)
            digest = file_sha256(video)
            last = old / "part-1-last.jpg"
            last.write_bytes(b"\xff\xd8\xff\xd9")
            asr = old / "asr.json"
            _write(asr, {"segments": [{"text": "肩带可调节"}], "video_sha256": digest})
            part_sha = subclip_plan.digest(part)
            task = {
                "shot": "S05", "part": 1, "attempt": 2, "acceptance": "PASS",
                "state": "DOWNLOADED", "technical_decode": "PASS",
                "mild_asr_accepted": True, "audio_source": "h3_best_effort",
                "download_sha256": digest, "sha256": digest,
                "asr_sha256": file_sha256(asr), "last_frame_sha256": file_sha256(last),
                "part_sha256": part_sha, "frame_sha256": "f" * 64,
                "mode": "i2v", "generation_version": 15, "prompt_sha256": "p" * 64,
                "seed": 99, "base_seed": 20029, "h3_size": {"width": 480, "height": 864},
                "image_sha256": "i" * 64, "voice_sha256": "v" * 64,
                "speech_pace": "normal", "duration_requested": 2.0,
                "generation_mode": {"mode": "beat"}, "generic_carry": True,
                "review": "qa/vlm-raw/fake.json",
            }
            _write(old / "take.task.json", task)
            _write(film / "qa/vlm-raw/fake.json", {
                "inputs": {"x": 1}, "response": {"ok": True},
            })
            scopes = [(film / "shots/candidates/S05/subclips/part-1/new-scope",
                       {"mode": "ref2v", "generation_version": 8,
                        "h3_size": {"width": 480, "height": 864}})]
            with patch.object(h3_submit, "_subclip_scopes", return_value=scopes), \
                    patch.object(h3_submit, "_checked_subclip_take", return_value=last) as checked, \
                    patch.object(h3_submit, "_subclip_speech_pace", return_value="normal"):
                receipt, attempts = h3_submit._generate_subclip_part(
                    film, row, part, 1, "plan", [film / "qa/x.jpg"], None,
                    {"mode": "ref2v", "h3_size": {"width": 480, "height": 864},
                     "generation_version": 8}, 83, "auto",
                )
            self.assertEqual(attempts, [])
            self.assertEqual(receipt["attempt"], 2)
            self.assertIn("old-scope", receipt["take_path"])
            checked.assert_called_once()

    def test_subclip_best_effort_accepts_mild_asr_take(self):
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ("shots", "tasks", "qa", "prompts"):
                (film / folder).mkdir(parents=True, exist_ok=True)
            part = {"sec": 2.0, "spoken": "上班逛商场", "job": "Hold product."}
            row = {
                "id": "S05", "sec": 2.0, "spoken": "上班逛商场", "role": "HOST",
                "beat": {"shot_size": "medium"}, "generation_mode": {"mode": "beat"},
                "closeness": "other",
            }
            take = film / "shots/candidates/S05/subclips/part-1/scope/take-01"
            take.mkdir(parents=True)
            video = take / "video.mp4"
            _silent_mp4(video, sec=2.0)
            digest = file_sha256(video)
            _write(take / "asr.json", {
                "segments": [{"text": "上班逛沙场"}],
                "video_sha256": digest,
            })
            task = {
                "shot": "S05", "part": 1, "attempt": 0, "acceptance": "FAIL",
                "failure_categories": ["asr_meaning"],
                "acceptance_error": "subclip ASR failed: changed words: 商 → 沙",
                "download_sha256": digest, "sha256": digest, "asr_sha256": "a" * 64,
                "mode": "ref2v", "base_seed": 1, "seed": 1,
            }
            _write(take / "take.task.json", task)
            scopes = [(take.parent, {"mode": "ref2v", "generation_version": 7})]
            with patch.object(h3_submit, "_review_subclip", return_value=None), \
                    patch.object(h3_submit, "_subclip_asr",
                                 return_value=asr_verify.compare_meaning(
                                     "上班逛商场", "上班逛沙场", strict_additions=True)):
                receipt, _attempts = h3_submit._try_accept_subclip_best_effort(
                    film, row, part, 1, "plan", [film / "qa/x.jpg"], None,
                    {"mode": "ref2v", "h3_size": {"width": 480, "height": 864}}, 1, "auto",
                    part_mode=None, scopes=scopes, attempts=[],
                )
            self.assertIsNotNone(receipt)
            accepted = json.loads((take / "take.task.json").read_text())
            self.assertEqual(accepted["acceptance"], "PASS")
            self.assertEqual(accepted["audio_source"], "h3_best_effort")
            self.assertTrue(accepted["mild_asr_accepted"])

    def test_low_motion_loop_blocks_subclip_best_effort(self):
        """Visual low_motion_loop must never promote via h3_best_effort."""
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots/candidates/S05/subclips/part-2/scope").mkdir(parents=True)
            (film / "qa").mkdir(parents=True)
            row = {
                "id": "S05", "sec": 3.2, "spoken": "日常或出去玩，你会怎么搭？", "role": "HOST",
                "beat": {"shot_size": "medium", "product_visible": True},
                "generation_mode": {"mode": "beat"}, "closeness": "other",
            }
            part = {"sec": 3.2, "spoken": row["spoken"], "job": "Slip one strap onto the shoulder."}
            take = film / "shots/candidates/S05/subclips/part-2/scope/take-01"
            take.mkdir(parents=True)
            video = take / "video.mp4"
            _silent_mp4(video, sec=3.2)
            digest = file_sha256(video)
            _write(take / "asr.json", {"segments": [{"text": row["spoken"]}], "video_sha256": digest})
            _write(take / "take.task.json", {
                "shot": "S05", "part": 2, "attempt": 0, "acceptance": "FAIL",
                "failure_categories": ["asr_meaning"],
                "download_sha256": digest, "sha256": digest, "asr_sha256": "a" * 64,
                "mode": "i2v", "base_seed": 1, "seed": 1,
            })
            scopes = [(take.parent, {"mode": "i2v", "generation_version": 7})]

            def fail_loop(*_args, **_kwargs):
                raise h3_submit.AttemptFailed(
                    "subclip visual review failed: low_motion_loop",
                    "subclip_visual", "low_motion_loop")

            with patch.object(h3_submit, "_review_subclip", side_effect=fail_loop), \
                    patch.object(h3_submit, "_subclip_asr",
                                 return_value={"verdict": "FAIL", "issues": ["added spoken words: 人"],
                                               "coverage": 0.9, "cer": 0.05}):
                receipt, _attempts = h3_submit._try_accept_subclip_best_effort(
                    film, row, part, 2, "plan", [film / "qa/x.jpg"], None,
                    {"mode": "i2v", "h3_size": {"width": 480, "height": 864}}, 1, "auto",
                    part_mode="i2v", scopes=scopes, attempts=[],
                )
            self.assertIsNone(receipt)
            self.assertEqual(json.loads((take / "take.task.json").read_text())["acceptance"], "FAIL")

    def test_structure_hallucination_blocks_subclip_best_effort(self):
        """Visual structure_hallucination must never promote via h3_best_effort."""
        from replica_pipeline import h3_submit
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots/candidates/S05/subclips/part-2/scope").mkdir(parents=True)
            (film / "qa").mkdir(parents=True)
            row = {
                "id": "S05", "sec": 3.2, "spoken": "日常或出去玩，你会怎么搭？", "role": "HOST",
                "beat": {"shot_size": "medium", "product_visible": True},
                "generation_mode": {"mode": "beat"}, "closeness": "other",
            }
            part = {
                "sec": 3.2, "spoken": row["spoken"],
                "job": "Place both original shoulder straps over the shoulders and wear the bag on the back briefly.",
            }
            take = film / "shots/candidates/S05/subclips/part-2/scope/take-01"
            take.mkdir(parents=True)
            video = take / "video.mp4"
            _silent_mp4(video, sec=3.2)
            digest = file_sha256(video)
            _write(take / "asr.json", {"segments": [{"text": row["spoken"]}], "video_sha256": digest})
            _write(take / "take.task.json", {
                "shot": "S05", "part": 2, "attempt": 0, "acceptance": "FAIL",
                "failure_categories": ["asr_meaning"],
                "download_sha256": digest, "sha256": digest, "asr_sha256": "a" * 64,
                "mode": "i2v", "base_seed": 1, "seed": 1,
            })
            scopes = [(take.parent, {"mode": "i2v", "generation_version": 7})]

            def fail_structure(*_args, **_kwargs):
                raise h3_submit.AttemptFailed(
                    "subclip visual review failed: structure_hallucination",
                    "subclip_visual", "structure_hallucination")

            with patch.object(h3_submit, "_review_subclip", side_effect=fail_structure), \
                    patch.object(h3_submit, "_subclip_asr",
                                 return_value={"verdict": "FAIL", "issues": ["added spoken words: 人"],
                                               "coverage": 0.9, "cer": 0.05}):
                receipt, _attempts = h3_submit._try_accept_subclip_best_effort(
                    film, row, part, 2, "plan", [film / "qa/x.jpg"], None,
                    {"mode": "i2v", "h3_size": {"width": 480, "height": 864}}, 1, "auto",
                    part_mode="i2v", scopes=scopes, attempts=[],
                )
            self.assertIsNone(receipt)
            self.assertEqual(json.loads((take / "take.task.json").read_text())["acceptance"], "FAIL")
            self.assertIn("structure_hallucination", h3_submit.VISUAL_RETRY_CATEGORIES)


class SubclipMotionPlanTests(unittest.TestCase):
    def test_part_count_and_duration_cap_at_4s(self):
        from replica_pipeline import subclip_plan
        row = {
            "id": "S05", "sec": 9.416667, "spoken": "再看包身。提着看。日常怎么搭？",
            "silent": False, "job": "Show the bag.",
            "beat": {"t0": 0, "t1": 9.416667, "shot_size": "medium", "product_visible": True},
        }
        self.assertEqual(subclip_plan.part_count(row), 3)
        self.assertEqual(subclip_plan.MAX_I2V_PART_SEC, 4.0)
        good = [
            {"sec": 3.1, "spoken": "再看包身。", "job": "Angle the bag to catch edge light."},
            {"sec": 3.1, "spoken": "提着看。",
             "job": "Tilt or turn the product with both hands so a new face catches the light, then settle into a brief front hold."},
            {"sec": 3.216667, "spoken": "日常怎么搭？",
             "job": "Lift and present the product steadily so its outline stays visible."},
        ]
        self.assertEqual(subclip_plan.validate_parts(row, good), good)
        with self.assertRaisesRegex(ValueError, r"\[2\.5, 4\.0\]"):
            subclip_plan.validate_parts(row, [
                {**good[0], "sec": 4.5}, {**good[1], "sec": 2.5}, {**good[2], "sec": 2.416667},
            ])

    def test_part2_static_hold_gets_distinct_interaction(self):
        from replica_pipeline import subclip_plan
        parts = [
            {"sec": 3.2, "spoken": "再看包身，走线细。",
             "job": "Angle the backpack so edge stitching catches the light."},
            {"sec": 3.2, "spoken": "日常或出去玩，你会怎么搭？",
             "job": "Facing the camera, she holds the backpack steady by its top handle at chest level."},
            {"sec": 3.0, "spoken": "包上两团装饰挺俏皮。",
             "job": "Facing the camera, she holds the backpack steady by its top handle at chest level."},
        ]
        enriched = subclip_plan.ensure_interaction_jobs(parts)
        self.assertEqual(enriched[0]["job"], parts[0]["job"])
        self.assertNotEqual(enriched[1]["job"], parts[1]["job"])
        self.assertNotEqual(enriched[2]["job"], parts[2]["job"])
        self.assertNotEqual(enriched[1]["job"], enriched[2]["job"])
        self.assertNotRegex(enriched[1]["job"], r"(?i)strap|shoulder|cavity|compartment")
        self.assertRegex(enriched[1]["job"], r"(?i)lift|present|outline|turn|point")
        self.assertRegex(enriched[2]["job"], r"touch|point|detail")
        with self.assertRaisesRegex(ValueError, "distinct interaction"):
            subclip_plan.validate_parts(
                {"id": "S05", "sec": 9.4, "spoken": "".join(p["spoken"] for p in parts),
                 "beat": {"t0": 0, "t1": 9.4}},
                parts,
            )

    def test_interaction_mapping_is_category_agnostic(self):
        from replica_pipeline import subclip_plan
        wear = subclip_plan.interaction_job_for_spoken("日常出门怎么背怎么搭？", part_index=2)
        detail = subclip_plan.interaction_job_for_spoken("正面细节和装饰更俏皮。", part_index=2)
        open_job = subclip_plan.interaction_job_for_spoken("拉开里面分区更好找。", part_index=2)
        adjust = subclip_plan.interaction_job_for_spoken("肩带长短可调节。", part_index=2)
        self.assertNotRegex(wear, r"(?i)strap|shoulder|cavity|compartment")
        self.assertRegex(wear, r"(?i)lift|present|outline|turn|point")
        self.assertRegex(detail, r"touch|point")
        self.assertNotRegex(open_job, r"(?i)compartment|interior|cavity|strap")
        self.assertRegex(open_job, r"(?i)lift|present|outline|turn|point")
        self.assertNotRegex(adjust, r"(?i)strap|buckle|shoulder|cavity")
        self.assertRegex(adjust, r"(?i)lift|present|outline|turn|point")

    def test_dual_backpack_forbids_single_shoulder_jobs(self):
        from replica_pipeline import subclip_plan
        dual_row = {
            "id": "S05", "sec": 9.4, "spoken": "再看包身。日常怎么搭？正面装饰俏皮。",
            "job": "Show the dual-shoulder backpack.",
            "beat": {"t0": 0, "t1": 9.4, "subject": "粉色双肩包", "shot_size": "medium",
                     "product_visible": True},
        }
        profile = subclip_plan.product_structure_profile(row=dual_row)
        self.assertEqual(profile["kind"], "dual_backpack")
        self.assertFalse(profile["allows_single_shoulder_action"])
        wear = subclip_plan.interaction_job_for_spoken(
            "日常出门怎么背怎么搭？", part_index=2, structure=profile)
        self.assertNotRegex(wear, r"(?i)slip one strap|one shoulder|single[- ]shoulder|单肩|斜挎")
        self.assertRegex(wear, r"(?i)both (?:original )?shoulder straps|top handle|dual-strap")
        parts = [
            {"sec": 3.1, "spoken": "再看包身。",
             "job": "Angle the backpack so edge stitching catches the light."},
            {"sec": 3.2, "spoken": "日常怎么搭？",
             "job": "Facing the camera, she holds the backpack steady by its top handle at chest level."},
            {"sec": 3.1, "spoken": "正面装饰俏皮。",
             "job": "Slip one strap or the near wear point onto the body and lightly settle it so the worn/carry pose reads clearly."},
        ]
        enriched = subclip_plan.ensure_interaction_jobs(parts, row=dual_row)
        for part in enriched:
            self.assertFalse(subclip_plan.job_conflicts_structure(part["job"], profile), part["job"])
        self.assertNotRegex(enriched[1]["job"], r"(?i)slip one strap|one shoulder|单肩|斜挎")
        self.assertNotRegex(enriched[2]["job"], r"(?i)slip one strap|one shoulder|单肩|斜挎")
        conflicting = [
            parts[0],
            {"sec": 3.2, "spoken": "日常怎么搭？",
             "job": "Slip one strap or the near wear point onto the body and lightly settle it so the worn/carry pose reads clearly."},
            {"sec": 3.1, "spoken": "正面装饰俏皮。",
             "job": "Raise the free hand to lightly touch or point at the front surface detail so that feature reads clearly."},
        ]
        with self.assertRaisesRegex(ValueError, "physical structure"):
            subclip_plan.validate_parts(dual_row, conflicting)

    def test_single_shoulder_bag_keeps_sling_actions(self):
        from replica_pipeline import subclip_plan
        sling_row = {
            "id": "S03", "sec": 6.0, "spoken": "斜挎出门。肩带可调。",
            "job": "Show the cross-body shoulder bag.",
            "beat": {"t0": 0, "t1": 6.0, "subject": "黑色斜挎包", "shot_size": "medium",
                     "product_visible": True},
        }
        profile = subclip_plan.product_structure_profile(row=sling_row)
        self.assertEqual(profile["kind"], "single_shoulder")
        self.assertTrue(profile["allows_single_shoulder_action"])
        wear = subclip_plan.interaction_job_for_spoken(
            "日常出门怎么背怎么搭？", part_index=2, structure=profile)
        self.assertRegex(wear, r"(?i)slip one strap|wear point")
        parts = [
            {"sec": 3.0, "spoken": "斜挎出门。",
             "job": "Angle the bag so the front panel catches the light."},
            {"sec": 3.0, "spoken": "肩带可调。",
             "job": "Facing the camera, she holds the bag steady by its strap at chest level."},
        ]
        enriched = subclip_plan.ensure_interaction_jobs(parts, row=sling_row)
        self.assertRegex(enriched[1]["job"], r"(?i)slip one strap|adjust|buckle|strap")


if __name__ == "__main__":
    unittest.main()
