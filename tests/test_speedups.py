"""Deterministic coverage for Stage 4/5 speedups: concurrency locks, silent strip, soft action, retry cap."""
from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import assemble_tools, h3_submit, runtime_opts, tts_fallback


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _tone_mp4(path: Path, sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=320x576:d={sec}",
            "-f", "lavfi", "-i", f"sine=frequency=880:duration={sec}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        check=True,
    )


class RuntimeOptsTests(unittest.TestCase):
    def test_defaults_and_env_overrides(self):
        self.assertEqual(runtime_opts.stills_concurrency(None), 4)
        self.assertEqual(runtime_opts.h3_concurrency(None), 2)
        self.assertEqual(runtime_opts.stills_concurrency(5), 5)
        self.assertEqual(runtime_opts.h3_concurrency(1), 1)
        with patch.dict("os.environ", {"REPLICA_STILLS_CONCURRENCY": "5", "REPLICA_H3_CONCURRENCY": "3"}):
            self.assertEqual(runtime_opts.stills_concurrency(None), 5)
            self.assertEqual(runtime_opts.h3_concurrency(None), 3)

    def test_only_soft_action_failures(self):
        self.assertTrue(runtime_opts.only_soft_action_failures(["job_achieved"]))
        self.assertTrue(runtime_opts.only_soft_action_failures(["job_achieved", "action_match"]))
        self.assertFalse(runtime_opts.only_soft_action_failures(["job_achieved", "structure_hallucination"]))
        self.assertFalse(runtime_opts.only_soft_action_failures(["low_motion_loop"]))
        self.assertFalse(runtime_opts.only_soft_action_failures([]))
        self.assertFalse(runtime_opts.only_soft_action_failures(["asr_meaning"]))

    def test_unexpected_speech_only(self):
        self.assertTrue(runtime_opts.unexpected_speech_only(
            ["unexpected speech on silent shot"]))
        self.assertFalse(runtime_opts.unexpected_speech_only(
            ["unexpected speech on silent shot", "coverage too low"]))
        self.assertFalse(runtime_opts.unexpected_speech_only([]))

    def test_simplify_action_job(self):
        text = runtime_opts.simplify_action_job("Open zipper, remove laptop, put dual backpack into trunk")
        self.assertIn("single clear product showcase", text)
        self.assertIn("Original intent", text)


class LedgerLockRaceTests(unittest.TestCase):
    def test_concurrent_failure_shot_merges_without_lost_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            path = film / h3_submit.FAILURES_NAME
            path.parent.mkdir(parents=True, exist_ok=True)
            report_a: dict = {"shots": {}}
            report_b: dict = {"shots": {}}
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def writer(shot: str, report: dict) -> None:
                try:
                    barrier.wait(timeout=5)
                    h3_submit._merge_failure_shot(
                        path, report, shot,
                        [{"seed": 1, "issues": [f"{shot}-fail"], "failure_categories": ["tool_error"]}],
                    )
                except BaseException as exc:  # noqa: BLE001 — collect for main thread
                    errors.append(exc)

            threads = [
                threading.Thread(target=writer, args=("S02", report_a)),
                threading.Thread(target=writer, args=("S03", report_b)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            self.assertEqual(errors, [])
            final = json.loads(path.read_text())
            self.assertIn("S02", final["shots"])
            self.assertIn("S03", final["shots"])
            self.assertEqual(final["shots"]["S02"][0]["issues"], ["S02-fail"])
            self.assertEqual(final["shots"]["S03"][0]["issues"], ["S03-fail"])


class SilentVoiceStripTests(unittest.TestCase):
    def test_strip_silent_shot_voice_removes_sine_content(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            video = film / "shots" / "S05.mp4"
            _tone_mp4(video, sec=0.8)
            before = video.read_bytes()
            out = h3_submit.strip_silent_shot_voice(film, "S05", video)
            self.assertEqual(out, video)
            self.assertNotEqual(video.read_bytes(), before)
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video),
                ],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("audio", probe.stdout)

    def test_check_downloaded_soft_passes_unexpected_speech_on_silent_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S05"
            video = film / "shots" / f"{shot}.mp4"
            _tone_mp4(video, sec=0.6)
            digest = h3_submit.file_sha256(video)
            _write_json(film / h3_submit.PLAN_NAME, {
                "shots": [{"id": shot, "silent": True, "spoken": "", "job": "hold product",
                           "duration": 0.6}],
            })
            state = {
                "download_sha256": digest,
                "sha256": digest,
                "review_observations": [],
                "task_id": "t1",
                "prompt_sha256": "p" * 64,
                "image_sha256": "i" * 64,
            }
            meaning_fail = {
                "verdict": "FAIL",
                "issues": ["unexpected speech on silent shot"],
                "blocking_issues": [{"check": "asr_meaning", "evidence": "unexpected speech on silent shot"}],
                "minor_issues": [],
                "unknown_checks": [],
                "policy_version": 1,
                "policy_sha256": "x" * 64,
                "asr_sha256": "a" * 64,
                "video_sha256": digest,
                "expected_spoken": "",
                "recognized": "嗯",
            }
            visual_pass = {
                "status": "PASS", "verdict": "PASS", "issues": [],
                "blocking_issues": [], "failure_categories": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": 1, "policy_sha256": "x" * 64,
            }
            with patch.object(h3_submit, "_validate_task_inputs", return_value={}), \
                    patch.object(h3_submit, "shot_row", return_value={
                        "id": shot, "silent": True, "spoken": "", "job": "hold product",
                    }), \
                    patch.object(h3_submit, "_planned_shot_sec", return_value=0.6), \
                    patch.object(h3_submit, "_duration_matches", return_value=True), \
                    patch.object(h3_submit, "ffprobe_duration", return_value=0.6), \
                    patch.object(h3_submit, "has_audio_stream", return_value=True), \
                    patch.object(h3_submit, "scan_audio_glitches", return_value={}), \
                    patch.object(h3_submit, "verify_shot_meaning", return_value=dict(meaning_fail)), \
                    patch.object(h3_submit, "review_shot", return_value=dict(visual_pass)), \
                    patch.object(h3_submit.asr_verify, "write_meaning") as write_meaning, \
                    patch.object(h3_submit, "strip_silent_shot_voice") as strip, \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
                meaning, reviewed = h3_submit._check_downloaded_shot(
                    film, shot, video, state, role="", provider="auto",
                )
            self.assertEqual(meaning["verdict"], "PASS")
            self.assertTrue(meaning.get("silent_voice_strip") or state.get("silent_voice_strip"))
            self.assertEqual(reviewed["status"], "PASS")
            strip.assert_called_once()
            write_meaning.assert_called()


class SoftActionAndRetryCapTests(unittest.TestCase):
    def test_max_attempts_tightened_to_three(self):
        self.assertEqual(h3_submit.MAX_ATTEMPTS, 3)
        self.assertEqual(h3_submit.VIDEO_HARD_CAP, 4)

    def test_best_effort_allows_soft_action_without_structure_break(self):
        item = {
            "failure_categories": ["job_achieved"],
            "visual_status": "FAIL",
            "visual_issues": ["job not fully achieved"],
            "issues": ["VLM video review failed: job not fully achieved"],
            "video": "shots/candidates/S06/attempt-0/take.mp4",
            "task": "shots/candidates/S06/attempt-0/take.task.json",
        }
        self.assertTrue(tts_fallback.is_best_effort_eligible(item))
        blocked = {**item, "failure_categories": ["job_achieved", "structure_hallucination"]}
        self.assertFalse(tts_fallback.is_best_effort_eligible(blocked))
        # Mild low_motion_loop is softenable at exhaustion when product structure stays intact.
        looped = {**item, "failure_categories": ["low_motion_loop"]}
        self.assertTrue(tts_fallback.is_best_effort_eligible(looped))

    def test_check_downloaded_soft_passes_job_achieved(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S06"
            video = film / "shots" / f"{shot}.mp4"
            _tone_mp4(video, sec=0.6)
            digest = h3_submit.file_sha256(video)
            state = {
                "download_sha256": digest, "sha256": digest,
                "review_observations": [], "task_id": "t1",
            }
            meaning_pass = {
                "verdict": "PASS", "issues": [], "blocking_issues": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": 1, "policy_sha256": "x" * 64,
                "asr_sha256": "a" * 64, "video_sha256": digest,
                "expected_spoken": "", "recognized": "",
            }
            visual_fail = {
                "status": "FAIL", "verdict": "FAIL",
                "issues": ["job not fully achieved"],
                "blocking_issues": [{"check": "job_achieved"}],
                "failure_categories": ["job_achieved"],
                "minor_issues": [], "unknown_checks": [],
                "policy_version": 1, "policy_sha256": "x" * 64,
            }
            with patch.object(h3_submit, "_validate_task_inputs", return_value={}), \
                    patch.object(h3_submit, "shot_row", return_value={
                        "id": shot, "silent": True, "spoken": "", "job": "release into bin",
                    }), \
                    patch.object(h3_submit, "_planned_shot_sec", return_value=0.6), \
                    patch.object(h3_submit, "_duration_matches", return_value=True), \
                    patch.object(h3_submit, "ffprobe_duration", return_value=0.6), \
                    patch.object(h3_submit, "has_audio_stream", return_value=True), \
                    patch.object(h3_submit, "scan_audio_glitches", return_value={}), \
                    patch.object(h3_submit, "verify_shot_meaning", return_value=dict(meaning_pass)), \
                    patch.object(h3_submit, "review_shot", return_value=dict(visual_fail)), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
                meaning, reviewed = h3_submit._check_downloaded_shot(
                    film, shot, video, state, role="", provider="auto",
                )
            self.assertEqual(meaning["verdict"], "PASS")
            self.assertEqual(reviewed["status"], "PASS")
            self.assertTrue(reviewed.get("soft_action_accepted") or state.get("soft_action_accepted"))

    def test_visual_retry_prompt_degrades_soft_action(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {
                "id": "S06",
                "job": "Fully release hands into the bin then close the lid",
                "spoken": "",
            }
            task_rel = "tasks/S06.task.json"
            old_meta = {
                "prompt_sha256": "p" * 64,
                "image_sha256": "i" * 64,
                "voice_sha256": "",
                "frame_sha256": "f" * 64,
                "h3_size": {"width": 480, "height": 864},
                "retry_corrections": [],
            }
            task = {
                "task_id": "t1",
                "prompt_sha256": "p" * 64,
                "image_sha256": "i" * 64,
                "voice_sha256": "",
                "acceptance": "FAIL",
                "acceptance_error": "job_achieved: incomplete release",
                "failure_categories": ["job_achieved"],
                "generation_version": 1,
            }
            _write_json(film / task_rel, task)
            item = {
                "task": task_rel,
                "task_id": "t1",
                "prompt_sha256": "p" * 64,
                "frame_sha256": "f" * 64,
                "h3_size": {"width": 480, "height": 864},
                "issues": ["job_achieved"],
                "failure_categories": ["job_achieved"],
                "generation": {"base_seed": 83, "attempt": 0},
            }
            meta = dict(old_meta)

            def fake_inputs(*_a, **_k):
                return "base prompt text", None, None, dict(old_meta)

            with patch.object(h3_submit, "_generation_inputs", side_effect=fake_inputs), \
                    patch.object(h3_submit, "_attempt_base_seed", return_value=83), \
                    patch.object(h3_submit, "_visual_only_failure", return_value=True), \
                    patch.object(h3_submit, "log"):
                version, prompt, renewed = h3_submit._visual_retry_prompt(
                    film, row, [item], 83, 1, "base prompt text", meta,
                )
            self.assertEqual(version, 1)
            self.assertTrue(renewed.get("retry_corrections"))
            self.assertIn("Simplify to one stable showcase", renewed["retry_corrections"][0])
            self.assertIn("showcase", prompt.casefold())


class StillAttemptChargeLockTests(unittest.TestCase):
    def test_concurrent_charge_still_attempt_does_not_lose_counts(self):
        from replica_pipeline import automation

        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            _write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01"}, {"id": "S02"}]})
            _write_json(film / automation.REPORT_NAME, {
                "shots": {"S02": {**automation.blank_shot_state(), "still_attempts": 0}},
            })
            barrier = threading.Barrier(8)
            outcomes: list[bool] = []

            def worker() -> None:
                barrier.wait(timeout=5)
                outcomes.append(automation.charge_still_attempt(film, "S02", canon_sid="S01"))

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            report = json.loads((film / automation.REPORT_NAME).read_text())
            attempts = int(report["shots"]["S02"]["still_attempts"])
            self.assertEqual(attempts, sum(1 for ok in outcomes if ok))
            self.assertLessEqual(attempts, automation.STILL_HARD_CAP)


class NightBatchConcurrencyForwardTests(unittest.TestCase):
    def test_batch_autorun_forwards_concurrency_kwargs(self):
        from replica_pipeline import night_batch

        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            film = parent / "01-x"
            (film / "qa").mkdir(parents=True)
            _write_json(film / "qa" / "PIPELINE.json", {"stages": {}})
            captured: dict = {}

            def fake_autorun(path, **kwargs):
                captured.update(kwargs)
                return {"verdict": "PASS"}

            with patch.object(night_batch.automation, "autorun", side_effect=fake_autorun), \
                    patch.object(night_batch, "_default_source", return_value=None), \
                    patch.object(night_batch, "_write_reports",
                                 return_value={"passed": 1, "failed": 0, "total": 1, "elapsed_sec": 0}):
                night_batch.batch_autorun(
                    [film], assemble=False, through_stage=1,
                    stills_concurrency=4, h3_concurrency=3,
                )
            self.assertEqual(captured.get("stills_concurrency"), 4)
            self.assertEqual(captured.get("h3_concurrency"), 3)


class TimelineSilentMuxTests(unittest.TestCase):
    def test_empty_spoken_marked_silent_in_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shots = [
                {"id": "S01", "spoken": "你好", "duration": 1.0},
                {"id": "S05", "spoken": "", "silent": False, "duration": 1.0},
            ]
            for sid in ("S01", "S05"):
                _tone_mp4(film / "shots" / f"{sid}.mp4", sec=1.0)
            timeline = assemble_tools.build_assembly_timeline(
                film, shots, durations={"S01": 1.0, "S05": 1.0},
            )
            silent_spans = [span for span in timeline["audio"] if span.get("silent")]
            self.assertTrue(any(span["owner"] == "S05" for span in silent_spans), timeline)


if __name__ == "__main__":
    unittest.main()
