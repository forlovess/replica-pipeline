"""Mock-only observability: media preflight, attempt traces, still ledger, batch report, diagnostics."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from replica_pipeline import artifact_io, automation, night_batch, observability, still_usage


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class MediaPreflightTests(unittest.TestCase):
    def test_ffprobe_and_ffmpeg_refuse_missing_or_empty_media(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "source.mp4"
            with self.assertRaises(artifact_io.MediaArtifactError) as missing_probe:
                observability.run_external(["ffprobe", "-v", "error", str(missing)])
            probe = missing_probe.exception
            self.assertEqual(probe.code, "MEDIA_ARTIFACT_MISSING_OR_EMPTY")
            self.assertEqual(probe.path, str(missing))
            self.assertFalse(probe.file_exists)
            self.assertEqual(probe.file_size_bytes, 0)
            self.assertIn("No such file", probe.stderr_tail)
            self.assertIn(str(missing), str(probe))

            empty = root / "shot.mp4"
            empty.write_bytes(b"")
            with self.assertRaises(artifact_io.MediaArtifactError) as empty_ffmpeg:
                observability.run_external(["ffmpeg", "-v", "error", "-i", str(empty), "-f", "null", "-"])
            ffmpeg = empty_ffmpeg.exception
            self.assertEqual(ffmpeg.code, "MEDIA_ARTIFACT_MISSING_OR_EMPTY")
            self.assertTrue(ffmpeg.file_exists)
            self.assertEqual(ffmpeg.file_size_bytes, 0)
            self.assertIn(str(empty), ffmpeg.stderr_tail)
            self.assertIn("0 bytes", ffmpeg.stderr_tail)
            self.assertIn("ffmpeg", " ".join(ffmpeg.cmd))


class H3AttemptTraceTests(unittest.TestCase):
    def test_exhausted_attempts_survive_on_the_exception_and_diagnostics(self):
        attempts = [
            {
                "attempt_idx": 1,
                "task_id": "task-s02-1",
                "endpoint": "http://h3.local/a",
                "http_code": 504,
                "h3_state": "ERROR",
                "asr_verdict": {"planned": "这个包能装下书包", "heard": "这个包能装下书", "coverage": 0.72, "cer": 0.18},
                "visual_verdict": {"blocking_checks": ["identity", "product_not_visible"]},
            },
            {
                "attempt_idx": 2,
                "task_id": "task-s02-2",
                "endpoint": "http://h3.local/b",
                "http_code": 200,
                "h3_state": "FAIL",
                "asr_verdict": {"planned": "这个包能装下书包", "heard": "这个宝能装", "coverage": 0.4, "cer": 0.55},
                "visual_verdict": {"blocking_checks": ["shot_size"]},
            },
            {
                "attempt_idx": 3,
                "task_id": "task-s02-3",
                "endpoint": "http://h3.local/a",
                "http_code": 429,
                "h3_state": "QUEUE_FULL",
                "asr_verdict": {"planned": "这个包能装下书包", "heard": "", "coverage": 0.0, "cer": 1.0},
                "visual_verdict": {"blocking_checks": ["action_match"]},
            },
        ]
        trace = observability.summarize_attempts(attempts)
        message = "S02: H3 attempts exhausted\n" + observability.format_attempt_trace(trace)
        exc = automation.StageFailure(
            message, "asr_meaning",
            evidence={"attempt_trace": trace, "root_cause": message, "failure_type": "h3_attempts_exhausted", "shot": "S02"},
        )
        text = str(exc)
        self.assertIn("H3 attempts exhausted", text)
        self.assertIn("task-s02-1", text)
        self.assertIn("task-s02-2", text)
        self.assertIn("task-s02-3", text)
        self.assertIn("这个包能装下书包", text)
        self.assertIn("这个包能装下书", text)
        self.assertIn("identity", text)
        self.assertIn("shot_size", text)
        self.assertIn("action_match", text)

        with TemporaryDirectory() as directory:
            film = Path(directory) / "demo-film"
            (film / "qa").mkdir(parents=True)
            (film / "qa" / "progress.jsonl").write_text(

                "\n".join(json.dumps({"event": f"e{i}", "detail": f"step {i}"}) for i in range(20)) + "\n",
                encoding="utf-8",
            )
            _write(film / "qa" / "PIPELINE.json", {"h3_mode": "online", "closeness": "other"})
            _write(film / "qa" / "BRIEF-RULES.json", {"product_name": "书包", "sku": "sku-1"})
            batch = Path(directory) / "batch"
            path = observability.write_diagnostics(film, {
                "verdict": "FAIL",
                "failure_stage": "5_h3",
                "root_cause": message,
                "attempt_trace": trace,
                "failure_type": "h3_attempts_exhausted",
                "shot": "S02",
                "h3_mode": "online",
                "presenter_mode": "person",
                "stderr_tail": "gateway timeout while polling task-s02-1",
            }, batch_dir=batch)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["failed_stage"], "5_h3")
            self.assertIn("task-s02-2", payload["root_cause"])
            self.assertEqual([item["task_id"] for item in payload["attempt_trace"]],
                             ["task-s02-1", "task-s02-2", "task-s02-3"])
            self.assertEqual(payload["attempt_trace"][0]["asr_verdict"]["planned"], "这个包能装下书包")
            self.assertEqual(payload["attempt_trace"][0]["asr_verdict"]["heard"], "这个包能装下书")
            self.assertIn("planned=", payload["attempt_trace"][0]["asr_verdict"]["diff"])
            self.assertEqual(payload["attempt_trace"][1]["visual_verdict"]["blocking_checks"], ["shot_size"])
            self.assertEqual(len(payload["progress_tail"]), 15)
            self.assertIn("gateway timeout", payload["stderr_tail"])
            self.assertTrue((batch / path.name).is_file())
            self.assertEqual(payload["git_commit"], observability.git_head_short())
            self.assertIn("T", payload["recorded_at"])


class StillLedgerTests(unittest.TestCase):
    def test_still_usage_matches_autorun_attempt_counts(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir()
            still_usage.reset_usage_stats()
            still_usage.record_call(provider="codex:image_gen", ok=True)
            still_usage.record_call(provider="codex:image_gen", ok=False, retry=True)
            usage = still_usage.write_film_usage_report(film)
            _write(film / automation.REPORT_NAME, {
                "film": str(film),
                "shots": {"S01": {**automation.blank_shot_state(), "still_attempts": 0}},
            })
            _write(film / automation.STILL_RUN, {
                "total_attempts": {"S01": {"first": 2, "end": 0}},
                "history": [
                    {"shot": "S01", "kind": "first", "attempt": 1, "provider": "codex:image_gen",
                     "status": "fail", "blocking_checks": ["identity"], "tool_error": False},
                    {"shot": "S01", "kind": "first", "attempt": 2, "provider": "codex:image_gen",
                     "status": "fail", "tool_error": True, "blocking_checks": ["tool_error"]},
                ],
            })
            stale = {"film": str(film), "shots": {"S01": {**automation.blank_shot_state(), "still_attempts": 0}}}
            automation.preserve_shot_ledgers(film, stale)
            self.assertEqual(stale["shots"]["S01"]["still_attempts"], 2)
            self.assertEqual(usage["calls"], 2)
            self.assertEqual(usage["failed_calls"], 1)
            self.assertEqual(usage["retry_calls"], 1)
            self.assertEqual(stale["shots"]["S01"]["still_attempts"], usage["calls"])
            disk = json.loads((film / still_usage.USAGE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(disk["calls"], stale["shots"]["S01"]["still_attempts"])


class BatchReportObservabilityTests(unittest.TestCase):
    def test_report_separates_latest_failure_from_history(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "film-a"
            (film / "qa").mkdir(parents=True)
            _write(film / "qa" / "AUTORUN.json", {
                "stages": {
                    "1_read_source": {"status": "pass", "wall_sec": 1.2},
                    "4_stills": {"status": "pass", "wall_sec": 3.4},
                    "5_h3": {"status": "fail", "wall_sec": 9.5},
                },
            })
            _write(film / "qa" / "STILL-USAGE.json", {
                "provider": "codex:image_gen", "calls": 4, "failed_calls": 1, "retry_calls": 1,
                "estimated_cost_yuan": 0.8,
            })
            _write(film / "qa" / "H3-USAGE.json", {
                "h3_mode": "online", "api_submit_count": 6, "transport_retry_count": 2,
                "business_qc_retry_count": 1, "estimated_cost_yuan": 3.5,
                "total_generated_video_sec": 12,
            })
            _write(film / "qa" / "VLM-USAGE.json", {"calls": 7})
            _write(film / "qa" / "MAKE-STILLS.json", {
                "history": [
                    {"shot": "S01", "kind": "first", "attempt": 1, "status": "pass"},
                    {"shot": "S02", "kind": "first", "attempt": 1, "status": "fail"},
                ],
            })
            _write(film / "qa" / "assemble-check.json", {
                "speech_tail_pad_sec": 0.4,
                "speech_tail_pads": [
                    {"shot": "S01", "trimmed_tail": True, "tail_pad_applied": 0.35},
                    {"shot": "S02", "trimmed_tail": False, "tail_pad_applied": 0.5},
                ],
            })
            row = {
                "film": str(film),
                "status": "FAIL",
                "elapsed_sec": 14.1,
                "failure_stage": "5_h3",
                "reason": "S02: H3 attempts exhausted",
                "root_cause": "S02: H3 attempts exhausted\nattempt 1: task_id=task-s02-1 blocking=['identity']",
                "result_generation": "latest",
                "history": [{
                    "result_generation": "prior",
                    "recorded_at": "2026-12-13T22:01:00+08:00",
                    "git_commit": "abc1234",
                    "status": "FAIL",
                    "failure_stage": "4_stills",
                    "root_cause": "older still failure",
                }],
                "h3_usage": {
                    "h3_mode": "online", "api_submit_count": 6, "transport_retry_count": 2,
                    "business_qc_retry_count": 1, "total_generated_video_sec": 12,
                    "estimated_cost_yuan": 3.5,
                },
                "still_usage": {"calls": 4, "failed_calls": 1, "retry_calls": 1, "estimated_cost_yuan": 0.8},
            }
            summary = night_batch._write_reports(root, [row], started=time.time() - 2)
            self.assertEqual(summary["films"][0]["result_generation"], "latest")
            self.assertNotEqual(summary["films"][0]["history"][0]["result_generation"], "latest")
            self.assertRegex(summary["films"][0]["recorded_at"], r"\d{4}-\d{2}-\d{2}T")
            self.assertEqual(summary["films"][0]["git_commit"], observability.git_head_short())
            self.assertEqual(summary["git_commit"], observability.git_head_short())
            self.assertEqual(summary["films"][0]["stage_timings"]["5_h3"], 9.5)
            self.assertEqual(summary["films"][0]["still_calls"], 4)
            self.assertEqual(summary["films"][0]["h3_calls"], 6)
            self.assertEqual(summary["films"][0]["h3_retry_calls"], 3)
            self.assertEqual(summary["films"][0]["vlm_calls"], 7)
            self.assertEqual(summary["films"][0]["still_first_pass_rate"], 0.5)
            self.assertTrue(summary["films"][0]["speech_tail"]["has_trimmed_tail"])
            self.assertEqual(summary["films"][0]["speech_tail"]["min_tail_pad_sec"], 0.35)
            md = (root / "BATCH_REPORT.md").read_text(encoding="utf-8")
            self.assertIn(observability.git_head_short(), md)
            self.assertIn("task-s02-1", md)
            self.assertIn("## Observations", md)
            self.assertIn("## History", md)
            self.assertIn("older still failure", md)
            self.assertIn("still_calls: 4", md)
            self.assertTrue((film / "qa" / f"DIAGNOSTICS_{film.name}.json").is_file())
            self.assertTrue((root / f"DIAGNOSTICS_{film.name}.json").is_file())


class DiagnosticsOnFailTests(unittest.TestCase):
    def test_batch_fail_writes_diagnostics_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "film-b"
            (film / "qa").mkdir(parents=True)
            (film / "source-excerpt.mp4").write_bytes(b"not-empty")

            def fake_autorun(path, **kwargs):
                return {
                    "verdict": "FAIL",
                    "failure_stage": "5_h3",
                    "reason": "S01: H3 attempts exhausted",
                    "root_cause": "S01: H3 attempts exhausted\nattempt 1: task_id=task-s01-1 blocking=['identity']",
                    "attempt_trace": observability.summarize_attempts([{
                        "attempt_idx": 1,
                        "task_id": "task-s01-1",
                        "endpoint": "http://h3.local",
                        "http_code": 500,
                        "asr_verdict": {"planned": "你好", "heard": "你号", "coverage": 0.5, "cer": 0.5},
                        "visual_verdict": {"blocking_checks": ["identity"]},
                    }]),
                }

            from unittest import mock
            with mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    [film], assemble=False, overlap_stages=False, through_stage=5, report_dir=root,
                )
            self.assertEqual(report["failed"], 1)
            shot = report["films"][0]
            self.assertEqual(shot["result_generation"], "latest")
            self.assertIn("task-s01-1", shot["root_cause"])
            diag = json.loads((film / "qa" / f"DIAGNOSTICS_{film.name}.json").read_text(encoding="utf-8"))
            self.assertEqual(diag["attempt_trace"][0]["task_id"], "task-s01-1")
            self.assertEqual(diag["attempt_trace"][0]["visual_verdict"]["blocking_checks"], ["identity"])
            self.assertIn("你号", diag["attempt_trace"][0]["asr_verdict"]["heard"])


if __name__ == "__main__":
    unittest.main()
