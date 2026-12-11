"""Deterministic tests for live progress boards / jsonl / notification isolation."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import progress
from replica_pipeline.progress import (
    BATCH_PROGRESS_MD,
    PROGRESS_JSONL,
    PROGRESS_MD,
    BatchProgressReporter,
    ProgressReporter,
)


class ProgressReporterTests(unittest.TestCase):
    def test_stage_and_shot_events_update_board_and_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "01-demo"
            film.mkdir()
            buf = io.StringIO()
            with redirect_stdout(buf):
                reporter = ProgressReporter(film, shot_ids=["S01", "S02", "S03"])
                reporter.stage_start("5_h3")
                reporter.shot_start("S01")
                reporter.shot_retry(
                    "S01", attempt=2, max_attempts=5, reason="low_motion_loop/structure_hallucination"
                )
                reporter.shot_part("S02", 2, 3, attempt=1)
                reporter.shot_done("S01", status="PASS", audio_source="h3", attempts=2)
                reporter.shot_done("S02", status="PASS", audio_source="h3_best_effort", attempts=1)
                reporter.stage_done("5_h3", "pass")
                reporter.film_done("PASS")

            text = buf.getvalue()
            self.assertIn("[Stage 5 START]", text)
            self.assertIn("[Stage 5 | 1/3] S01 START", text)
            self.assertIn("retry 2/5: low_motion_loop/structure_hallucination", text)
            self.assertIn("S02 P2/3", text)
            self.assertIn("S01 PASS (h3)", text)
            self.assertIn("[Stage 5 DONE]", text)
            self.assertIn("[Film DONE]", text)

            board = (film / PROGRESS_MD).read_text(encoding="utf-8")
            self.assertIn("# Progress — 01-demo", board)
            self.assertIn("| S01 | PASS |", board)
            self.assertIn("| S02 | PASS |", board)
            self.assertIn("h3_best_effort", board)
            self.assertIn("## Recent events", board)

            lines = (film / PROGRESS_JSONL).read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 6)
            events = [json.loads(line)["event"] for line in lines]
            self.assertIn("stage_start", events)
            self.assertIn("shot_retry", events)
            self.assertIn("shot_part", events)
            self.assertIn("shot_done", events)
            self.assertIn("stage_done", events)
            self.assertIn("film_done", events)
            # Atomic board write leaves no temp leftovers.
            leftovers = list((film / "qa").glob(".PROGRESS.md.*"))
            self.assertEqual(leftovers, [])

    def test_atomic_board_replace_is_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film-a"
            film.mkdir()
            reporter = ProgressReporter(film, shot_ids=["S01"])
            reporter.stage_start("4_stills")
            path = film / PROGRESS_MD
            first = path.read_text(encoding="utf-8")
            self.assertTrue(first.startswith("# Progress"))
            reporter.shot_done("S01", status="PASS", audio_source="h3")
            second = path.read_text(encoding="utf-8")
            self.assertIn("| S01 | PASS |", second)
            self.assertNotEqual(first, second)

    def test_notification_hook_failure_does_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film-b"
            film.mkdir()
            calls = {"n": 0}

            def boom(*_a, **_k):
                calls["n"] += 1
                raise RuntimeError("hook exploded")

            reporter = ProgressReporter(
                film,
                on_stage_cmd="false",
                webhook_url="http://127.0.0.1:9/progress",
            )
            with patch.object(progress.subprocess, "run", side_effect=boom), \
                    patch.object(progress.urllib.request, "urlopen", side_effect=boom):
                # Must not raise.
                reporter.stage_start("1_read_source")
                reporter.stage_done("1_read_source", "pass")
                reporter.film_done("PASS")
            self.assertGreaterEqual(calls["n"], 1)
            self.assertTrue((film / PROGRESS_MD).is_file())
            self.assertTrue((film / PROGRESS_JSONL).is_file())

    def test_h3_log_bridge_updates_retry_and_best_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film-c"
            film.mkdir()
            reporter = ProgressReporter(film, shot_ids=["S05"])
            token = progress.bind(reporter)
            try:
                progress.note_h3_log("S05", "SUBMITTED", "task-1", "beat")
                progress.note_h3_log("S05", "SUBCLIP", 2, "TAKE", 1)
                progress.note_retry(
                    "S05",
                    ["low_motion_loop", "structure_hallucination"],
                    attempt=2,
                    max_attempts=4,
                )
                progress.note_h3_log("S05", "H3_BEST_EFFORT", "mild ASR keep")
            finally:
                progress.reset(token)
            board = (film / PROGRESS_MD).read_text(encoding="utf-8")
            self.assertIn("S05", board)
            self.assertIn("h3_best_effort", board)
            self.assertIn("P2", board)
            events = [
                json.loads(line)["event"]
                for line in (film / PROGRESS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertIn("shot_start", events)
            self.assertIn("shot_part", events)
            self.assertIn("shot_retry", events)
            self.assertIn("shot_best_effort", events)


class BatchProgressTests(unittest.TestCase):
    def test_batch_progress_board_updates_per_film(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            f1 = root / "01-a"
            f2 = root / "02-b"
            f1.mkdir()
            f2.mkdir()
            buf = io.StringIO()
            with redirect_stdout(buf):
                batch = BatchProgressReporter(root, [f1, f2])
                r1 = batch.film_start(0, f1)
                r1.stage_start("5_h3")
                batch.film_done(0, f1, status="PASS", elapsed_s=1680, detail="ok")
                batch.film_start(1, f2)
                batch.film_done(1, f2, status="FAIL", elapsed_s=90, detail="5_h3")
            out = buf.getvalue()
            self.assertIn("[Batch 1/2] 01-a START", out)
            self.assertIn("[Batch 1/2] 01-a DONE -> PASS", out)
            self.assertIn("elapsed=28m", out)
            self.assertIn("[Batch 2/2] 02-b DONE -> FAIL", out)

            board = (root / BATCH_PROGRESS_MD).read_text(encoding="utf-8")
            self.assertIn("# Batch progress", board)
            self.assertIn("| 1 | 01-a | PASS |", board)
            self.assertIn("| 2 | 02-b | FAIL |", board)
            self.assertIn("passed: 1", board)
            self.assertIn("failed: 1", board)

            # Per-film PROGRESS.md also exists for the started film.
            self.assertTrue((f1 / PROGRESS_MD).is_file())

    def test_batch_hook_exception_is_swallowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "01-x"
            film.mkdir()

            def boom(*_a, **_k):
                raise RuntimeError("batch hook fail")

            with patch.object(progress.subprocess, "run", side_effect=boom):
                batch = BatchProgressReporter(root, [film], on_stage_cmd="echo hi")
                batch.film_start(0, film)
                batch.film_done(0, film, status="PASS", elapsed_s=12)
            self.assertTrue((root / BATCH_PROGRESS_MD).is_file())


if __name__ == "__main__":
    unittest.main()
