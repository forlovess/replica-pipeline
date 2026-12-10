"""Regression tests for R1/R1c exit=2 night_batch auto-resume fixes."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import automation, h3_submit, subclip_plan, tts_doubao, tts_fallback
from replica_pipeline.gate import GateError
from replica_pipeline.vlm_review import write_json


def _write(path: Path, payload: dict) -> None:
    write_json(path, payload)


class BootstrapGateRecoveryTests(unittest.TestCase):
    def test_parse_bootstrap_gate_error(self):
        parsed = automation.parse_bootstrap_gate_error(
            "GATE FAIL: S01: accept HOST bootstrap shot before submitting S02")
        self.assertEqual(parsed, ("S01", "S02"))
        self.assertIsNone(automation.parse_bootstrap_gate_error("unrelated gate failure"))

    def test_recover_bootstrap_gate_reaccepts_and_clears(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots").mkdir()
            (film / "tasks").mkdir(parents=True)
            (film / "shots" / "S01.mp4").write_bytes(b"video")
            _write(film / "tasks" / "S01.task.json", {"shot": "S01", "acceptance": "PASS"})
            message = "GATE FAIL: S01: accept HOST bootstrap shot before submitting S02"
            with patch.object(h3_submit, "accepted_shot_errors", side_effect=[["stale"], []]), \
                    patch.object(h3_submit, "accept_downloaded_shot", return_value={"ok": True}) as accept, \
                    patch.object(h3_submit, "shot_row", return_value={"id": "S01"}):
                # recover imports shot_row from reference_clip via automation
                with patch("replica_pipeline.automation.shot_row", return_value={"id": "S01"}):
                    self.assertTrue(automation.recover_bootstrap_gate(film, message, provider="codex"))
            accept.assert_called_once_with(film, "S01", vlm_provider="codex")

    def test_autorun_resumes_after_bootstrap_gate_error(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            _write(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": False})
            (film / "qa/presenter-place.md").write_text("presenter\n", encoding="utf-8")
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"still")
            _write(film / "qa/PERSON-LOCK.json", {
                "traits": {"gender": "女", "apparent_age": "青年", "hair": "黑短发", "outfit": "素色上衣"},
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
            })
            state = automation.pipeline.blank_state(film.name)
            for stage in automation.pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
                state["stages"][stage]["inputs"] = {}
            state["closeness"] = "other"
            automation.pipeline.save(film, state)

            calls = {"generate": 0}

            def fake_generate(film_dir, **kwargs):
                calls["generate"] += 1
                if calls["generate"] == 1:
                    raise GateError("GATE FAIL: S01: accept HOST bootstrap shot before submitting S02")
                return {"ok": True, "complete": True, "shots": ["S01", "S02"], "skipped": [], "reused": {}}

            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch.object(automation, "preflight_check"), \
                    patch("replica_pipeline.presenter_bootstrap.bootstrap_film_presenter",
                          return_value={"created": []}), \
                    patch.object(automation, "note_tts_configuration"), \
                    patch.object(automation, "recover_bootstrap_gate", return_value=True) as recover, \
                    patch.object(automation, "_run_stage") as run_stage, \
                    patch.object(automation, "_gate_stage"), \
                    patch.object(automation.pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "record_passed_shots"), \
                    patch.object(automation, "sync_video_attempt_ledger"), \
                    patch.object(automation, "generation_attempt_counts", return_value={}), \
                    patch.object(automation, "failed_shot_ids", return_value=[]), \
                    patch.object(automation, "stage_observations", return_value={}):
                def stage_runner(film_dir, stage, **kwargs):
                    if stage != "5_h3":
                        return None
                    return fake_generate(film_dir)

                run_stage.side_effect = stage_runner
                result = automation.autorun(film, through_stage=5, resume_after=4, closeness="other")
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(result.get("bootstrap_gate_repairs"), 1)
            recover.assert_called()
            self.assertGreaterEqual(calls["generate"], 2)


class HardCapTtsInsuranceTests(unittest.TestCase):
    def test_hard_cap_insurance_requires_configured_tts_and_mild_take(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            mild = {
                "cer": 0.2, "coverage": 0.9, "recognized": "这款盒",
                "expected_spoken": "这款包", "issues": ["changed words: 包 → 盒"],
            }
            _write(film / "qa/H3-MEANING.json", {"shots": {"S05": mild}})
            _write(film / "qa/CANDIDATES.json", {"shots": {"S05": {"items": [
                {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["x"]},
            ]}}})
            with patch.object(tts_doubao, "configured", return_value=False):
                self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S05", used=4, cap=5))
            with patch.object(tts_doubao, "configured", return_value=True):
                self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S05", used=3, cap=5))
                self.assertTrue(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S05", used=4, cap=5))
                self.assertTrue(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S05", used=5, cap=5))


class TtsPreflightTests(unittest.TestCase):
    def test_default_warns_and_records_false_without_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            report = {"film": str(film), "verdict": "RUNNING", "stages": {}}
            stderr = io.StringIO()
            with patch.object(tts_doubao, "load_tts_dotenv"), \
                    patch.object(tts_doubao, "configured", return_value=False), \
                    redirect_stderr(stderr):
                automation.note_tts_configuration(film, report, require_tts=False)
            self.assertFalse(report["tts_configured"])
            saved = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertFalse(saved["tts_configured"])
            self.assertIn("Doubao TTS is not configured", stderr.getvalue())

    def test_require_tts_fails_preflight_when_unconfigured(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            report = {"film": str(film), "verdict": "RUNNING", "stages": {}}
            with patch.object(tts_doubao, "load_tts_dotenv"), \
                    patch.object(tts_doubao, "configured", return_value=False), \
                    redirect_stderr(io.StringIO()):
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.note_tts_configuration(film, report, require_tts=True)
            self.assertEqual(caught.exception.categories, ["gate_error"])
            self.assertIn("require-tts", str(caught.exception))


class StaleSubclipAsrModeTests(unittest.TestCase):
    def test_clear_stale_part1_asr_mode_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            mode = {
                "mode": "i2v",
                "take_task": "shots/candidates/S05/part-1/take.task.json",
                "take_sha256": "a" * 64,
                "asr_sha256": "b" * 64,
            }
            entry = {
                "plan_version": subclip_plan.SUBCLIP_PLAN_VERSION,
                "spoken": row["spoken"], "sec": row["sec"], "job": row["job"],
                "frame_sha256": "c" * 64,
                "beat_plan_sha256": "d" * 64,
                "parts": [
                    {"sec": 4.5, "spoken": "省得", "job": "a"},
                    {"sec": 4.5, "spoken": "来回翻", "job": "b"},
                ],
                "raw": {"raw": {"sha256": "e" * 64, "path": "qa/raw/S05-aaaaaaaaaaaa-subclip-split.json"}},
                "part_modes": {"1": mode},
            }
            _write(film / subclip_plan.SUBCLIP_PLANS_NAME, {"shots": {"S05": entry}})
            self.assertTrue(subclip_plan.clear_stale_part1_asr_mode(film, row))
            saved = json.loads((film / subclip_plan.SUBCLIP_PLANS_NAME).read_text())
            self.assertNotIn("part_modes", saved["shots"]["S05"])

    def test_current_subclip_plan_wraps_unrecoverable_errors_as_stage_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            with patch.object(subclip_plan, "current", side_effect=ValueError(
                    "S05: invalid subclip split evidence: subclip Part 1 ASR mode requires a failed ref2v take")), \
                    patch.object(subclip_plan, "clear_stale_part1_asr_mode", return_value=False):
                with self.assertRaises(automation.StageFailure) as caught:
                    h3_submit._current_subclip_plan(film, row)
            self.assertEqual(caught.exception.categories, ["tool_error"])
            self.assertTrue((caught.exception.evidence or {}).get("h3_exhaustion", {}).get("subclip_chain"))

    def test_current_subclip_plan_retries_after_clearing_stale_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            recovered = {"parts": [], "id": "cleared"}
            with patch.object(subclip_plan, "current", side_effect=[
                ValueError("S05: invalid subclip split evidence: Part 1 ASR mode take binding changed"),
                recovered,
            ]), patch.object(subclip_plan, "clear_stale_part1_asr_mode", return_value=True) as clear:
                self.assertIs(h3_submit._current_subclip_plan(film, row), recovered)
            clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
