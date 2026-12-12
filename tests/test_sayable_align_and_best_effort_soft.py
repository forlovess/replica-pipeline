"""Stage 2/3↔5 sayable alignment + H3_BEST_EFFORT softenable visual soft-pass."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import h3_submit, runtime_opts, script_lint, tts_fallback
from replica_pipeline.subclip_plan import validate_parts


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


class SayableAlignTests(unittest.TestCase):
    def test_mild_overflow_is_warning_not_hard_error(self) -> None:
        # Reproduce night-batch-04 03 S05 subclip: fast just over sayable by <0.30s.
        shot_sec = 3.9
        sayable = script_lint.speech_sayable_budget(shot_sec)
        # 25% planning reserve: 3.9 × 0.75 = 2.925 (was 3.315 at the 0.85 derate).
        self.assertAlmostEqual(sayable, round(shot_sec * script_lint.SPEECH_PLANNING_DERATE, 3), places=3)
        # Build spoken so the fast estimate sits in (sayable, sayable + slack].
        spoken = ""
        est_fast = 0.0
        while est_fast <= sayable:
            spoken += "啊"
            est_fast = script_lint.estimate_zh_speech(spoken, pace="fast")["estimated_sec"]
        self.assertGreater(est_fast, sayable)
        self.assertLessEqual(est_fast - sayable, script_lint.SAYABLE_SOFT_SLACK_SEC + 1e-9)
        prompt = f"<Picture 1> product.\n<d>{spoken}</d>"
        lint = script_lint.lint_prompt(prompt, shot_id="S05", shot_sec=shot_sec, silent=False, mode="beat")
        self.assertTrue(lint["ok"], lint["errors"])
        self.assertTrue(any("mild sayable overflow" in w for w in lint["warnings"]))

    def test_subclip_plan_uses_same_sayable_gate_no_loose_escape(self) -> None:
        # Fast estimate near raw sec*1.05 would previously pass via escape; now sayable rejects.
        row = {
            "id": "S05",
            "sec": 3.9,
            "spoken": "这根伞绳肩带可调节，黑白点挺好看，包身是哑光黑。",
            "job": "Show the cord strap and hold the bag steady at the waist.",
            "beat": {"shot_size": "medium"},
        }
        # One part covering the whole shot with overcrowded copy.
        crowded = "这根伞绳肩带可调节黑白点挺好看包身是哑光黑通勤逛街出门都方便再看看细节"
        parts = [{"sec": 3.9, "spoken": crowded, "job": row["job"]}]
        with self.assertRaises(ValueError):
            validate_parts(row, parts)

    def test_auto_fit_before_subclip_lint_hard_fail(self) -> None:
        shot_sec = 3.9
        # Force overflow past soft slack so lint errors, then auto-trim recovers.
        long_spoken = "这根伞绳肩带可调节。黑白点挺好看。包身是哑光黑。通勤逛街随手出门都方便。再看一眼细节。"
        overflow = script_lint.sayable_overflow_sec(long_spoken, shot_sec)
        self.assertGreater(overflow, script_lint.SAYABLE_SOFT_SLACK_SEC)
        prompt = f"<Picture 1> hold.\n<Audio 1> lock.\n<d>{long_spoken}</d>"
        lint = script_lint.lint_prompt(prompt, shot_id="S05", shot_sec=shot_sec, silent=False, mode="beat")
        self.assertFalse(lint["ok"])
        fitted_lint, _, fitted_prompt = h3_submit._lint_prompt_with_sayable_fit(
            prompt, None, dict(shot_id="S05", shot_sec=shot_sec, silent=False, mode="beat"),
        )
        self.assertTrue(fitted_lint["ok"], fitted_lint["errors"])
        self.assertNotEqual(fitted_prompt, prompt)
        self.assertTrue(any("auto-trimmed" in w for w in fitted_lint["warnings"]))


class BestEffortSoftVisualTests(unittest.TestCase):
    def test_best_effort_accepts_softenable_low_motion_with_prior_visual_pass(self) -> None:
        self.assertTrue(runtime_opts.best_effort_visual_acceptable(["beat_intent", "low_motion_loop"]))
        self.assertFalse(runtime_opts.best_effort_visual_acceptable(["structure_hallucination"]))
        self.assertFalse(runtime_opts.best_effort_visual_acceptable(["identity", "low_motion_loop"]))

        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S05"
            cand = film / "shots" / "candidates" / shot / "take-01.mp4"
            cand.parent.mkdir(parents=True)
            cand.write_bytes(b"fake-mp4")
            digest = "a" * 64
            task_cand = film / "tasks" / f"{shot}-cand.task.json"
            _write_json(task_cand, {
                "state": "DOWNLOADED", "task_id": "t1",
                "download_sha256": digest, "sha256": digest,
            })
            item = {
                "visual_status": "PASS",
                "failure_categories": ["asr_meaning"],
                "issues": ["changed words: 来 → 懒"],
                "video": str(cand.relative_to(film)),
                "task": str(task_cand.relative_to(film)),
                "coverage": 0.95,
                "cer": 0.05,
            }
            meaning = {
                "verdict": "FAIL", "issues": ["changed words: 来 → 懒"],
                "blocking_issues": [], "asr_sha256": "m" * 64,
                "video_sha256": digest, "cer": 0.05, "coverage": 0.95,
                "expected_spoken": "不用来回翻。", "recognized": "不用懒迴翻",
            }
            fail_review = {
                "status": "FAIL", "verdict": "FAIL",
                "failure_categories": ["beat_intent", "low_motion_loop"],
                "issues": ["static hold", "strap not shown"],
                "review_id": "r" * 32, "review_version": 1,
                "shot_sha256": digest, "provider": "mock",
                "raw": {"beat": "x"},
            }
            with mock.patch.object(tts_fallback, "select_best_effort_h3_candidate",
                                   return_value=(cand, json.loads(task_cand.read_text()), item, meaning)), \
                    mock.patch.object(tts_fallback, "shot_row", return_value={
                        "id": shot, "silent": False, "spoken": "不用来回翻。", "job": "hold",
                    }), \
                    mock.patch.object(tts_fallback, "voice_requirements", return_value=("", shot, None)), \
                    mock.patch.object(tts_fallback, "verify_shot_meaning", return_value={
                        **meaning, "verdict": "PASS", "issues": [], "blocking_issues": [],
                        "asr_path": f"qa/asr/{shot}.json",
                    }), \
                    mock.patch.object(tts_fallback, "review_shot", return_value=fail_review), \
                    mock.patch.object(tts_fallback, "speech_chars", return_value="不用来回翻"), \
                    mock.patch.object(tts_fallback, "write_meaning"), \
                    mock.patch.object(tts_fallback, "file_sha256", return_value=digest), \
                    mock.patch.object(tts_fallback, "_copy_artifact") as copy_art, \
                    mock.patch.object(tts_fallback, "record_shot_review") as rec:
                def _copy(src, dst):
                    Path(dst).parent.mkdir(parents=True, exist_ok=True)
                    Path(dst).write_bytes(Path(src).read_bytes())
                copy_art.side_effect = _copy
                def _rec(f, sid, entry):
                    _write_json(Path(f) / "qa" / "H3-VISUAL-LOCK.json", {"shots": {sid: entry}})
                rec.side_effect = _rec
                with mock.patch.object(tts_fallback, "mark_audio_source"), \
                        mock.patch.object(tts_fallback, "ensure_voice_lock"):
                    out = tts_fallback.apply_h3_best_effort(film, shot, provider="auto")
            self.assertTrue(out.get("ok"))
            lock = json.loads((film / "qa" / "H3-VISUAL-LOCK.json").read_text())
            self.assertEqual(lock["shots"][shot].get("status"), "PASS")
            self.assertTrue(lock["shots"][shot].get("soft_action_accepted"))


if __name__ == "__main__":
    unittest.main()
