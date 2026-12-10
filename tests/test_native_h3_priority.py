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


if __name__ == "__main__":
    unittest.main()
