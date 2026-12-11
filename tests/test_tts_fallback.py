"""Doubao TTS fallback, dynamic voice match, filler ASR, and HOST lock tests."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import asr_verify, tts_doubao, tts_fallback
from replica_pipeline.script_lint import speech_chars


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _silent_mp4(path: Path, sec: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=720x1280:d={sec}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        check=True,
    )


def _tone_wav(path: Path, sec: float = 1.5) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency=880:duration={sec}",
            "-ac", "1", "-ar", "48000", str(path),
        ],
        check=True,
    )
    return path.read_bytes()


class FillerAsrTests(unittest.TestCase):
    def test_harmless_one_or_two_char_fillers_pass(self):
        script = "我知道你们出门得带个包。"
        for pad in ("你", "现在"):
            with self.subTest(pad=pad):
                result = asr_verify.compare_meaning(script, pad + script, strict_additions=True)
                self.assertEqual(result["verdict"], "PASS", result["issues"])

    def test_kit_prefix_and_meaning_change_still_fail(self):
        script = "我知道你们出门得带个包。"
        kit = asr_verify.compare_meaning(script, "中广景" + script, strict_additions=True)
        self.assertEqual(kit["verdict"], "FAIL")
        self.assertTrue(any(issue.startswith("added spoken words:") for issue in kit["issues"]))
        self.assertTrue(asr_verify.is_garble_speech_failure({
            **kit, "recognized": "中广景" + script, "expected_spoken": script,
        }))
        # Acoustic near-homophone pairs are forgiven by asr_verify; use a clear meaning swap.
        changed = asr_verify.compare_meaning("这款双肩包特别轻便", "那只旅行箱非常沉重", strict_additions=True)
        self.assertEqual(changed["verdict"], "FAIL")
        self.assertTrue(
            any(("changed words:" in issue) or ("added spoken words:" in issue) or ("missing" in issue)
                for issue in changed["issues"]),
            changed["issues"],
        )


class DotenvCredentialTests(unittest.TestCase):
    def test_loads_video_factory_env_aliases_without_shell_export(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "\n".join([
                    "VIDEO_FACTORY_VOLC_TTS_APP_ID=app-from-dotenv",
                    "VIDEO_FACTORY_VOLC_TTS_ACCESS_TOKEN=token-from-dotenv",
                    "VIDEO_FACTORY_VOLC_TTS_RESOURCE_ID=seed-tts-2.0",
                    "# VIDEO_FACTORY_ARK_API_KEY should also work as speech X-Api-Key",
                    "VIDEO_FACTORY_ARK_API_KEY=",
                ]) + "\n",
                encoding="utf-8",
            )
            saved = {
                key: os.environ.pop(key)
                for key in list(os.environ)
                if key.startswith(("VIDEO_FACTORY_", "VOLC_TTS_", "REPLICA_VOLC_", "ARK_API_KEY"))
            }
            try:
                tts_doubao._DOTENV_LOADED = False
                tts_doubao._DOTENV_FILES = ()
                loaded = tts_doubao.load_tts_dotenv(force=True, paths=[env_path])
                self.assertEqual([path.resolve() for path in loaded], [env_path.resolve()])
                self.assertTrue(tts_doubao.configured())
                summary = tts_doubao.credential_source_summary()
                self.assertEqual(
                    [Path(path).resolve() for path in summary["dotenv_files"]],
                    [env_path.resolve()],
                )
                self.assertEqual(summary["env_key_names"]["app_id"], "VIDEO_FACTORY_VOLC_TTS_APP_ID")
                self.assertEqual(summary["env_key_names"]["access_token"], "VIDEO_FACTORY_VOLC_TTS_ACCESS_TOKEN")
                # Never expose secret values in the summary payload.
                blob = json.dumps(summary)
                self.assertNotIn("token-from-dotenv", blob)
                self.assertNotIn("app-from-dotenv", blob)
            finally:
                for key in list(os.environ):
                    if key.startswith(("VIDEO_FACTORY_", "VOLC_TTS_", "REPLICA_VOLC_", "ARK_API_KEY")):
                        os.environ.pop(key, None)
                os.environ.update(saved)
                tts_doubao._DOTENV_LOADED = False
                tts_doubao._DOTENV_FILES = ()


class VoiceMatchTests(unittest.TestCase):
    def test_no_global_default_speaker_requires_traits_or_override(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            with self.assertRaises(tts_doubao.DoubaoTTSError):
                tts_doubao.resolve_speaker(film, traits={})

    def test_match_female_and_male_from_person_lock_traits(self):
        female = tts_doubao.match_speaker_from_traits({
            "gender": "女性", "apparent_age": "成年青年", "hair": "短发", "outfit": "素色浅蓝针织上衣",
        })
        self.assertEqual(female["gender"], "female")
        self.assertIn("female", female["speaker"])
        male = tts_doubao.match_speaker_from_traits({
            "gender": "男性", "apparent_age": "中年", "hair": "短发", "outfit": "深色外套",
        })
        self.assertEqual(male["gender"], "male")
        self.assertIn("male", male["speaker"])

    def test_resolve_speaker_locks_into_voice_lock_via_annotate(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            _write_json(film / "qa/PERSON-LOCK.json", {
                "traits": {
                    "gender": "女性", "apparent_age": "成年青年",
                    "hair": "黑色齐肩短发", "outfit": "素色浅蓝针织上衣、米白色长裤",
                },
                "place": "studio",
            })
            voice = tts_doubao.resolve_speaker(film)
            tts_fallback.annotate_voice_lock_tts(film, "HOST", voice["speaker"])
            meta = json.loads((film / "qa/VOICE-LOCK.json").read_text())
            host = meta["roles"]["HOST"]
            self.assertEqual(host["tts_speaker"], voice["speaker"])
            self.assertEqual(host["audio_source"], "tts_fallback")
            self.assertEqual(tts_fallback.host_tts_locked(film), voice["speaker"])


class TtsCacheAndRemuxTests(unittest.TestCase):
    def test_cache_hit_makes_zero_api_calls_and_atempo_capped(self):
        calls = []

        def fake_post(text, speaker, rate):
            calls.append((text, speaker, rate))
            # Encode a tiny fake mp3 by writing wav then... synthesize_to_cache expects mp3 bytes
            # that ffmpeg can read. Produce real mp3 bytes via ffmpeg.
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / "t.wav"
                mp3 = Path(td) / "t.mp3"
                _tone_wav(wav, sec=1.2)
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-codec:a", "libmp3lame", str(mp3)],
                    check=True,
                )
                return mp3.read_bytes()

        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            video = film / "shots" / "S01.mp4"
            _silent_mp4(video, sec=2.0)
            video_sha = __import__("replica_pipeline.video_qa", fromlist=["file_sha256"]).file_sha256(video)
            first = tts_doubao.synthesize_to_cache(
                film, "S01", spoken="你好世界", video_sha=video_sha,
                speaker="zh_female_yingyujiaoxue_uranus_bigtts", rate=1.0, post=fake_post,
            )
            self.assertFalse(first["cache_hit"])
            self.assertEqual(len(calls), 1)
            second = tts_doubao.synthesize_to_cache(
                film, "S01", spoken="你好世界", video_sha=video_sha,
                speaker="zh_female_yingyujiaoxue_uranus_bigtts", rate=1.0, post=fake_post,
            )
            self.assertTrue(second["cache_hit"])
            self.assertEqual(len(calls), 1)
            out = film / "shots" / "S01-tts.mp4"
            # Force a long TTS clip relative to a short target to exercise atempo.
            long_wav = film / "qa" / "tts" / "long.wav"
            _tone_wav(long_wav, sec=3.0)
            fitted = tts_doubao.replace_shot_audio(video, long_wav, out, target_sec=2.0)
            self.assertLessEqual(fitted["atempo"], tts_doubao.MAX_ATEMPO + 1e-9)
            with self.assertRaises(tts_doubao.DoubaoTTSError):
                tts_doubao.replace_shot_audio(video, long_wav, out, target_sec=2.0, max_atempo=1.5)


class SpeechTriggerTests(unittest.TestCase):
    def test_garble_triggers_immediately_mild_waits_for_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            meaning = {
                "cer": 0.6, "coverage": 0.3, "recognized": "中广景迷你款乱码",
                "expected_spoken": "你好", "issues": ["added spoken words: 中 广 景 迷 你 款"],
            }
            _write_json(film / "qa/H3-MEANING.json", {"shots": {"S01": meaning}})
            task = {
                "failure_categories": ["asr_meaning"],
                "candidate_visual_review": {"status": "PASS"},
                "download_sha256": "a" * 64,
            }
            tts_fallback.set_tts_fallback_enabled(True)
            try:
                self.assertTrue(tts_fallback.should_trigger_tts_fallback(film, "S01", task))

                mild = {
                    "cer": 0.2, "coverage": 0.9, "recognized": "这款盒",
                    "expected_spoken": "这款包", "issues": ["changed words: 包 → 盒"],
                }
                _write_json(film / "qa/H3-MEANING.json", {"shots": {"S01": mild}})
                _write_json(film / "qa/CANDIDATES.json", {"shots": {"S01": {"items": []}}})
                self.assertFalse(tts_fallback.should_trigger_tts_fallback(film, "S01", task))
                _write_json(film / "qa/CANDIDATES.json", {"shots": {"S01": {"items": [
                    {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["x"]},
                ]}}})
                self.assertFalse(tts_fallback.should_trigger_tts_fallback(film, "S01", task))
                _write_json(film / "qa/CANDIDATES.json", {"shots": {"S01": {"items": [
                    {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["x"]},
                    {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["y"]},
                ]}}})
                self.assertTrue(tts_fallback.should_trigger_tts_fallback(film, "S01", task))
            finally:
                tts_fallback.set_tts_fallback_enabled(False)


class HostBootstrapTtsTests(unittest.TestCase):
    def test_s01_tts_unlocks_s02_and_reuses_same_speaker(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for shot in ("S01", "S02"):
                _silent_mp4(film / "shots" / f"{shot}.mp4", sec=2.0)
            _write_json(film / "qa/REBEAT-PLAN.json", {"shots": [
                {"id": "S01", "sec": 2, "spoken": "你好世界", "beat": {}, "role": "HOST",
                 "generation_mode": {"mode": "beat"}},
                {"id": "S02", "sec": 2, "spoken": "继续介绍", "beat": {}, "role": "HOST",
                 "generation_mode": {"mode": "beat"}},
            ]})
            _write_json(film / "qa/PERSON-LOCK.json", {
                "traits": {
                    "gender": "女性", "apparent_age": "成年青年",
                    "hair": "黑色齐肩短发", "outfit": "素色浅蓝针织上衣",
                },
                "place": "studio",
            })
            _write_json(film / "qa/AUTORUN.json", {"shots": {}, "stages": {}, "verdict": "RUNNING"})
            (film / "prompts").mkdir()
            (film / "prompts" / "S01.txt").write_text("<HOST><d>你好世界</d>\n")
            (film / "prompts" / "S02.txt").write_text("<HOST><d>继续介绍</d>\n")

            calls = []

            def fake_post(text, speaker, rate):
                calls.append(speaker)
                with tempfile.TemporaryDirectory() as td:
                    wav = Path(td) / "t.wav"
                    mp3 = Path(td) / "t.mp3"
                    _tone_wav(wav, sec=1.0)
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-codec:a", "libmp3lame", str(mp3)],
                        check=True,
                    )
                    return mp3.read_bytes()

            # Pretend ASR always passes after remux.
            pass_meaning = {
                "verdict": "PASS", "issues": [], "coverage": 1.0, "cer": 0.0,
                "blocking_issues": [], "minor_issues": [], "unknown_checks": [],
                "policy_version": 1, "policy_sha256": "p" * 64,
                "asr_sha256": "b" * 64, "video_sha256": "c" * 64,
                "expected_spoken": "你好世界", "recognized": "你好世界",
            }

            def fake_verify(film_path, shot, **kwargs):
                video = film_path / "shots" / f"{shot}.mp4"
                sha = __import__("replica_pipeline.video_qa", fromlist=["file_sha256"]).file_sha256(video)
                asr = film_path / "qa/asr" / f"{shot}.json"
                asr.parent.mkdir(parents=True, exist_ok=True)
                _write_json(asr, {"segments": [{"text": speech_chars(
                    json.loads((film_path / "qa/REBEAT-PLAN.json").read_text())["shots"][
                        0 if shot == "S01" else 1
                    ]["spoken"]
                )}], "video_sha256": sha})
                entry = {
                    **pass_meaning,
                    "video_sha256": sha,
                    "asr_sha256": __import__("replica_pipeline.video_qa", fromlist=["file_sha256"]).file_sha256(asr),
                    "asr_path": str(asr.relative_to(film_path)),
                    "expected_spoken": speech_chars(
                        next(row["spoken"] for row in json.loads((film_path / "qa/REBEAT-PLAN.json").read_text())["shots"]
                             if row["id"] == shot)
                    ),
                    "recognized": speech_chars(
                        next(row["spoken"] for row in json.loads((film_path / "qa/REBEAT-PLAN.json").read_text())["shots"]
                             if row["id"] == shot)
                    ),
                }
                asr_verify.write_meaning(film_path, shot, entry)
                return entry

            def fake_review(film_path, shot, **kwargs):
                return {
                    "status": "PASS", "issues": [], "failure_categories": [],
                    "blocking_issues": [], "minor_issues": [], "unknown_checks": [],
                    "policy_version": 1, "policy_sha256": "p" * 64,
                }

            _write_json(film / "tasks" / "S01.task.json", {
                "state": "NEEDS_ACCEPTANCE",
                "failure_categories": ["asr_meaning"],
                "candidate_visual_review": {"status": "PASS"},
                "download_sha256": __import__("replica_pipeline.video_qa", fromlist=["file_sha256"]).file_sha256(
                    film / "shots" / "S01.mp4"
                ),
            })

            tts_fallback.set_tts_fallback_enabled(True)
            try:
                with patch.object(tts_fallback, "verify_shot_meaning", side_effect=fake_verify), \
                     patch.object(tts_fallback, "review_shot", side_effect=fake_review), \
                     patch.object(tts_fallback, "record_shot_review", return_value=None), \
                     patch.object(tts_fallback, "ensure_voice_lock", side_effect=lambda film, **kw: (
                         tts_fallback.annotate_voice_lock_tts(
                             film, "HOST",
                             tts_doubao.resolve_speaker(film)["speaker"],
                         ) or {"wav": "qa/voice-lock/S01-voice.wav"}
                     )):
                    # ensure_voice_lock mock should also create wav meta; simplify by writing bank.
                    (film / "qa/voice-lock").mkdir(parents=True)
                    _tone_wav(film / "qa/voice-lock" / "S01-voice.wav", sec=0.5)
                    result = tts_fallback.apply_tts_fallback(film, "S01", provider="openai", post=fake_post)

                self.assertTrue(result["ok"])
                speaker = result["tts_speaker"]
                self.assertTrue(speaker)
                self.assertEqual(tts_fallback.host_tts_locked(film), speaker)

                # S02 gate: voice bank + tts lock present.
                from replica_pipeline.voice_lock import voice_requirements
                # Rebuild a valid voice bank entry pointing at current S01.
                from replica_pipeline.video_qa import file_sha256
                s01_sha = file_sha256(film / "shots" / "S01.mp4")
                _write_json(film / "qa/VOICE-LOCK.json", {
                    "roles": {
                        "HOST": {
                            "source_shot": "S01",
                            "source_sha256": s01_sha,
                            "wav": "qa/voice-lock/S01-voice.wav",
                            "wav_sha256": file_sha256(film / "qa/voice-lock" / "S01-voice.wav"),
                            "tts_speaker": speaker,
                            "audio_source": "tts_fallback",
                        }
                    }
                })
                role, bootstrap, bank = voice_requirements(film, "S02", verify_bank=True)
                self.assertEqual(role, "HOST")
                self.assertEqual(bootstrap, "S01")
                self.assertIsNotNone(bank)

                state = {"duration_requested": 2.0, "download_sha256": file_sha256(film / "shots" / "S02.mp4")}
                forced = tts_fallback.maybe_force_host_tts(
                    film, "S02", film / "shots" / "S02.mp4", state, "HOST", "S01", post=fake_post,
                )
                self.assertIsNotNone(forced)
                self.assertEqual(forced["speaker"], speaker)
                self.assertTrue(all(item == speaker for item in calls))
            finally:
                tts_fallback.set_tts_fallback_enabled(False)


if __name__ == "__main__":
    unittest.main()
