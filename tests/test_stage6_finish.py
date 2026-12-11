"""Unit tests for Stage 6 finish: caption proportional fallback, music strip, 20ms afade."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replica_pipeline.assemble_tools import (  # noqa: E402
    CLIP_AFADE_SEC,
    SPEECH_HEAD_PAD_SEC,
    SPEECH_TAIL_PAD_SEC,
    align_phrases_to_asr,
    detect_trim_window,
    ensure_cue_monotone,
    proportional_align_phrases,
    recommended_font_size,
    validate_assemble_data,
)
from replica_pipeline.music_strip import (  # noqa: E402
    clip_afade_filter,
    music_strip_enabled,
    strip_film_shots,
    strip_h3_music,
)


class CaptionProportionalFallbackTests(unittest.TestCase):
    def test_missing_word_timestamps_uses_proportional_and_passes_qc(self) -> None:
        phrases = [
            {"spoken": "你看", "caption": "你看"},
            {"spoken": "这个包真好看", "caption": "这个包真好看"},
        ]
        with mock.patch(
            "replica_pipeline.assemble_tools.speech_window_for_clip",
            return_value=(0.2, 3.8),
        ):
            cues = align_phrases_to_asr(
                Path("S12.mp4"),
                chars=[],  # no word-level timestamps
                phrases=phrases,
                trim_t0=0.0,
                clip_dur=4.0,
                offset=10.0,
                shot="S12",
                allow_proportional=True,
            )
        self.assertEqual(len(cues), 2)
        self.assertTrue(all(c["align"] == "proportional" for c in cues))
        self.assertEqual(cues[0]["text"], "你看")
        self.assertAlmostEqual(cues[0]["start"], 10.2, places=2)
        self.assertLess(cues[0]["end"], cues[1]["start"] + 1e-6)
        self.assertAlmostEqual(cues[-1]["end"], 13.8, places=2)
        # Monotone guard
        fixed = ensure_cue_monotone(cues)
        for a, b in zip(fixed, fixed[1:]):
            self.assertLessEqual(a["end"], b["start"] + 1e-6)
            self.assertLess(a["start"], a["end"])

        with tempfile.TemporaryDirectory() as tmp:
            film = Path(tmp)
            (film / "qa").mkdir()
            cues_path = film / "qa" / "captions.asr-cues.json"
            cues_path.write_text(json.dumps(fixed, ensure_ascii=False))
            (film / "qa" / "assemble-check.json").write_text(
                json.dumps(
                    {
                        "bgm_source": "none",
                        "has_captions": True,
                        "caption_align": "proportional",
                        "caption_align_fallback": [
                            {"shot": "S12", "caption_align_fallback": "proportional"}
                        ],
                        "width": 1152,
                        "caption_font_px": recommended_font_size(1152),
                        "leading_glitch_trimmed": True,
                        "caption_cues_path": "qa/captions.asr-cues.json",
                        "clip_afade_sec": CLIP_AFADE_SEC,
                    }
                )
            )
            self.assertEqual(validate_assemble_data(film), [])

    def test_proportional_weights_by_char_count(self) -> None:
        cues = proportional_align_phrases(
            ["你看", "这个包真好看"],
            clip_dur=5.0,
            window=(0.0, 5.0),
            shot="S12",
        )
        self.assertEqual(len(cues), 2)
        # Second phrase is longer → wider span
        self.assertGreater(cues[1]["end"] - cues[1]["start"], cues[0]["end"] - cues[0]["start"])

    def test_ensure_cue_monotone_fixes_overlap_and_inverted(self) -> None:
        cues = ensure_cue_monotone(
            [
                {"start": 1.0, "end": 0.5, "text": "a"},
                {"start": 1.1, "end": 2.0, "text": "b"},
                {"start": 1.5, "end": 2.5, "text": "c"},
            ]
        )
        for row in cues:
            self.assertLess(row["start"], row["end"])
        for a, b in zip(cues, cues[1:]):
            self.assertLessEqual(a["end"], b["start"] + 1e-6)


class MusicStripTests(unittest.TestCase):
    def test_enabled_env_toggle(self) -> None:
        with mock.patch.dict("os.environ", {"REPLICA_STRIP_H3_MUSIC": "0"}, clear=False):
            self.assertFalse(music_strip_enabled(None))
        with mock.patch.dict("os.environ", {"REPLICA_STRIP_H3_MUSIC": "1"}, clear=False):
            self.assertTrue(music_strip_enabled(None))
        self.assertFalse(music_strip_enabled(False))
        self.assertTrue(music_strip_enabled(True))

    def test_strip_degrades_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            film = Path(tmp)
            (film / "shots").mkdir()
            (film / "qa").mkdir()
            src = film / "shots" / "S07.mp4"
            src.write_bytes(b"not-a-real-video")
            with mock.patch("replica_pipeline.music_strip._demusic_command", return_value=None), mock.patch(
                "replica_pipeline.music_strip._strip_with_demucs",
                side_effect=RuntimeError("demucs boom"),
            ), mock.patch(
                "replica_pipeline.music_strip.file_sha256",
                return_value="abc123",
            ):
                receipt = strip_h3_music(film, "S07", enabled=True)
            self.assertFalse(receipt["stripped"])
            self.assertIn("degraded", str(receipt.get("reason") or ""))
            # Original untouched
            self.assertEqual(src.read_bytes(), b"not-a-real-video")

    def test_strip_film_shots_disabled_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            film = Path(tmp)
            (film / "qa").mkdir()
            (film / "qa" / "REBEAT-PLAN.json").write_text(
                json.dumps({"shots": [{"id": "S01"}, {"id": "S02"}]})
            )
            summary = strip_film_shots(film, enabled=False)
            self.assertEqual(summary["stripped_shots"], [])
            self.assertEqual(len(summary["shots"]), 2)
            self.assertTrue(all(r.get("reason") == "disabled" for r in summary["shots"]))

    def test_strip_cache_hit_replays_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            film = Path(tmp)
            (film / "shots").mkdir()
            src = film / "shots" / "S03.mp4"
            src.write_bytes(b"orig-bytes")
            digest = "deadbeef"
            cache = film / "qa" / "music-strip" / "S03"
            cache.mkdir(parents=True)
            cleaned = cache / f"{digest}.mp4"
            cleaned.write_bytes(b"cleaned-bytes")
            (cache / f"{digest}.json").write_text(
                json.dumps(
                    {
                        "shot": "S03",
                        "stripped": True,
                        "engine": "demucs",
                        "intervals": [{"start": 0.2, "end": 3.8}],
                        "source_sha256": digest,
                    }
                )
            )
            with mock.patch("replica_pipeline.music_strip.file_sha256", return_value=digest), mock.patch(
                "replica_pipeline.music_strip._demusic_command",
                return_value=["demusic"],
            ):
                receipt = strip_h3_music(film, "S03", enabled=True)
            self.assertTrue(receipt.get("cache_hit"))
            self.assertTrue(receipt["stripped"])
            self.assertEqual(src.read_bytes(), b"cleaned-bytes")
            self.assertIn("0.2", str(receipt.get("intervals")))


class ClipAfadeTests(unittest.TestCase):
    def test_clip_afade_filter_20ms(self) -> None:
        self.assertEqual(CLIP_AFADE_SEC, 0.02)
        filt = clip_afade_filter(duration=4.0, fade=0.02)
        self.assertEqual(
            filt,
            "afade=t=in:st=0:d=0.020,afade=t=out:st=3.980:d=0.020",
        )

    def test_clip_afade_short_clip_clamps_duration(self) -> None:
        filt = clip_afade_filter(duration=0.01, fade=0.02)
        # duration raised to at least 2*fade + epsilon
        self.assertIn("afade=t=in:st=0:d=0.020", filt)
        self.assertIn("afade=t=out:st=", filt)

    def test_clip_afade_skips_out_when_no_tail_pad(self) -> None:
        # Speech flush to clip end: keep fade-in only so last syllable is not ramped away.
        filt = clip_afade_filter(duration=4.0, fade=0.02, fade_out=False)
        self.assertEqual(filt, "afade=t=in:st=0:d=0.020")
        self.assertNotIn("afade=t=out", filt)


class SpeechTailPadTests(unittest.TestCase):
    def test_spoken_trim_keeps_020s_tail_pad(self) -> None:
        self.assertEqual(SPEECH_TAIL_PAD_SEC, 0.20)
        self.assertEqual(SPEECH_HEAD_PAD_SEC, 0.05)
        # Speech long enough that min_clip_sec does not dominate the tail pad.
        chars = [
            {"text": "里", "start": 0.40, "end": 0.55},
            {"text": "面", "start": 0.55, "end": 0.70},
            {"text": "怎", "start": 1.80, "end": 2.00},
        ]
        audio = {
            "duration": 3.00,
            "segments": [(0.40, 2.00)],
            "leading_glitch": None,
        }
        with mock.patch("replica_pipeline.assemble_tools.scan_audio_glitches", return_value=audio):
            win = detect_trim_window(Path("S01.mp4"), chars)
        self.assertTrue(win["trimmed_tail"])
        self.assertAlmostEqual(win["last_word_end"], 2.00)
        # Force ≥0.20s after last word, clamped inside source duration.
        self.assertGreaterEqual(win["t1"] - win["last_word_end"], 0.20 - 1e-6)
        self.assertAlmostEqual(win["t1"], 2.20)
        self.assertAlmostEqual(win["tail_pad_applied"], SPEECH_TAIL_PAD_SEC)
        self.assertLessEqual(win["t1"], audio["duration"] + 1e-9)
        self.assertAlmostEqual(win["t0"], max(0.0, 0.40 - SPEECH_HEAD_PAD_SEC))

    def test_tail_pad_clamps_to_source_end_when_short(self) -> None:
        chars = [
            {"text": "喜", "start": 0.20, "end": 0.40},
            {"text": "欢", "start": 0.40, "end": 0.90},
        ]
        # Only 0.08s left after last word — pad must clamp, never past dur.
        audio = {
            "duration": 0.98,
            "segments": [(0.20, 0.90)],
            "leading_glitch": None,
        }
        with mock.patch("replica_pipeline.assemble_tools.scan_audio_glitches", return_value=audio):
            win = detect_trim_window(Path("S13.mp4"), chars)
        self.assertLessEqual(win["t1"], audio["duration"] + 1e-9)
        self.assertAlmostEqual(win["t1"], 0.98)
        self.assertGreaterEqual(win["tail_pad_applied"], 0.0)
        self.assertLessEqual(win["tail_pad_applied"], SPEECH_TAIL_PAD_SEC + 1e-6)

    def test_vad_cannot_end_before_last_word(self) -> None:
        # VAD ends early; pad must still be measured from the later word end.
        chars = [
            {"text": "走", "start": 0.30, "end": 0.50},
            {"text": "线", "start": 1.80, "end": 2.00},
        ]
        audio = {
            "duration": 3.00,
            "segments": [(0.30, 1.50)],  # VAD short of last word end
            "leading_glitch": None,
        }
        with mock.patch("replica_pipeline.assemble_tools.scan_audio_glitches", return_value=audio):
            win = detect_trim_window(Path("S12.mp4"), chars)
        self.assertGreaterEqual(win["t1"], 2.00 + SPEECH_TAIL_PAD_SEC - 1e-6)
        self.assertAlmostEqual(win["t1"], 2.20)
        self.assertAlmostEqual(win["last_word_end"], 2.00)


if __name__ == "__main__":
    unittest.main()

