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
    align_phrases_to_asr,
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


if __name__ == "__main__":
    unittest.main()
