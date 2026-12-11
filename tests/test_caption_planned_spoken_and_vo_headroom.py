"""Stage-6 planned_spoken captions + Stage 2/3 short-shot VO headroom."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replica_pipeline import assemble_tools  # noqa: E402
from replica_pipeline.script_lint import (  # noqa: E402
    SHORT_SHOT_PLANNING_DERATE,
    SHORT_SHOT_SEC,
    SPEECH_PLANNING_DERATE,
    estimate_zh_speech,
    lint_prompt,
    speech_headroom_sec,
    speech_sayable_budget,
    vo_speech_timing,
)


class PlannedSpokenCaptionTests(unittest.TestCase):
    def test_asr_homophones_never_burn_into_cues(self) -> None:
        """ASR may hear 伞人/通心; burned text must stay 伞绳/通勤 from plan."""
        planned_phrases = [
            {"spoken": "黑白点的伞绳", "display": "黑白点的伞绳"},
            {"spoken": "通勤逛街", "display": "通勤逛街"},
        ]
        # Homophone ASR glyphs (同音错别字) with valid word timestamps.
        asr_chars = []
        cursor = 0.2
        for ch in "黑白点的伞人通心逛奖":
            asr_chars.append({"text": ch, "start": cursor, "end": cursor + 0.28})
            cursor += 0.30
        dbs = [-12.0] * 80
        with mock.patch.object(assemble_tools, "audio_db_bins", return_value=dbs):
            cues = assemble_tools.align_phrases_to_asr(
                Path("S05.mp4"),
                asr_chars,
                planned_phrases,
                trim_t0=0.0,
                clip_dur=5.0,
                offset=0.0,
                shot="S05",
                allow_proportional=True,
            )
        joined = "".join(cue["text"] for cue in cues)
        self.assertIn("伞绳", joined)
        self.assertIn("通勤", joined)
        self.assertNotIn("伞人", joined)
        self.assertNotIn("通心", joined)
        self.assertNotIn("逛奖", joined)
        for cue in cues:
            self.assertEqual(cue["source"], "script")
            self.assertNotRegex(cue["text"], r"伞人|通心|逛奖|散人")
        # Timestamps must be monotone and non-overlapping.
        fixed = assemble_tools.ensure_cue_monotone(cues)
        for cue in fixed:
            self.assertLess(cue["start"], cue["end"])
        for left, right in zip(fixed, fixed[1:]):
            self.assertLessEqual(left["end"], right["start"] + 1e-6)

    def test_proportional_fallback_also_keeps_planned_glyphs(self) -> None:
        phrases = [
            {"spoken": "看这根伞绳", "display": "看这根伞绳"},
            {"spoken": "通勤很合适", "display": "通勤很合适"},
        ]
        with mock.patch.object(
            assemble_tools, "speech_window_for_clip", return_value=(0.1, 2.5)
        ):
            cues = assemble_tools.align_phrases_to_asr(
                Path("S02.mp4"),
                chars=[],  # force proportional
                phrases=phrases,
                trim_t0=0.0,
                clip_dur=3.0,
                shot="S02",
                allow_proportional=True,
            )
        self.assertTrue(all(c["align"] == "proportional" for c in cues))
        self.assertEqual(cues[0]["text"], "看这根伞绳")
        self.assertEqual(cues[1]["text"], "通勤很合适")


class ShortShotVoHeadroomTests(unittest.TestCase):
    def test_sayable_budget_reserves_tail_headroom(self) -> None:
        # Longer cuts: stricter of 12% derate vs 0.35s pad → 12% derate wins.
        self.assertAlmostEqual(speech_sayable_budget(6.0), round(6.0 * SPEECH_PLANNING_DERATE, 3))
        self.assertGreaterEqual(speech_headroom_sec(6.0), 0.35)
        # Short showcase cuts use the 15% derate (not a crushing fixed pad).
        self.assertLessEqual(1.5, SHORT_SHOT_SEC)
        self.assertAlmostEqual(speech_sayable_budget(1.5), round(1.5 * SHORT_SHOT_PLANNING_DERATE, 3))
        self.assertGreater(speech_headroom_sec(1.5), 0.2)
        self.assertAlmostEqual(speech_sayable_budget(4.0), round(4.0 * SPEECH_PLANNING_DERATE, 3))

    def test_short_shot_vo_density_rejects_overcrowded_line(self) -> None:
        row = {"id": "S03", "sec": 1.5, "t0": 0.0, "t1": 1.5}
        # ~8 han chars at normal 4.4/s ≈ 1.82s > sayable 1.275s.
        crowded = "先看这个前面拉链"
        with self.assertRaises(ValueError) as ctx:
            vo_speech_timing(row, crowded)
        self.assertIn("sayable", str(ctx.exception))
        # A refined short clause must fit inside 1.5 × 0.85 sayable.
        short = "看拉链"
        timing = vo_speech_timing(row, short)
        self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)
        self.assertAlmostEqual(timing["budget_sec"], speech_sayable_budget(1.5))
        self.assertGreaterEqual(timing["headroom_sec"], 0.2)

    def test_lint_prompt_errors_when_short_shot_overflows_headroom(self) -> None:
        prompt = (
            "<Picture 1> product close-up.\n"
            "<d>先看这个前面有好几处细节要注意一下</d>"
        )
        result = lint_prompt(prompt, shot_id="S04", shot_sec=1.5, silent=False)
        self.assertFalse(result["ok"])
        self.assertTrue(any("sayable" in err or "clipped" in err for err in result["errors"]))

    def test_longer_shot_still_fits_reasonable_copy(self) -> None:
        row = {"id": "S01", "sec": 4.0, "t0": 0.0, "t1": 4.0}
        spoken = "这款包日常出门很合适"
        # Sanity: estimate under planning budget so pace stays normal.
        est = estimate_zh_speech(spoken)["estimated_sec"]
        self.assertLessEqual(est, speech_sayable_budget(4.0) + 1e-9)
        timing = vo_speech_timing(row, spoken)
        self.assertEqual(timing["pace"], "normal")
        self.assertGreaterEqual(timing["headroom_sec"], 0.3)


if __name__ == "__main__":
    unittest.main()
