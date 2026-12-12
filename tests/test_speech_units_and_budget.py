"""Pronunciation units, hook budget, ASR token parity, and caption weights."""
from __future__ import annotations

import unittest
from pathlib import Path

from replica_pipeline import asr_verify
from replica_pipeline.assemble_tools import proportional_align_phrases
from replica_pipeline.script_lint import (
    PACE_RATES_ZH,
    SHORT_SHOT_PLANNING_DERATE,
    count_speech_units,
    estimate_zh_speech,
    speech_sayable_budget,
)

ROOT = Path(__file__).resolve().parents[1]


class SpeechUnitTests(unittest.TestCase):
    def test_50ml_matches_chinese_reading_timing_and_asr(self) -> None:
        digit = count_speech_units("50ml")
        spoken = count_speech_units("五十毫升")
        self.assertAlmostEqual(spoken, 4, delta=0.01)
        self.assertAlmostEqual(digit, spoken, delta=0.5)
        self.assertEqual(count_speech_units("50mL"), digit)
        self.assertEqual(count_speech_units("500"), 2)
        self.assertEqual(count_speech_units("五百"), 2)
        self.assertEqual(count_speech_units("50"), count_speech_units("五十"))

        cues = proportional_align_phrases(
            ["50ml", "五十毫升"],
            clip_dur=4.0,
            window=(0.0, 4.0),
        )
        self.assertEqual(len(cues), 2)
        left = cues[0]["end"] - cues[0]["start"]
        right = cues[1]["end"] - cues[1]["start"]
        self.assertAlmostEqual(left, right, delta=0.05)

        result = asr_verify.compare_meaning("50ml", "五十毫升")
        self.assertGreaterEqual(result["coverage"], 0.80)
        self.assertNotIn("number or negation changed", result["issues"])
        self.assertEqual(result["verdict"], "PASS", result["issues"])

    def test_spf_and_type_c_are_not_overcounted(self) -> None:
        # Spoken form is S-P-F + 五十 + 加.
        self.assertLessEqual(count_speech_units("SPF50+"), 6)
        self.assertEqual(count_speech_units("SPF50+"), 6)
        self.assertEqual(count_speech_units("Type-C"), 2)
        self.assertLess(count_speech_units("Type-C"), len("Type-C"))
        self.assertEqual(count_speech_units("TypeC"), 2)
        self.assertEqual(count_speech_units("USB-C"), 4)
        self.assertLess(count_speech_units("USB-C"), len("USB-C"))
        self.assertEqual(count_speech_units("Hz"), 2)
        self.assertEqual(count_speech_units("Hz"), count_speech_units("赫兹"))

        spf = asr_verify.compare_meaning("SPF50+", "SPF五十加")
        self.assertGreaterEqual(spf["coverage"], 0.80)
        self.assertNotIn("number or negation changed", spf["issues"])
        self.assertEqual(spf["verdict"], "PASS", spf["issues"])

        for heard in ("type c", "TypeC", "Type-C"):
            result = asr_verify.compare_meaning("Type-C", heard)
            self.assertGreaterEqual(result["coverage"], 0.80, heard)
            self.assertNotIn("number or negation changed", result["issues"])
            self.assertEqual(result["verdict"], "PASS", (heard, result["issues"]))

    def test_different_number_or_dropped_negation_still_fails(self) -> None:
        for expected, heard in (
            ("50ml", "15ml"),
            ("50ml", "十五毫升"),
            ("SPF50+", "SPF15+"),
            ("只要50", "只要15"),
            ("不能水洗", "能水洗"),
            ("没有破损", "有破损"),
        ):
            result = asr_verify.compare_meaning(expected, heard)
            self.assertEqual(result["verdict"], "FAIL", (expected, heard, result["issues"]))
            self.assertIn("number or negation changed", result["issues"])

    def test_short_shot_budget_never_exceeds_the_shot(self) -> None:
        self.assertLessEqual(speech_sayable_budget(0.15), 0.15)
        self.assertGreaterEqual(speech_sayable_budget(0.15), 0.0)
        self.assertEqual(speech_sayable_budget(0), 0.0)
        # 1.2s keeps the derate. A hard 0.4s pad must not collapse the line.
        self.assertAlmostEqual(
            speech_sayable_budget(1.2), round(1.2 * SHORT_SHOT_PLANNING_DERATE, 3)
        )
        self.assertGreater(speech_sayable_budget(1.2), 0.8)

    def test_proportional_weights_use_pronunciation_units(self) -> None:
        self.assertEqual(proportional_align_phrases([], clip_dur=2.0), [])
        # Type-C is 2 spoken units. Raw letters (including the hyphen) are wider
        # than 清爽好用, so a character weight would give Type-C the longer slice.
        self.assertLess(count_speech_units("Type-C"), count_speech_units("清爽好用"))
        self.assertGreater(len("Type-C"), len("清爽好用"))
        cues = proportional_align_phrases(
            ["Type-C", "清爽好用"],
            clip_dur=6.0,
            window=(0.0, 6.0),
        )
        self.assertLess(cues[0]["end"] - cues[0]["start"], cues[1]["end"] - cues[1]["start"])

        spf = count_speech_units("SPF50+")
        clause = "这个防晒日常出门也很清爽"
        self.assertGreater(count_speech_units(clause), spf)
        weighted = proportional_align_phrases(
            ["SPF50+", clause],
            clip_dur=10.0,
            window=(0.0, 10.0),
        )
        self.assertGreater(
            weighted[1]["end"] - weighted[1]["start"],
            weighted[0]["end"] - weighted[0]["start"],
        )

    def test_hook_budget_comes_from_the_normal_rate(self) -> None:
        source = (ROOT / "replica_pipeline" / "automation.py").read_text()
        self.assertNotIn("13 speech units / Chinese characters", source)
        self.assertNotIn("13 Chinese characters", source)
        self.assertIn("pronunciation units", source)
        self.assertIn("3 * estimate_zh_speech", source)
        rate = estimate_zh_speech("啊")["rate"]
        self.assertEqual(rate, PACE_RATES_ZH["normal"])
        self.assertAlmostEqual(round(3 * rate, 1), 13.2, places=1)


if __name__ == "__main__":
    unittest.main()
