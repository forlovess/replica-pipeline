"""Tighter sayable reserve and vo-density floor / sparse-facts exhaustion."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from replica_pipeline import automation, pipeline
from replica_pipeline.script_lint import (
    SPEECH_COMFORT_FRACTION,
    SPEECH_PLANNING_DERATE,
    estimate_zh_speech,
    lint_prompt,
    speech_sayable_budget,
    spoken_fits_sayable,
    vo_speech_timing,
)


class SayableReserveTests(unittest.TestCase):
    def test_normal_shots_keep_about_fifteen_percent_and_old_edge_band_is_not_comfortable(self) -> None:
        self.assertAlmostEqual(SPEECH_PLANNING_DERATE, 0.70)
        self.assertAlmostEqual(SPEECH_COMFORT_FRACTION, 0.85)
        shot = 6.0
        sayable = speech_sayable_budget(shot)
        self.assertAlmostEqual(sayable, round(shot * 0.70, 3))
        self.assertGreaterEqual(shot - sayable, shot * 0.29)
        # Previous planning budget was shot × 0.88. A normal estimate in that
        # budget's 92–100% band must not stay on a comfortable normal pace.
        old_sayable = round(shot * 0.88, 3)
        spoken = "啊" * 22  # 22 / 4.4 = 5.0s
        normal = estimate_zh_speech(spoken)["estimated_sec"]
        self.assertGreater(normal, old_sayable * 0.92)
        self.assertLessEqual(normal, old_sayable + 1e-9)
        self.assertGreater(normal, sayable * SPEECH_COMFORT_FRACTION)
        row = {"id": "S01", "sec": shot, "t0": 0.0, "t1": shot}
        timing = vo_speech_timing(row, spoken)
        self.assertEqual(timing["pace"], "fast")
        self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)
        prompt = f"<Picture 1> product.\n<d>{spoken}</d>"
        lint = lint_prompt(prompt, shot_id="S01", shot_sec=shot, silent=False, mode="beat",
                           expect_audio_tag=False)
        self.assertTrue(lint["ok"], lint["errors"])
        self.assertTrue(any("tight timing" in warning for warning in lint["warnings"]))

        comfortable = "这款包日常出门很合适"
        comfortable_timing = vo_speech_timing(row, comfortable)
        self.assertEqual(comfortable_timing["pace"], "normal")
        self.assertLessEqual(
            comfortable_timing["normal_sec"], sayable * SPEECH_COMFORT_FRACTION + 1e-9
        )

    def test_empty_spoken_still_fits(self) -> None:
        for shot in (1.5, 6.0):
            self.assertTrue(spoken_fits_sayable("", shot))
            self.assertTrue(spoken_fits_sayable("", shot, pace="normal"))
            timing = vo_speech_timing({"id": "S02", "sec": shot, "t0": 0.0, "t1": shot}, "")
            self.assertEqual(timing["pace"], "normal")
            self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)


class VoDensityFloorTests(unittest.TestCase):
    def test_displayed_point_eight_zero_passes_and_point_seven_nine_fails(self) -> None:
        shown_as_floor = pipeline.vo_density_errors({
            "source_chars": 10000,
            "remake_chars": 7996,
            "ratio": 7996 / 10000,
            "facts_exhausted": False,
            "looped_claims": False,
        })
        self.assertEqual(shown_as_floor, [])
        self.assertEqual(pipeline.displayed_density_ratio(7996 / 10000), 0.80)

        below = pipeline.vo_density_errors({
            "source_chars": 1000,
            "remake_chars": 794,
            "ratio": 794 / 1000,
            "facts_exhausted": False,
            "looped_claims": False,
        })
        self.assertEqual(len(below), 1)
        self.assertIn("remake/source=0.79 < 0.80", below[0])
        self.assertNotIn("0.80 < 0.80", below[0])

        exhausted = pipeline.vo_density_errors({
            "source_chars": 1000,
            "remake_chars": 500,
            "ratio": 0.5,
            "facts_exhausted": True,
            "looped_claims": False,
        })
        self.assertEqual(exhausted, [])

        looped = pipeline.vo_density_errors({
            "source_chars": 100,
            "remake_chars": 90,
            "ratio": 0.9,
            "facts_exhausted": True,
            "looped_claims": True,
        })
        self.assertTrue(any("looped_claims" in item for item in looped))


def _near_floor_draft(remake: str, source: str, *, sec: float = 12.0) -> tuple[dict, dict, dict]:
    plan = {"shots": [{"id": "S01", "t0": 0.0, "t1": sec, "sec": sec}]}
    response = {
        "shots": [{
            "id": "S01",
            "spoken": remake,
            "hook": "粉格包",
            "hook_reason": "",
            "role": "HOST",
            "clause_mapping": [{
                "source_clause": source,
                "remake_clause": remake,
                "status": "kept",
                "reason": "",
            }],
        }],
        "facts_exhausted": False,
        "density_reason": "",
    }
    rules = {"allowed_claims": ["粉格包"]}
    return plan, response, rules


class SparseFactsExhaustionTests(unittest.TestCase):
    def test_near_floor_retry_can_be_marked_exhausted_but_half_ratio_cannot(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 28  # 31/40 = 0.775
        plan, response, rules = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(plan, response, [source], rules, len(source))

        text, density = automation._vo_draft(
            {"shots": [dict(plan["shots"][0])]}, response, [source], rules, len(source),
            repeated_density_failure=True,
        )
        self.assertGreaterEqual(density["ratio"], 0.75)
        self.assertLess(pipeline.displayed_density_ratio(density["ratio"]), 0.80)
        self.assertTrue(density["facts_exhausted"])
        self.assertFalse(density["looped_claims"])
        self.assertIn("product fact already spoken", density["reason"])
        self.assertTrue(response["facts_exhausted"])
        self.assertIn("S01:", text)

        short_source = "啊" * 20
        short_remake = "粉格包" + "呀" * 7  # 10/20 = 0.50
        short_plan, short_response, short_rules = _near_floor_draft(short_remake, short_source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source=0.50"):
            automation._vo_draft(
                short_plan, short_response, [short_source], short_rules, len(short_source),
                repeated_density_failure=True,
            )
        self.assertFalse(short_response["facts_exhausted"])

    def test_unused_claims_and_required_name_block_exhaustion(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 28
        plan, response, rules = _near_floor_draft(remake, source)
        rules = {**rules, "allowed_claims": ["粉格包", "可调节肩带"]}
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(
                plan, response, [source], rules, len(source), repeated_density_failure=True,
            )
        self.assertFalse(response["facts_exhausted"])

        named = {**rules, "allowed_claims": ["粉格包"], "required_product_name": "别的名字"}
        plan, response, _ = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(
                plan, response, [source], named, len(source), repeated_density_failure=True,
            )
        self.assertIsNone(automation._sparse_facts_exhaustion_reason(
            {"ratio": 0.77, "facts_exhausted": False, "looped_claims": True},
            remake, {"allowed_claims": ["粉格包"]},
        ))

    def test_stalled_retry_exhausts_even_when_optional_claims_remain(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 27  # 30/40 = 0.75; prior displayed ratio 0.79 did not improve
        plan, response, rules = _near_floor_draft(remake, source)
        rules = {**rules, "allowed_claims": ["粉格包", "可调节肩带"]}
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(plan, response, [source], rules, len(source), repeated_density_failure=True)
        text, density = automation._vo_draft(
            {"shots": [dict(plan["shots"][0])]}, response, [source], rules, len(source),
            repeated_density_failure=True, prior_density_shown=[0.79],
        )
        self.assertTrue(density["facts_exhausted"])
        self.assertIn("did not improve", density["reason"])
        self.assertIn("S01:", text)
        self.assertFalse(density["looped_claims"])

    def test_spoken_wardrobe_must_match_the_presenter_outfit(self) -> None:
        outfit = "米杏色针织衫，深色长裤"
        remake = "绿上衣配棕色水桶包，短裤球鞋都穿好了。"
        conflicts = automation.presenter_wardrobe_conflicts(remake, outfit)
        self.assertIn("绿上衣", conflicts)
        self.assertTrue(any("短裤" in item for item in conflicts))
        self.assertEqual(automation.presenter_wardrobe_conflicts("这个棕色水桶包容量很大", outfit), [])
        self.assertEqual(automation.presenter_wardrobe_conflicts("", outfit), [])
        self.assertIn("绿上衣", automation.presenter_wardrobe_conflicts(remake, "与参考源片出镜人一致"))
        source = remake
        plan, response, rules = _near_floor_draft(remake, source, sec=8.0)
        with self.assertRaisesRegex(automation.StageFailure, r"spoken wardrobe"):
            automation._vo_draft(
                plan, response, [source], {**rules, "presenter_outfit": outfit}, len(source),
            )

    def test_bie_de_mishear_passes_but_omitted_claim_phrase_fails(self) -> None:
        from replica_pipeline.asr_verify import compare_meaning
        expected = "凑近看，包面有鳄鱼压纹。我挑胸包，还想看看别的细节。"
        heard = "凑近看，包面有鳄鱼压纹。我挑胸包，还想看看鐵的细节。"
        ok = compare_meaning(expected, heard)
        self.assertEqual("PASS", ok["verdict"], ok["issues"])
        dropped = compare_meaning(expected, "我挑胸包，还想看看鐵的细节。")
        self.assertEqual("FAIL", dropped["verdict"])
        self.assertTrue(any("凑近看" in issue or "鳄鱼" in issue or "omitted" in issue or "missing" in issue
                            for issue in dropped["issues"]))
        negation = compare_meaning("别买这个包", "鐵买这个包")
        self.assertEqual("FAIL", negation["verdict"])
        self.assertTrue(any("negation" in issue or "changed words" in issue for issue in negation["issues"]))

    def test_vo_adapt_accepts_repeated_near_floor_density_failure(self) -> None:
        source_line = "啊" * 40
        remake = "粉格包" + "呀" * 28
        _, draft, _ = _near_floor_draft(remake, source_line)
        reviewed = dict(structure_match=True, rhythm_match=True, facts_supported=True, reason="", issues=[])
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            automation.write_json(film / "qa/source.json", {"path": str(source), "duration": 12.0})
            automation.write_json(film / "qa/source-asr.json", {"text": source_line})
            automation.write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格包"]})
            automation.write_json(film / "qa/SIZE-LOCK.json", {"source": "user_spec", "phrase": "迷你款"})
            regions = {"segments": [{"t0": 0, "t1": 12.0, "kind": "product_demo"}]}
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm",
                                 side_effect=[(item, "codex:test") for item in (draft, draft, reviewed)]) as invoke:
                automation.vo_adapt(film)
            self.assertEqual(invoke.call_count, 3)
            evidence = json.loads((film / "qa/vo-density.json").read_text())
            self.assertEqual([item["status"] for item in evidence["attempts"]], ["fail", "pass"])
            self.assertIn("vo-density", evidence["attempts"][0]["reason"])
            self.assertTrue(evidence["facts_exhausted"])
            self.assertFalse(evidence["looped_claims"])
            self.assertGreaterEqual(evidence["ratio"], 0.75)
            self.assertLess(pipeline.displayed_density_ratio(evidence["ratio"]), 0.80)
            raw = json.loads((film / evidence["raw"]["path"]).read_text())
            self.assertTrue(raw["response"]["facts_exhausted"])
            self.assertEqual(raw["response"]["density_reason"], evidence["reason"])
            self.assertIn("product fact already spoken", evidence["reason"])

    def test_source_hanging_accessory_is_rejected_unless_brief_allows_it(self) -> None:
        job = ("Medium shot. The gray tote stands front-on with the olive round pouch "
               "and mint cord hanging across the front.")
        reason = "用图中已确认的橄榄绿圆形挂包替换绿色玩偶，保留挂件亮相。"
        rules = {"product_name": "灰尼龙字母包",
                 "allowed_claims": ["灰色尼龙，正面有一行字母", "包口有抽绳", "可折叠、耐脏"]}
        leak = automation.source_accessory_leak_in_job(job, reason, rules=rules)
        self.assertIsNotNone(leak)
        self.assertIn("hanging accessory", leak)
        allowed = {**rules, "allowed_claims": rules["allowed_claims"] + ["正面有挂件"]}
        self.assertIsNone(automation.source_accessory_leak_in_job(job, reason, rules=allowed))
        clean = "Medium shot. The gray nylon tote stands front-on with the letter print readable."
        self.assertIsNone(automation.source_accessory_leak_in_job(clean, "", rules=rules))

    def test_hands_only_limb_added_presenter_is_demoted(self) -> None:
        from replica_pipeline import shot_review
        decision = {
            "verdict": "FAIL",
            "blocking_issues": [
                {"check": "added_presenter", "severity": "blocking",
                 "evidence": "The presenter's hand, forearm, trouser legs, and shoes appear throughout.",
                 "fix": "Frame the tote alone."},
                {"check": "beat_intent", "severity": "blocking",
                 "evidence": "The planned front-on still is missing.",
                 "fix": "Hold the still."},
            ],
            "minor_issues": [],
        }
        demoted = shot_review.demote_hands_only_limb_presenter(decision)
        self.assertEqual(demoted["verdict"], "FAIL")
        self.assertEqual([item["check"] for item in demoted["blocking_issues"]], ["beat_intent"])
        self.assertEqual(demoted["minor_issues"][0]["check"], "added_presenter")
        face = {
            "verdict": "FAIL",
            "blocking_issues": [
                {"check": "added_presenter", "severity": "blocking",
                 "evidence": "A face enters the product-only beat.",
                 "fix": "Keep the face out."},
            ],
            "minor_issues": [],
        }
        kept = shot_review.demote_hands_only_limb_presenter(face)
        self.assertEqual(kept["verdict"], "FAIL")
        self.assertEqual([item["check"] for item in kept["blocking_issues"]], ["added_presenter"])


if __name__ == "__main__":
    unittest.main()
