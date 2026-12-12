"""Small-product scale, printed packaging, and sub-2s frame sampling."""
from __future__ import annotations

import unittest

from replica_pipeline import review_policy, shot_review


def _checks(issues: list[dict]) -> list[str]:
    return [item["check"] for item in issues]


class SmallProductScaleTests(unittest.TestCase):
    def test_small_or_finger_occluded_measurement_is_not_a_hard_scale_fail(self):
        small = {"physical_cm": {"height": 1.5}}
        scale = {"mode": "held", "carry": "in_hands", "bottom_above_waist": None, "measurements": [
            {"dimension": "height", "cue": "hand_width", "ratio": 1.0},
        ]}
        issues = review_policy.size_issues(scale, small)
        self.assertNotIn("size_out_of_tolerance", _checks(issues))
        self.assertIn("not_measurable", _checks(issues))
        self.assertEqual(review_policy.evaluate([], issues)["verdict"], "PASS")

        occluded = {"physical_cm": {"height": 27}}
        covered = {"mode": "held", "carry": "in_hands", "bottom_above_waist": None, "measurements": [
            {"dimension": "height", "cue": "hand_width", "ratio": 0.1, "finger_occluded": True},
        ]}
        covered_issues = review_policy.size_issues(covered, occluded)
        self.assertNotIn("size_out_of_tolerance", _checks(covered_issues))
        self.assertIn("not_measurable", _checks(covered_issues))
        self.assertEqual(review_policy.evaluate([], covered_issues)["verdict"], "PASS")

    def test_large_bag_far_out_of_tolerance_still_blocks(self):
        size = {"physical_cm": {"height": 27, "width": 26}}
        scale = {"mode": "held", "carry": "in_hands", "bottom_above_waist": None, "measurements": [
            {"dimension": "height", "cue": "torso_width", "ratio": 0.2},
        ]}
        issues = review_policy.size_issues(scale, size)
        self.assertIn("size_out_of_tolerance", _checks(issues))
        self.assertEqual(review_policy.evaluate([], issues)["verdict"], "FAIL")
        self.assertIn("size_out_of_tolerance", review_policy.load_policy()["checks"])
        self.assertEqual(
            review_policy.load_policy()["checks"]["size_out_of_tolerance"]["severity"], "blocking",
        )

    def test_worn_rule_waist_check_skips_desk_beauty_products(self):
        beauty = {
            "physical_cm": {"height": 12},
            "worn_rule": "above the waist",
            "phrase": "desk beauty bottle",
            "product_category": "beauty",
        }
        scale = {"mode": "worn", "carry": "not_worn", "bottom_above_waist": False, "measurements": []}
        issues = review_policy.size_issues(scale, beauty)
        self.assertNotIn("worn_rule", _checks(issues))
        self.assertFalse(any("Bag bottom" in item["evidence"] for item in issues))
        desk = {**scale, "mode": "desk", "bottom_above_waist": None}
        desk_issues = review_policy.size_issues(desk, {**beauty, "worn_rule": "包底在腰以上"})
        self.assertNotIn("worn_rule", _checks(desk_issues))
        self.assertFalse(any("Bag bottom" in item["evidence"] for item in desk_issues))

        bag = {"physical_cm": {"height": 30}, "worn_rule": "包底在腰以上"}
        bag_scale = {"mode": "worn", "carry": "both_shoulders", "bottom_above_waist": False, "measurements": []}
        self.assertIn("worn_rule", _checks(review_policy.size_issues(bag_scale, bag)))


class PrintedPackagingTests(unittest.TestCase):
    def test_bottle_print_is_not_a_blocking_caption_and_subtitles_still_are(self):
        for evidence in (
            "SPF 50 printed on the bottle",
            "50 ml printed on the pack",
            "Type-C printed on the device",
        ):
            with self.subTest(evidence=evidence):
                finding = review_policy.issue("captions", evidence, "Leave the factory print.", "blocking")
                result = review_policy.evaluate([finding])
                self.assertTrue(review_policy.printed_packaging_caption(evidence))
                self.assertEqual(result["verdict"], "PASS")
                self.assertEqual(result["blocking_issues"], [])
                self.assertEqual(result["minor_issues"][0]["check"], "captions")
        overlay = review_policy.issue(
            "captions", "burned-in subtitle overlay across the bottom", "Remove the subtitle.", "blocking",
        )
        blocked = review_policy.evaluate([overlay])
        self.assertEqual(blocked["verdict"], "FAIL")
        self.assertEqual(blocked["blocking_issues"][0]["check"], "captions")
        self.assertEqual(review_policy.load_policy()["checks"]["captions"]["severity"], "blocking")


class ShortShotFrameTimesTests(unittest.TestCase):
    def test_frame_times_accepts_one_second_shot(self):
        row = {"id": "S01", "sec": 1.0, "t0": 0, "t1": 1.0}
        times = shot_review.frame_times(row, 1.0)
        self.assertGreaterEqual(len(times), 2)
        self.assertGreater(times[-1]["generated"], times[0]["generated"])
        shorter = shot_review.frame_times({**row, "sec": 0.8, "t1": 0.8}, 0.8)
        self.assertGreaterEqual(len(shorter), 2)


if __name__ == "__main__":
    unittest.main()
