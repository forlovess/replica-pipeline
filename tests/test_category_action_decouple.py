"""Category-safe subclip actions, bag-only dark-cavity retry, and kit size phrases."""
from __future__ import annotations

import re
import unittest

from replica_pipeline import automation, beats, runtime_opts, subclip_plan

_FORBIDDEN = ("strap", "shoulder", "cavity", "compartment", "zipper", "肩带", "内腔")


def _row(name: str, spoken: str, *, sec: float = 9.0) -> dict:
    return {
        "id": "S02",
        "sec": sec,
        "spoken": spoken,
        "silent": False,
        "job": f"Show the {name}.",
        "beat": {"subject": name, "product_visible": True, "shot_size": "medium", "t0": 0, "t1": sec},
    }


def _assert_generic_job(test: unittest.TestCase, job: str) -> None:
    folded = job.casefold()
    for bad in _FORBIDDEN:
        test.assertNotIn(bad, folded, job)
    test.assertRegex(job, r"(?i)lift and present|slowly turn|point at the front|touch or point|tilt or turn")


class GenericSubclipActionTests(unittest.TestCase):
    def test_beauty_and_phone_use_lift_turn_or_point(self):
        cases = (
            ("美妆瓶", "日常怎么用"),
            ("phone", "看细节"),
        )
        for name, spoken in cases:
            row = _row(name, spoken)
            profile = subclip_plan.product_structure_profile(row=row)
            self.assertEqual(profile["kind"], "generic", name)
            self.assertFalse(profile["allows_single_shoulder_action"])
            self.assertTrue(subclip_plan.eligible(row))
            self.assertFalse(subclip_plan.eligible({**row, "sec": 7}))
            for text in (spoken, "日常怎么用", "看细节", "拉开里面看看", "肩带可调节"):
                job = subclip_plan.interaction_job_for_spoken(text, part_index=2, row=row)
                _assert_generic_job(self, job)

    def test_generic_rewrites_strap_and_cavity_jobs(self):
        row = _row("美妆瓶", "看这支美妆瓶。日常怎么用。打开看看里面。")
        parts = [
            {"sec": 3.0, "spoken": "看这支美妆瓶。", "job": "Show the bottle outline."},
            {"sec": 3.0, "spoken": "日常怎么用。",
             "job": "Slip one strap or the near wear point onto the body and lightly settle it so the worn/carry pose reads clearly."},
            {"sec": 3.0, "spoken": "打开看看里面。",
             "job": "Open or part the near compartment with one hand and hold the interior briefly visible to camera."},
        ]
        enriched = subclip_plan.ensure_interaction_jobs(parts, row=row)
        self.assertEqual(enriched[0]["job"], parts[0]["job"])
        self.assertNotEqual(enriched[1]["job"], enriched[2]["job"])
        for part in enriched:
            folded = part["job"].casefold()
            for bad in _FORBIDDEN:
                self.assertNotIn(bad, folded, part["job"])
        for part in enriched[1:]:
            _assert_generic_job(self, part["job"])

    def test_daily_or_chuan_alone_is_not_apparel(self):
        daily = subclip_plan.product_structure_profile(row=_row("美妆瓶", "日常怎么穿"))
        self.assertEqual(daily["kind"], "generic")
        styling = subclip_plan.product_structure_profile(row=_row("phone", "这件穿搭好看"))
        self.assertEqual(styling["kind"], "generic")
        dress = subclip_plan.product_structure_profile(row=_row("红色连衣裙", "这件连衣裙怎么穿"))
        self.assertEqual(dress["kind"], "apparel")
        wear = subclip_plan.interaction_job_for_spoken("怎么穿上身", part_index=2, structure=dress)
        self.assertRegex(wear, r"(?i)strap|wear|adjust")
        shown = subclip_plan.interaction_job_for_spoken("看看版型", part_index=2, structure=dress)
        self.assertNotRegex(shown, r"(?i)open or part the near compartment|storage cavity")

    def test_backpack_and_sling_keep_strap_and_open_jobs(self):
        dual = _row("粉色双肩包", "日常出门怎么背怎么搭？")
        dual["job"] = "Show the dual-shoulder backpack."
        profile = subclip_plan.product_structure_profile(row=dual)
        self.assertEqual(profile["kind"], "dual_backpack")
        self.assertFalse(profile["allows_single_shoulder_action"])
        wear = subclip_plan.interaction_job_for_spoken(
            "日常出门怎么背怎么搭？", part_index=2, structure=profile)
        self.assertRegex(wear, r"(?i)both (?:original )?shoulder straps|top handle|dual-strap")
        self.assertNotRegex(wear, r"(?i)slip one strap|one shoulder|single[- ]shoulder")

        sling = _row("黑色斜挎包", "斜挎出门。拉开里面。")
        sling["job"] = "Show the cross-body shoulder bag."
        sling_profile = subclip_plan.product_structure_profile(row=sling)
        self.assertEqual(sling_profile["kind"], "single_shoulder")
        self.assertTrue(sling_profile["allows_single_shoulder_action"])
        sling_wear = subclip_plan.interaction_job_for_spoken(
            "日常出门怎么背怎么搭？", part_index=2, structure=sling_profile)
        self.assertRegex(sling_wear, r"(?i)slip one strap|wear point")
        opened = subclip_plan.interaction_job_for_spoken(
            "拉开里面分区更好找。", part_index=3, structure=sling_profile)
        self.assertRegex(opened, r"(?i)compartment|interior")

    def test_prompt_lists_profile_actions(self):
        generic = subclip_plan.allowed_action_prompt(subclip_plan._generic_structure())
        self.assertIn("lift and present", generic.casefold())
        self.assertIn("slowly turn", generic.casefold())
        self.assertIn("fingertip", generic.casefold())
        self.assertIn("Never invent straps or open a storage cavity.", generic)
        self.assertNotIn("open/reveal a compartment", generic)
        self.assertNotIn("dual-strap wear", generic)
        bag = subclip_plan.allowed_action_prompt(
            {"kind": "dual_backpack", "allows_single_shoulder_action": False, "allows_dual_wear": True})
        self.assertIn("dual-strap wear", bag)
        self.assertIn("open/reveal a compartment", bag)


class DarkCavityAndHoldTests(unittest.TestCase):
    def test_bag_cavity_cue_and_nonbag_shadow_tip(self):
        self.assertTrue(runtime_opts.dark_cavity_visual_failure(
            ["beat_intent"],
            [{"evidence": "内腔和腔体都看不清"}],
            "开口内部",
        ))
        self.assertTrue(runtime_opts.dark_cavity_evidence("compartment floor and inner walls"))
        self.assertFalse(runtime_opts.dark_cavity_visual_failure(
            ["beat_intent"],
            [{"evidence": "看不清，阴影很重"}],
            "看不清 阴影",
        ))
        self.assertFalse(runtime_opts.dark_cavity_evidence("interior storage space is too dark"))
        tip = runtime_opts.GENERIC_SUBJECT_LIGHTING_TIP
        folded = tip.casefold()
        for bad in ("cavity", "strap", "shoulder", "handle", "backpack", "内腔", "肩带"):
            self.assertNotIn(bad, folded)
        self.assertIn("brighten the subject", folded)
        self.assertTrue(runtime_opts.generic_dark_read("产品看不清，脸上有阴影"))
        self.assertFalse(runtime_opts.generic_dark_read("开口内部的内腔"))

    def test_empty_simplify_job_is_generic_hold(self):
        text = runtime_opts.simplify_action_job("")
        folded = text.casefold()
        self.assertNotIn("backpack", folded)
        self.assertNotIn("shoulder", folded)
        self.assertNotIn("top handle", folded)
        self.assertIn("steady", folded)
        self.assertIn("unchanged", folded)
        kept = runtime_opts.simplify_action_job("Turn the bottle slowly")
        self.assertIn("single clear product showcase", kept)
        self.assertIn("Original intent", kept)
        self.assertIn("Turn the bottle slowly", kept)


class PlacementInsideTests(unittest.TestCase):
    def test_packaging_is_not_placed_inside_a_bag(self):
        pattern = automation.PLACEMENT_INSIDE
        for text in ("装进包装", "放进包装", "袋装食品很好吃"):
            self.assertIsNone(pattern.search(text), text)
        for text in ("放进包内", "装进袋", "She put the cloth into the bag."):
            self.assertIsNotNone(pattern.search(text), text)


class KitSizePhraseTests(unittest.TestCase):
    def test_nonbag_size_survives_and_bag_phrase_still_translates(self):
        row = {"id": "S01", "job": "Show the product.", "beat": {"subject": "美妆瓶"}}
        beauty = beats.kit_carry_direction(row, {"phrase": "旅行装容量"})
        self.assertIn("travel-size capacity", beauty.casefold())
        screen = beats.kit_carry_direction(row, {"phrase": "屏幕尺寸"})
        self.assertIn("screen size", screen.casefold())
        unknown = beats.kit_carry_direction(row, {"phrase": "釉色肩线外扩"})
        self.assertIn("釉色肩线外扩", unknown)
        self.assertIn("[", unknown)
        bag = beats.kit_carry_direction(row, {"worn_rule": "包底在腰以上"})
        self.assertIn("bag bottom at or above the waist", bag.casefold())
        mini = beats.kit_carry_direction(row, {"phrase": "近正方形迷你包"})
        self.assertIn("mini near-square bag", mini.casefold())
        worn = (
            "上身镜按实物与上身比例参考图，包底在腰以上。"
            "手持、开袋按近正方形迷你包相对成年前臂和躯干的实际比例。"
        )
        carry = beats.kit_carry_direction(row, {"worn_rule": worn, "phrase": "迷你款，正面近正方形"})
        self.assertIn("bag bottom at or above the waist", carry)
        self.assertIn("mini near-square bag", carry.casefold())
        self.assertIsNone(re.search(r"[\u3400-\u9fff]", carry))


if __name__ == "__main__":
    unittest.main()
