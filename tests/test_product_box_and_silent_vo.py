"""Coverage for product_box VLM tolerance and silent-shot VO auto-clear."""
from __future__ import annotations

import unittest
from copy import deepcopy
from unittest import mock

from replica_pipeline import automation, review_policy
from replica_pipeline.reference_clip import normalize_product_box, valid_box


class NormalizeProductBoxTests(unittest.TestCase):
    def test_valid_xywh_passthrough(self):
        box = [0.1, 0.2, 0.3, 0.4]
        self.assertEqual(normalize_product_box(box), box)
        self.assertTrue(valid_box(normalize_product_box(box)))

    def test_clamp_overflow_xywh(self):
        # x+w > 1 → shrink width
        out = normalize_product_box([0.7, 0.7, 0.5, 0.5])
        self.assertIsNotNone(out)
        self.assertTrue(valid_box(out))
        self.assertAlmostEqual(out[0] + out[2], 1.0, places=6)
        self.assertAlmostEqual(out[1] + out[3], 1.0, places=6)

    def test_xyxy_corners_converted(self):
        # Clearly corners: x2/y2 > 1 if treated as width
        out = normalize_product_box([0.1, 0.2, 0.8, 0.9])
        # 0.1+0.8<=1 and 0.2+0.9>1 → xyxy path via as_xywh_invalid on height
        self.assertIsNotNone(out)
        self.assertTrue(valid_box(out))
        self.assertAlmostEqual(out[0], 0.1, places=6)
        self.assertAlmostEqual(out[1], 0.2, places=6)
        self.assertGreater(out[2], 0)
        self.assertGreater(out[3], 0)

    def test_zero_area_and_malformed_return_none(self):
        self.assertIsNone(normalize_product_box([0.5, 0.5, 0.0, 0.2]))
        self.assertIsNone(normalize_product_box([0.5, 0.5, 0.2, 0.0]))
        self.assertIsNone(normalize_product_box("nope"))
        self.assertIsNone(normalize_product_box([1, 2, 3]))
        self.assertIsNone(normalize_product_box(None))


class StillReviewProductBoxTests(unittest.TestCase):
    def _context(self):
        scale = {
            "mode": "held",
            "carry": "in_hands",
            "bottom_above_waist": True,
            "measurements": [{"dimension": "height", "cue": "hand_width", "ratio": 2.0}],
        }
        return {
            "review_kind": "still-first",
            "clean_count": 1,
            "product_required": True,
            "size": {"physical_cm": {"height": 20}},
            "visual_review_schema": review_policy.VISUAL_REVIEW_SCHEMA_VERSION,
        }, scale

    def _base_response(self, scale):
        return {
            **dict.fromkeys(("identity_match", "person_match", "no_extra_tags", "no_captions"), True),
            "product_box": [0.1, 0.1, 0.4, 0.4],
            "clean_refs_ok": [True],
            "scale": scale,
            "issues": [],
        }

    def test_clamps_invalid_box_instead_of_raising(self):
        context, scale = self._context()
        response = self._base_response(scale)
        response["product_box"] = [0.8, 0.8, 0.5, 0.5]  # overflows unit square as xywh
        result = review_policy.still_review(response, context)
        self.assertTrue(valid_box(response["product_box"]))
        self.assertNotIn("product_box", [i["check"] for i in result["blocking_issues"]])

    def test_unusable_box_is_retryable_blocking_not_valueerror(self):
        context, scale = self._context()
        response = self._base_response(scale)
        response["product_box"] = [0.5, 0.5, 0.0, 0.0]
        result = review_policy.still_review(response, context)
        self.assertEqual(result["verdict"], "FAIL")
        checks = [item["check"] for item in result["blocking_issues"]]
        self.assertIn("product_box", checks)
        self.assertIsNone(response["product_box"])

    def test_missing_box_key_is_retryable_blocking_not_valueerror(self):
        context, scale = self._context()
        response = self._base_response(scale)
        del response["product_box"]
        result = review_policy.still_review(response, context)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("product_box", [item["check"] for item in result["blocking_issues"]])


class SilentVoAutoclearTests(unittest.TestCase):
    def test_forces_empty_spoken_on_silent_source(self):
        from replica_pipeline import beats

        rows = beats.plan_base({"beats": [
            {"id": "B01", "kind": "content", "t0": 0, "t1": 2, "source_line": ""},
        ]})["shots"]
        response = {
            "shots": [{
                "id": rows[0]["id"],
                "spoken": "这里不该有口播",
                "role": "HOST",
                "hook": "",
                "hook_reason": "",
                "clause_mapping": [],
            }],
            "facts_exhausted": False,
            "density_reason": "",
        }
        plan = {"shots": deepcopy(rows)}
        with mock.patch("builtins.print") as printed:
            text, density = automation._vo_draft(plan, response, [""], {}, 0)
        self.assertTrue(plan["shots"][0]["silent"])
        self.assertEqual(plan["shots"][0]["spoken"], "")
        self.assertEqual(density["per_shot"][rows[0]["id"]]["remake_chars"], 0)
        self.assertNotIn(f"{rows[0]['id']}:", text)
        warning = " ".join(str(call) for call in printed.call_args_list)
        self.assertIn("silent source shot", warning)
        self.assertIn("forcing empty spoken", warning)


if __name__ == "__main__":
    unittest.main()
