"""Still-cost guards: attempt caps, fail-fuse, boundary soft-pass red lines, STILL-USAGE."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import automation, night_batch, review_policy, still_usage
from replica_pipeline.vlm_review import write_json


def _size_issue(observed: float, expected: float = 1.0) -> dict:
    return review_policy.issue(
        "size_out_of_tolerance",
        f"height/torso_width: observed {observed:g}, expected {expected:.3f} ±25%",
        "Adjust the product height.",
        "blocking",
    )


def _shot_size_issue(delta: int) -> dict:
    return review_policy.issue(
        "shot_size",
        f"shot_size_delta={delta}",
        "Frame the main subject correctly.",
        "blocking" if delta >= 2 else "minor",
    )


class StillAttemptBudgetTests(unittest.TestCase):
    def test_anchor_keeps_four_non_anchor_uses_three(self):
        self.assertEqual(automation.STILL_ATTEMPTS, 3)
        self.assertEqual(automation.STILL_HARD_CAP, 4)
        self.assertEqual(automation.STILL_ANCHOR_ATTEMPTS, 4)
        self.assertEqual(automation.STILL_ANCHOR_HARD_CAP, 5)
        self.assertEqual(automation.still_attempt_budget("S01", "S01"), 4)
        self.assertEqual(automation.still_attempt_budget("S02", "S01"), 3)
        self.assertEqual(automation.still_attempt_budget("S01", "S01", rollback_used=True), 5)
        self.assertEqual(automation.still_attempt_budget("S02", "S01", rollback_used=True), 4)

    def test_charge_creates_autorun_and_respects_hard_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir()
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S02"}, {"id": "S01"}]})
            ok = []
            for _ in range(6):
                ok.append(automation.charge_still_attempt(film, "S02", canon_sid="S01"))
            self.assertEqual(ok, [True, True, True, True, False, False])
            report = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertEqual(report["shots"]["S02"]["still_attempts"], 4)

    def test_sync_still_attempt_ledger_aligns_with_make_stills(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir()
            write_json(film / automation.REPORT_NAME, {
                "film": str(film), "shots": {"S02": {**automation.blank_shot_state(), "still_attempts": 0}},
            })
            write_json(film / automation.STILL_RUN, {
                "total_attempts": {"S02": {"first": 3, "end": 0}},
                "history": [
                    {"shot": "S02", "kind": "first", "attempt": 1},
                    {"shot": "S02", "kind": "first", "attempt": 2},
                    {"shot": "S02", "kind": "first", "attempt": 3},
                ],
            })
            automation.sync_still_attempt_ledger(film)
            report = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertEqual(report["shots"]["S02"]["still_attempts"], 3)


class StillFailFuseTests(unittest.TestCase):
    def test_fail_fuse_stops_remaining_non_anchor_after_two_exhausted(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shots = [{"id": f"S{i:02d}"} for i in range(1, 6)]
            write_json(film / automation.PLAN_NAME, {"shots": shots})
            drawn: list[str] = []

            def lock_review(film_arg, row, provider):
                if row["id"] == "S01":
                    return {"verdict": "PASS", "blocking_issues": []}
                raise automation.StageFailure(
                    f"{row['id']}: identity miss",
                    "identity",
                    evidence={"blocking_issues": [{"check": "identity"}], "verdict": "FAIL"},
                )

            def draw(film_arg, row, kind, feedback, **kwargs):
                drawn.append(row["id"])
                return {"still_sha256": f"hash-{row['id']}-{len(drawn)}"}

            passed = {"verdict": "PASS", "blocking_issues": [], "minor_issues": [], "end_required": False}
            env = {"REPLICA_STILL_FAIL_FUSE": "1", "REPLICA_STILLS_CONCURRENCY": "1"}
            with patch.dict(os.environ, env, clear=False), \
                    patch.object(automation, "_init_person"), \
                    patch.object(automation, "_draw_still", side_effect=draw), \
                    patch.object(automation, "_write_still_reviews", side_effect=lock_review), \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "review_still_with_vlm", return_value=passed):
                with self.assertRaises(automation.StageFailure) as raised:
                    automation.make_stills(film, attempts=1, concurrency=1)
            self.assertIn("still_fail_fuse", raised.exception.categories)
            # Anchor passes once; two non-anchor shots exhaust then fuse aborts the rest.
            self.assertIn("S01", drawn)
            self.assertNotIn("S05", drawn)
            self.assertLessEqual(len(set(drawn)), 4)

    def test_fail_fuse_can_be_disabled(self):
        self.assertTrue(automation.still_fail_fuse_enabled())
        with patch.dict(os.environ, {"REPLICA_STILL_FAIL_FUSE": "0"}, clear=False):
            self.assertFalse(automation.still_fail_fuse_enabled())


class StillBoundarySoftPassTests(unittest.TestCase):
    def test_attempt_one_borderline_size_stays_blocking(self):
        # block=0.5 → hard hi=1.5; soft band +0.10 → 1.55 is borderline soft-eligible only on retry.
        decision = {
            "verdict": "FAIL",
            "blocking_issues": [_size_issue(1.55)],
            "minor_issues": [],
        }
        out = review_policy.apply_still_boundary_soft_pass(decision, attempt=1)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(len(out["blocking_issues"]), 1)
        self.assertNotIn("still_boundary_soft_pass", out)

    def test_attempt_two_borderline_size_soft_passes(self):
        decision = {
            "verdict": "FAIL",
            "blocking_issues": [_size_issue(1.55)],
            "minor_issues": [],
        }
        out = review_policy.apply_still_boundary_soft_pass(decision, attempt=2)
        self.assertEqual(out["verdict"], "PASS")
        self.assertTrue(out.get("still_boundary_soft_pass"))
        self.assertEqual(out["blocking_issues"], [])
        self.assertEqual(out["minor_issues"][0]["check"], "size_out_of_tolerance")

    def test_severe_size_never_soft_passes(self):
        decision = {
            "verdict": "FAIL",
            "blocking_issues": [_size_issue(2.0)],
            "minor_issues": [],
        }
        out = review_policy.apply_still_boundary_soft_pass(decision, attempt=5)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(len(out["blocking_issues"]), 1)

    def test_product_box_and_identity_never_soft_pass(self):
        for check in ("product_box", "identity"):
            with self.subTest(check=check):
                decision = {
                    "verdict": "FAIL",
                    "blocking_issues": [
                        review_policy.issue(check, f"{check} miss", "fix it", "blocking"),
                        _size_issue(1.55),
                    ],
                    "minor_issues": [],
                }
                out = review_policy.apply_still_boundary_soft_pass(decision, attempt=3)
                self.assertEqual(out["verdict"], "FAIL")
                self.assertTrue(any(item["check"] == check for item in out["blocking_issues"]))

    def test_shot_size_delta_one_soft_passes_on_retry_delta_two_stays_hard(self):
        soft = {
            "verdict": "FAIL",
            "blocking_issues": [_shot_size_issue(1)],
            "minor_issues": [],
        }
        out = review_policy.apply_still_boundary_soft_pass(soft, attempt=2)
        self.assertEqual(out["verdict"], "PASS")
        self.assertTrue(out.get("still_boundary_soft_pass"))

        hard = {
            "verdict": "FAIL",
            "blocking_issues": [_shot_size_issue(2)],
            "minor_issues": [],
        }
        kept = review_policy.apply_still_boundary_soft_pass(hard, attempt=2)
        self.assertEqual(kept["verdict"], "FAIL")
        self.assertEqual(kept["blocking_issues"][0]["check"], "shot_size")

    def test_compact_feedback_uses_fix_templates(self):
        feedback = [
            review_policy.issue("carry_pose", "bad carry", "long verbose guidance", "blocking"),
            review_policy.issue("action_match", "wrong action", "another long note", "blocking"),
            review_policy.issue("shot_size", "shot_size_delta=2", "reframe carefully", "blocking"),
        ]
        text = automation._compact_still_feedback(feedback)
        self.assertIn(automation.STILL_FIX_TEMPLATES["carry_pose"], text)
        self.assertIn(automation.STILL_FIX_TEMPLATES["action_match"], text)
        self.assertIn(automation.STILL_FIX_TEMPLATES["shot_size"], text)


class StillUsageLedgerTests(unittest.TestCase):
    def tearDown(self):
        still_usage.reset_usage_stats()

    def test_edit_image_records_success_and_failure(self):
        from replica_pipeline import image_edit

        still_usage.reset_usage_stats()
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "out.jpg"
            with patch.object(image_edit, "_codex_edit", return_value=({"ok": True}, "codex:image_gen")), \
                    patch.dict(os.environ, {"OPENAI_API_KEY": "", "REPLICA_IMAGE_KEY": ""}, clear=False):
                image_edit.edit_image([Path(directory)], "prompt", dest, provider="codex")
            stats = still_usage.usage_stats().as_dict()
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["failed_calls"], 0)
            self.assertEqual(stats["providers"].get("codex:image_gen"), 1)

            still_usage.reset_usage_stats()
            with patch.object(image_edit, "_codex_edit", side_effect=RuntimeError("boom")), \
                    patch.dict(os.environ, {"OPENAI_API_KEY": "", "REPLICA_IMAGE_KEY": ""}, clear=False):
                with self.assertRaises(RuntimeError):
                    image_edit.edit_image([Path(directory)], "prompt", dest, provider="codex")
            stats = still_usage.usage_stats().as_dict()
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["failed_calls"], 1)

    def test_make_stills_writes_still_usage_and_syncs_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01"}]})
            still_usage.reset_usage_stats()

            def draw(*args, **kwargs):
                still_usage.record_call(provider="codex:image_gen", ok=True)
                return {"still_sha256": "abc"}

            passed = {
                "verdict": "PASS", "blocking_issues": [], "minor_issues": [],
                "end_required": False,
            }
            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_draw_still", side_effect=draw), \
                    patch.object(automation, "_write_still_reviews", return_value={"verdict": "PASS"}), \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "review_still_with_vlm", return_value=passed):
                result = automation.make_stills(film)
            self.assertIn("still_usage", result)
            usage_path = film / still_usage.USAGE_NAME
            self.assertTrue(usage_path.is_file())
            blob = json.loads(usage_path.read_text())
            self.assertGreaterEqual(blob["calls"], 1)
            self.assertEqual(blob["provider"], "codex:image_gen")
            with patch.dict(os.environ, {"REPLICA_STILL_UNIT_PRICE": "0.2"}, clear=False):
                priced = still_usage.estimate_still_cost(calls=blob["calls"])
            self.assertEqual(priced, round(0.2 * blob["calls"], 4))
            autorun = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertGreaterEqual(autorun["shots"]["S01"]["still_attempts"], 1)

    def test_batch_report_includes_still_usage_rollup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "film"
            (film / "qa").mkdir(parents=True)
            usage = {
                "provider": "codex:image_gen",
                "providers": {"codex:image_gen": 3},
                "provider_calls": {"codex:image_gen": 3},
                "calls": 3,
                "failed_calls": 1,
                "estimated_cost_yuan": 0.6,
            }
            still_usage.write_film_usage_report(film, usage)
            row = {
                "film": str(film),
                "status": "PASS",
                "elapsed_sec": 1,
                "still_usage": usage,
                "h3_usage": {
                    "h3_mode": "local", "api_submit_count": 0, "transport_retry_count": 0,
                    "business_qc_retry_count": 0, "total_generated_video_sec": 0,
                    "estimated_cost_yuan": "N/A",
                },
            }
            import time
            summary = night_batch._write_reports(root, [row], started=time.time() - 1)
            self.assertEqual(summary["still_usage"]["calls"], 3)
            self.assertEqual(summary["still_usage"]["failed_calls"], 1)
            md = (root / night_batch.BATCH_REPORT_MD).read_text(encoding="utf-8")
            self.assertIn("still_calls: 3", md)
            self.assertIn("still_estimated_cost_yuan:", md)


if __name__ == "__main__":
    unittest.main()
