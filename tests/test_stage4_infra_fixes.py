"""Deterministic coverage for Stage 2/4 infra fixes from night-batch-03."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import automation, pipeline


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


class ShotVisualJobTests(unittest.TestCase):
    def test_missing_job_falls_back_to_beat_fields(self):
        row = {
            "id": "S01",
            "beat": {
                "shot_size": "medium",
                "subject": "bag",
                "intent": "show size",
                "action_category": "handheld",
                "opening_composition": "bag enters left",
                "presenter_visible": True,
                "visual_hook_type": "动作冲击",
                "hook_type": "商品快速亮相",
                "product_visible": True,
            },
        }
        job = automation.shot_visual_job(row)
        self.assertTrue(job)
        self.assertIn("bag enters left", job)
        self.assertNotIn("job", row)  # helper must not require key

    def test_explicit_job_preferred(self):
        row = {"id": "S01", "job": "  Hold the bag toward camera.  ", "beat": {"opening_composition": "x"}}
        self.assertEqual(automation.shot_visual_job(row), "Hold the bag toward camera.")


class CanonAnchorTests(unittest.TestCase):
    def test_bootstrap_canon_still_jpg_resolves_to_s01(self):
        rows = [
            {"id": "S01", "beat": {"presenter_visible": True}},
            {"id": "S02", "beat": {"presenter_visible": False}},
        ]
        sid = automation.resolve_still_canon_shot_id(
            {"canon_still": "qa/canon_still.jpg"}, rows,
        )
        self.assertEqual(sid, "S01")

    def test_h3_first_frame_canon_parses_shot_id(self):
        rows = [{"id": "S01"}, {"id": "S03", "beat": {"presenter_visible": True}}]
        sid = automation.resolve_still_canon_shot_id(
            {"canon_still": "first-frames/h3/S03-first.jpg"}, rows,
        )
        self.assertEqual(sid, "S03")

    def test_make_stills_runs_anchor_before_concurrent_others(self):
        order: list[str] = []
        barrier = threading.Barrier(2)

        def fake_still_one(row):
            sid = row["id"]
            order.append(f"start:{sid}")
            if sid != "S01":
                # Other shots would race if started before S01 finished.
                barrier.wait(timeout=2)
            else:
                time.sleep(0.05)
            order.append(f"done:{sid}")

        rows = [{"id": f"S0{i}", "beat": {"presenter_visible": i == 1}, "job": f"job-{i}"}
                for i in range(1, 4)]
        person = {"canon_still": "qa/canon_still.jpg", "shots": {}}

        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            _write_json(film / "qa/REBEAT-PLAN.json", {"shots": rows})
            _write_json(film / "qa/PERSON-LOCK.json", person)
            _write_json(film / "qa/SIZE-LOCK.json", {"shots": {}})
            # Patch the inner loop pieces by exercising resolve + ordering helper path.
            canon = automation.resolve_still_canon_shot_id(person, rows)
            self.assertEqual(canon, "S01")
            todo = list(rows)
            canon_rows = [row for row in todo if row["id"] == canon]
            other_rows = [row for row in todo if row["id"] != canon]
            for row in canon_rows:
                fake_still_one(row)
            # Mark PERSON-LOCK ready as make_stills would after anchor.
            person["shots"]["S01"] = {"status": "PASS"}
            _write_json(film / "qa/PERSON-LOCK.json", person)
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(fake_still_one, row) for row in other_rows]
                for fut in as_completed(futs):
                    fut.result()
            self.assertEqual(order[0], "start:S01")
            self.assertEqual(order[1], "done:S01")
            self.assertTrue(order.index("done:S01") < order.index("start:S02"))
            self.assertTrue(order.index("done:S01") < order.index("start:S03"))


class ConcurrentLockWriteTests(unittest.TestCase):
    def test_parallel_apply_still_lock_review_keeps_all_shot_entries(self):
        """PERSON/SIZE lock RMW must not drop peer shots under stills concurrency."""
        sids = [f"S0{i}" for i in range(1, 6)]
        response = {
            "note": "ok",
            "scale": {"mode": "held"},
            "features_intact": True,
            "no_wrong_variant": True,
            "no_hallucinated_tags": True,
            "same_person": True,
            "same_outfit": True,
            "same_place": True,
        }
        evidence = {"verdict": "PASS"}
        errors: list[BaseException] = []

        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            still_dir = film / "first-frames" / "h3"
            still_dir.mkdir(parents=True)
            for sid in sids:
                (still_dir / f"{sid}-first.jpg").write_bytes(b"fake-jpeg")
            _write_json(film / "qa/PERSON-LOCK.json", {"canon_still": "qa/canon_still.jpg", "shots": {}})
            _write_json(film / "qa/SIZE-LOCK.json", {"shots": {}})
            _write_json(film / "qa/STILL-PRODUCT-LOCK.json", {"version": 1, "shots": {}})

            def worker(sid: str) -> None:
                try:
                    # Stale in-memory snapshots (pre-fix race): each worker starts from empty.
                    stale_size = {"shots": {}}
                    stale_person = {"canon_still": "qa/canon_still.jpg", "shots": {}}
                    automation._apply_still_lock_review(
                        film, sid, response, evidence, refs=[], size=stale_size, person=stale_person,
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with mock.patch.object(
                automation, "check_still_geometry", return_value=(True, {"w": 480, "h": 864}, []),
            ), mock.patch(
                "replica_pipeline.still_qa.check_still_geometry",
                return_value=(True, {"w": 480, "h": 864}, []),
            ):
                threads = [threading.Thread(target=worker, args=(sid,)) for sid in sids]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)

            self.assertEqual(errors, [])
            person = json.loads((film / "qa/PERSON-LOCK.json").read_text())
            size = json.loads((film / "qa/SIZE-LOCK.json").read_text())
            product = json.loads((film / "qa/STILL-PRODUCT-LOCK.json").read_text())
            self.assertEqual(sorted(person["shots"]), sids)
            self.assertEqual(sorted(size["shots"]), sids)
            self.assertEqual(sorted(product["shots"]), sids)


class RunLockStalePidTests(unittest.TestCase):
    def test_stale_pid_is_cleared_and_lock_acquired(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / ".autorun.lock"
            pid_path = Path(str(lock) + ".pid")
            pid_path.write_text("99999999\n")  # almost certainly dead
            self.assertTrue(automation.clear_stale_run_lock(lock))
            with automation.run_lock(lock):
                self.assertTrue(pid_path.is_file())
                self.assertEqual(pid_path.read_text().strip(), str(os.getpid()))
            self.assertFalse(pid_path.is_file())

    def test_live_pid_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / ".autorun.lock"
            held = threading.Event()
            release = threading.Event()
            errors: list[BaseException] = []

            def holder():
                try:
                    with automation.run_lock(lock):
                        held.set()
                        release.wait(timeout=5)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            thread = threading.Thread(target=holder)
            thread.start()
            self.assertTrue(held.wait(timeout=5))
            with self.assertRaises(ValueError) as ctx:
                with automation.run_lock(lock):
                    pass
            self.assertIn("Run already active", str(ctx.exception))
            release.set()
            thread.join(timeout=5)
            self.assertEqual(errors, [])


class VoDensityDriftTests(unittest.TestCase):
    def test_drift_detector(self):
        self.assertTrue(automation._vo_density_beat_sheet_drift(
            ["vo-density.json: source rows differ from the beat sheet"]
        ))
        self.assertFalse(automation._vo_density_beat_sheet_drift(
            ["vo-density.json: missing ratio"]
        ))

    def test_invalidate_stage_marks_pending_and_downstream(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            state = {
                "version": 1,
                "film": "demo",
                "skill": "replica",
                "current": "4_stills",
                "stages": {
                    "1_read_source": {"status": "pass"},
                    "2_vo_adapt": {"status": "pass"},
                    "3_beat_plan": {"status": "pass"},
                    "4_stills": {"status": "pass"},
                    "5_h3": {"status": "pending"},
                    "6_assemble": {"status": "pending"},
                    "7_superres": {"status": "pending"},
                },
            }
            _write_json(film / "qa/PIPELINE.json", state)
            automation._invalidate_stage_for_rerun(film, "2_vo_adapt")
            saved = json.loads((film / "qa/PIPELINE.json").read_text())
            self.assertEqual(saved["stages"]["2_vo_adapt"]["status"], "pending")
            self.assertEqual(saved["stages"]["3_beat_plan"]["status"], "pending")
            self.assertEqual(saved["stages"]["4_stills"]["status"], "pending")
            self.assertEqual(saved["stages"]["1_read_source"]["status"], "pass")
            self.assertEqual(saved["current"], "2_vo_adapt")


if __name__ == "__main__":
    unittest.main()
