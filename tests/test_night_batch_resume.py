"""Deterministic mock-only coverage for night_batch checkpoint/resume (no real H3)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from replica_pipeline import artifact_io, h3_submit, night_batch, pipeline


def _touch_film(root: Path, name: str) -> Path:
    film = root / name
    (film / "qa").mkdir(parents=True)
    (film / "source-excerpt.mp4").write_bytes(b"x")
    return film


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _seed_batch(root: Path, films: list[Path], rows: list[dict]) -> Path:
    night_batch.write_batch_manifest(
        root, films, options={"assemble": True, "overlap_stages": True, "h3_mode": "local"},
    )
    _write_json(root / "BATCH_REPORT.json", {
        "total": len(rows),
        "passed": sum(1 for r in rows if r.get("status") == "PASS"),
        "failed": sum(1 for r in rows if r.get("status") == "FAIL"),
        "films": rows,
    })
    return root


class NightBatchResumeTests(unittest.TestCase):
    def test_resume_skips_pass_and_fail_continues_mid_stage5(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pass_film = _touch_film(root, "01-pass")
            mid_film = _touch_film(root, "02-mid")
            fail_film = _touch_film(root, "03-fail")
            export = root / "exports" / "01-pass.mp4"
            export.parent.mkdir(parents=True)
            export.write_bytes(b"fake-mp4")
            _write_json(pass_film / "qa/assemble-export.json", {"export": str(export)})
            # Mid film: stages 1–4 passed → resume_after=4
            state = pipeline.blank_state(mid_film.name)
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(mid_film, state)

            rows = [
                {"film": str(pass_film), "status": "PASS", "export": str(export), "elapsed_sec": 1},
                {"film": str(mid_film), "status": "pending", "elapsed_sec": 0},
                {"film": str(fail_film), "status": "FAIL", "reason": "boom", "failure_stage": "5_h3"},
            ]
            _seed_batch(root, [pass_film, mid_film, fail_film], rows)

            calls: list[tuple] = []

            def fake_autorun(film, **kwargs):
                name = Path(film).name
                calls.append((name, kwargs.get("through_stage"), kwargs.get("resume_after", 0),
                              bool(kwargs.get("assemble"))))
                return {"verdict": "PASS", "export": str(Path(film) / "qa/captioned.mp4")}

            with mock.patch.object(artifact_io, "validate_video_file", return_value=None), \
                    mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    [],
                    resume=root,
                    retry_failed=False,
                    assemble=True,
                    overlap_stages=True,
                    report_dir=root,
                )

            by_name = {Path(r["film"]).name: r for r in report["films"]}
            self.assertTrue(str(by_name["01-pass"]["status"]).startswith("SKIPPED"))
            self.assertIn("cached PASS", by_name["01-pass"]["status"])
            self.assertTrue(str(by_name["03-fail"]["status"]).startswith("SKIPPED"))
            self.assertEqual(by_name["02-mid"]["status"], "PASS")
            # Only mid film should invoke autorun (prefetch skipped → H3 + export).
            mid_calls = [c for c in calls if c[0] == "02-mid"]
            self.assertTrue(mid_calls)
            self.assertFalse(any(c[0] == "01-pass" for c in calls))
            self.assertFalse(any(c[0] == "03-fail" for c in calls))
            self.assertTrue((root / "BATCH_MANIFEST.json").is_file())
            text = (root / "BATCH_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("SKIPPED", text)

    def test_retry_failed_reruns_fail_under_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fail_film = _touch_film(root, "01-fail")
            rows = [{"film": str(fail_film), "status": "FAIL", "reason": "prior", "failure_stage": "4_stills"}]
            _seed_batch(root, [fail_film], rows)
            state = pipeline.blank_state(fail_film.name)
            state["stages"]["4_stills"]["status"] = "fail"
            pipeline.save(fail_film, state)

            calls: list[tuple] = []

            def fake_autorun(film, **kwargs):
                calls.append((kwargs.get("through_stage"), kwargs.get("resume_after", 0),
                              bool(kwargs.get("assemble"))))
                return {"verdict": "PASS"}

            with mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    [],
                    resume=root,
                    retry_failed=True,
                    assemble=True,
                    overlap_stages=True,
                    report_dir=root,
                )

            self.assertEqual(report["failed"], 0)
            self.assertEqual(report["passed"], 1)
            self.assertTrue(calls)  # FAIL was retried

    def test_resume_accepts_rich_film_dict_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            film = _touch_film(root, "03-kuromi-purple-b")
            export = root / "exports" / "cached.mp4"
            export.parent.mkdir(parents=True)
            export.write_bytes(b"fake")
            pass_film = _touch_film(root, "01-pass")
            _write_json(pass_film / "qa/assemble-export.json", {"export": str(export)})
            # Hand-written stress-batch style manifest (films as dicts).
            _write_json(root / "BATCH_MANIFEST.json", {
                "batch": "night-batch-04",
                "films": [
                    {
                        "id": "01-pass",
                        "film": str(pass_film),
                        "kit": str(root / "01-pass-kit"),
                        "sku": "x",
                    },
                    {
                        "id": "03-kuromi-purple-b",
                        "film": str(film),
                        "kit": str(root / "03-kit"),
                        "sku": "kuromi-purple",
                    },
                ],
                "options": {"assemble": True, "overlap_stages": True},
            })
            _write_json(root / "BATCH_REPORT.json", {
                "total": 2,
                "passed": 1,
                "failed": 1,
                "films": [
                    {"film": str(pass_film), "status": "PASS", "export": str(export)},
                    {"film": str(film), "status": "FAIL", "reason": "boom", "failure_stage": "5_h3"},
                ],
            })
            state = pipeline.blank_state(film.name)
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            pipeline.save(film, state)

            calls: list[str] = []

            def fake_autorun(film_path, **kwargs):
                calls.append(Path(film_path).name)
                return {"verdict": "PASS", "export": str(Path(film_path) / "out.mp4")}

            with mock.patch.object(artifact_io, "validate_video_file", return_value=None), \
                    mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    [],
                    resume=root,
                    retry_failed=True,
                    assemble=True,
                    overlap_stages=True,
                    report_dir=root,
                )

            self.assertTrue(calls)
            self.assertEqual(set(calls), {"03-kuromi-purple-b"})
            self.assertNotIn("01-pass", calls)
            by_name = {Path(r["film"]).name: r for r in report["films"]}
            self.assertTrue(str(by_name["01-pass"]["status"]).startswith("SKIPPED"))
            self.assertEqual(by_name["03-kuromi-purple-b"]["status"], "PASS")


class AtomicWriteTests(unittest.TestCase):
    def test_mid_write_exception_leaves_no_corrupt_target(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "clip.mp4"
            target.write_bytes(b"good-original")

            def boom(_path):
                raise artifact_io.ArtifactIntegrityError("simulated probe fail")

            with self.assertRaises(artifact_io.ArtifactIntegrityError):
                artifact_io.atomic_write_bytes(target, b"corrupt-half", validate=boom)

            self.assertEqual(target.read_bytes(), b"good-original")
            self.assertFalse(Path(str(target) + ".tmp").exists())
            self.assertFalse(list(root.glob("*.tmp")))

    def test_resume_cleans_leftover_tmp(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            film = _touch_film(root, "01-a")
            leftover = film / "shots" / "S01.mp4.tmp"
            leftover.parent.mkdir(parents=True)
            leftover.write_bytes(b"half")
            json_tmp = film / "tasks" / "S01.task.json.tmp"
            json_tmp.parent.mkdir(parents=True)
            json_tmp.write_text("{")
            _seed_batch(root, [film], [{"film": str(film), "status": "pending"}])

            with mock.patch.object(night_batch.automation, "autorun",
                                   return_value={"verdict": "PASS"}):
                night_batch.batch_autorun([], resume=root, assemble=False, overlap_stages=False)

            self.assertFalse(leftover.exists())
            self.assertFalse(json_tmp.exists())


class H3InflightReclaimTests(unittest.TestCase):
    def test_reclaim_completed_avoids_second_submit(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "tasks").mkdir(parents=True)
            (film / "shots").mkdir(parents=True)
            (film / "qa").mkdir(parents=True)
            taskf = film / "tasks" / "S01.task.json"
            video = film / "shots" / "S01.mp4"
            state = {
                "shot": "S01",
                "acceptance": None,
                "prompt_sha256": "abc",
                "image_sha256": ["img"],
                "seed": 83,
                "duration_requested": 4.0,
                "mode": "i2v",
                "h3_size": {"width": 720, "height": 1280},
            }
            req_hash = h3_submit.compute_request_hash(state)
            state["request_hash"] = req_hash
            h3_submit.persist_inflight_job(
                state, job_id="job-1", endpoint="http://h3.test", request_hash=req_hash,
            )
            # Simulate interrupt after submit: task_id set, no video yet.
            state["task_id"] = "job-1"
            state["state"] = "RUNNING"
            h3_submit._save_task(taskf, state)

            submit_count = {"n": 0}

            def fake_req(key, path, method="GET", body=None, **kwargs):
                if method == "POST":
                    submit_count["n"] += 1
                    return json.dumps({"taskId": "job-NEW"}).encode()
                if path.endswith("/file"):
                    # Minimal non-empty bytes; validation mocked below.
                    return b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
                return json.dumps({"status": "COMPLETED"}).encode()

            row = {"id": "S01", "sec": 4.0}

            with mock.patch.object(h3_submit, "api_key", return_value="k"), \
                    mock.patch.object(h3_submit, "endpoint_pool") as pool_factory, \
                    mock.patch.object(h3_submit, "req", side_effect=fake_req), \
                    mock.patch.object(h3_submit, "usage_stats",
                                      return_value=h3_submit.H3UsageStats(h3_mode="local")), \
                    mock.patch.object(h3_submit, "persist_usage_to_task", side_effect=lambda s, **k: s), \
                    mock.patch.object(artifact_io, "validate_video_file", return_value=None), \
                    mock.patch.object(h3_submit, "_normalize_beat_download", return_value={}), \
                    mock.patch.object(h3_submit, "file_sha256", return_value="deadbeef"), \
                    mock.patch.dict("os.environ", {"H3_MODE": "local"}, clear=False):
                pool = mock.Mock()
                pool.acquire_existing.return_value = "http://h3.test"
                pool.acquire.return_value = "http://h3.test"
                pool_factory.return_value = pool
                h3_submit.reset_usage_stats(h3_mode="local")
                loaded = json.loads(taskf.read_text())
                result = h3_submit._submit_and_download(
                    film, row, taskf, video, loaded, payload={"mode": "i2v"},
                )

            self.assertEqual(submit_count["n"], 0)
            self.assertEqual(result.get("state"), "NEEDS_ACCEPTANCE")
            self.assertTrue(video.is_file())

    def test_reclaim_not_found_falls_back_to_resubmit(self):
        state = {
            "inflight_job_id": "missing-job",
            "inflight_request_hash": "hash1",
            "request_hash": "hash1",
            "prompt_sha256": "p",
            "seed": 1,
            "duration_requested": 3,
            "task_id": "missing-job",
            "h3_endpoint": "http://h3.test",
            "acceptance": None,
        }
        with mock.patch.object(h3_submit, "api_key", return_value="k"), \
                mock.patch.object(h3_submit, "endpoint_pool") as pool_factory, \
                mock.patch.object(h3_submit, "query_remote_job_status", return_value="NOT_FOUND"), \
                mock.patch.dict("os.environ", {"H3_MODE": "local"}, clear=False):
            pool = mock.Mock()
            pool.acquire_existing.return_value = "http://h3.test"
            pool_factory.return_value = pool
            outcome = h3_submit.reclaim_inflight_job(state, current_hash="hash1")
        self.assertEqual(outcome, "resubmit")
        self.assertNotIn("inflight_job_id", state)
        self.assertNotIn("task_id", state)


if __name__ == "__main__":
    unittest.main()
