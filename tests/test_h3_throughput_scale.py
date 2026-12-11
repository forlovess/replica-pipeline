"""Deterministic coverage for night_batch overlap + H3 multi-endpoint pool (no real H3)."""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from replica_pipeline import h3_submit, night_batch, progress, runtime_opts


def _touch_film(root: Path, name: str) -> Path:
    film = root / name
    (film / "qa").mkdir(parents=True)
    (film / "source-excerpt.mp4").write_bytes(b"x")
    return film


class StillsConcurrencyDefaultTests(unittest.TestCase):
    def test_default_stills_is_four_h3_stays_two(self):
        self.assertEqual(runtime_opts.DEFAULT_STILLS_CONCURRENCY, 4)
        self.assertEqual(runtime_opts.DEFAULT_H3_CONCURRENCY, 2)
        self.assertEqual(runtime_opts.stills_concurrency(None), 4)
        self.assertEqual(runtime_opts.h3_concurrency(None), 2)


class H3EndpointPoolTests(unittest.TestCase):
    def tearDown(self) -> None:
        h3_submit.reset_h3_endpoint_pool()

    def test_parse_single_node_default_compatible(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            # Clear multi-endpoint override; keep / clear H3_BASE_URL deliberately.
            env = {"H3_ENDPOINTS": "", "H3_BASE_URL": "http://127.0.0.1:28000"}
            with mock.patch.dict("os.environ", env, clear=False):
                h3_submit.reset_h3_endpoint_pool()
                urls = h3_submit.parse_h3_endpoints(None)
                self.assertEqual(urls, ["http://127.0.0.1:28000"])
                pool = h3_submit.configure_h3_endpoints(None)
                self.assertEqual(pool.urls, ["http://127.0.0.1:28000"])

    def test_parse_h3_endpoints_csv_and_least_inflight(self):
        raw = "http://192.168.1.10:8000, http://192.168.1.11:8000/"
        urls = h3_submit.parse_h3_endpoints(raw)
        self.assertEqual(urls, ["http://192.168.1.10:8000", "http://192.168.1.11:8000"])
        pool = h3_submit.configure_h3_endpoints(raw)
        a = pool.acquire()
        b = pool.acquire()
        self.assertEqual({a, b}, set(urls))
        self.assertEqual(pool.inflight_snapshot()[a], 1)
        self.assertEqual(pool.inflight_snapshot()[b], 1)
        # Third acquire prefers least inflight (both 1 → first url by index).
        c = pool.acquire()
        self.assertEqual(c, urls[0])
        pool.release(a)
        pool.release(b)
        pool.release(c)
        self.assertEqual(pool.inflight_snapshot(), {urls[0]: 0, urls[1]: 0})

    def test_unhealthy_node_skipped_then_restored(self):
        pool = h3_submit.configure_h3_endpoints(
            ["http://node-a:1", "http://node-b:1"],
        )
        pool.mark_unhealthy("http://node-a:1", ttl_sec=60)
        chosen = [pool.acquire() for _ in range(3)]
        self.assertTrue(all(u == "http://node-b:1" for u in chosen))
        for u in chosen:
            pool.release(u)

    def test_req_passes_explicit_base(self):
        seen: list[str] = []

        class _Resp:
            def read(self):
                return b'{"ok":true}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=0):
            seen.append(req.full_url)
            return _Resp()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            h3_submit.req("k", "/v1/videos", base="http://pool-node:9")
        self.assertEqual(seen, ["http://pool-node:9/v1/videos"])


class NightBatchOverlapTests(unittest.TestCase):
    def test_overlap_prefetch_h3_export_and_prefetch_fail_isolation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            films = [_touch_film(root, name) for name in ("01-a", "02-b", "03-c")]
            events: list[tuple] = []
            barrier = threading.Barrier(2)
            lock = threading.Lock()

            def fake_autorun(film, **kwargs):
                name = Path(film).name
                through = kwargs.get("through_stage")
                resume = kwargs.get("resume_after", 0)
                assemble = bool(kwargs.get("assemble"))
                with lock:
                    events.append((name, through, resume, assemble, time.time()))
                # 01 prefetch
                if name == "01-a" and through == 4:
                    return {"verdict": "PASS"}
                # 02 prefetch fails — must not kill 01 H3
                if name == "02-b" and through == 4:
                    # Ensure 01 is (or will be) in Stage 5 while we "fail" prefetch.
                    try:
                        barrier.wait(timeout=2)
                    except threading.BrokenBarrierError:
                        pass
                    return {"verdict": "FAIL", "failure_stage": "4_stills", "reason": "prefetch boom"}
                # 03 prefetch ok
                if name == "03-c" and through == 4:
                    return {"verdict": "PASS"}
                # Stage 5
                if through == 5 and not assemble:
                    if name == "01-a":
                        try:
                            barrier.wait(timeout=2)
                        except threading.BrokenBarrierError:
                            pass
                        time.sleep(0.05)  # hold H3 slot briefly so 02 prefetch can overlap
                    return {"verdict": "PASS"}
                # Stage 6 export
                if through == 5 and assemble:
                    return {"verdict": "PASS", "export": str(Path(film) / "qa/captioned.mp4")}
                return {"verdict": "FAIL", "reason": f"unexpected {name} {kwargs}"}

            with mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    films,
                    assemble=True,
                    through_stage=5,
                    report_dir=root,
                    overlap_stages=True,
                )

            self.assertEqual(report["total"], 3)
            self.assertEqual(report["passed"], 2)
            self.assertEqual(report["failed"], 1)
            by_film = {Path(row["film"]).name: row for row in report["films"]}
            self.assertEqual(by_film["01-a"]["status"], "PASS")
            self.assertEqual(by_film["02-b"]["status"], "FAIL")
            self.assertEqual(by_film["03-c"]["status"], "PASS")
            self.assertTrue((root / "BATCH_REPORT.md").is_file())
            self.assertTrue((root / "BATCH_PROGRESS.md").is_file())

            # 01 H3 (through=5, assemble=False) must start before 02 prefetch finishes failing
            # and 01 export must be a separate assemble=True call after H3.
            phases = [(n, t, r, a) for (n, t, r, a, _ts) in events]
            self.assertIn(("01-a", 4, 0, False), phases)
            self.assertIn(("01-a", 5, 4, False), phases)
            self.assertIn(("01-a", 5, 4, True), phases)
            self.assertIn(("02-b", 4, 0, False), phases)
            # 02 must never enter Stage 5/6 after prefetch FAIL.
            self.assertNotIn(("02-b", 5, 4, False), phases)
            self.assertNotIn(("02-b", 5, 4, True), phases)
            # 03 still runs after 02 prefetch FAIL.
            self.assertIn(("03-c", 4, 0, False), phases)
            self.assertIn(("03-c", 5, 4, False), phases)

            # Overlap proof: 02 prefetch call starts while 01 is in H3 window.
            h3_01 = next(e for e in events if e[0] == "01-a" and e[1] == 5 and e[3] is False)
            pref_02 = next(e for e in events if e[0] == "02-b" and e[1] == 4)
            # Prefetch of 02 is submitted when 01 enters H3; timestamps should be close /
            # 02 prefetch recorded around the H3 window (barrier synchronized).
            self.assertLessEqual(abs(pref_02[4] - h3_01[4]), 2.0)

    def test_no_overlap_stages_falls_back_to_serial_whole_film(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            films = [_touch_film(root, name) for name in ("01-a", "02-b")]
            calls: list[tuple] = []

            def fake_autorun(film, **kwargs):
                calls.append((Path(film).name, kwargs.get("through_stage"), bool(kwargs.get("assemble"))))
                return {"verdict": "PASS", "export": str(Path(film) / "out.mp4")}

            with mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    films, assemble=True, through_stage=5, report_dir=root, overlap_stages=False,
                )
            self.assertEqual(report["passed"], 2)
            self.assertEqual(calls, [("01-a", 5, True), ("02-b", 5, True)])

    def test_batch_progress_board_thread_safe_parallel_roles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            films = [_touch_film(root, name) for name in ("01-a", "02-b", "03-c")]
            board = progress.BatchProgressReporter(root, films)
            board.film_start(0, films[0], role="EXPORT")
            board.set_film_role(0, "EXPORT", stage="6_assemble", detail="Stage 6 exporting")
            board.film_start(1, films[1], role="H3")
            board.set_film_role(1, "H3", stage="5_h3", detail="Stage 5 H3")
            board.film_start(2, films[2], role="PREFETCH")
            board.set_film_role(2, "PREFETCH", stage="4_stills", detail="Stage 4 prefetching")

            errors: list[BaseException] = []

            def hammer() -> None:
                try:
                    for _ in range(40):
                        board.set_film_role(1, "H3", stage="5_h3", detail="Stage 5 H3")
                        board.on_film_event(
                            board._reporters[2],
                            {"event": "stage_start", "stage": "4_stills", "film": "03-c"},
                        )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=hammer) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)
            self.assertEqual(errors, [])
            text = (root / "BATCH_PROGRESS.md").read_text(encoding="utf-8")
            self.assertIn("01-a: Stage 6 exporting", text)
            self.assertIn("02-b: Stage 5 H3", text)
            self.assertIn("03-c: Stage 4 prefetching", text)
            # Valid markdown table still parseable
            self.assertIn("| # | film | status | stage | elapsed | detail |", text)
            # JSON report writer under concurrent publish
            rows = [
                {"film": str(films[0]), "status": "PASS", "elapsed_sec": 1},
                {"film": str(films[1]), "status": "H3", "elapsed_sec": 0},
                {"film": str(films[2]), "status": "PREFETCH", "elapsed_sec": 0},
            ]
            night_batch._write_reports(root, rows, started=time.time() - 1)
            data = json.loads((root / "BATCH_REPORT.json").read_text())
            self.assertEqual(data["total"], 3)


class BatchProgressExampleTests(unittest.TestCase):
    def test_overlap_progress_example_shape(self):
        """Document the expected BATCH_PROGRESS.md parallel line for operators."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            films = [_touch_film(root, name) for name in ("01-kuromi", "02-melody", "03-labubu")]
            board = progress.BatchProgressReporter(root, films)
            board.set_film_role  # noqa: B018 — touch attribute
            board.rows[0].update(status="EXPORT", stage="6_assemble", detail="Stage 6 exporting")
            board.rows[1].update(status="H3", stage="5_h3", detail="Stage 5 H3")
            board.rows[2].update(status="PREFETCH", stage="4_stills", detail="Stage 4 prefetching")
            board._write_board()
            example = (root / "BATCH_PROGRESS.md").read_text(encoding="utf-8")
            self.assertIn(
                "01-kuromi: Stage 6 exporting · 02-melody: Stage 5 H3 · 03-labubu: Stage 4 prefetching",
                example,
            )


if __name__ == "__main__":
    unittest.main()
