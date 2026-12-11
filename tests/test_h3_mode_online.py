"""Deterministic mock-only coverage for local/online H3 mode switching."""
from __future__ import annotations

import io
import json
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from replica_pipeline import h3_submit, night_batch, runtime_opts


def _touch_film(root: Path, name: str) -> Path:
    film = root / name
    (film / "qa").mkdir(parents=True)
    (film / "source-excerpt.mp4").write_bytes(b"x")
    return film


def _reset_mode_state() -> None:
    runtime_opts.set_h3_mode(None)
    h3_submit.reset_h3_endpoint_pool()
    h3_submit.reset_h3_key_pool()
    h3_submit.reset_usage_stats(h3_mode="local")


class H3ModeProfileTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_mode_state()

    def test_local_defaults_stay_backward_compatible(self):
        with mock.patch.dict("os.environ", {"H3_MODE": "", "REPLICA_H3_CONCURRENCY": "",
                                           "REPLICA_H3_BATCH_SLOTS": ""}, clear=False):
            _reset_mode_state()
            self.assertEqual(runtime_opts.h3_mode(), "local")
            self.assertEqual(runtime_opts.h3_concurrency(None), 2)
            self.assertEqual(runtime_opts.h3_batch_slots(None), 1)
            self.assertEqual(runtime_opts.DEFAULT_H3_CONCURRENCY, 2)

    def test_online_profile_links_concurrency_and_batch_slots(self):
        with mock.patch.dict("os.environ", {"H3_MODE": "", "REPLICA_H3_CONCURRENCY": "",
                                           "REPLICA_H3_BATCH_SLOTS": ""}, clear=False):
            profile = runtime_opts.apply_h3_mode_profile("online")
            self.assertEqual(profile["h3_mode"], "online")
            self.assertEqual(profile["h3_concurrency"], 5)
            self.assertEqual(profile["h3_batch_slots"], 2)

    def test_cli_overrides_beat_online_profile_knobs(self):
        with mock.patch.dict("os.environ", {"H3_MODE": "", "REPLICA_H3_CONCURRENCY": "",
                                           "REPLICA_H3_BATCH_SLOTS": ""}, clear=False):
            profile = runtime_opts.apply_h3_mode_profile(
                "online", h3_concurrency_cli=3, h3_batch_slots_cli=4,
            )
            self.assertEqual(profile["h3_mode"], "online")
            self.assertEqual(profile["h3_concurrency"], 3)
            self.assertEqual(profile["h3_batch_slots"], 4)

    def test_cli_beats_env_mode(self):
        with mock.patch.dict("os.environ", {"H3_MODE": "online"}, clear=False):
            runtime_opts.set_h3_mode(None)
            self.assertEqual(runtime_opts.h3_mode(), "online")
            runtime_opts.set_h3_mode("local")
            self.assertEqual(runtime_opts.h3_mode(), "local")

    def test_online_configure_fail_fast_without_keys(self):
        with mock.patch.dict("os.environ", {
            "H3_MODE": "online",
            "H3_ONLINE_BASE_URL": "",
            "H3_ONLINE_API_KEYS": "",
            "H3_ONLINE_API_KEY": "",
        }, clear=False):
            with self.assertRaises(ValueError) as ctx:
                h3_submit.configure_h3_mode("online")
            self.assertIn("H3_ONLINE_BASE_URL", str(ctx.exception))

    def test_online_configure_accepts_single_key_alias(self):
        with mock.patch.dict("os.environ", {
            "H3_ONLINE_BASE_URL": "https://api.example.test",
            "H3_ONLINE_API_KEYS": "",
            "H3_ONLINE_API_KEY": "sk_test_single_key_zzzz",
        }, clear=False):
            cfg = h3_submit.configure_h3_mode("online")
            self.assertEqual(cfg["h3_mode"], "online")
            self.assertEqual(cfg["key_count"], 1)
            self.assertEqual(cfg["base_url"], "https://api.example.test")


class H3KeyPoolAndTransportTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_mode_state()

    def test_multi_key_least_inflight_scheduling(self):
        pool = h3_submit.H3KeyPool(["key-aaa-1111", "key-bbb-2222", "key-ccc-3333"])
        a_i, a_k = pool.acquire()
        b_i, b_k = pool.acquire()
        self.assertNotEqual(a_i, b_i)
        self.assertEqual({a_k, b_k}, {"key-aaa-1111", "key-bbb-2222"})
        c_i, _ = pool.acquire()
        self.assertEqual(c_i, 2)
        pool.release(a_i)
        pool.release(b_i)
        pool.release(c_i)
        self.assertEqual(pool.inflight_snapshot(), {0: 0, 1: 0, 2: 0})

    def test_429_cooldown_prefers_other_key(self):
        pool = h3_submit.H3KeyPool(["key-hot-aaaa", "key-cool-bbbb"])
        pool.mark_rate_limited(0, ttl_sec=60)
        chosen = [pool.acquire()[0] for _ in range(4)]
        self.assertTrue(all(i == 1 for i in chosen))
        for i in chosen:
            pool.release(i)

    def test_transport_retries_do_not_consume_max_attempts(self):
        """429/5xx backoff lives inside req(); MAX_ATTEMPTS stays a business QC budget."""
        self.assertEqual(h3_submit.MAX_ATTEMPTS, 3)
        calls = {"n": 0}

        class _Resp:
            def read(self):
                return b'{"ok":true}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=0):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.HTTPError(
                    req.full_url, 503, "unavailable", hdrs=mock.MagicMock(get=lambda *a, **k: None),
                    fp=io.BytesIO(b"upstream down"),
                )
            return _Resp()

        h3_submit.reset_usage_stats(h3_mode="online")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch.object(h3_submit.time, "sleep", return_value=None):
            body = h3_submit.req("sk_dummy", "/v1/videos", base="http://example.test",
                                 max_transport_retries=5)
        self.assertEqual(body, b'{"ok":true}')
        self.assertEqual(calls["n"], 3)
        self.assertEqual(h3_submit.usage_stats().transport_retry_count, 2)
        # Business QC budget unchanged by transport layer.
        self.assertEqual(h3_submit.MAX_ATTEMPTS, 3)
        self.assertEqual(h3_submit.usage_stats().business_qc_retry_count, 0)

    def test_429_records_transport_retry_and_cools_key(self):
        with mock.patch.dict("os.environ", {
            "H3_ONLINE_BASE_URL": "https://api.example.test",
            "H3_ONLINE_API_KEYS": "sk_one_xxxx,sk_two_yyyy",
        }, clear=False):
            h3_submit.configure_h3_mode("online")
            pool = h3_submit.key_pool()
            assert pool is not None
            idx, key = pool.acquire()
            calls = {"n": 0}

            class _Resp:
                def read(self):
                    return b'{"id":"job1"}'

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def fake_urlopen(req, timeout=0):
                calls["n"] += 1
                if calls["n"] == 1:
                    headers = mock.MagicMock()
                    headers.get = lambda name, default=None: "1" if name == "Retry-After" else default
                    raise urllib.error.HTTPError(
                        req.full_url, 429, "rate", hdrs=headers, fp=io.BytesIO(b"slow down"),
                    )
                return _Resp()

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(h3_submit.time, "sleep", return_value=None):
                h3_submit.req(key, "/v1/videos", "POST", {"prompt": "x"},
                              base="https://api.example.test", key_index=idx,
                              count_submit=True, max_transport_retries=3)
            pool.release(idx)
            self.assertGreaterEqual(h3_submit.usage_stats().transport_retry_count, 1)
            self.assertEqual(h3_submit.usage_stats().api_submit_count, 1)
            # Key was cooled; subsequent acquire prefers the sibling.
            cooled = pool.cooldown_snapshot().get(idx, 0)
            self.assertGreater(cooled, time.time() - 1)


class NightBatchOnlineSlotsTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_mode_state()

    def test_online_batch_slots_two_runs_stage5_concurrently(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            films = [_touch_film(root, name) for name in ("01-a", "02-b")]
            barrier = threading.Barrier(2)
            lock = threading.Lock()
            events: list[tuple] = []
            concurrent = {"max": 0, "live": 0}

            def fake_autorun(film, **kwargs):
                name = Path(film).name
                through = kwargs.get("through_stage")
                assemble = bool(kwargs.get("assemble"))
                resume = kwargs.get("resume_after", 0)
                with lock:
                    events.append((name, through, resume, assemble, time.time()))
                if through == 4:
                    return {"verdict": "PASS"}
                if through == 5 and not assemble:
                    with lock:
                        concurrent["live"] += 1
                        concurrent["max"] = max(concurrent["max"], concurrent["live"])
                    try:
                        barrier.wait(timeout=2)
                    except threading.BrokenBarrierError:
                        pass
                    time.sleep(0.05)
                    with lock:
                        concurrent["live"] -= 1
                    return {"verdict": "PASS", "h3_usage": {
                        "h3_mode": "online", "api_submit_count": 1,
                        "transport_retry_count": 0, "business_qc_retry_count": 0,
                        "total_generated_video_sec": 2.0, "estimated_cost_yuan": "N/A",
                    }}
                if through == 5 and assemble:
                    return {"verdict": "PASS", "export": str(Path(film) / "out.mp4")}
                return {"verdict": "FAIL", "reason": f"unexpected {kwargs}"}

            env = {
                "H3_ONLINE_BASE_URL": "https://api.example.test",
                "H3_ONLINE_API_KEYS": "sk_batch_aaaa,sk_batch_bbbb",
                "H3_MODE": "",
                "REPLICA_H3_CONCURRENCY": "",
                "REPLICA_H3_BATCH_SLOTS": "",
            }
            with mock.patch.dict("os.environ", env, clear=False), \
                 mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun(
                    films,
                    assemble=True,
                    through_stage=5,
                    report_dir=root,
                    overlap_stages=True,
                    h3_mode="online",
                    h3_batch_slots=2,
                )

            self.assertEqual(report["passed"], 2)
            self.assertEqual(report["h3_mode"], "online")
            self.assertGreaterEqual(concurrent["max"], 2)
            self.assertIn("h3_usage", report)
            self.assertEqual(report["h3_usage"]["api_submit_count"], 2)
            md = (root / "BATCH_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("h3_mode: online", md)
            self.assertIn("api_submit_count:", md)


class RedactionAndUsageTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_mode_state()

    def test_api_keys_never_leak_into_logs_json_or_markdown(self):
        secret = "sk_super_secret_should_never_leak_9999"
        with mock.patch.dict("os.environ", {
            "H3_ONLINE_BASE_URL": "https://api.example.test",
            "H3_ONLINE_API_KEYS": f"{secret},sk_other_key_8888",
            "H3_ONLINE_UNIT_PRICE": "0.5",
            "H3_ONLINE_UNIT_PRICE_PER": "call",
        }, clear=False):
            h3_submit.configure_h3_mode("online")
            h3_submit.usage_stats().record_submit()
            h3_submit.usage_stats().record_transport_retry(2)
            h3_submit.usage_stats().record_business_qc_retry(1)
            h3_submit.usage_stats().record_generated_sec(4.0)

            with TemporaryDirectory() as directory:
                film = Path(directory) / "film"
                (film / "qa").mkdir(parents=True)
                (film / "tasks").mkdir()
                task = {
                    "state": "SUBMITTED",
                    "task_id": "job1",
                    "key_index": 0,
                    "h3_usage": h3_submit.usage_stats().as_dict(),
                    # Accidental paste must still be scrubbed on persist paths.
                    "debug_note": f"used {secret}",
                }
                h3_submit.persist_usage_to_task(task, extra={"key_index": 0})
                # task dict may still hold debug_note; reports must not.
                usage = h3_submit.write_film_usage_report(film)
                text = (film / h3_submit.USAGE_NAME).read_text(encoding="utf-8")
                self.assertNotIn(secret, text)
                self.assertNotIn(secret, json.dumps(usage))
                self.assertEqual(usage["estimated_cost_yuan"], 0.5)
                self.assertEqual(usage["api_submit_count"], 1)

                row = {
                    "film": str(film),
                    "status": "PASS",
                    "h3_mode": "online",
                    "h3_usage": usage,
                    "elapsed_sec": 1,
                }
                summary = night_batch._write_reports(film.parent, [row], started=time.time() - 1)
                blob = (film.parent / "BATCH_REPORT.json").read_text(encoding="utf-8")
                md = (film.parent / "BATCH_REPORT.md").read_text(encoding="utf-8")
                self.assertNotIn(secret, blob)
                self.assertNotIn(secret, md)
                self.assertIn("h3_usage", summary)
                self.assertEqual(summary["h3_usage"]["transport_retry_count"], 2)
                self.assertEqual(summary["h3_usage"]["business_qc_retry_count"], 1)

            # Log path also redacts.
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                h3_submit.log("S01", f"auth {secret}")
            self.assertNotIn(secret, buf.getvalue())

    def test_online_preflight_and_resume_helpers(self):
        with TemporaryDirectory() as directory:
            still = Path(directory) / "still.jpg"
            still.write_bytes(b"jpeg-bytes")
            h3_submit.online_preflight_inputs(still_path=still, prompt="hello world")
            with self.assertRaises(h3_submit.AttemptFailed):
                h3_submit.online_preflight_inputs(still_path=still, prompt="   ")
            with self.assertRaises(h3_submit.AttemptFailed):
                h3_submit.online_preflight_inputs(still_path=Path(directory) / "missing.jpg",
                                                  prompt="ok")
            state = {
                "acceptance": "PASS",
                "state": "DOWNLOADED",
                "task_id": "t1",
                "sha256": "abc",
                "prompt_sha256": "p1",
                "seed": 83,
                "duration_requested": 4.0,
            }
            self.assertTrue(h3_submit.should_skip_online_submit(
                state, prompt_sha256="p1", seed=83, duration=4.0,
            ))
            self.assertFalse(h3_submit.should_skip_online_submit(
                state, prompt_sha256="other", seed=83, duration=4.0,
            ))

    def test_local_endpoints_prefer_h3_local_endpoints(self):
        with mock.patch.dict("os.environ", {
            "H3_LOCAL_ENDPOINTS": "http://local-a:1,http://local-b:2",
            "H3_ENDPOINTS": "http://legacy:3",
            "H3_BASE_URL": "http://base:4",
        }, clear=False):
            urls = h3_submit.parse_h3_endpoints(None)
            self.assertEqual(urls, ["http://local-a:1", "http://local-b:2"])


if __name__ == "__main__":
    unittest.main()
