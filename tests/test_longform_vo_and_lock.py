"""Long-film VO grouping, per-task H3 poll budget, and run-lock heartbeat. No network."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import automation, h3_submit, vlm_review


def _shots(count: int) -> list[dict]:
    return [{"id": f"S{index:02d}", "asr": "你好"} for index in range(1, count + 1)]


def _ids(prompt: str) -> tuple[str, ...]:
    return tuple(re.findall(r'"id": "(S\d+)"', prompt))


class VoGroupingTests(unittest.TestCase):
    def test_22_shots_make_three_groups_and_retry_only_group_two(self):
        shots = _shots(22)
        groups = automation.vo_shot_groups(shots)
        # 22 cannot be partitioned into integers that are all in 8–10 (that sums
        # to 24–30). The even split under a cap of 10 is three groups: 8, 7, 7.
        self.assertEqual(len(groups), 3)
        self.assertEqual([len(group) for group in groups], [8, 7, 7])
        self.assertTrue(all(size <= automation.VO_GROUP_MAX for size in (8, 7, 7)))
        band = automation.vo_shot_groups(_shots(24))
        self.assertTrue(all(automation.VO_GROUP_MIN <= len(group) <= automation.VO_GROUP_MAX for group in band))

        group_ids = [tuple(row["id"] for row in group) for group in groups]
        calls = []
        failed = {"group2": False}

        def fake(images, prompt, schema, *, provider="auto", kind=None, row_count=0, max_tokens=None):
            found = _ids(prompt)
            calls.append(found)
            self.assertEqual(row_count, len(found))
            self.assertGreaterEqual(max_tokens, 3000)
            self.assertEqual(max_tokens, automation.vo_group_max_tokens(len(found)))
            if found == group_ids[1] and not failed["group2"]:
                failed["group2"] = True
                raise json.JSONDecodeError("truncated", "", 0)
            return {
                "shots": [{"id": sid} for sid in found],
                "facts_exhausted": False,
                "density_reason": "",
            }, "openai:test"

        prompt = f"Timed source shots: {json.dumps(shots, ensure_ascii=False)}."
        binding = {"review_kind": "vo-adapt", "source_rows": shots}
        with TemporaryDirectory() as directory, patch.object(automation, "invoke_vlm", side_effect=fake):
            response, _evidence = automation.ask_vo_grouped(
                Path(directory), "FILM", "vo-adapt", [], prompt, automation.VO_SCHEMA, "openai", binding,
                shots,
                lambda text, group: automation._narrow_vo_adapt_prompt(
                    text, group, source_rows=shots, binding=binding),
            )
        self.assertEqual(calls, [group_ids[0], group_ids[1], group_ids[1], group_ids[2]])
        self.assertEqual([item["id"] for item in response["shots"]], [row["id"] for row in shots])
        self.assertGreater(
            automation.vo_group_max_tokens(len(groups[0])),
            automation.vo_group_max_tokens(len(groups[1])),
        )

    def test_five_shots_stay_one_call(self):
        shots = _shots(5)
        self.assertEqual(len(automation.vo_shot_groups(shots)), 1)
        calls = []

        def fake(images, prompt, schema, *, provider="auto", kind=None, row_count=0, max_tokens=None):
            calls.append(_ids(prompt))
            self.assertEqual(max_tokens, automation.vo_group_max_tokens(5))
            self.assertEqual(row_count, 5)
            return {
                "shots": [{"id": row["id"]} for row in shots],
                "facts_exhausted": False,
                "density_reason": "",
            }, "openai:test"

        prompt = f"Timed source shots: {json.dumps(shots, ensure_ascii=False)}."
        binding = {"review_kind": "vo-adapt", "source_rows": shots}

        def explode(text, group):
            raise AssertionError("a film of 5 shots must not be split")

        with TemporaryDirectory() as directory, patch.object(automation, "invoke_vlm", side_effect=fake):
            automation.ask_vo_grouped(
                Path(directory), "FILM", "vo-adapt", [], prompt, automation.VO_SCHEMA, "openai", binding,
                shots, explode,
            )
        self.assertEqual(calls, [tuple(row["id"] for row in shots)])


class VlmTokenLimitTests(unittest.TestCase):
    def test_openai_body_includes_max_tokens_when_provided(self):
        captured = {}

        class _Body:
            def read(self):
                payload = {"choices": [{"message": {"content": "{\"ok\": true}"}, "finish_reason": "stop"}]}
                return json.dumps(payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=0):
            captured["body"] = json.loads(req.data.decode())
            return _Body()

        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        env = {"REPLICA_VLM_URL": "http://example.test/v1", "REPLICA_VLM_KEY": "k", "REPLICA_VLM_MODEL": "gpt-test"}
        with patch.dict(os.environ, env), patch("replica_pipeline.vlm_review.urllib.request.urlopen", fake_urlopen):
            parsed, _provider = vlm_review._call_openai_vlm([], "hi", schema, max_tokens=4321)
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(captured["body"]["max_tokens"], 4321)

        def fake_urlopen_plain(req, timeout=0):
            captured["plain"] = json.loads(req.data.decode())
            return _Body()

        with patch.dict(os.environ, env), patch("replica_pipeline.vlm_review.urllib.request.urlopen", fake_urlopen_plain):
            vlm_review._call_openai_vlm([], "hi", schema)
        self.assertNotIn("max_tokens", captured["plain"])

    def test_openai_length_finish_is_invalid_json(self):
        class _Body:
            def read(self):
                payload = {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
                return json.dumps(payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        env = {"REPLICA_VLM_URL": "http://example.test/v1", "REPLICA_VLM_KEY": "k", "REPLICA_VLM_MODEL": "gpt-test"}
        with patch.dict(os.environ, env), patch("replica_pipeline.vlm_review.urllib.request.urlopen", lambda req, timeout=0: _Body()):
            with self.assertRaises(json.JSONDecodeError):
                vlm_review._call_openai_vlm([], "hi", schema, max_tokens=3000)

    def test_codex_cli_does_not_fail_for_missing_token_flag(self):
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        seen = {}

        def fake_run(cmd, input, capture_output, text, timeout):
            seen["cmd"] = cmd
            out = Path(cmd[cmd.index("-o") + 1])
            out.write_text(json.dumps({"ok": True}))
            self.assertNotIn("--max-tokens", cmd)
            self.assertFalse(any("max_tokens" in str(arg) for arg in cmd))
            return vlm_review.subprocess.CompletedProcess(cmd, 0, "", "")

        env = os.environ.copy()
        env.pop("REPLICA_VLM_CODEX_MODEL", None)
        with patch.dict(os.environ, env, clear=True), \
                patch("replica_pipeline.vlm_review.shutil.which", return_value="codex"), \
                patch("replica_pipeline.vlm_review.subprocess.run", fake_run):
            parsed, provider = vlm_review._call_codex_vlm([], "prompt", schema, max_tokens=5000)
        self.assertEqual(parsed, {"ok": True})
        # Default cheap Codex tier is gpt-6-luna when REPLICA_VLM_CODEX_MODEL is unset.
        self.assertEqual(provider, "codex:cli:gpt-6-luna")
        self.assertIn("--model", seen["cmd"])
        self.assertEqual(seen["cmd"][seen["cmd"].index("--model") + 1], "gpt-6-luna")
        self.assertTrue(seen["cmd"])


class PollTimeoutTests(unittest.TestCase):
    def test_poll_timeout_honors_env_and_scales_past_15s(self):
        with patch.dict(os.environ, {"H3_POLL_TIMEOUT_SEC": "90"}):
            self.assertEqual(h3_submit.poll_timeout_sec(), 90.0)
            self.assertEqual(h3_submit.poll_timeout_sec(120), 90.0)
        env = os.environ.copy()
        env.pop("H3_POLL_TIMEOUT_SEC", None)
        with patch.dict(os.environ, env, clear=True):
            short = h3_submit.poll_timeout_sec(15)
            longer = h3_submit.poll_timeout_sec(90)
        self.assertEqual(short, h3_submit.DEFAULT_POLL_TIMEOUT_SEC)
        self.assertEqual(short, 45 * 60)
        self.assertGreater(longer, short)
        self.assertEqual(longer, 45 * 60 + (90 - 15) * 60)

    def test_poll_elapsed_uses_unix_time_across_midnight(self):
        started = datetime(2024, 1, 1, 23, 50, tzinfo=timezone.utc).timestamp()
        crossed = datetime(2024, 1, 2, 0, 20, tzinfo=timezone.utc).timestamp()
        self.assertEqual(h3_submit.poll_elapsed_sec(started, crossed), 30 * 60)
        self.assertLess(h3_submit.poll_elapsed_sec(started, crossed), h3_submit.DEFAULT_POLL_TIMEOUT_SEC)


class RunLockHeartbeatTests(unittest.TestCase):
    def test_heartbeat_updates_and_stale_live_pid_can_be_taken_over(self):
        with TemporaryDirectory() as directory:
            lock = Path(directory) / ".autorun.lock"
            pid_path = automation._run_lock_pid_path(lock)
            with automation.run_lock(lock):
                heartbeat_path = automation._run_lock_heartbeat_path(lock)
                self.assertTrue(heartbeat_path.is_file())
                self.assertEqual(pid_path.read_text().strip(), str(os.getpid()))
                first = float(heartbeat_path.read_text())
                automation._refresh_run_lock_heartbeat(lock, now=first + 5)
                self.assertEqual(float(heartbeat_path.read_text()), first + 5)

            pid_path.write_text(f"{os.getpid()}\n")
            start = datetime(2024, 1, 1, 23, 50, tzinfo=timezone.utc).timestamp()
            fresh = datetime(2024, 1, 2, 0, 30, tzinfo=timezone.utc).timestamp()
            stale = datetime(2024, 1, 2, 0, 40, tzinfo=timezone.utc).timestamp()
            self.assertEqual(fresh - start, 40 * 60)
            self.assertEqual(stale - start, 50 * 60)
            automation._refresh_run_lock_heartbeat(lock, now=start)
            self.assertFalse(automation.clear_stale_run_lock(lock, now=fresh))
            self.assertTrue(pid_path.is_file())
            with self.assertLogs("replica_pipeline.automation", level="WARNING") as logs:
                self.assertTrue(automation.clear_stale_run_lock(lock, now=stale))
            self.assertTrue(any("heartbeat" in line.lower() for line in logs.output))
            self.assertFalse(pid_path.is_file())
            with automation.run_lock(lock):
                self.assertEqual(pid_path.read_text().strip(), str(os.getpid()))

    def test_dead_pid_is_cleared_even_with_a_fresh_heartbeat(self):
        with TemporaryDirectory() as directory:
            lock = Path(directory) / ".autorun.lock"
            pid_path = automation._run_lock_pid_path(lock)
            pid_path.write_text("99999999\n")
            automation._refresh_run_lock_heartbeat(lock, now=1_700_000_000.0)
            self.assertTrue(automation.clear_stale_run_lock(lock, now=1_700_000_060.0))
            self.assertFalse(pid_path.is_file())
            self.assertFalse(automation._run_lock_heartbeat_path(lock).is_file())


if __name__ == "__main__":
    unittest.main()
