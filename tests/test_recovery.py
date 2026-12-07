import hashlib
import tempfile
import unittest
from pathlib import Path

from replica_pipeline.recovery import (
    already_used,
    circuit_open,
    failure_signature,
    load_ledger,
    plan_identity,
    record_use,
    save_ledger,
)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.ledger = {"uses": []}
        self.signature = failure_signature("5_generate", "S01", "plan-a", ["asr"])

    def test_recorded_signature_and_action_are_used(self):
        self.assertFalse(already_used(self.ledger, self.signature, "fallback"))
        ledger = record_use(self.ledger, self.signature, "fallback", verdict="pass")
        self.assertTrue(already_used(ledger, self.signature, "fallback"))
        self.assertFalse(already_used(ledger, self.signature, "redraw"))

    def test_changed_plan_has_no_prior_uses(self):
        original = failure_signature("5_generate", "S01", plan_identity("frame-a", "你好"), ["asr"])
        changed = failure_signature("5_generate", "S01", plan_identity("frame-b", "你好"), ["asr"])
        ledger = record_use(self.ledger, original, "fallback", verdict="fail")
        self.assertFalse(already_used(ledger, changed, "fallback"))
        self.assertFalse(circuit_open(ledger, changed))

    def test_failed_use_opens_circuit(self):
        ledger = record_use(self.ledger, self.signature, "fallback", verdict="fail")
        self.assertTrue(circuit_open(ledger, self.signature))

    def test_two_passing_uses_open_circuit(self):
        ledger = record_use(self.ledger, self.signature, "fallback", verdict="pass")
        self.assertFalse(circuit_open(ledger, self.signature))
        ledger = record_use(ledger, self.signature, "redraw", verdict="pass")
        self.assertTrue(circuit_open(ledger, self.signature))

    def test_signature_sorts_and_deduplicates_categories(self):
        first = failure_signature("stage", "", "plan-a", ["visual", "asr", "visual"])
        second = failure_signature("stage", "", "plan-a", ["asr", "visual"])
        self.assertEqual(first, second)
        self.assertEqual(first["categories"], ["asr", "visual"])
        self.assertEqual(first["shot"], "")

    def test_plan_identity_hashes_frame_and_normalized_speech(self):
        expected = hashlib.sha256("hash\n你好".encode("utf-8")).hexdigest()
        self.assertEqual(plan_identity("hash", "你好！"), expected)

    def test_other_verdicts_are_rejected(self):
        with self.assertRaises(ValueError):
            record_use(self.ledger, self.signature, "fallback", verdict="success")
        self.assertEqual(self.ledger, {"uses": []})

    def test_missing_and_corrupt_ledgers_are_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            path = film / "qa" / "RECOVERY.json"
            self.assertEqual(load_ledger(film), self.ledger)
            path.parent.mkdir()
            for contents in ("{", '{"uses": {}}', '{"uses": [null]}'):
                with self.subTest(contents=contents):
                    path.write_text(contents, encoding="utf-8")
                    self.assertEqual(load_ledger(film), self.ledger)

    def test_ledger_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            ledger = record_use(self.ledger, self.signature, "fallback", verdict="fail")
            save_ledger(film, ledger)
            self.assertEqual(load_ledger(film), ledger)
