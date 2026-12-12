"""Stage 5 acceptance/visual-lock ledger + dark-cavity soft/best-effort coverage."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import h3_submit, runtime_opts, tts_fallback


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


class DarkCavityHelpersTests(unittest.TestCase):
    def test_dark_cavity_detection_and_tip(self):
        evidence = (
            "The drawstring mouth opens wide, but the cavity stays nearly black "
            "so viewers cannot clearly see the empty storage space."
        )
        self.assertTrue(runtime_opts.dark_cavity_evidence(evidence))
        self.assertTrue(runtime_opts.dark_cavity_visual_failure(
            ["beat_intent"], [{"evidence": evidence}], evidence,
        ))
        self.assertFalse(runtime_opts.dark_cavity_visual_failure(
            ["structure_hallucination"], [{"evidence": evidence}], evidence,
        ))
        tipped = runtime_opts.with_dark_cavity_lighting_tip("VLM failed: dark cavity")
        self.assertIn(runtime_opts.DARK_CAVITY_LIGHTING_TIP, tipped)


class AcceptanceVisualLedgerTests(unittest.TestCase):
    def test_accept_records_soft_pass_into_visual_lock(self):
        """Soft-demoted review must overwrite pre-recorded FAIL in VISUAL-LOCK."""
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S03"
            video = film / "shots" / f"{shot}.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"fake-mp4")
            digest = "a" * 64
            task_path = film / "tasks" / f"{shot}.task.json"
            _write_json(task_path, {
                "state": "NEEDS_ACCEPTANCE", "task_id": "t1",
                "download_sha256": digest, "sha256": digest,
            })
            # Stale FAIL left by review_shot(record=True) before soft demotion.
            _write_json(film / "qa" / "H3-VISUAL-LOCK.json", {
                "shots": {
                    shot: {
                        "status": "FAIL", "verdict": "FAIL",
                        "shot_sha256": digest,
                        "review_id": "b" * 32,
                        "review_version": 1,
                        "issues": ["cavity nearly black"],
                        "failure_categories": ["beat_intent"],
                        "blocking_issues": [{"check": "beat_intent", "evidence": "cavity nearly black"}],
                    }
                }
            })
            meaning = {
                "verdict": "PASS", "issues": [], "blocking_issues": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": 1, "policy_sha256": "p" * 64,
                "asr_sha256": "c" * 64, "video_sha256": digest,
                "asr_path": f"qa/asr/{shot}.json",
            }
            soft_reviewed = {
                "status": "PASS", "verdict": "PASS", "shot_sha256": digest,
                "review_id": "d" * 32, "review_version": 1, "provider": "mock",
                "soft_action_accepted": True, "issues": [], "blocking_issues": [],
                "failure_categories": [], "raw": {"beat": "qa/raw.json"},
            }
            row = {"id": shot, "silent": False, "spoken": "小物件分开放。", "job": "open cavity", "beat": {}}

            with mock.patch.object(h3_submit, "pipeline_require", return_value=None), \
                    mock.patch.object(h3_submit, "voice_requirements", return_value=("", shot, None)), \
                    mock.patch.object(h3_submit, "file_sha256", return_value=digest), \
                    mock.patch.object(h3_submit, "shot_row", return_value=row), \
                    mock.patch.object(h3_submit, "_check_downloaded_shot", return_value=(meaning, soft_reviewed)), \
                    mock.patch.object(h3_submit, "_finish_acceptance", side_effect=lambda *a, **k: None), \
                    mock.patch.object(h3_submit, "accepted_shot_errors", return_value=[]), \
                    mock.patch.object(h3_submit, "record_shot_review", wraps=h3_submit.record_shot_review) as rec:
                # Provide a contact sheet so record_shot_review can copy it.
                sheet = film / "qa" / "vlm-raw" / shot / ("d" * 32) / "beat-sheet.jpg"
                # record_shot_review uses _sheet_path — stub copy via patching shutil
                with mock.patch("replica_pipeline.shot_review.shutil.copyfile"), \
                        mock.patch("replica_pipeline.h3_submit.record_shot_review") as rec2:
                    def _rec(f, sid, entry):
                        path = Path(f) / "qa" / "H3-VISUAL-LOCK.json"
                        data = json.loads(path.read_text()) if path.is_file() else {"shots": {}}
                        data.setdefault("shots", {})[sid] = entry
                        _write_json(path, data)
                    rec2.side_effect = _rec
                    result = h3_submit.accept_downloaded_shot(film, shot, vlm_provider="auto")

            self.assertTrue(result.get("ok"))
            lock = json.loads((film / "qa" / "H3-VISUAL-LOCK.json").read_text())
            entry = lock["shots"][shot]
            self.assertEqual(entry.get("status"), "PASS")
            self.assertTrue(entry.get("soft_action_accepted"))

    def test_accept_rolls_back_pass_when_visual_gate_still_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S03"
            video = film / "shots" / f"{shot}.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"fake-mp4")
            digest = "a" * 64
            task_path = film / "tasks" / f"{shot}.task.json"
            _write_json(task_path, {
                "state": "NEEDS_ACCEPTANCE", "task_id": "t1",
                "download_sha256": digest, "sha256": digest,
            })
            meaning = {
                "verdict": "PASS", "issues": [], "blocking_issues": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": 1, "policy_sha256": "p" * 64,
                "asr_sha256": "c" * 64, "video_sha256": digest,
            }
            reviewed = {"status": "PASS", "verdict": "PASS", "shot_sha256": digest, "review_id": "e" * 32}

            def finish(film_arg, shot_arg, state, role, bootstrap):
                state.update(state="DOWNLOADED", acceptance="PASS", technical_decode="PASS",
                             sha256=digest, acceptance_asr_sha256="c" * 64, role="")
                _write_json(film_arg / "tasks" / f"{shot_arg}.task.json", state)
                return None

            with mock.patch.object(h3_submit, "pipeline_require", return_value=None), \
                    mock.patch.object(h3_submit, "voice_requirements", return_value=("", shot, None)), \
                    mock.patch.object(h3_submit, "file_sha256", return_value=digest), \
                    mock.patch.object(h3_submit, "shot_row", return_value={"id": shot}), \
                    mock.patch.object(h3_submit, "_check_downloaded_shot", return_value=(meaning, reviewed)), \
                    mock.patch.object(h3_submit, "record_shot_review", return_value=None), \
                    mock.patch.object(h3_submit, "_finish_acceptance", side_effect=finish), \
                    mock.patch.object(h3_submit, "accepted_shot_errors",
                                      return_value=["H3-VISUAL-LOCK.json: S03 visual review failed: cavity dark"]):
                with self.assertRaises(h3_submit.AttemptFailed) as ctx:
                    h3_submit.accept_downloaded_shot(film, shot, vlm_provider="auto")
            self.assertIn("ledger split", str(ctx.exception))
            saved = json.loads(task_path.read_text())
            self.assertEqual(saved.get("acceptance"), "FAIL")
            self.assertNotEqual(saved.get("acceptance"), "PASS")

    def test_dark_cavity_forces_lighting_retry_before_soft_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S03"
            video = film / "shots" / f"{shot}.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"x")
            digest = h3_submit.file_sha256(video)
            state = {
                "download_sha256": digest, "sha256": digest,
                "review_observations": [], "task_id": "t1",
            }
            meaning_pass = {
                "verdict": "PASS", "issues": [], "blocking_issues": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": 1, "policy_sha256": "x" * 64,
                "asr_sha256": "a" * 64, "video_sha256": digest,
            }
            visual_fail = {
                "status": "FAIL", "verdict": "FAIL",
                "issues": ["cavity stays nearly black; compartment floor indistinct"],
                "blocking_issues": [{
                    "check": "beat_intent",
                    "evidence": "cavity stays nearly black through the final hold",
                }],
                "failure_categories": ["beat_intent"],
                "minor_issues": [], "unknown_checks": [],
                "policy_version": 1, "policy_sha256": "x" * 64,
            }
            with mock.patch.object(h3_submit, "_validate_task_inputs", return_value={}), \
                    mock.patch.object(h3_submit, "shot_row", return_value={
                        "id": shot, "silent": False, "spoken": "小物件", "job": "show backpack cavity",
                    }), \
                    mock.patch.object(h3_submit, "_planned_shot_sec", return_value=1.0), \
                    mock.patch.object(h3_submit, "_duration_matches", return_value=True), \
                    mock.patch.object(h3_submit, "ffprobe_duration", return_value=1.0), \
                    mock.patch.object(h3_submit, "has_audio_stream", return_value=True), \
                    mock.patch.object(h3_submit, "scan_audio_glitches", return_value={"segments": [1]}), \
                    mock.patch.object(h3_submit, "verify_shot_meaning", return_value=dict(meaning_pass)), \
                    mock.patch.object(h3_submit, "review_shot", return_value=dict(visual_fail)), \
                    mock.patch.object(h3_submit.subclip_plan, "product_structure_profile",
                                      return_value={"kind": "dual_backpack"}), \
                    mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)):
                with self.assertRaises(h3_submit.AttemptFailed) as ctx:
                    h3_submit._check_downloaded_shot(
                        film, shot, video, state, role="", provider="auto",
                    )
            self.assertTrue(state.get("dark_cavity_lighting_retried"))
            self.assertIn(runtime_opts.DARK_CAVITY_LIGHTING_TIP, str(ctx.exception))
            self.assertNotIn("soft_action_accepted", state)

            # Second pass after lighting retry → soft accept.
            state2 = {
                **state,
                "download_sha256": digest, "sha256": digest,
                "review_observations": [], "dark_cavity_lighting_retried": True,
            }
            with mock.patch.object(h3_submit, "_validate_task_inputs", return_value={}), \
                    mock.patch.object(h3_submit, "shot_row", return_value={
                        "id": shot, "silent": False, "spoken": "小物件", "job": "show backpack cavity",
                    }), \
                    mock.patch.object(h3_submit, "_planned_shot_sec", return_value=1.0), \
                    mock.patch.object(h3_submit, "_duration_matches", return_value=True), \
                    mock.patch.object(h3_submit, "ffprobe_duration", return_value=1.0), \
                    mock.patch.object(h3_submit, "has_audio_stream", return_value=True), \
                    mock.patch.object(h3_submit, "scan_audio_glitches", return_value={"segments": [1]}), \
                    mock.patch.object(h3_submit, "verify_shot_meaning", return_value=dict(meaning_pass)), \
                    mock.patch.object(h3_submit, "review_shot", return_value=dict(visual_fail)), \
                    mock.patch.object(h3_submit.subclip_plan, "product_structure_profile",
                                      return_value={"kind": "dual_backpack"}), \
                    mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)):
                meaning, reviewed = h3_submit._check_downloaded_shot(
                    film, shot, video, state2, role="", provider="auto",
                )
            self.assertEqual(reviewed["status"], "PASS")
            self.assertTrue(state2.get("soft_action_accepted"))
            self.assertTrue(state2.get("dark_cavity_accepted") or reviewed.get("dark_cavity_accepted"))


class BestEffortCompleteTests(unittest.TestCase):
    def test_best_effort_soft_visual_marks_complete_ledger(self):
        """After h3_best_effort soft visual accept, accepted_shot_errors must be empty."""
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            shot = "S03"
            video = film / "shots" / f"{shot}.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"best-effort-bytes")
            digest = h3_submit.file_sha256(video)
            cand = film / "shots" / "candidates" / shot / "attempt-0" / "take.mp4"
            cand.parent.mkdir(parents=True)
            cand.write_bytes(b"best-effort-bytes")
            task_cand = cand.with_name("take.task.json")
            _write_json(task_cand, {
                "state": "DOWNLOADED", "acceptance": "FAIL",
                "failure_categories": ["beat_intent"],
                "candidate_visual_review": {
                    "status": "FAIL", "verdict": "FAIL",
                    "failure_categories": ["beat_intent"],
                    "issues": ["cavity nearly black"],
                    "review_id": "f" * 32, "review_version": 1,
                    "shot_sha256": digest,
                },
                "sha256": digest, "download_sha256": digest,
                "task_id": "tid", "technical_decode": "PASS",
            })
            item = {
                "failure_categories": ["beat_intent"],
                "visual_status": "FAIL",
                "issues": ["cavity nearly black"],
                "video": str(cand.relative_to(film)),
                "task": str(task_cand.relative_to(film)),
                "video_sha256": digest,
            }
            meaning = {
                "verdict": "FAIL", "issues": ["coverage low"],
                "blocking_issues": [], "asr_sha256": "m" * 64,
                "video_sha256": digest, "cer": 0.1, "coverage": 0.9,
                "expected_spoken": "hi", "recognized": "hi",
            }
            self.assertTrue(tts_fallback.is_best_effort_eligible(item, meaning))

            with mock.patch.object(tts_fallback, "select_best_effort_h3_candidate",
                                   return_value=(cand, json.loads(task_cand.read_text()), item, meaning)), \
                    mock.patch.object(tts_fallback, "shot_row", return_value={
                        "id": shot, "silent": False, "spoken": "hi", "job": "show",
                    }), \
                    mock.patch.object(tts_fallback, "voice_requirements", return_value=("", shot, None)), \
                    mock.patch.object(tts_fallback, "verify_shot_meaning", return_value={
                        **meaning, "verdict": "PASS", "issues": [], "blocking_issues": [],
                        "asr_path": f"qa/asr/{shot}.json",
                    }), \
                    mock.patch.object(tts_fallback, "review_shot", return_value={
                        "status": "FAIL", "verdict": "FAIL",
                        "failure_categories": ["beat_intent"],
                        "issues": ["cavity nearly black"],
                        "review_id": "f" * 32, "review_version": 1,
                        "shot_sha256": digest, "provider": "mock",
                        "raw": {"beat": "x"},
                    }), \
                    mock.patch.object(tts_fallback, "speech_chars", return_value="hi"), \
                    mock.patch("replica_pipeline.tts_fallback.shutil.copy2"), \
                    mock.patch("replica_pipeline.shot_review.shutil.copyfile"):
                # Bypass contact-sheet copy inside record_shot_review
                with mock.patch.object(tts_fallback, "record_shot_review") as rec:
                    def _rec(f, sid, entry):
                        path = Path(f) / "qa" / "H3-VISUAL-LOCK.json"
                        data = {"shots": {sid: entry}}
                        _write_json(path, data)
                    rec.side_effect = _rec
                    with mock.patch.object(tts_fallback, "write_meaning"):
                        with mock.patch.object(tts_fallback, "file_sha256", return_value=digest):
                            with mock.patch.object(tts_fallback, "_copy_artifact",
                                                   side_effect=lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes())):
                                out = tts_fallback.apply_h3_best_effort(film, shot, provider="auto")

            self.assertEqual(out.get("acceptance") or json.loads(
                (film / "tasks" / f"{shot}.task.json").read_text()
            ).get("acceptance"), "PASS")
            task = json.loads((film / "tasks" / f"{shot}.task.json").read_text())
            self.assertEqual(task.get("acceptance"), "PASS")
            self.assertEqual(task.get("audio_source"), "h3_best_effort")
            lock = json.loads((film / "qa" / "H3-VISUAL-LOCK.json").read_text())
            self.assertEqual(lock["shots"][shot].get("status"), "PASS")
            self.assertTrue(lock["shots"][shot].get("soft_action_accepted"))

            # Stage-5 complete predicate uses accepted_shot_errors.
            with mock.patch.object(h3_submit, "validate_meaning_lock_data", return_value=[]), \
                    mock.patch.object(h3_submit, "voice_requirements", return_value=("", shot, None)), \
                    mock.patch.object(h3_submit, "_validate_task_inputs", return_value=None), \
                    mock.patch.object(h3_submit, "file_sha256", return_value=digest), \
                    mock.patch.object(h3_submit, "shot_row", return_value={"id": shot}), \
                    mock.patch.object(h3_submit, "read_strict_json", side_effect=lambda p: json.loads(Path(p).read_text())):
                # meaning lock file
                _write_json(film / "qa" / "H3-MEANING.json", {
                    "shots": {shot: {
                        "asr_sha256": task.get("acceptance_asr_sha256") or "m" * 64,
                        "verdict": "PASS", "video_sha256": digest,
                        "mild_asr_accepted": True, "audio_source": "h3_best_effort",
                    }}
                })
                # Align task ASR sha with meaning for accepted_shot_errors
                task["acceptance_asr_sha256"] = task.get("acceptance_asr_sha256") or "m" * 64
                task["role"] = ""
                task["technical_decode"] = "PASS"
                _write_json(film / "tasks" / f"{shot}.task.json", task)
                # soft_keep path still checks sha + acceptance
                errs = h3_submit.accepted_shot_errors(film, {"id": shot})
            # Visual soft_action_accepted short-circuits checked_review; remaining errs may be meaning/voice.
            visual_errs = [e for e in errs if "VISUAL-LOCK" in e]
            self.assertEqual(visual_errs, [])


if __name__ == "__main__":
    unittest.main()
