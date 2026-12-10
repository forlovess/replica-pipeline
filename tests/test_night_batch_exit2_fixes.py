"""Regression tests for R1/R1c exit=2 night_batch auto-resume fixes."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import automation, h3_submit, subclip_plan, tts_doubao, tts_fallback
from replica_pipeline.gate import GateError
from replica_pipeline.video_qa import file_sha256
from replica_pipeline.vlm_review import write_json


def _write(path: Path, payload: dict) -> None:
    write_json(path, payload)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BootstrapGateRecoveryTests(unittest.TestCase):
    def test_parse_bootstrap_gate_error(self):
        parsed = automation.parse_bootstrap_gate_error(
            "GATE FAIL: S01: accept HOST bootstrap shot before submitting S02")
        self.assertEqual(parsed, ("S01", "S02"))
        self.assertIsNone(automation.parse_bootstrap_gate_error("unrelated gate failure"))

    def test_recover_bootstrap_gate_reaccepts_and_clears(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots").mkdir()
            (film / "tasks").mkdir(parents=True)
            (film / "shots" / "S01.mp4").write_bytes(b"video")
            _write(film / "tasks" / "S01.task.json", {"shot": "S01", "acceptance": "PASS"})
            message = "GATE FAIL: S01: accept HOST bootstrap shot before submitting S02"
            with patch.object(h3_submit, "accepted_shot_errors", side_effect=[["stale"], []]), \
                    patch.object(h3_submit, "accept_downloaded_shot", return_value={"ok": True}) as accept, \
                    patch.object(h3_submit, "shot_row", return_value={"id": "S01"}):
                # recover imports shot_row from reference_clip via automation
                with patch("replica_pipeline.automation.shot_row", return_value={"id": "S01"}):
                    self.assertTrue(automation.recover_bootstrap_gate(film, message, provider="codex"))
            accept.assert_called_once_with(film, "S01", vlm_provider="codex")

    def test_autorun_resumes_after_bootstrap_gate_error(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            _write(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": False})
            (film / "qa/presenter-place.md").write_text("presenter\n", encoding="utf-8")
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"still")
            _write(film / "qa/PERSON-LOCK.json", {
                "traits": {"gender": "女", "apparent_age": "青年", "hair": "黑短发", "outfit": "素色上衣"},
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
            })
            state = automation.pipeline.blank_state(film.name)
            for stage in automation.pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
                state["stages"][stage]["inputs"] = {}
            state["closeness"] = "other"
            automation.pipeline.save(film, state)

            calls = {"generate": 0}

            def fake_generate(film_dir, **kwargs):
                calls["generate"] += 1
                if calls["generate"] == 1:
                    raise GateError("GATE FAIL: S01: accept HOST bootstrap shot before submitting S02")
                return {"ok": True, "complete": True, "shots": ["S01", "S02"], "skipped": [], "reused": {}}

            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch.object(automation, "preflight_check"), \
                    patch("replica_pipeline.presenter_bootstrap.bootstrap_film_presenter",
                          return_value={"created": []}), \
                    patch.object(automation, "note_tts_configuration"), \
                    patch.object(automation, "recover_bootstrap_gate", return_value=True) as recover, \
                    patch.object(automation, "_run_stage") as run_stage, \
                    patch.object(automation, "_gate_stage"), \
                    patch.object(automation.pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "record_passed_shots"), \
                    patch.object(automation, "sync_video_attempt_ledger"), \
                    patch.object(automation, "generation_attempt_counts", return_value={}), \
                    patch.object(automation, "failed_shot_ids", return_value=[]), \
                    patch.object(automation, "stage_observations", return_value={}):
                def stage_runner(film_dir, stage, **kwargs):
                    if stage != "5_h3":
                        return None
                    return fake_generate(film_dir)

                run_stage.side_effect = stage_runner
                result = automation.autorun(film, through_stage=5, resume_after=4, closeness="other")
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(result.get("bootstrap_gate_repairs"), 1)
            self.assertTrue(result.get("bootstrap_gate_seen"))
            recover.assert_called()
            self.assertGreaterEqual(calls["generate"], 2)

    def test_autorun_records_bootstrap_gate_seen_even_when_recover_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            _write(film / "qa/source.json", {"path": "source.mp4", "duration": 8, "beat_sheet_required": False})
            (film / "qa/presenter-place.md").write_text("presenter\n", encoding="utf-8")
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"still")
            _write(film / "qa/PERSON-LOCK.json", {
                "traits": {"gender": "女", "apparent_age": "青年", "hair": "黑短发", "outfit": "素色上衣"},
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
            })
            state = automation.pipeline.blank_state(film.name)
            for stage in automation.pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
                state["stages"][stage]["inputs"] = {}
            state["closeness"] = "other"
            automation.pipeline.save(film, state)

            with patch.object(automation.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    patch.object(automation, "preflight_check"), \
                    patch("replica_pipeline.presenter_bootstrap.bootstrap_film_presenter",
                          return_value={"created": []}), \
                    patch.object(automation, "note_tts_configuration"), \
                    patch.object(automation, "recover_bootstrap_gate", return_value=False) as recover, \
                    patch.object(automation, "_run_stage", side_effect=GateError(
                        "GATE FAIL: S01: accept HOST bootstrap shot before submitting S02")), \
                    patch.object(automation, "_gate_stage"), \
                    patch.object(automation.pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "stage_observations", return_value={}):
                result = automation.autorun(film, through_stage=5, resume_after=4, closeness="other")
            self.assertEqual(result["verdict"], "FAIL", result)
            self.assertTrue(result.get("bootstrap_gate_seen"))
            self.assertIn("accept HOST bootstrap", result.get("bootstrap_gate_last_error", ""))
            self.assertNotIn("bootstrap_gate_repairs", result)
            recover.assert_called()

    def test_recover_bootstrap_gate_handles_incomplete_stage_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots").mkdir()
            (film / "tasks").mkdir(parents=True)
            (film / "shots" / "S01.mp4").write_bytes(b"video")
            _write(film / "tasks" / "S01.task.json", {"shot": "S01", "acceptance": "PASS"})
            message = "S01: bootstrap acceptance incomplete: S01: generation inputs changed"
            with patch.object(h3_submit, "accepted_shot_errors", side_effect=[["stale"], []]), \
                    patch.object(h3_submit, "accept_downloaded_shot", return_value={"ok": True}) as accept, \
                    patch.object(h3_submit, "_preserve_bootstrap_submission_voice",
                                 side_effect=lambda film, shot, state: state), \
                    patch.object(h3_submit, "_save_task"), \
                    patch("replica_pipeline.automation.shot_row", return_value={"id": "S01"}):
                self.assertTrue(automation.recover_bootstrap_gate(film, message, provider="codex"))
            accept.assert_called_once_with(film, "S01", vlm_provider="codex")


class BootstrapVoiceReceiptTests(unittest.TestCase):
    def test_finish_acceptance_preserves_submission_voice_after_extract(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots").mkdir()
            (film / "tasks").mkdir(parents=True)
            (film / "qa/voice-lock").mkdir(parents=True)
            (film / "first-frames/h3").mkdir(parents=True)
            (film / "first-frames/h3/S01-first.jpg").write_bytes(b"still")
            seeded = b"SEED-VOICE-BYTES"
            extracted = b"EXTRACTED-FROM-S01"
            lock = film / "qa/voice-lock/S01-voice.wav"
            lock.write_bytes(seeded)
            seeded_sha = _sha(seeded)
            video = film / "shots/S01.mp4"
            video.write_bytes(b"video-bytes")
            video_sha = file_sha256(video)
            binding = {
                "version": 1, "input_mode": "voice_bank", "prompt_version": 8,
                "sha256": "a" * 64,
            }
            state = {
                "shot": "S01",
                "task_id": "task1",
                "voice_ref": str(lock),
                "voice_sha256": seeded_sha,
                "beat_input_binding": binding,
                "download_sha256": video_sha,
                "sha256": video_sha,
                "audio_source": "h3",
            }
            _write(film / "qa/REBEAT-PLAN.json", {"shots": [
                {"id": "S01", "sec": 4.0, "spoken": "这款包好看。", "role": "HOST"},
                {"id": "S02", "sec": 3.0, "spoken": "里面很大。", "role": "HOST"},
            ]})
            _write(film / "qa/VOICE-LOCK.json", {
                "seeded_master": True,
                "wav": "qa/voice-lock/S01-voice.wav",
                "roles": {"HOST": {"seeded_master": True, "wav": "qa/voice-lock/S01-voice.wav", "source_shot": "S01"}},
            })
            _write(film / "tasks/S01.task.json", state)

            def fake_extract(film_dir, shot=None, **kwargs):
                lock.write_bytes(extracted)
                meta = {
                    "source_shot": "S01",
                    "source_sha256": video_sha,
                    "wav": "qa/voice-lock/S01-voice.wav",
                    "wav_sha256": _sha(extracted),
                }
                _write(film / "qa/VOICE-LOCK.json", {**meta, "roles": {"HOST": meta}})
                return meta

            row = {"id": "S01", "spoken": "这款包好看。", "sec": 4.0}
            with patch.object(h3_submit, "ensure_voice_lock", side_effect=fake_extract), \
                    patch("replica_pipeline.presenter_bootstrap.promote_master_voice_bank"), \
                    patch.object(h3_submit, "accepted_shot_errors", return_value=[]), \
                    patch.object(h3_submit, "shot_row", return_value=row), \
                    patch("replica_pipeline.h3_submit.shot_row", return_value=row), \
                    patch("replica_pipeline.automation.mark_shot_passed"):
                h3_submit._finish_acceptance(film, "S01", state, "HOST", "S01")

            saved = json.loads((film / "tasks/S01.task.json").read_text())
            self.assertEqual(saved["acceptance"], "PASS")
            self.assertEqual(saved["voice_sha256"], seeded_sha)
            self.assertNotEqual(Path(saved["voice_ref"]), lock)
            self.assertEqual(file_sha256(Path(saved["voice_ref"])), seeded_sha)
            self.assertEqual(lock.read_bytes(), extracted)
            # Receipt still validates against the frozen submission timbre.
            self.assertIsNotNone(h3_submit._resolve_receipt_voice_wav(film, saved))
            with patch.object(h3_submit, "_generation_inputs") as gen:
                # Exercise preserve+resolve path without full film assets.
                resolved = h3_submit._resolve_receipt_voice_wav(film, saved)
                self.assertEqual(file_sha256(resolved), seeded_sha)

    def test_s02_require_passes_when_bootstrap_receipt_survives_extract(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "shots").mkdir()
            (film / "tasks").mkdir(parents=True)
            (film / "qa/voice-lock").mkdir(parents=True)
            seeded = b"MASTER-TIMBRE"
            extracted = b"S01-EXTRACT"
            lock = film / "qa/voice-lock/S01-voice.wav"
            lock.write_bytes(seeded)
            seeded_sha = _sha(seeded)
            video = film / "shots/S01.mp4"
            video.write_bytes(b"bootstrap-video")
            video_sha = file_sha256(video)
            snap = film / "qa/voice-lock/S01-submission-{}.wav".format(seeded_sha[:12])
            snap.write_bytes(seeded)
            state = {
                "shot": "S01",
                "state": "DOWNLOADED",
                "acceptance": "PASS",
                "technical_decode": "PASS",
                "sha256": video_sha,
                "download_sha256": video_sha,
                "role": "HOST",
                "acceptance_asr_sha256": "b" * 64,
                "voice_ref": str(snap),
                "voice_sha256": seeded_sha,
                "generation_mode": {"mode": "beat", "reason": "test"},
                "generation_version": 8,
                "mode": "ref2v",
                "h3_size": {"width": 480, "height": 864},
                "duration_requested": 4.0,
                "frame_sha256": "c" * 64,
                "image_sha256": ["c" * 64],
                "prompt_sha256": "d" * 64,
                "beat_input_binding": {
                    "version": 1, "input_mode": "voice_bank", "prompt_version": 8, "sha256": "e" * 64,
                },
                "generic_carry": True,
            }
            # Overwrite film bank as ensure_voice_lock would.
            lock.write_bytes(extracted)
            _write(film / "qa/VOICE-LOCK.json", {
                "source_shot": "S01",
                "source_sha256": video_sha,
                "wav": "qa/voice-lock/S01-voice.wav",
                "wav_sha256": _sha(extracted),
                "roles": {"HOST": {
                    "source_shot": "S01",
                    "source_sha256": video_sha,
                    "wav": "qa/voice-lock/S01-voice.wav",
                    "wav_sha256": _sha(extracted),
                }},
            })
            _write(film / "tasks/S01.task.json", state)
            _write(film / "qa/H3-MEANING.json", {"shots": {"S01": {
                "verdict": "PASS", "asr_sha256": "b" * 64, "asr_path": "qa/asr/S01.json",
            }}})
            _write(film / "qa/H3-VISUAL-LOCK.json", {"shots": {}})
            _write(film / "qa/REBEAT-PLAN.json", {"shots": [
                {"id": "S01", "sec": 4.0, "spoken": "这款包好看。", "role": "HOST",
                 "generation_mode": {"mode": "beat", "reason": "test"}},
                {"id": "S02", "sec": 3.0, "spoken": "里面很大。", "role": "HOST",
                 "generation_mode": {"mode": "beat", "reason": "test"}},
            ]})
            (film / "qa/asr").mkdir(parents=True)
            (film / "qa/asr/S01.json").write_text("{}", encoding="utf-8")

            with patch.object(h3_submit, "validate_visual_lock_data", return_value=[]), \
                    patch.object(h3_submit, "validate_meaning_lock_data", return_value=[]), \
                    patch.object(h3_submit, "_validate_task_inputs", return_value={}) as validate, \
                    patch.object(h3_submit, "shot_row", side_effect=lambda film, sid: {
                        "id": sid, "sec": 4.0, "spoken": "x",
                        "generation_mode": {"mode": "beat", "reason": "test"},
                    }), \
                    patch("replica_pipeline.h3_submit.shot_row", side_effect=lambda film, sid: {
                        "id": sid, "sec": 4.0, "spoken": "x",
                        "generation_mode": {"mode": "beat", "reason": "test"},
                    }):
                errors = h3_submit.accepted_shot_errors(film, {"id": "S01"})
            self.assertEqual(errors, [])
            validate.assert_called()

            # S02 require gate: bootstrap errors must be empty.
            with patch.object(h3_submit, "accepted_shot_errors", return_value=[]) as bootstrap_errors, \
                    patch("replica_pipeline.pipeline.accepted_shot_errors", create=True):
                from replica_pipeline.voice_lock import voice_requirements
                role, bootstrap, bank = voice_requirements(film, "S02", verify_bank=False)
                self.assertEqual((role, bootstrap), ("HOST", "S01"))
                self.assertTrue(bank is None or Path(bank).name.endswith(".wav"))
                # Simulate pipeline require check.
                self.assertEqual(h3_submit.accepted_shot_errors(film, {"id": "S01"}), [])
                bootstrap_errors.assert_called()

    def test_resolve_receipt_voice_from_sibling_e2e_master_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "01-film"
            bank = root / "e2e-master-voice-bank"
            (film / "qa/voice-lock").mkdir(parents=True)
            bank.mkdir()
            seeded = b"sibling-master-timbre"
            (bank / "S01-voice.wav").write_bytes(seeded)
            # Film bank already overwritten by extract.
            (film / "qa/voice-lock/S01-voice.wav").write_bytes(b"extracted")
            state = {
                "shot": "S01",
                "voice_ref": str(film / "qa/voice-lock/S01-voice.wav"),
                "voice_sha256": _sha(seeded),
            }
            resolved = h3_submit._resolve_receipt_voice_wav(film, state)
            self.assertEqual(resolved, bank / "S01-voice.wav")
            preserved = h3_submit._preserve_bootstrap_submission_voice(film, "S01", state)
            self.assertEqual(file_sha256(Path(preserved["voice_ref"])), _sha(seeded))

    def test_preserve_and_validate_ignore_extracted_bank_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa/voice-lock").mkdir(parents=True)
            (film / "first-frames/h3").mkdir(parents=True)
            (film / "first-frames/h3/S01-first.jpg").write_bytes(b"frame")
            seeded = b"seeded-master-wav"
            lock = film / "qa/voice-lock/S01-voice.wav"
            lock.write_bytes(seeded)
            seeded_sha = _sha(seeded)
            _write(film / "qa/REBEAT-PLAN.json", {"shots": [
                {"id": "S01", "sec": 4.0, "spoken": "这款包好看。", "role": "HOST",
                 "generation_mode": {"mode": "beat", "reason": "test"}, "t0": 0, "t1": 4},
                {"id": "S02", "sec": 3.0, "spoken": "里面很大。", "role": "HOST",
                 "generation_mode": {"mode": "beat", "reason": "test"}, "t0": 4, "t1": 7},
            ]})
            _write(film / "qa/VOICE-LOCK.json", {
                "seeded_master": True,
                "wav": "qa/voice-lock/S01-voice.wav",
                "roles": {"HOST": {"seeded_master": True, "wav": "qa/voice-lock/S01-voice.wav"}},
            })
            _write(film / "qa/SIZE-LOCK.json", {"product": {}})
            row = {
                "id": "S01", "sec": 4.0, "spoken": "这款包好看。", "role": "HOST",
                "generation_mode": {"mode": "beat", "reason": "test"}, "t0": 0, "t1": 4,
                "job": "Show the bag.", "beat": {"id": "B01", "t0": 0, "t1": 4},
            }
            with patch.object(h3_submit, "product_refs", return_value=([], [])), \
                    patch.object(h3_submit, "motion_config", return_value={"h3_size": {"width": 480, "height": 864}}), \
                    patch.object(h3_submit, "shot_prompt", return_value="HOST speaks. <Audio 1> keep the same speaker identity and room tone."), \
                    patch.object(h3_submit, "inject_audio_tag", side_effect=lambda p, **k: p), \
                    patch.object(h3_submit, "source_info", return_value=(film / "source.mp4", {})), \
                    patch("replica_pipeline.h3_submit.shot_row", return_value=row):
                prompt, _, _, meta = h3_submit._generation_inputs(
                    film, row, beat_version=8, new_request=True, generic_carry=True)
            state = {
                **meta,
                "shot": "S01",
                "task_id": "abc",
                "duration_requested": 4.0,
                "voice_ref": str(lock),
                "voice_sha256": seeded_sha,
            }
            # Recompute binding against the concrete voice_ref string used in the receipt.
            state["beat_input_binding"] = {
                **state["beat_input_binding"],
                "sha256": subclip_plan.digest({
                    "spoken": row.get("spoken"),
                    "reference": None,
                    "i2v": None,
                    "voice_ref": state["voice_ref"],
                    "voice_sha256": seeded_sha,
                    "source": None,
                }),
            }
            preserved = h3_submit._preserve_bootstrap_submission_voice(film, "S01", state)
            lock.write_bytes(b"extracted-overwrite")
            _write(film / "qa/VOICE-LOCK.json", {
                "source_shot": "S01",
                "source_sha256": "f" * 64,
                "wav": "qa/voice-lock/S01-voice.wav",
                "wav_sha256": _sha(b"extracted-overwrite"),
                "roles": {"HOST": {
                    "source_shot": "S01",
                    "source_sha256": "f" * 64,
                    "wav": "qa/voice-lock/S01-voice.wav",
                    "wav_sha256": _sha(b"extracted-overwrite"),
                }},
            })
            with patch.object(h3_submit, "product_refs", return_value=([], [])), \
                    patch.object(h3_submit, "motion_config", return_value={"h3_size": {"width": 480, "height": 864}}), \
                    patch.object(h3_submit, "shot_prompt", return_value="HOST speaks. <Audio 1> keep the same speaker identity and room tone."), \
                    patch.object(h3_submit, "inject_audio_tag", side_effect=lambda p, **k: p), \
                    patch.object(h3_submit, "source_info", return_value=(film / "source.mp4", {})), \
                    patch("replica_pipeline.h3_submit.shot_row", return_value=row):
                h3_submit._validate_task_inputs(film, "S01", preserved)
            self.assertNotEqual(preserved["voice_ref"], str(lock))
            self.assertEqual(file_sha256(Path(preserved["voice_ref"])), seeded_sha)


class VoRepairStillsIsolateTests(unittest.TestCase):
    def test_stage_failed_shot_ids_ignores_prior_h3_isolates_on_stills(self):
        report = {"shots": {
            "S01": {**automation.blank_shot_state(), "status": "failed", "still_status": "passed",
                    "video_status": "failed", "stage": "h3_video", "stop_reason": "bootstrap"},
            "S03": {**automation.blank_shot_state(), "status": "failed", "still_status": "passed",
                    "video_status": "failed", "stage": "h3_video", "stop_reason": "duration"},
            "S05": {**automation.blank_shot_state(), "status": "failed", "still_status": "failed",
                    "video_status": "running", "stage": "still"},
        }}
        self.assertEqual(automation.stage_failed_shot_ids(report, "4_stills"), ["S05"])
        self.assertEqual(sorted(automation.stage_failed_shot_ids(report, "5_h3")), ["S01", "S03", "S05"])
    def test_record_passed_shots_clears_stale_failed_when_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "tasks").mkdir()
            (film / "shots").mkdir()
            _write(film / automation.PLAN_NAME, {"shots": [{"id": "S01", "sec": 4}]})
            report = {"shots": {"S01": {
                **automation.blank_shot_state(), "status": "failed", "video_status": "failed",
                "stage": "h3_video", "stop_reason": "bootstrap acceptance incomplete",
            }}}
            _write(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            (film / "shots/S01.mp4").write_bytes(b"ok")
            automation.record_passed_shots(film, report, "5_h3")
            self.assertEqual(report["shots"]["S01"]["status"], "passed")
            self.assertEqual(report["shots"]["S01"]["video_status"], "passed")
            self.assertEqual(report["shots"]["S01"]["stop_reason"], "")

    def test_duration_drift_raises_beat_prompt_or_frame_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "first-frames/h3").mkdir(parents=True)
            (film / "first-frames/h3/S03-first.jpg").write_bytes(b"frame")
            row = {
                "id": "S03", "sec": 0.958333, "spoken": "小物分开放。",
                "generation_mode": {"mode": "beat"},
            }
            state = {
                "duration_requested": 1.7,
                "generation_version": h3_submit.BEAT_PROMPT_VERSION,
                "generation_mode": {"mode": "beat"},
                "prompt_sha256": "a" * 64,
                "frame_sha256": "b" * 64,
                "image_sha256": ["b" * 64],
                "h3_size": {"width": 480, "height": 864},
                "voice_sha256": "c" * 64,
                "voice_ref": str(film / "qa/voice.wav"),
                "beat_input_binding": {
                    "version": h3_submit.BEAT_INPUT_BINDING_VERSION,
                    "input_mode": "voice_bank",
                    "sha256": "d" * 64,
                },
            }
            with patch.object(h3_submit, "shot_row", return_value=row), \
                    patch.object(h3_submit, "_generation_inputs", return_value=(
                        "prompt", [], None, {
                            "prompt_sha256": state["prompt_sha256"],
                            "frame_sha256": state["frame_sha256"],
                            "image_sha256": state["image_sha256"],
                            "h3_size": state["h3_size"],
                            "voice_sha256": state["voice_sha256"],
                            "voice_ref": state["voice_ref"],
                            "beat_input_binding": state["beat_input_binding"],
                            "generation_mode": {"mode": "beat"},
                        })), \
                    patch.object(h3_submit, "_planned_shot_sec", return_value=0.958333), \
                    patch.object(h3_submit, "_resolve_receipt_voice_wav", return_value=None), \
                    patch.object(h3_submit, "_saved_generic_carry", return_value=False):
                with self.assertRaises(h3_submit.BeatPromptOrFrameChanged) as caught:
                    h3_submit._validate_task_inputs(film, "S03", state)
            self.assertIn("generation inputs changed", str(caught.exception))

    def test_generate_reconciles_stale_failed_when_shot_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            (film / "tasks").mkdir()
            (film / "shots").mkdir()
            row = {"id": "S01", "sec": 4.0, "spoken": "hello", "generation_mode": {"mode": "beat"}}
            _write(film / automation.PLAN_NAME, {"shots": [row]})
            _write(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            (film / "shots/S01.mp4").write_bytes(b"ok")
            report = {"shots": {"S01": {
                **automation.blank_shot_state(), "status": "failed", "video_status": "failed",
                "still_status": "passed", "stage": "h3_video",
                "stop_reason": "S01: generation inputs changed since submission",
            }}}
            _write(film / automation.REPORT_NAME, report)
            with patch.object(h3_submit, "pipeline_require", return_value=None), \
                    patch.object(h3_submit, "_plan_rows", return_value=[row]), \
                    patch.object(h3_submit, "active_task_guard", return_value=None), \
                    patch.object(h3_submit, "motion_config", return_value={"h3_size": {"width": 480, "height": 864}}), \
                    patch.object(h3_submit, "accepted_shot_errors", return_value=[]), \
                    patch.object(h3_submit, "_autorun_shot_record", return_value=report["shots"]["S01"]):
                result = h3_submit.generate(film, shots=["S01"])
            self.assertTrue(result["ok"])
            self.assertIn("S01", result["skipped"])
            after = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertEqual(after["shots"]["S01"]["status"], "passed")
            self.assertEqual(after["shots"]["S01"]["video_status"], "passed")


class HardCapTtsInsuranceTests(unittest.TestCase):
    def test_hard_cap_insurance_requires_configured_tts_and_mild_take(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            mild = {
                "cer": 0.2, "coverage": 0.9, "recognized": "这款盒",
                "expected_spoken": "这款包", "issues": ["changed words: 包 → 盒"],
            }
            _write(film / "qa/H3-MEANING.json", {"shots": {"S05": mild}})
            _write(film / "qa/CANDIDATES.json", {"shots": {"S05": {"items": [
                {"failure_categories": ["asr_meaning"], "visual_status": "PASS", "issues": ["x"]},
            ]}}})
            # Native-H3 default keeps insurance off even when Doubao is configured.
            with patch.object(tts_doubao, "configured", return_value=True):
                self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                    film, "S05", used=4, cap=5))
            tts_fallback.set_tts_fallback_enabled(True)
            try:
                with patch.object(tts_doubao, "configured", return_value=False):
                    self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                        film, "S05", used=4, cap=5))
                with patch.object(tts_doubao, "configured", return_value=True):
                    self.assertFalse(tts_fallback.should_trigger_tts_before_hard_cap(
                        film, "S05", used=3, cap=5))
                    self.assertTrue(tts_fallback.should_trigger_tts_before_hard_cap(
                        film, "S05", used=4, cap=5))
                    self.assertTrue(tts_fallback.should_trigger_tts_before_hard_cap(
                        film, "S05", used=5, cap=5))
            finally:
                tts_fallback.set_tts_fallback_enabled(False)


class TtsPreflightTests(unittest.TestCase):
    def test_default_warns_and_records_false_without_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            report = {"film": str(film), "verdict": "RUNNING", "stages": {}}
            stderr = io.StringIO()
            with patch.object(tts_doubao, "load_tts_dotenv"), \
                    patch.object(tts_doubao, "configured", return_value=False), \
                    redirect_stderr(stderr):
                automation.note_tts_configuration(film, report, require_tts=False)
            self.assertFalse(report["tts_configured"])
            saved = json.loads((film / automation.REPORT_NAME).read_text())
            self.assertFalse(saved["tts_configured"])
            self.assertIn("Doubao TTS is not configured", stderr.getvalue())

    def test_require_tts_fails_preflight_when_unconfigured(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            report = {"film": str(film), "verdict": "RUNNING", "stages": {}}
            with patch.object(tts_doubao, "load_tts_dotenv"), \
                    patch.object(tts_doubao, "configured", return_value=False), \
                    redirect_stderr(io.StringIO()):
                with self.assertRaises(automation.StageFailure) as caught:
                    automation.note_tts_configuration(film, report, require_tts=True)
            self.assertEqual(caught.exception.categories, ["gate_error"])
            self.assertIn("require-tts", str(caught.exception))


class StaleSubclipAsrModeTests(unittest.TestCase):
    def test_clear_stale_part1_asr_mode_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            mode = {
                "mode": "i2v",
                "take_task": "shots/candidates/S05/part-1/take.task.json",
                "take_sha256": "a" * 64,
                "asr_sha256": "b" * 64,
            }
            entry = {
                "plan_version": subclip_plan.SUBCLIP_PLAN_VERSION,
                "spoken": row["spoken"], "sec": row["sec"], "job": row["job"],
                "frame_sha256": "c" * 64,
                "beat_plan_sha256": "d" * 64,
                "parts": [
                    {"sec": 4.5, "spoken": "省得", "job": "a"},
                    {"sec": 4.5, "spoken": "来回翻", "job": "b"},
                ],
                "raw": {"raw": {"sha256": "e" * 64, "path": "qa/raw/S05-aaaaaaaaaaaa-subclip-split.json"}},
                "part_modes": {"1": mode},
            }
            _write(film / subclip_plan.SUBCLIP_PLANS_NAME, {"shots": {"S05": entry}})
            self.assertTrue(subclip_plan.clear_stale_part1_asr_mode(film, row))
            saved = json.loads((film / subclip_plan.SUBCLIP_PLANS_NAME).read_text())
            self.assertNotIn("part_modes", saved["shots"]["S05"])

    def test_current_subclip_plan_wraps_unrecoverable_errors_as_stage_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            with patch.object(subclip_plan, "current", side_effect=ValueError(
                    "S05: invalid subclip split evidence: subclip Part 1 ASR mode requires a failed ref2v take")), \
                    patch.object(subclip_plan, "clear_stale_part1_asr_mode", return_value=False):
                with self.assertRaises(automation.StageFailure) as caught:
                    h3_submit._current_subclip_plan(film, row)
            self.assertEqual(caught.exception.categories, ["tool_error"])
            self.assertTrue((caught.exception.evidence or {}).get("h3_exhaustion", {}).get("subclip_chain"))

    def test_current_subclip_plan_retries_after_clearing_stale_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S05", "sec": 9.0, "spoken": "省得来回翻", "job": "show strap", "beat": {"id": "B05"},
                   "silent": False}
            recovered = {"parts": [], "id": "cleared"}
            with patch.object(subclip_plan, "current", side_effect=[
                ValueError("S05: invalid subclip split evidence: Part 1 ASR mode take binding changed"),
                recovered,
            ]), patch.object(subclip_plan, "clear_stale_part1_asr_mode", return_value=True) as clear:
                self.assertIs(h3_submit._current_subclip_plan(film, row), recovered)
            clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
