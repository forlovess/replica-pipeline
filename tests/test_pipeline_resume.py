import argparse
import io
import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import assemble_tools, automation, beats, h3_submit, hypit_bridge, pipeline, superres, voice_lock
from replica_pipeline.video_qa import file_sha256
from replica_pipeline.vlm_review import write_json


class PipelineResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.film = Path(directory.name)
        self.qa = self.film / "qa"
        self.qa.mkdir()
        self.source = self.film / "source.mp4"
        self.source.write_bytes(b"source")

    def test_pending_command_preserves_running_report_and_exits_zero(self):
        args = argparse.Namespace(cmd="autorun", film=self.film, source=None, provider="auto",
                                  seed=83, assemble=False, closeness="other", through_stage=5)
        for verdict, status in (("RUNNING", 0), ("PASS", 0), ("FAIL", 2)):
            report = {"verdict": verdict, "stages": {"5_h3": {"status": verdict.lower()}}}
            with (patch.object(automation, "autorun", return_value=report),
                  patch("sys.stdout", new_callable=io.StringIO) as stdout):
                self.assertEqual(pipeline.cmd_automation(args), status)
                self.assertEqual(json.loads(stdout.getvalue()), report)

    def test_completed_ambiguous_reviews_survive_an_invalid_timestamp(self):
        candidates = [{"t": 2, "score": .4, "decision": "ambiguous"},
                      {"t": 4, "score": .3, "decision": "ambiguous"}]

        def detect(*args, evidence, **kwargs):
            evidence.extend(dict(candidate) for candidate in candidates)
            return []

        with (patch.object(hypit_bridge, "probe_source_video", return_value={"duration": 6}),
              patch.object(hypit_bridge, "detect_source_boundaries", side_effect=detect),
              patch.object(hypit_bridge, "extract_video_jpeg", side_effect=lambda source, output, **kw: output),
              patch.object(hypit_bridge, "build_source_overview"),
              patch("replica_pipeline.vlm_review.invoke_vlm",
                    side_effect=[({"cut": True}, "codex:test"), ({"cut": "no"}, "codex:test"),
                                 ({"cut": False}, "codex:test")]) as review):
            options = {"script": True, "extract_bgm": False}
            with self.assertRaisesRegex(ValueError, "4.000"):
                hypit_bridge.prepare_source(self.film, self.source, **options)
            self.assertFalse((self.qa / "cuts.json").exists())
            hypit_bridge.prepare_source(self.film, self.source, **options)
            self.assertEqual(review.call_count, 3)
            self.assertIn("4.000s", review.call_args.args[1])
            cuts = self.qa / "cuts.json"
            saved = cuts.read_bytes()
            self.assertEqual(json.loads(saved)["cuts"], [{"t": 2, "score": .4}])
            (self.qa / "SOURCE-PREP.json").unlink()
            hypit_bridge.prepare_source(self.film, self.source, **options)
            self.assertEqual(cuts.read_bytes(), saved)
            self.assertEqual(review.call_count, 3)

    def test_short_segments_and_beats_merge_into_neighbor(self):
        segments = [{"kind": "content", "t0": 0, "t1": 1},
                    {"kind": "content", "t0": 1, "t1": 4},
                    {"kind": "content", "t0": 4, "t1": 5}]
        shots = automation.cut_plan(segments)["shots"]
        self.assertEqual([(shot["t0"], shot["t1"]) for shot in shots], [(0, 5)])
        self.assertEqual(segments[1]["t0"], 1)
        with self.assertRaises(automation.StageFailure):
            automation.cut_plan(segments[:1])

        rows = [{"id": "B01", "kind": "content", "t0": 0, "t1": .1, "source_line": "看"},
                {"id": "B02", "kind": "content", "t0": .1, "t1": 4, "source_line": "这里"}]
        shot, = beats.plan_base({"beats": rows})["shots"]
        self.assertEqual((shot["t0"], shot["t1"], shot["beat"]["source_line"]), (0, 4, "看这里"))
        with self.assertRaisesRegex(ValueError, "shorter"):
            beats.plan_base({"beats": rows}, selected="B01")
        with self.assertRaisesRegex(ValueError, "invalid source beat duration"):
            beats.plan_base({"beats": [{**rows[0], "t1": -1}, rows[1]]})

    def test_split_assigns_crossing_word_to_content_neighbor_and_ignores_card(self):
        sheet = {"beats": [
            {"id": "B01", "kind": "content", "t0": 0, "t1": 16, "source_line": "看"},
            {"id": "B02", "kind": "content", "t0": 16, "t1": 20, "source_line": "邻居"},
            {"id": "B03", "kind": "title_card", "t0": 20, "t1": 21, "source_line": ""},
        ]}
        words = [{"word": word, "start": t0, "end": t1} for word, t0, t1 in
                 [("看", 7, 9), ("这边", 15.8, 16.5), ("卡", 20, 21)]]
        shots = beats.plan_base(sheet, asr={"words": words})["shots"]
        self.assertEqual([row["beat"]["source_line"] for row in shots], ["看", "", "邻居这边"])
        self.assertEqual([(row["t0"], row["t1"]) for row in shots], [(0, 8), (8, 16), (16, 20)])

    def test_corrupt_bank_or_crop_never_returns_audio(self):
        (self.film / "shots").mkdir()
        source = self.film / "shots/S01.mp4"
        source.write_bytes(b"old take")
        wav = self.qa / "bank.wav"
        with wave.open(str(wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(96000))
        bank = {"wav_sha256": file_sha256(wav), "source_sha256": file_sha256(source), "trim_start_sec": 0}
        for changed in ({"wav_sha256": "bad"}, {"source_sha256": "bad"}, {"trim_start_sec": "bad"}):
            write_json(voice_lock.voice_meta_path(self.film), {**bank, **changed})
            self.assertEqual(voice_lock.crop_speech_reference(self.film, "HOST", "S01", wav, "看"), (None, None))
        write_json(voice_lock.voice_meta_path(self.film), bank)
        selected, binding = voice_lock.crop_speech_reference(self.film, "HOST", "S01", wav, "看")
        self.assertEqual(selected, wav)
        self.assertIsNone(binding["sample_range"])
        with (patch.object(voice_lock, "_speech_window", return_value=(0, 32000)),
              patch.object(voice_lock, "_crop_wav", side_effect=RuntimeError("crop failed"))):
            self.assertEqual(voice_lock.crop_speech_reference(self.film, "HOST", "S01", wav, "看"), (None, None))

    def test_protected_bootstrap_keeps_the_existing_role_bank(self):
        (self.film / "shots").mkdir()
        write_json(self.qa / "REBEAT-PLAN.json", {"shots": [{"id": "S01"}, {"id": "S02"}]})
        source = self.film / "shots/S01.mp4"
        source.write_bytes(b"replacement bootstrap")
        write_json(self.film / "tasks/S02.task.json", {"task_id": "already-submitted"})
        wav = voice_lock.voice_lock_path(self.film)
        wav.parent.mkdir()
        wav.write_bytes(b"role bank")
        bank = {"wav": str(wav.relative_to(self.film)), "wav_sha256": file_sha256(wav),
                "source_sha256": "a" * 64, "source_shot": "S01", "trim_start_sec": 0}
        write_json(voice_lock.voice_meta_path(self.film), {"roles": {"HOST": bank}})
        with patch.object(voice_lock.subprocess, "run") as ffmpeg:
            saved = voice_lock.ensure_voice_lock(self.film, shot="S01")
        ffmpeg.assert_not_called()
        self.assertEqual(saved["source_sha256"], bank["source_sha256"])
        self.assertEqual(wav.read_bytes(), b"role bank")
        self.assertEqual(voice_lock.voice_requirements(self.film, "S02"), ("HOST", "S01", wav))

    def test_persisted_superres_creation_adopts_only_valid_uuid(self):
        source = self.qa / "captioned.mp4"
        source.write_bytes(b"captioned")
        task = self.qa / "superres.task.json"
        task_id = "12345678-1234-4321-8234-123456789012"
        for key in ("taskId", "task_id", "id", "invalid"):
            with self.subTest(key=key):
                write_json(task, {"input_sha256": file_sha256(source), "state": "CREATING",
                                  "base_url": "https://example.com", "creation_response": {key: task_id}})
                with (patch.object(superres, "require"), patch.object(superres, "_api_key", return_value="mock"),
                      patch.object(superres, "_json_request", side_effect=OSError("lookup failed")) as request):
                    if key == "invalid":
                        with self.assertRaisesRegex(ValueError, "valid taskId"):
                            superres.run_superres(self.film)
                        request.assert_not_called()
                    else:
                        with self.assertRaisesRegex(OSError, "lookup failed"):
                            superres.run_superres(self.film)
                        request.assert_called_once_with("https://example.com", "mock", f"/v1/upscales/{task_id}")
                        self.assertEqual(json.loads(task.read_text())["task_id"], task_id)
                self.assertFalse((self.qa / "SUPERRES.json").exists())

    def test_assemble_failure_preserves_outputs_and_reuses_matching_encodes(self):
        shots = self.film / "shots"
        shots.mkdir()
        for sid in ("S01", "S02"):
            (shots / f"{sid}.mp4").write_bytes(sid.encode())
        write_json(self.qa / "REBEAT-PLAN.json", {"shots": [{"id": sid} for sid in ("S01", "S02")]})

        def encode(src, dest, *args, **kwargs):
            dest.write_bytes(src.read_bytes() + b" encoded")

        def concat(args, **kwargs):
            Path(args[-1]).write_bytes(b"assembled")
            return subprocess.CompletedProcess(args, 0)

        with (patch.object(assemble_tools, "_has_audio_stream", return_value=False),
              patch.object(assemble_tools, "ffprobe_duration", return_value=4),
              patch.object(assemble_tools, "_encode_trimmed_clip", side_effect=encode) as encoded,
              patch.object(assemble_tools, "_clean_remux", side_effect=lambda src, dest: dest.write_bytes(src.read_bytes())),
              patch.object(assemble_tools.subprocess, "run", side_effect=concat) as command):
            options = {"skip_gate": True, "allow_uncaptioned": True}
            assemble_tools.assemble_film(self.film, **options)
            self.assertEqual(encoded.call_count, 2)
            tracked = [self.qa / name for name in ("captioned.mp4", "assemble-check.json",
                                                    "assemble-work/clips/S01.mp4", "assemble-work/clips/S02.mp4")]
            originals = [path.read_bytes() for path in tracked]
            (shots / "S02.mp4").write_bytes(b"replacement")
            encoded.reset_mock()
            command.side_effect = subprocess.CalledProcessError(1, ["ffmpeg"])
            with self.assertRaises(subprocess.CalledProcessError):
                assemble_tools.assemble_with_recovery(self.film, **options)
            self.assertEqual([path.read_bytes() for path in tracked], originals)
            encoded.assert_called_once()
            self.assertEqual(encoded.call_args.args[0].name, "S02.mp4")
            encoded.reset_mock()
            command.side_effect = concat
            assemble_tools.assemble_film(self.film, **options)
            encoded.assert_called_once()
            self.assertEqual(tracked[-1].read_bytes(), b"replacement encoded")

    def test_stitch_rejects_delta_when_only_asr_passed_part_can_absorb_it(self):
        # All parts ASR-locked: a mild overrun is shared as one chain-wide tempo.
        with (patch.object(h3_submit, "ffprobe_duration", side_effect=[4.4, 4, 8]),
              patch.object(h3_submit.subprocess, "run") as encode):
            durations = h3_submit._stitch_subclips([Path("first"), Path("second")], Path("output"), 8,
                                                   {"width": 64, "height": 96}, planned_parts=[4, 4],
                                                   asr_passed={1, 2}, retryable={2})
        encode.assert_called_once()
        self.assertAlmostEqual(sum(durations), 8)
        self.assertTrue(all(fitted < raw for fitted, raw in zip(durations, [106 / 24, 96 / 24])))
        # Beyond the mild tempo window the retryable part is still blamed and nothing is encoded.
        with (patch.object(h3_submit, "ffprobe_duration", side_effect=[5.0, 4.5]),
              patch.object(h3_submit.subprocess, "run") as encode):
            with self.assertRaises(h3_submit.StitchDurationError) as failure:
                h3_submit._stitch_subclips([Path("first"), Path("second")], Path("output"), 8,
                                          {"width": 64, "height": 96}, planned_parts=[4, 4],
                                          asr_passed={1, 2}, retryable={2})
        self.assertEqual(failure.exception.part, 2)
        encode.assert_not_called()

    def test_beat_group_reuses_completed_group_and_repairs_only_invalid_rows(self):
        count = beats.BEATS_PER_REVIEW + 2
        rows = [{"id": f"B{i + 1:02d}", "t0": 2 * i, "t1": 2 * (i + 1), "source_line": "看"}
                for i in range(count)]
        inputs = {"source_sha256": file_sha256(self.source), "source_rows": rows}
        summary = dict.fromkeys(beats.DIMENSIONS, "内容")
        detail = {**dict.fromkeys(beats.DETAILS["properties"], "展示"),
                  "kind": "content", "shot_size": "close_up", "product_visible": True, "presenter_visible": True}
        first = {"summary": summary, "beats": [detail] * beats.BEATS_PER_REVIEW}
        invalid = {"summary": summary, "beats": [detail, {**detail, "product_visible": "yes"}]}
        repaired = {**detail, "subject": "修正"}
        source_data = (self.source, inputs, rows, {})
        with (patch.object(beats, "_source_data", return_value=source_data),
              patch.object(beats, "closeness", return_value="other"),
              patch.object(beats, "extract_review_frame", return_value=self.source),
              patch.object(beats, "build_review_sheet", return_value=self.source),
              patch.object(automation, "invoke_vlm", side_effect=[
                  (first, "codex:test"), OSError("interrupted"),
                  (invalid, "codex:test"), ({"summary": summary, "beats": [repaired]}, "codex:test"),
              ]) as model):
            with self.assertRaisesRegex(automation.StageFailure, "interrupted"):
                beats.build(self.film)
            self.assertFalse((self.film / beats.SHEET).exists())
            sheet = beats.build(self.film)
            self.assertEqual(model.call_count, 4)
            self.assertEqual(sheet["beats"][-2]["subject"], detail["subject"])
            self.assertEqual(sheet["beats"][-1]["subject"], repaired["subject"])
            self.assertEqual(model.call_args.kwargs["row_count"], 1)
            self.assertIn(f"rows in order: B{count:02d}", model.call_args.args[1])
            self.assertEqual(beats.load(self.film), sheet)

    def test_english_direction_schema_stops_after_three_responses(self):
        row = {"id": "S01", "job": "拿起产品"}
        with patch.object(h3_submit, "invoke_vlm", return_value=({"directions": "拿起产品"}, "codex:test")) as model:
            with self.assertRaises(h3_submit.ShotStopped) as stopped:
                h3_submit._ensure_english_directions(self.film, row, "codex")
        self.assertEqual(stopped.exception.categories, ["tool_error"])
        self.assertEqual(model.call_count, 3)

    def test_spoken_duration_failure_precedes_asr_or_decode(self):
        shot = "S01"
        row = {"id": shot, "sec": 4, "beat": {"t0": 0, "t1": 4}, "silent": False, "closeness": "other"}
        digest = file_sha256(self.source)
        with (patch.object(h3_submit, "_validate_task_inputs"),
              patch.object(h3_submit, "shot_row", return_value=row),
              patch.object(h3_submit, "ffprobe_duration", return_value=5.1),
              patch.object(h3_submit, "verify_shot_meaning") as asr,
              patch.object(h3_submit.subprocess, "run") as ffmpeg):
            self.assertEqual(h3_submit._normalize_beat_download(self.film, row, self.source, "task"), {})
            with self.assertRaises(h3_submit.AttemptFailed) as failed:
                h3_submit._check_downloaded_shot(self.film, shot, self.source, {"sha256": digest}, "HOST", "auto")
        self.assertEqual(failed.exception.categories, ["duration"])
        self.assertEqual(file_sha256(self.source), digest)
        asr.assert_not_called()
        ffmpeg.assert_not_called()

    def test_candidate_schema_recheck_is_pending_then_stops_without_pass(self):
        shot = "S01"
        plan_row = {"id": shot}
        candidate = self.film / "candidate.mp4"
        candidate.write_bytes(b"archived take")
        digest = file_sha256(candidate)
        task = {"task_id": "old", "download_sha256": digest, "prompt_sha256": "prompt"}
        write_json(self.film / "candidate.task.json", task)
        item = {"candidate_id": "S01-attempt001", "attempt": 1, "video": candidate.name,
                "video_sha256": digest, "task": "candidate.task.json", "task_id": task["task_id"],
                "prompt_sha256": task["prompt_sha256"]}
        data = {"shots": {shot: {"items": [item]}}}
        with (patch.object(h3_submit, "pipeline_require"),
              patch.object(h3_submit, "load_candidates", return_value=data),
              patch.object(h3_submit, "save_candidates"),
              patch.object(h3_submit, "voice_requirements", return_value=("", shot, None)),
              patch.object(h3_submit, "_check_downloaded_shot",
                           side_effect=h3_submit.ReviewSchemaError("invalid schema")) as review,
              patch.object(h3_submit, "_promote_candidate") as promote):
            first = h3_submit._recheck_shot(self.film, plan_row, "codex")
            second = h3_submit._recheck_shot(self.film, plan_row, "codex")
            third = h3_submit._recheck_shot(self.film, plan_row, "codex")
        self.assertEqual(first["pending"], "invalid schema")
        self.assertEqual(first["tool_errors"], [])
        self.assertEqual(first["failures"], {})
        self.assertEqual(second["schema_stopped"], "invalid schema")
        self.assertEqual(third, second)
        self.assertEqual(review.call_count, 2)
        promote.assert_not_called()
        self.assertEqual(json.loads((self.film / "candidate.task.json").read_text()), task)

    def test_vo_retry_scopes_unnamed_density_and_product_failures(self):
        ids = ["S01", "S02", "S03"]
        rows = [{"id": sid, "beat": {"source_line": line}}
                for sid, line in zip(ids, ("第一段文案", "这是新产品", "感谢观看呀"))]
        previous = {"shots": [{"id": sid, "spoken": line}
                              for sid, line in zip(ids, ("第一段文案", "太短", "感谢观看呀"))]}
        density, _, _ = automation._vo_retry_feedback(
            {"reason": "vo-density: remake/source below limit"}, previous, rows, [], None, script=True)
        self.assertEqual(density["editable_shot_ids"], ["S02"])
        self.assertEqual(density["locked_shot_ids"], ["S01", "S03"])
        product, _, _ = automation._vo_retry_feedback(
            {"blocking_issues": [{"check": "required_product_name", "evidence": "Required name absent",
                                  "fix": "Say the name"}], "review": {}},
            previous, rows, [], None, script=True, rules={"required_product_name": "新产品"})
        self.assertEqual(product["editable_shot_ids"], ["S02"])
        self.assertEqual(product["locked_shot_ids"], ["S01", "S03"])
