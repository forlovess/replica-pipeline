import base64
import io
import json
import struct
import tempfile
import wave
from pathlib import Path
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError

from replica_pipeline import h3_submit, video_qa, voice_lock

original_shot_prompt = h3_submit.shot_prompt


class H3RequestTests(unittest.TestCase):
    def setUp(self):
        urlopen = patch.object(h3_submit.urllib.request, "urlopen")
        sleep = patch.object(h3_submit.time, "sleep")
        self.urlopen = urlopen.start()
        self.sleep = sleep.start()
        self.addCleanup(urlopen.stop)
        self.addCleanup(sleep.stop)

    def test_two_timeouts_then_returns_body(self):
        self.urlopen.side_effect = [TimeoutError(), TimeoutError(), io.BytesIO(b"result")]

        self.assertEqual(h3_submit.req("fake", "/v1/videos"), b"result")
        self.assertEqual(self.urlopen.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])

    def test_transport_retries_exhausted_raises(self):
        # Default budget: 1 attempt + DEFAULT_TRANSPORT_MAX_RETRIES (5) = 6 urlopen calls.
        last_error = TimeoutError("final request")
        self.urlopen.side_effect = [TimeoutError()] * 5 + [last_error]

        with self.assertRaises(TimeoutError) as caught:
            h3_submit.req("fake", "/v1/videos")

        self.assertIs(caught.exception, last_error)
        self.assertEqual(self.urlopen.call_count, 6)
        self.assertEqual(
            self.sleep.call_args_list,
            [call(1.0), call(2.0), call(4.0), call(8.0), call(16.0)],
        )

    def test_http_400_raises_without_retry(self):
        error = HTTPError("http://example.test", 400, "Bad Request", {}, io.BytesIO(b"bad input"))
        self.urlopen.side_effect = error

        with self.assertRaises(HTTPError) as caught:
            h3_submit.req("fake", "/v1/videos")

        self.assertIs(caught.exception, error)
        self.assertEqual(caught.exception.read(), b"bad input")
        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()

    def test_retries_rate_limit_server_error_and_wrapped_connection_error(self):
        self.urlopen.side_effect = [
            HTTPError("http://example.test", 429, "Too Many Requests", {}, io.BytesIO()),
            HTTPError("http://example.test", 503, "Service Unavailable", {}, io.BytesIO()),
            URLError(ConnectionResetError()),
            io.BytesIO(b"result"),
        ]

        self.assertEqual(h3_submit.req("fake", "/v1/videos"), b"result")
        self.assertEqual(self.urlopen.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])

    def test_unrelated_url_error_raises_without_retry(self):
        self.urlopen.side_effect = URLError("unknown URL type")

        with self.assertRaises(URLError):
            h3_submit.req("fake", "/v1/videos")

        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()


class BeatSpeechReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.film = Path(directory).resolve()
        for folder in ("shots", "qa/asr", "qa/voice-lock", "tasks", "first-frames/h3"):
            (self.film / folder).mkdir(parents=True)
        self.video = self.film / "shots/S01.mp4"
        self.video.write_bytes(b"accepted guide")
        self.wav = voice_lock.voice_lock_path(self.film)
        with wave.open(str(self.wav), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(struct.pack("<2h", 6000, -6000) * 4000
                            + struct.pack("<2h", 3000, -3000) * 28000)
        self.bank = {"source_shot": "S01", "source_sha256": video_qa.file_sha256(self.video),
                     "wav": str(self.wav.relative_to(self.film)), "wav_sha256": video_qa.file_sha256(self.wav),
                     "trim_start_sec": 0.04}
        self.write("qa/VOICE-LOCK.json", {"roles": {"HOST": self.bank}})
        self.guide = {"id": "S01", "spoken": "都轻松打开"}
        self.target = {"id": "S02", "spoken": "都好", "sec": 4, "job": "Hold still.", "beat": {"shot_size": "medium"},
                       "generation_mode": {"mode": "beat"}}
        self.write("qa/REBEAT-PLAN.json", {"shots": [self.guide, self.target]})
        self.write("qa/SIZE-LOCK.json", {})
        (self.film / "first-frames/h3/S02-first.jpg").write_bytes(b"first frame")
        self.enterContext(patch.object(h3_submit, "product_refs", return_value=([], [])))
        self.enterContext(patch.object(h3_submit, "shot_prompt", return_value="<Picture 1> <d>都好</d>"))
        self.enterContext(patch.object(h3_submit, "motion_config", side_effect=lambda _: {"h3_size": {"width": 480, "height": 832}}))
        self.enterContext(patch.object(h3_submit.asr_verify, "_transcribe", side_effect=AssertionError("unexpected ASR")))
        self.enterContext(patch.object(h3_submit, "invoke_vlm", side_effect=AssertionError("unexpected VLM")))

    def write(self, path, data):
        (self.film / path).write_text(json.dumps(data, ensure_ascii=False))

    def bind_asr(self, timings, *, stale=False, spoken=None):
        spoken = spoken or self.guide["spoken"]
        asr = "qa/asr/S01.json"
        words = [{"word": word, "start_seconds": start, "end_seconds": end} for word, start, end in timings]
        self.write(asr, {"video_sha256": self.bank["source_sha256"],
                         "passages": [{"text": spoken, "words": words}]})
        digest = video_qa.file_sha256(self.film / asr)
        self.write("tasks/S01.task.json", {"state": "DOWNLOADED", "acceptance": "PASS",
                                          "sha256": self.bank["source_sha256"], "acceptance_asr_sha256": digest})
        self.write("qa/H3-MEANING.json", {"shots": {"S01": {
            "verdict": "PASS", "coverage": 1, "cer": 0, "issues": [], "expected_spoken": spoken, "recognized": spoken,
            "video_sha256": self.bank["source_sha256"], "asr_path": asr, "asr_sha256": digest,
        }}})
        if stale:
            (self.film / asr).write_text((self.film / asr).read_text() + "\n")

    def test_exact_two_second_disjoint_crop_is_sent_and_bound(self):
        self.bind_asr([("都", 0, 0.5), ("轻松", 0.5, 1.5), ("打开", 1.5, 2.5)])
        bank_record = (self.film / "qa/VOICE-LOCK.json").read_bytes()
        payload, meta = h3_submit.build_payload(self.film, "S02", 4)
        self.assertEqual((payload, meta), h3_submit.build_payload(self.film, "S02", 4))
        self.assertEqual(meta["speech_reference"]["sample_range"], [8000, 40000])
        self.assertEqual(meta["speech_reference"]["source_shot"], "S01")
        self.assertEqual(meta["speech_reference"]["source_wav_sha256"], self.bank["wav_sha256"])
        clip = Path(meta["voice_ref"])
        self.assertEqual(meta["voice_sha256"], video_qa.file_sha256(clip))
        with wave.open(str(clip), "rb") as wav:
            self.assertEqual(wav.getnframes(), 32000)
            self.assertEqual(wav.readframes(32000), struct.pack("<2h", 3000, -3000) * 16000)
        self.assertEqual(base64.b64decode(payload["referenceAudiosBase64"][0]), clip.read_bytes())
        self.assertIn("match the timbre only", payload["prompt"])
        self.assertFalse(payload["useReferenceVideoAudio"])
        self.assertEqual(video_qa.file_sha256(self.wav), self.bank["wav_sha256"])
        self.assertEqual((self.film / "qa/VOICE-LOCK.json").read_bytes(), bank_record)

        sent = []

        def submit(film, row, task, video, state, request):
            sent.append((state, request))
            return {**state, "task_id": "fake-submit"}

        with patch.object(h3_submit, "pipeline_require"), patch.object(
            h3_submit, "_submit_and_download", side_effect=submit
        ), patch.object(h3_submit, "_accept_attempt"), patch.object(h3_submit, "archive_current_shot", return_value=None):
            h3_submit._run(self.film, "S02")
        self.assertEqual(len(sent), 1)
        state, request = sent[0]
        self.assertEqual(request, payload)
        self.assertEqual(state["speech_reference"], meta["speech_reference"])
        (self.film / "qa/H3-MEANING.json").unlink()
        self.assertEqual(h3_submit._validate_task_inputs(self.film, "S02", state), {})
        clip.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            h3_submit._validate_task_inputs(self.film, "S02", state)

    def test_unusable_word_timing_keeps_timbre_reference(self):
        cases = [
            ("1.99 seconds", [("都", 0, 0.5), ("轻松打开", 0.5, 2.49)], False, "都轻松打开"),
            ("missing timing", [], False, "都轻松打开"),
            ("incomplete timing", [("轻松打开", 0.5, 2.5)], False, "都轻松打开"),
            ("stale digest", [("都", 0, 0.5), ("轻松打开", 0.5, 2.5)], True, "都轻松打开"),
            ("whole line", [("都好", 0.5, 2.5)], False, "都好"),
            ("overlapping excluded word", [("都", 0, 0.6), ("轻松打开", 0.5, 2.5)], False, "都轻松打开"),
        ]
        for label, timings, stale, spoken in cases:
            with self.subTest(label=label):
                self.guide["spoken"] = spoken
                self.write("qa/REBEAT-PLAN.json", {"shots": [self.guide, self.target]})
                self.bind_asr(timings, stale=stale, spoken=spoken)
                payload, meta = h3_submit.build_payload(self.film, "S02", 4)
                self.assertIn("<Audio 1>", payload["prompt"])
                self.assertIn("Do not repeat any words from the reference audio.", payload["prompt"])
                self.assertEqual(base64.b64decode(payload["referenceAudiosBase64"][0]),
                                 Path(meta["voice_ref"]).read_bytes())
                if label in {"1.99 seconds", "overlapping excluded word"}:
                    end = 39840 if label == "1.99 seconds" else 40000
                    self.assertEqual(meta["speech_reference"]["sample_range"], [0, end])
                else:
                    self.assertEqual(meta["voice_ref"], str(self.wav))
                    self.assertNotIn("speech_reference", meta)
                self.assertTrue(payload["referenceImagesBase64"])
                self.assertFalse(payload["useReferenceVideoAudio"])
                self.assertEqual(h3_submit._validate_task_inputs(
                    self.film, "S02", {**meta, "duration_requested": 4}), {})


    def test_trim_uses_ffmpeg_seek_rounded_to_milliseconds(self):
        self.bank["trim_start_sec"] = 0.1054
        self.write("qa/VOICE-LOCK.json", {"roles": {"HOST": self.bank}})
        self.bind_asr([("都", 0, 0.605), ("轻松", 0.605, 1.605), ("打开", 1.605, 2.605)])
        _, meta = h3_submit.build_payload(self.film, "S02", 4)
        self.assertEqual(meta["speech_reference"]["sample_range"], [8000, 40000])

    def test_submit_without_sample_uses_voice_bank_payload_and_lint(self):
        self.bind_asr([])
        with patch.object(h3_submit, "pipeline_require"), patch.object(
            h3_submit, "_submit_and_download", return_value={"task_id": "bank-fallback"}
        ) as submit, patch.object(h3_submit, "lint_prompt", wraps=h3_submit.lint_prompt) as lint, patch.object(
            h3_submit, "_accept_attempt"
        ), patch.object(h3_submit, "archive_current_shot", return_value=None):
            h3_submit._run(self.film, "S02")
        submit.assert_called_once()
        state, payload = submit.call_args.args[-2:]
        self.assertNotIn("speech_reference", state)
        self.assertEqual(state["beat_input_binding"]["input_mode"], "voice_bank")
        self.assertTrue(lint.call_args.kwargs["expect_audio_tag"])
        self.assertEqual(lint.call_args.args[0], payload["prompt"])
        self.assertEqual(base64.b64decode(payload["referenceAudiosBase64"][0]), self.wav.read_bytes())
        self.assertFalse(payload["useReferenceVideoAudio"])

    def test_saved_null_sample_receipt_still_replays_without_audio(self):
        binding = voice_lock._speech_reference_binding(self.film, "HOST", "S01", self.bank["wav_sha256"])
        prompt, _, voice, saved = h3_submit._generation_inputs(
            self.film, self.target, speech_reference=binding, replay_binding=True)
        self.assertEqual(prompt, "<Picture 1> <d>都好</d>")
        self.assertIsNone(voice)
        self.assertEqual(saved["beat_input_binding"]["input_mode"], "no_sample")
        self.assertEqual(saved["speech_reference"], binding)
        self.assertEqual(h3_submit._validate_task_inputs(self.film, "S02", {**saved, "duration_requested": 4}), {})

    def test_accepted_legacy_beats_keep_task_and_asr_receipts(self):
        self.bind_asr([("都", 0, 0.5), ("轻松", 0.5, 1.5), ("打开", 1.5, 2.5)])
        video = self.film / "shots/S02.mp4"
        video.write_bytes(b"accepted legacy take")
        digest = video_qa.file_sha256(video)
        with (patch.object(h3_submit, "shot_prompt", original_shot_prompt),
              patch.object(h3_submit, "pipeline_require"),
              patch.object(h3_submit, "_plan_rows", return_value=[self.target]),
              patch.object(h3_submit, "validate_visual_lock_data", return_value=[]),
              patch.object(h3_submit, "crop_speech_reference") as select,
              patch.object(h3_submit, "req") as request):
            for version in (8, 9, 15, 16, h3_submit.BEAT_OPENING_HOLD_VERSION,
                            h3_submit.BEAT_SYLLABLE_NOVOICE_VERSION):
                with self.subTest(version=version):
                    no_voice = version == h3_submit.BEAT_SYLLABLE_NOVOICE_VERSION
                    self.target.update(spoken="从" if no_voice else "都好", sec=0.8 if no_voice else 4)
                    self.write("qa/REBEAT-PLAN.json", {"shots": [self.guide, self.target]})
                    self.write("qa/asr/S02.json", {"text": self.target["spoken"], "video_sha256": digest})
                    meaning = h3_submit.verify_shot_meaning(self.film, "S02")
                    self.assertEqual(meaning["verdict"], "PASS")
                    _, _, voice, meta = h3_submit._generation_inputs(self.film, self.target, beat_version=version)
                    self.assertEqual(voice, None if no_voice else self.wav)
                    self.assertNotIn("beat_input_binding", meta)
                    self.write("tasks/S02.task.json", {
                        **meta, "task_id": f"legacy-{version}", "state": "DOWNLOADED", "acceptance": "PASS",
                        "technical_decode": "PASS", "sha256": digest, "download_sha256": digest,
                        "acceptance_asr_sha256": meaning["asr_sha256"], "duration_requested": self.target["sec"],
                    })
                    paths = [self.film / name for name in ("tasks/S02.task.json", "qa/asr/S02.json",
                                                           "qa/H3-MEANING.json")]
                    saved = [path.read_bytes() for path in paths]
                    result = h3_submit.generate(self.film, shots=["S02"])
                    self.assertTrue(result["complete"], result)
                    self.assertEqual(result["skipped"], ["S02"])
                    self.assertEqual([path.read_bytes() for path in paths], saved)
            select.assert_not_called()
            request.assert_not_called()
            task = h3_submit.read_strict_json(paths[0])
            self.write("tasks/S02.task.json", {**task, "download_sha256": "0" * 64})
            self.assertIn("downloaded video changed", " ".join(h3_submit.accepted_shot_errors(self.film, self.target)))

    def test_pending_bound_crop_ignores_new_word_times_and_rejects_tampering(self):
        self.bind_asr([("都", 0, 0.5), ("轻松", 0.5, 1.5), ("打开", 1.5, 2.5)])
        _, meta = h3_submit.build_payload(self.film, "S02", 4)
        self.assertEqual(meta["beat_input_binding"]["input_mode"], "crop")
        state = {**meta, "state": "SUBMITTED", "task_id": "bound-crop", "duration_requested": 4}
        self.bind_asr([("都", 0, 1), ("轻松打开", 1, 2.5)])
        self.write("tasks/S02.task.json", state)
        with (patch.object(h3_submit, "pipeline_require"),
              patch.object(h3_submit, "api_key", return_value="fake"),
              patch.object(h3_submit, "req", side_effect=KeyboardInterrupt) as request,
              patch.object(h3_submit, "crop_speech_reference") as select):
            with self.assertRaises(KeyboardInterrupt):
                h3_submit._run(self.film, "S02")
            request.assert_called_once_with(
                "fake", "/v1/videos/bound-crop", timeout=40, base=h3_submit.BASE)
            request.reset_mock()
            for update in (
                {"beat_input_binding": None},
                {"beat_input_binding": {**meta["beat_input_binding"], "input_mode": "no_sample"}},
                {"speech_reference": {**meta["speech_reference"], "sample_range": None}},
                {"voice_sha256": "0" * 64},
            ):
                with self.subTest(update=update):
                    self.write("tasks/S02.task.json", {**state, **update})
                    with self.assertRaisesRegex(ValueError, "binding|generation inputs changed"):
                        h3_submit._run(self.film, "S02")
            select.assert_not_called()
            request.assert_not_called()

    def test_pending_unmarked_request_polls_original_attempt(self):
        _, _, _, old = h3_submit._generation_inputs(self.film, self.target)
        state = {**old, "state": "SUBMITTED", "seed": 2083, "task_id": "old-task",
                 "generation": {"base_seed": 83, "attempt": 2}, "duration_requested": 4}
        self.write("tasks/S02.task.json", state)
        with patch.object(h3_submit, "pipeline_require"), patch.object(
            h3_submit, "_submission_inputs", side_effect=AssertionError("unexpected request preparation")
        ), patch.object(h3_submit, "accepted_shot_errors", return_value=["pending"]), patch.object(
            h3_submit, "_submit_and_download", return_value=state
        ) as resume, patch.object(h3_submit, "_accept_attempt"), patch.object(
            h3_submit, "archive_current_shot", return_value=None
        ):
            h3_submit.generate(self.film, shots=["S02"])
        resume.assert_called_once()
        self.assertEqual(resume.call_args.args[-2:], (state, None))

    def prepare_speech_failures(self, shot, spoken, heard, *, closeness="other", sec=4):
        frame = self.film / "first-frames/h3/S02-first.jpg"
        frame.rename(frame.with_name(f"{shot}-first.jpg"))
        self.target.update(id=shot, spoken=spoken, closeness=closeness, sec=sec)
        self.write("qa/REBEAT-PLAN.json", {"shots": [self.guide, self.target]})
        self.bind_asr([("都", 0, 0.5), ("轻松", 0.5, 1.5), ("打开", 1.5, 2.5)])
        prompt = patch.object(h3_submit, "shot_prompt", side_effect=lambda *args, **kwargs:
                             " ".join(["<Picture 1>", *h3_submit._beat_dialogue_directions(self.target, version=kwargs["beat_version"]),
                                       f"<d>{spoken}</d> version {kwargs['beat_version']}"]))
        self.enterContext(prompt)
        for name, result in (
            ("pipeline_require", None),
            ("api_key", "fake"), ("ffprobe_duration", sec), ("has_audio_stream", True),
            # Healthy glitch scan: empty {} would trip "missing audio … glitches" (no segments).
            ("scan_audio_glitches", {
                "segments": [{"start": 0.0, "end": float(sec)}],
                "long_pauses": [], "mid_speech_glitches": [], "leading_glitch": None,
                "duration": float(sec),
            }),
            ("_normalize_beat_download", {}),
            ("review_shot", {
                "status": "PASS", "blocking_issues": [], "minor_issues": [],
                "unknown_checks": [], "policy_version": "test", "policy_sha256": "test",
                "review_id": "a" * 32, "provider": "codex:test",
                "contact_sheet": "qa/contact/S00.jpg",
            }),
        ):
            self.enterContext(patch.object(h3_submit, name, return_value=result))
        def _accepted_errors(film, row):
            # Generate pre-check: non-guide shots without PASS still need work.
            # Post-accept ledger gate: once acceptance is PASS, report no errors.
            task = film / "tasks" / f"{row['id']}.task.json"
            if task.is_file():
                try:
                    data = h3_submit.read_strict_json(task)
                except (OSError, ValueError, TypeError, KeyError):
                    data = {}
                if data.get("acceptance") == "PASS":
                    return []
            return [] if row["id"] == "S01" else ["needs acceptance"]

        self.enterContext(patch.object(h3_submit, "accepted_shot_errors", side_effect=_accepted_errors))
        # PASS reviews still call record_shot_review → contact-sheet copy; stub that IO.
        self.enterContext(patch.object(h3_submit, "record_shot_review"))
        self.enterContext(patch.object(h3_submit.subprocess, "run"))
        sent = []

        def request(_key, path, method="GET", body=None, **kwargs):
            if method == "POST":
                if len(sent) == len(heard):
                    raise AssertionError("unexpected H3 request")
                sent.append(body)
                return json.dumps({"taskId": f"take-{len(sent)}"}).encode()
            if path.endswith("/file"):
                return path.encode()
            return b'{"status":"SUCCEEDED"}'

        def transcribe(_film, _shot, video, asr, _language):
            asr.write_text(json.dumps({"text": heard[len(sent) - 1], "video_sha256": video_qa.file_sha256(video)}))

        self.enterContext(patch.object(h3_submit, "req", side_effect=request))
        self.enterContext(patch.object(h3_submit.asr_verify, "_transcribe", side_effect=transcribe))
        return sent

    def test_review_schema_retry_reuses_the_download_and_generation_slot(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["看看包面"])
        task_path = self.film / "tasks/S22.task.json"
        visual = h3_submit.review_shot.return_value
        for second_valid in (True, False):
            with self.subTest(second_valid=second_valid):
                # Use a clean task and video for this scenario.
                (self.film / "shots/S22.mp4").unlink(missing_ok=True)
                task_path.unlink(missing_ok=True)
                sent.clear()
                with (patch.object(h3_submit, "archive_current_shot", return_value=None),
                      patch.object(h3_submit, "scan_audio_glitches", return_value={"segments": [True]}),
                      patch.object(h3_submit, "review_shot", side_effect=[
                          h3_submit.ReviewSchemaError("invalid response"),
                          visual if second_valid else h3_submit.ReviewSchemaError("still invalid"),
                      ]) as review):
                    first = h3_submit.generate(self.film, shots=["S22"])
                    self.assertTrue(first["pending"])
                    first_task = h3_submit.read_strict_json(task_path)
                    self.assertNotEqual(first_task.get("acceptance"), "PASS")
                    second = h3_submit.generate(self.film, shots=["S22"])
                self.assertEqual(len(sent), 1)
                self.assertEqual(review.call_count, 2)
                second_task = h3_submit.read_strict_json(task_path)
                for key in ("task_id", "download_sha256", "generation", "prompt_sha256"):
                    self.assertEqual(second_task[key], first_task[key])
                self.assertEqual(second_task["acceptance"], "PASS" if second_valid else "FAIL")
                if not second_valid:
                    self.assertEqual(second["attempts"][0]["failure_categories"], ["tool_error"])

    def test_poll_wall_clock_times_out_without_reposting(self):
        self.prepare_speech_failures("S22", "看看包面", ["看看包面"])
        self.enterContext(patch.object(h3_submit, "accepted_shot_errors",
                                       side_effect=lambda _film, row: [] if row["id"] == "S01" else ["pending"]))
        task_path = self.film / "tasks/S22.task.json"
        timeout = h3_submit.poll_timeout_sec()
        real_elapsed = h3_submit.poll_elapsed_sec
        started = []

        def wall_clock(*checks):
            # Endpoint pools also read time.time(), so pin only the poll wall-clock checks.
            pending = list(checks)

            def elapsed(started_epoch, now=None):
                started.append(started_epoch)
                return real_elapsed(started_epoch, pending.pop(0) if len(pending) > 1 else pending[0])
            return elapsed

        with (patch.object(h3_submit, "req", side_effect=[b'{"taskId":"pending-1"}', b'{"status":"RUNNING"}']) as req,
              patch.object(h3_submit.time, "time", return_value=1_000.0),
              patch.object(h3_submit, "poll_elapsed_sec", side_effect=wall_clock(1_000.0, 1_000.0 + timeout + 1)),
              patch.object(h3_submit.time, "sleep")):
            result = h3_submit.generate(self.film, shots=["S22"])
        self.assertFalse(result["ok"])
        self.assertTrue(result["shot_stopped"])
        self.assertEqual(result["attempts"][0]["failure_categories"], ["infra_poll_timeout"])
        self.assertEqual([entry.args[1] for entry in req.call_args_list], ["/v1/videos", "/v1/videos/pending-1"])
        self.assertEqual(set(started), {1_000.0})
        saved = h3_submit.read_strict_json(task_path)
        self.assertEqual(saved["task_id"], "pending-1")
        self.assertEqual(saved["failure_categories"], ["infra_poll_timeout"])
        self.assertNotEqual(saved.get("acceptance"), "PASS")

        saved.update(state="SUBMITTED", poll_started_epoch=1_000.0)
        saved.pop("failure_categories", None)
        saved.pop("error", None)
        h3_submit.write_json(task_path, saved)
        started.clear()

        def poll_only(_key, path, method="GET", body=None, **_kwargs):
            if method != "GET":
                raise AssertionError("resume must not repost")
            return b'{"status":"RUNNING"}'

        # Inflight reclaim may probe the same task before the poll loop resumes its clock.
        with (patch.object(h3_submit, "req", side_effect=poll_only) as resume_req,
              patch.object(h3_submit.time, "time", return_value=9_000_000.0),
              patch.object(h3_submit, "poll_elapsed_sec",
                           side_effect=wall_clock(1_000.0 + timeout - 1, 1_000.0 + timeout + 5)),
              patch.object(h3_submit.time, "sleep")):
            resumed = h3_submit.generate(self.film, shots=["S22"])
        paths = [entry.args[1] for entry in resume_req.call_args_list]
        self.assertTrue(paths)
        self.assertEqual(set(paths), {"/v1/videos/pending-1"})
        self.assertEqual(set(started), {1_000.0})
        self.assertEqual(len(started), 2)
        self.assertEqual(resumed["attempts"][0]["failure_categories"], ["infra_poll_timeout"])
        self.assertEqual(h3_submit.read_strict_json(task_path)["task_id"], "pending-1")

    def test_mixed_failure_keeps_visual_finding_and_speech_retry(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面", "都看看包面"])
        # Hard identity (not soft beat_action) so the visual finding is appended literally
        # instead of being rewritten by ACTION_DEGRADE.
        visual = {**h3_submit.review_shot.return_value, "status": "FAIL",
                  "issues": ["The pocket never opens."], "failure_categories": ["identity"]}
        with patch.object(h3_submit, "review_shot", return_value=visual):
            result = h3_submit.generate(self.film, shots=["S22"])
        self.assertEqual(len(sent), 2)
        self.assertIn("The pocket never opens.", sent[1]["prompt"])
        self.assertIn("only ambient sound", sent[1]["prompt"])
        items = h3_submit.load_candidates(self.film)["shots"]["S22"]["items"]
        for item in items:
            self.assertEqual(set(item["failure_categories"]), {"asr_meaning", "identity"})
            self.assertFalse(h3_submit._visual_only_failure(item))
            self.assertIn("The pocket never opens.", item["issues"][0])
        self.assertFalse(result["ok"])

    def test_illegal_latest_correction_is_removed_before_submission(self):
        self.bind_asr([])
        version, base, meta = h3_submit._submission_inputs(self.film, self.target, [], "codex")
        corrected, changed = h3_submit._with_corrections(base, meta, ["illegal correction"])
        with (patch.object(h3_submit, "pipeline_require"),
              patch.object(h3_submit, "lint_prompt", side_effect=lambda prompt, **_kwargs:
                           {"ok": "illegal correction" not in prompt, "errors": ["illegal"], "warnings": []}),
              patch.object(h3_submit, "_submit_and_download", return_value={"task_id": "accepted"}) as submit,
              patch.object(h3_submit, "_accept_attempt"),
              patch.object(h3_submit, "archive_current_shot", return_value=None)):
            h3_submit._run(self.film, "S02", submission=(version, corrected, changed))
        submit.assert_called_once()
        state, payload = submit.call_args.args[-2:]
        self.assertEqual(payload["prompt"], base)
        self.assertEqual(state["prompt_sha256"], meta["prompt_sha256"])
        self.assertNotIn("retry_corrections", state)

    def test_illegal_base_prompt_stops_before_submission(self):
        with (patch.object(h3_submit, "pipeline_require"),
              patch.object(h3_submit, "lint_prompt",
                           return_value={"ok": False, "errors": ["illegal"], "warnings": []}),
              patch.object(h3_submit, "_submit_and_download") as submit):
            result = h3_submit.generate(self.film, shots=["S02"])
        submit.assert_not_called()
        self.assertEqual(result["attempts"][0]["failure_categories"], ["prompt_lint"])

    def test_s06_low_coverage_uses_single_syllable_then_no_voice(self):
        sent = self.prepare_speech_failures("S06", "从", ["", "", ""], sec=0.8)
        result = h3_submit.generate(self.film, shots=["S06"])
        self.assertFalse(result["ok"])
        self.assertIn("low ordered speech coverage", result["attempts"][-1]["issues"][0])
        self.assertEqual(len(sent), 3)
        self.assertIn("single tagged syllable", sent[1]["prompt"])
        self.assertEqual(h3_submit.re.findall(r"<d>(.*?)</d>", sent[1]["prompt"]), ["从"])
        self.assertTrue(sent[1]["referenceAudiosBase64"])
        self.assertNotIn("referenceAudiosBase64", sent[2])
        resumed = h3_submit.generate(self.film, shots=["S06"], base_seed=4321)
        self.assertEqual(resumed["attempts"], result["attempts"])
        self.assertEqual(len(sent), 3)

    def test_long_spare_time_stops_after_different_added_word(self):
        spoken = "看看包面"
        # Novel single-char edge pads are echo-forgiven; dialogue particles 都/就 still FAIL.
        sent = self.prepare_speech_failures("S22", spoken, ["都看看包面", "就看看包面"])
        with patch.object(h3_submit, "estimate_zh_speech", return_value={"estimated_sec": 2}) as estimate:
            result = h3_submit.generate(self.film, shots=["S22"])
            resumed = h3_submit.generate(self.film, shots=["S22"], base_seed=4321)
        estimate.assert_called_with(spoken, pace="normal")
        self.assertFalse(result["ok"])
        self.assertFalse(result.get("repeated_speech"))
        self.assertEqual(resumed["attempts"], result["attempts"])
        self.assertIn("added spoken words: 就", result["attempts"][-1]["issues"][0])
        self.assertEqual(len(sent), 2)
        self.assertIn("only ambient sound", sent[1]["prompt"])
        self.assertEqual(h3_submit.re.findall(r"<d>(.*?)</d>", sent[1]["prompt"]), [spoken])
        self.assertEqual(sent[1]["durationSeconds"], 4)
        _, last = h3_submit.load_candidates(self.film)["shots"]["S22"]["items"]
        self.assertEqual(last["beat_input_binding"]["prompt_version"], h3_submit.BEAT_STOP_SPEAKING_VERSION)

    def test_short_spare_time_keeps_base_prompt_after_added_word(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面"] * 2, sec=2.5)
        with patch.object(h3_submit, "estimate_zh_speech", return_value={"estimated_sec": 2}):
            result = h3_submit.generate(self.film, shots=["S22"])
        self.assertTrue(result["repeated_speech"])
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0]["prompt"], sent[1]["prompt"])

    def test_pure_action_failure_keeps_base_prompt(self):
        self.prepare_speech_failures("S22", "看看包面", ["看看包面"])
        item = {"task_id": "visual", "issues": ["VLM video review failed: incomplete movement"],
                "failure_categories": ["beat_action"]}
        with patch.object(h3_submit, "estimate_zh_speech") as estimate:
            version, _, _ = h3_submit._submission_inputs(self.film, self.target, [item], "auto")
        estimate.assert_not_called()
        self.assertEqual(version, h3_submit.BEAT_PROMPT_VERSION)

    def test_own_whole_shot_i2v_failure_consumes_slot_across_seeds(self):
        spoken = "你看这个背包的样子特别好看"
        # Non-near 样→黑 (样→箱 is acoustic-near and would soft-pass).
        heard = "你看这个背包的黑子特别好看"
        sent = self.prepare_speech_failures("S36", spoken, [heard] * 3, closeness="own")
        result = h3_submit.generate(self.film, shots=["S36"])
        self.assertFalse(result["ok"])
        self.assertEqual(len(sent), 3)
        self.assertEqual(set(sent[-1]), {"mode", "prompt", "width", "height", "durationSeconds",
                                         "seed", "firstFrameBase64"})
        self.assertEqual(sent[-1]["mode"], "i2v")
        self.assertEqual(sent[-1]["durationSeconds"], 4)
        self.assertEqual(h3_submit.re.findall(r"<d>(.*?)</d>", sent[-1]["prompt"]), [spoken])
        self.assertIn("Hold still.", sent[-1]["prompt"])
        self.assertNotIn("<Audio", sent[-1]["prompt"])
        self.assertEqual(result["attempts"][-1]["failure_categories"], ["asr_meaning"])
        meaning = h3_submit.read_strict_json(self.film / "qa/H3-MEANING.json")["shots"]["S36"]
        self.assertAlmostEqual(meaning["coverage"], 12 / 13, places=3)
        self.assertAlmostEqual(meaning["cer"], 1 / 13, places=3)
        resumed = h3_submit.generate(self.film, shots=["S36"], base_seed=4321)
        self.assertEqual(resumed["attempts"], result["attempts"])
        self.assertEqual(len(sent), 3)

    def test_polling_interruption_resumes_whole_shot_i2v(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面"] * 3, closeness="own")
        request = h3_submit.req.side_effect

        def interrupted(key, path, *args, **kwargs):
            if path == "/v1/videos/take-3":
                raise KeyboardInterrupt
            return request(key, path, *args, **kwargs)

        with patch.object(h3_submit, "req", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                h3_submit.generate(self.film, shots=["S22"])
        task = h3_submit.read_strict_json(self.film / "tasks/S22.task.json")
        self.assertEqual(task["state"], "SUBMITTED")
        self.assertEqual(task["beat_input_binding"]["input_mode"], "whole_shot_i2v")
        self.assertEqual(task["speech_i2v"]["triggers"], ["take-1", "take-2"])
        with patch.object(h3_submit, "req", side_effect=request) as resumed:
            result = h3_submit.generate(self.film, shots=["S22"], base_seed=4321)
        paths = [entry.args[1] for entry in resumed.call_args_list]
        self.assertGreaterEqual(len(paths), 2)
        self.assertEqual(paths[0], "/v1/videos/take-3")
        self.assertEqual(paths[-1], "/v1/videos/take-3/file")
        self.assertTrue(all(path.startswith("/v1/videos/take-3") for path in paths))
        self.assertTrue(result["speech_i2v"])
        self.assertEqual(len(sent), 3)

    def test_uncertain_whole_shot_i2v_submission_never_reposts(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面"] * 3, closeness="own")
        request = h3_submit.req.side_effect
        saved = []

        def uncertain(key, path, method="GET", body=None, **kwargs):
            if method == "POST" and body["mode"] == "i2v":
                saved.append(h3_submit.read_strict_json(self.film / "tasks/S22.task.json"))
                raise TimeoutError("POST response lost")
            return request(key, path, method, body, **kwargs)

        with patch.object(h3_submit, "req", side_effect=uncertain):
            lost = h3_submit.generate(self.film, shots=["S22"])
        self.assertFalse(lost["ok"])
        self.assertTrue(lost["shot_stopped"])
        self.assertEqual(lost["attempts"][0]["failure_categories"], ["submit_missing_task_id"])
        self.assertEqual(len(sent), 2)
        self.assertEqual(saved[0]["state"], "SUBMITTING")
        self.assertEqual(saved[0]["speech_i2v"]["slot"], {"shot": "S22", "line": "看看包面"})
        uncertain_task = h3_submit.read_strict_json(self.film / "tasks/S22.task.json")
        self.assertEqual(uncertain_task["state"], "UNCERTAIN_SUBMIT")
        self.assertTrue(uncertain_task["task_lookup_attempted"])
        self.assertFalse(uncertain_task.get("task_id"))
        with patch.object(h3_submit, "req") as resumed:
            again = h3_submit.generate(self.film, shots=["S22"], base_seed=4321)
        self.assertEqual(again["attempts"][0]["failure_categories"], ["submit_missing_task_id"])
        resumed.assert_not_called()

    def test_s22_stops_after_two_audio_requests_and_manual_report_resolves_candidates(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面", "都看看包面"])
        for reroll in (False, True):
            with self.assertRaisesRegex(h3_submit.AttemptFailed, "added spoken words: 都"):
                h3_submit.run(self.film, "S22", reroll=reroll)
        self.assertEqual(len(sent), 2)
        self.assertTrue(all(request["referenceAudiosBase64"] for request in sent))
        self.assertIn("only ambient sound", sent[1]["prompt"])
        report = h3_submit.read_strict_json(self.film / h3_submit.FAILURES_NAME)
        attempts = report["shots"]["S22"]
        self.assertEqual([attempt["task_id"] for attempt in attempts], ["take-1", "take-2"])
        self.assertEqual(report["repeated_speech_shot"], "S22")
        for attempt in attempts:
            video = self.film / attempt["candidate"]
            failure = attempt["speech_failure"]
            self.assertEqual(failure["video_sha256"], video_qa.file_sha256(video))
            audio = self.film / h3_submit.read_strict_json(video.with_name("S22.task.json"))["voice_ref"]
            self.assertEqual(failure["reference_audio_sha256"], video_qa.file_sha256(audio))
        with self.assertRaises(h3_submit.RepeatedSpeechFailure):
            h3_submit.run(self.film, "S22", reroll=True)
        self.assertEqual(len(sent), 2)

    def test_s23_different_misreads_count_across_prompt_versions(self):
        # Non-near onset swaps (正→蓝/黑). 正→封 is acoustic-near and soft-passes now.
        sent = self.prepare_speech_failures("S23", "正在看这个背包", ["蓝在看这个背包", "黑在看这个背包"])

        def next_version(_row, items, _digest, *, version, **_kwargs):
            return 9 if items else version

        with patch.object(h3_submit, "_beat_retry_version", side_effect=next_version):
            result = h3_submit.generate(self.film, shots=["S23"])
        self.assertTrue(result["repeated_speech"])
        self.assertEqual(len(sent), 2)
        self.assertNotEqual(sent[0]["prompt"], sent[1]["prompt"])
        self.assertEqual(sent[0]["referenceAudiosBase64"], sent[1]["referenceAudiosBase64"])
        failures = [attempt["speech_failure"]["errors"][0] for attempt in result["attempts"]]
        self.assertEqual([error["fragment"] for error in failures], ["正", "正"])
        self.assertEqual([error["evidence"] for error in failures], ["changed words: 正 → 蓝", "changed words: 正 → 黑"])

    def test_s35_needs_two_distinct_matching_archived_failures(self):
        sent = self.prepare_speech_failures("S35", "拿出里面的东西给你看", ["拿出里面的通信给你看"] * 2)
        result = h3_submit.generate(self.film, shots=["S35"])
        self.assertTrue(result["repeated_speech"])
        self.assertEqual(len(sent), 2)
        first, second = result["attempts"]
        first_error = first["speech_failure"]["errors"][0]
        self.assertEqual(first_error["fragment"], "东西")
        items = h3_submit.load_candidates(self.film)["shots"]["S35"]["items"]
        ref = first["speech_failure"]["reference_audio_sha256"]
        for row, takes, reference in (
            (self.target, [items[0], items[0]], ref),
            (self.target, items, "different reference"),
            ({**self.target, "id": "S36"}, items, ref),
            ({**self.target, "spoken": "我把东西拿出来"}, items, ref),
            (self.target, [{**item, "speech_failure": None} for item in items], ref),
            (self.target, [items[0], {**items[1], "failure_categories": ["beat_intent"]}], ref),
            (self.target, [items[0], {**items[1], "failure_categories": ["tool_error"]}], ref),
        ):
            with self.subTest(row=row, reference=reference, takes=[take["task_id"] for take in takes]):
                self.assertFalse(h3_submit._repeated_speech_attempts(self.film, row, takes, reference))
        for update in ({"video_sha256": first["speech_failure"]["video_sha256"]},
                       {"errors": [{**first_error, "fragment": "给你"}]},
                       {"errors": [{**first_error, "position": first_error["position"] + 1}]}):
            self.assertFalse(h3_submit._repeated_speech_pair(
                [first, {**second, "speech_failure": {**second["speech_failure"], **update}}]))

    def test_old_inflight_failures_archive_without_speech_retry_evidence(self):
        sent = self.prepare_speech_failures("S22", "看看包面", [])
        _, _, _, meta = h3_submit._generation_inputs(self.film, self.target)

        def transcribe(_film, _shot, video, asr, _language):
            asr.write_text(json.dumps({"text": "都看看包面", "video_sha256": video_qa.file_sha256(video)}))

        with (patch.object(h3_submit.asr_verify, "_transcribe", side_effect=transcribe),
              patch.object(h3_submit, "crop_speech_reference", wraps=voice_lock.crop_speech_reference) as select):
            for attempt in range(2):
                self.write("tasks/S22.task.json", {
                    **meta, "state": "SUBMITTED", "task_id": f"legacy-{attempt}", "duration_requested": 4,
                    "seed": 83 + 1000 * attempt, "generation": {"base_seed": 83, "attempt": attempt},
                    "track_speech_failure": True,
                })
                with self.assertRaises(h3_submit.AttemptFailed) as failed:
                    h3_submit._run(self.film, "S22")
                item = h3_submit.archive_current_shot(self.film, "S22", issues=[str(failed.exception)],
                                                      clear_active=True)
                self.assertNotIn("speech_failure", item)
                self.assertNotIn("beat_input_binding", h3_submit.read_strict_json(self.film / item["task"]))
            with patch.object(h3_submit, "accepted_shot_errors", return_value=[]):
                result = h3_submit._recheck_shot(self.film, self.target, "auto")
            self.assertEqual(len(result["failures"]), 2)
            select.assert_not_called()
        items = h3_submit.load_candidates(self.film)["shots"]["S22"]["items"]
        self.assertTrue(all("speech_failure" not in item for item in items))
        version, _, _ = h3_submit._submission_inputs(self.film, self.target, items, "auto")
        self.assertEqual(version, h3_submit.BEAT_RETRY_VERSION)
        self.assertEqual(sent, [])

    def test_bound_candidate_with_changed_inputs_stays_unusable(self):
        sent = self.prepare_speech_failures("S22", "看看包面", ["都看看包面"] * 2, sec=2.5)
        result = h3_submit.generate(self.film, shots=["S22"])
        self.assertTrue(result["repeated_speech"])
        item = h3_submit.load_candidates(self.film)["shots"]["S22"]["items"][0]
        task_path = self.film / item["task"]
        frame = self.film / "first-frames/h3/S22-first.jpg"
        video = self.film / item["video"]
        plan = self.film / "qa/REBEAT-PLAN.json"
        task = h3_submit.read_strict_json(task_path)
        changed = (
            (frame, b"new opening"),
            (video, b"other take"),
            (plan, json.dumps({"shots": [self.guide, {**self.target, "spoken": "看看拉链"}]}).encode()),
            (task_path, json.dumps({**task, "beat_input_binding": {**task["beat_input_binding"],
                                                                  "sha256": "0" * 64}}).encode()),
        )
        with (patch.object(h3_submit, "accepted_shot_errors", return_value=[]),
              patch.object(h3_submit, "review_shot") as review,
              patch.object(h3_submit, "crop_speech_reference") as select):
            for path, content in changed:
                with self.subTest(path=path.name):
                    original = path.read_bytes()
                    path.write_bytes(content)
                    try:
                        result = h3_submit._recheck_shot(self.film, self.target, "auto",
                                                         only_candidate=item["candidate_id"])
                        self.assertIsNone(result["candidate_id"])
                        self.assertIn(item["candidate_id"], result["failures"])
                    finally:
                        path.write_bytes(original)
            review.assert_not_called()
            select.assert_not_called()
        self.assertEqual(len(sent), 2)

    def test_rechecking_unmarked_candidates_does_not_backfill_speech_failures(self):
        self.prepare_speech_failures("S22", "看看包面", ["都看看包面", "都看看包面"])
        with patch.object(h3_submit, "_short_speech_retry", return_value=None):
            result = h3_submit.generate(self.film, shots=["S22"])
        self.assertTrue(result["repeated_speech"])
        data = h3_submit.load_candidates(self.film)
        items = data["shots"]["S22"]["items"]
        for item in items:
            item.pop("speech_failure")
            task_path = self.film / item["task"]
            task = h3_submit.read_strict_json(task_path)
            task.pop("speech_failure")
            self.write(item["task"], task)
        h3_submit.save_candidates(self.film, data)
        with patch.object(h3_submit, "accepted_shot_errors", return_value=[]):
            result = h3_submit._recheck_shot(self.film, self.target, "auto")
        self.assertEqual(len(result["failures"]), 2)
        for item in h3_submit.load_candidates(self.film)["shots"]["S22"]["items"]:
            self.assertNotIn("speech_failure", item)
        version, _, _ = h3_submit._submission_inputs(self.film, self.target, items, "auto")
        self.assertEqual(version, h3_submit.BEAT_RETRY_VERSION)

    def test_s36_single_misread_is_still_blocked_without_stopping_ladder(self):
        spoken = "你看这个背包的样子特别好看"
        heard = "你看这个背包的黑子特别好看"
        sent = self.prepare_speech_failures("S36", spoken, [heard])
        with self.assertRaisesRegex(h3_submit.AttemptFailed, "changed words: 样 → 黑"):
            h3_submit.run(self.film, "S36")
        self.assertEqual(len(sent), 1)
        meaning = h3_submit.read_strict_json(self.film / "qa/H3-MEANING.json")["shots"]["S36"]
        self.assertEqual(meaning["verdict"], "FAIL")
        self.assertAlmostEqual(meaning["coverage"], 0.923, places=3)
        self.assertAlmostEqual(meaning["cer"], 0.077, places=3)
        self.assertFalse((self.film / h3_submit.FAILURES_NAME).exists())

    def test_repeated_fragment_positions_require_an_unambiguous_alignment(self):
        for heard, positions in (("粉好正在看", [0]), ("正好粉在看", [2])):
            errors = []
            h3_submit.asr_verify.compare_meaning("正好正在看", heard, strict_additions=True, speech_errors=errors)
            self.assertEqual([error["position"] for error in errors], positions)
        errors = []
        # Non-near substitution (正→蓝): alignment stays ambiguous across repeated 正, so
        # verdict fails without a pinned speech_errors position (unlike same-onset 正→封).
        result = h3_submit.asr_verify.compare_meaning("正正打开", "蓝正打开", strict_additions=True, speech_errors=errors)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertFalse(errors)
