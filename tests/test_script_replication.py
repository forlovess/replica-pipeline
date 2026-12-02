import unittest

from replica_pipeline import beats


class ScriptReplicationTests(unittest.TestCase):
    def test_closeness_and_tolerance(self):
        self.assertEqual(beats.check_closeness(None), "other")
        with self.assertRaises(ValueError):
            beats.check_closeness("frame")
        beat = {"t0": 1, "t1": 6}
        self.assertTrue(beats.duration_matches(beat, "other", 5.8))
        self.assertFalse(beats.duration_matches(beat, "own", 5.8))
        self.assertTrue(beats.duration_matches(beat, "own", 5.5))

    def test_original_voice_is_retained_when_possible(self):
        mapping = [{"status": "kept", "source_clause": "你看这个包", "remake_clause": "看看这个包"}]
        self.assertTrue(beats.preserved_voice_issues("S01", mapping, "own"))
        self.assertFalse(beats.preserved_voice_issues("S01", mapping, "other"))
        mapping[0]["status"] = "substituted"
        self.assertFalse(beats.preserved_voice_issues("S01", mapping, "own"))

    def test_cards_are_not_rendered_and_short_beats_are_kept(self):
        primary = {"id": "B01", "kind": "content", "t0": 0, "t1": 1.6}
        sheet = {"closeness": "other", "beats": [
            primary, {"id": "B02", "kind": "title_card", "t0": 1.6, "t1": 2},
        ]}
        self.assertEqual([row["beat"] for row in beats.plan_base(sheet)["shots"]], [primary])

    def test_beat_at_h3_duration_limit_stays_one_shot(self):
        beat = {"id": "B01", "kind": "content", "t0": 37.403737, "t1": 52.403737, "source_line": "先看背带"}
        shots = beats.plan_base({"beats": [beat]})["shots"]
        self.assertEqual(shots, [{"id": "S01", "t0": beat["t0"], "t1": beat["t1"], "sec": 15.0,
                                  "beat": beat, "closeness": "other"}])

    def test_existing_beat_sheet_splits_overlong_content_with_timed_vo(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import pipeline, vlm_review

        start, end, next_end = 37.403737, 53.219737, 55
        words = [{"word": word, "start": left, "end": right} for word, left, right in [
            ("先看", 38, 39), ("背带", 45.0, 45.5), ("还能", 45.2, 45.6), ("调节", 53.0, 53.4),
            ("看这里", 53.7, 54.2),
        ]]
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "source.mp4").write_bytes(b"source fixture")
            vlm_review.write_json(film / "qa/source.json", {"path": "source.mp4", "duration": 57,
                                  "cuts_path": "qa/cuts.json", "asr_path": "qa/timed-asr.json"})
            vlm_review.write_json(film / "qa/cuts.json", {"cuts": [start, end, next_end]})
            vlm_review.write_json(film / "qa/timed-asr.json", {"segments": [{"words": words}]})
            _, inputs, source_rows, _ = beats._source_data(film)
            details = {**dict.fromkeys(beats.DETAILS["properties"], "展示"), "shot_size": "close_up",
                       "presenter_visible": False, "product_visible": True}
            response = {"beats": [{**details, "kind": kind} for kind in
                                  ("title_card", "content", "content", "platform_endcard")],
                        "summary": dict.fromkeys(beats.DIMENSIONS, "展示")}
            provider = "codex:test"
            raw = vlm_review.save_raw(film, "FILM", inputs["source_sha256"], "beat-sheet", response, provider, inputs)
            sheet = {"version": 2, "closeness": "other", "source_sha256": inputs["source_sha256"],
                     "beats": beats._materialize(response, source_rows), "summary": response["summary"],
                     "reviews": [{"provider": provider, "raw": raw}]}
            vlm_review.write_json(film / beats.SHEET, sheet)
            (film / beats.SHEET_MD).write_text(beats.markdown(sheet))
            self.assertEqual(pipeline.validate_source(film), [])

            shots = beats.film_plan_base(film)["shots"]
            self.assertEqual(beats.load(film), sheet)

        self.assertEqual([row["id"] for row in shots], ["S01", "S02", "S03"])
        self.assertEqual([row["beat"]["id"] for row in shots], ["B02", "B02", "B03"])
        first, second = shots[:2]
        self.assertEqual((first["t0"], first["t1"], second["t1"]), (start, second["t0"], end))
        self.assertAlmostEqual(first["t1"], (start + end) / 2)
        lines = [row["beat"]["source_line"] for row in (first, second)]
        self.assertEqual(lines, ["先看背带", "还能调节"])
        self.assertEqual("".join(lines), sheet["beats"][1]["source_line"])
        self.assertEqual(shots[2]["beat"]["source_line"], "看这里")
        for row in shots:
            self.assertEqual((row["beat"]["t0"], row["beat"]["t1"]), (row["t0"], row["t1"]))
            self.assertAlmostEqual(row["sec"], row["t1"] - row["t0"])
            self.assertLessEqual(beats.MIN_SEC, row["sec"])
            self.assertLessEqual(row["sec"], 15.0)

    def test_hook_check_is_stricter_for_own(self):
        self.assertFalse(beats.strict_hook({"closeness": "other", "beat": {"t0": 0}}))
        self.assertTrue(beats.strict_hook({"closeness": "own", "beat": {"t0": 2.9}}))
        self.assertFalse(beats.strict_hook({"closeness": "own", "beat": {"t0": 3}}))

    def test_policy_applies_to_h3_beat_instead_of_source_frame_matches(self):
        from replica_pipeline import shot_review

        inputs = {"beat": {"t0": 0, "t1": 5, "product_visible": True}, "closeness": "other",
                  "strict_hook": False, "actual_sec": 5.8, "generated_times": [0, 1], "size": {}}
        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        evidence = {**dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
                    "opening_composition_match": False, "shot_size_delta": 0, "identity_ok": [True, True],
                    "scale": [scale, scale], "issues": [], "product_visible": [True, False]}
        self.assertEqual(shot_review.beat_decision(evidence, inputs)["status"], "PASS")
        own = {**inputs, "closeness": "own", "strict_hook": True}
        self.assertEqual(shot_review.beat_decision(evidence, own)["failure_categories"],
                         ["hook_composition", "beat_duration"])
        evidence["beat_intent_shown"] = False
        self.assertIn("beat_intent", shot_review.beat_decision(evidence, inputs)["failure_categories"])

    def test_vo_review_fail_closed_and_policy_controls_style_findings(self):
        from replica_pipeline import review_policy

        observed = {"facts_supported": True, "structure_match": True, "rhythm_match": True,
                    "hook_kept": True, "cta_kept": True, "own_changes_necessary": True,
                    "issues": [review_policy.issue("ai_taste", "套话", "改成口语", "blocking")]}
        self.assertEqual(review_policy.vo_review(observed)["verdict"], "PASS")
        observed["issues"].append(review_policy.issue("fake_urgency", "虚假倒计时", "删除", "minor"))
        self.assertEqual(review_policy.vo_review(observed)["blocking_issues"][0]["check"], "fake_urgency")
        observed["structure_match"] = False
        self.assertIn("beat_structure", [item["check"] for item in review_policy.vo_review(observed)["blocking_issues"]])

    def test_real_gates_assemble_two_beats_using_fake_providers(self):
        from contextlib import ExitStack
        import json
        import os
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, h3_submit, pipeline, shot_review, vlm_review

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg required")
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            film, kit, source = root / "film", root / "kit", root / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=576x1024:r=24:d=3",
                            "-f", "lavfi", "-i", "color=white:s=576x1024:r=24:d=3",
                            "-filter_complex", "concat=n=2:v=1:a=0", "-c:v", "libx264", str(source)], check=True)
            ref = beats.extract_review_frame(source, 3.1, root / "product.jpg")
            for name, data in [("PRODUCT-REFS", {"clean": [str(ref)]}),
                               ("BRIEF-RULES", {"allowed_claims": ["浅粉白格"]}),
                               ("SIZE-LOCK", {"source": "first_frame"}), ("PERSON-LOCK", {})]:
                vlm_review.write_json(kit / "qa" / f"{name}.json", data)
            details = {**dict.fromkeys(beats.DETAILS["properties"], "展示"),
                       "kind": "content", "shot_size": "close_up", "presenter_visible": False,
                       "product_visible": True}
            scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
            visual = {**dict.fromkeys((*shot_review.PRODUCT_FLAGS, *shot_review.BEAT_FLAGS), True),
                      "opening_composition_match": True, "shot_size_delta": 0, "identity_ok": [True] * 6, "scale": [scale] * 6,
                      "product_visible": [True] * 6, "issues": []}
            responses = {
                "beats": {"beats": [details, details], "summary": dict.fromkeys(beats.DIMENSIONS, "展示")},
                "vo": {"shots": [{"id": sid, "spoken": "", "hook": "包身正面", "hook_reason": "",
                                  "role": "", "clause_mapping": []} for sid in ("S01", "S02")],
                       "facts_exhausted": False, "density_reason": ""},
                "structure_match": {**dict.fromkeys(
                    ["structure_match", "rhythm_match", "facts_supported", "hook_kept", "cta_kept", "own_changes_necessary"], True),
                    "reason": "", "issues": []},
                "jobs": {"shots": [{"id": sid, "job": "展示正面", "adaptation_reason": ""}
                                   for sid in ("S01", "S02")]},
                "same_person": {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS +
                                               ("no_captions",), True),
                                "scale": scale, "shot_size_delta": 0, "issues": [], "note": ""},
                "identity_match": {**dict.fromkeys(vlm_review.STILL_FLAGS, True),
                                   "product_box": [.1, .1, .4, .4], "shot_size_delta": 0,
                                   "opening_composition_match": True, "clean_refs_ok": [True], "issues": [], "scale": scale},
                "identity_ok": visual,
                "directions": {"directions": "Show the front of the bag."},
            }

            def model(images, prompt, schema, **kwargs):
                field = next(iter(schema["properties"]))
                if field == "shots":
                    field = "vo" if "facts_exhausted" in schema["properties"] else "jobs"
                if field == "jobs":
                    self.assertIn(f"Mandatory target setting: {automation.target_casting(film)[1]}", prompt)
                self.assertNotIn("source_frame", prompt)
                return responses[field], "codex:test"

            def edit(images, prompt, destination, **kwargs):
                self.assertNotIn("source shot frame", prompt)
                self.assertIn("target setting and wardrobe above are mandatory", prompt)
                self.assertIn("both straps over the shoulders", prompt)
                self.assertIn("keep it in the hands", prompt)
                self.assertEqual(images[0], ref.resolve())
                shutil.copyfile(ref, destination)
                return {"request_id": "fake-image"}, "openai:test"

            def fake_h3(key, path, method="GET", body=None, **kwargs):
                if method == "POST":
                    self.assertFalse(body["useReferenceVideoAudio"])
                    self.assertNotIn("referenceVideosBase64", body)
                    self.assertNotIn("referenceAudiosBase64", body)
                    self.assertNotIn("<d>", body["prompt"])
                    self.assertNotIn("<Video 1>", body["prompt"])
                    self.assertIn("No dialogue, no voice, no speech", body["prompt"])
                    self.assertIn("both straps over the shoulders", body["prompt"])
                    self.assertIn("keep it in the hands", body["prompt"])
                    return b'{"taskId":"fake"}'
                return take.read_bytes() if path.endswith("/file") else b'{"status":"SUCCEEDED"}'

            take = root / "take.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-t", "3", "-an", "-c:v", "copy", str(take)],
                           check=True)
            for module in (automation, h3_submit, shot_review, vlm_review):
                stack.enter_context(patch.object(module, "invoke_vlm", side_effect=model))
            stack.enter_context(patch.object(automation, "edit_image", side_effect=edit))
            stack.enter_context(patch.object(h3_submit, "api_key", return_value="fake"))
            stack.enter_context(patch.object(h3_submit, "req", side_effect=fake_h3))
            stack.enter_context(patch.dict(os.environ))
            os.environ.pop("REPLICA_H3_SIZE", None)
            result = automation.autorun(film, source=source, product_kit=kit, closeness="own", assemble=True)
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertFalse((film / "qa/source-regions.json").exists())
            state = pipeline.load(film)
            self.assertEqual(state["closeness"], "own")
            manifest = json.loads((film / "qa/assemble-check.json").read_text())
            self.assertEqual(manifest["shots_count"], 2)
            self.assertTrue(manifest["explicit_silent"])
            sheet = beats.load(film)
            raw = film / beats.evidence_paths(sheet)[0]
            raw.write_text("{}")
            self.assertTrue(pipeline._validate_stage(film, "1_read_source", state=state["stages"]["1_read_source"]))

    def test_h3_grid_normalization_keeps_original_and_reviews_real_duration(self):
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit
        from replica_pipeline.video_qa import ffprobe_duration, file_sha256

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg required")
        with TemporaryDirectory() as directory:
            film = Path(directory)
            part = film / "take.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=96x160:r=24",
                            "-frames:v", "22", "-c:v", "libx264", str(part)], check=True)
            digest = file_sha256(part)
            row = {"id": "S01", "beat": {"t0": 0, "t1": .5}, "sec": .5, "closeness": "own"}
            trim = h3_submit._normalize_beat_download(film, row, part, "remote")["duration_trim"]
            self.assertEqual(file_sha256(film / trim["raw_path"]), digest)
            self.assertAlmostEqual(ffprobe_duration(part), .5, places=3)
            self.assertNotEqual(file_sha256(part), digest)

    def test_transient_whisperx_busy_retries_without_turning_a_tool_error_into_pass(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import subprocess
        from unittest.mock import patch

        from replica_pipeline import asr_verify
        from replica_pipeline.vlm_review import write_json

        def success(command, **kwargs):
            write_json(Path(command[-1]), {"segments": [], "text": ""})

        with TemporaryDirectory() as directory:
            film = Path(directory)
            asr = film / "transcript.json"
            busy = subprocess.CalledProcessError(1, "hypit", output='HTTP 503: {"error":{"code":"BUSY"}}')
            def once_busy(command, **kwargs):
                if run.call_count == 1:
                    raise busy
                success(command, **kwargs)
            with patch.object(asr_verify, "_hypit_project", return_value=film), \
                    patch.object(asr_verify.shutil, "which", return_value="hypit"), \
                    patch.object(asr_verify.subprocess, "run", side_effect=once_busy) as run, \
                    patch.object(asr_verify.time, "sleep") as sleep:
                asr_verify._transcribe(film, "source", film / "fake.mp4", asr, "zh")
            self.assertTrue(asr.is_file())
            self.assertEqual(run.call_count, 2)
            sleep.assert_called_once_with(3)

    def test_calibration_pack_uses_twenty_offline_replayable_evidence_paths(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import calibration
        from replica_pipeline.vlm_review import write_json

        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw.json"
            write_json(raw, {"inputs": {}, "response": {}})
            media = root / "sample.jpg"
            media.write_bytes(b"fake image for writing test")
            beat = {"t0": 0, "t1": 3, "intent": "展示包身", "shot_size": "close_up",
                    "action_category": "展示", "source_line": "这个包好看"}
            records = [{"sample": "01-shot", "raw": raw, "kind": kind, "beat": beat,
                        "verdict": "PASS" if i % 2 else "FAIL", "issues": [], "media": media}
                       for kind in calibration.QUOTA for i in range(10)]
            with patch.object(calibration, "_attempts", return_value=records):
                result = calibration.build_pack(root, root / "pack")
            html = Path(result["index"]).read_text()
            self.assertEqual(html.count("<article>"), 20)
            self.assertEqual(html.count('value="no"'), 20)
            self.assertEqual(len(list((root / "pack/evidence").glob("*.json"))), 20)
            self.assertIn("download: 'labels.json'", html)
            self.assertNotIn("https://", html)

    def test_smoke_rounds_use_stage_four_passes_in_draw_order_and_never_reuse(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import pipeline, smoke

        with TemporaryDirectory() as directory:
            batch = Path(directory)
            samples = [{"film": f"{i:02d}-shot"} for i in range(1, 8)]
            for row in samples[1:]:
                state = pipeline.blank_state(row["film"])
                state["stages"]["4_stills"]["status"] = "pass"
                pipeline.save(batch / row["film"], state)
            first, n = smoke._limited_h3_samples(batch, samples, [], 2)
            second, n2 = smoke._limited_h3_samples(batch, samples, [], 2, h3_round=2)
            self.assertEqual((first, n), (samples[1:3], 2))
            self.assertEqual((second, n2), (samples[3:5], 2))
            self.assertEqual(smoke._limited_h3_samples(batch, samples, second[1:], 2, h3_round=2)[0], second)

    def test_opt_in_motion_guide_is_decodable_and_has_no_soundtrack(self):
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, video_qa, vlm_review

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg required")
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=96x160:r=24:d=2",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                            "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
            vlm_review.write_json(film / "qa/source.json", {"path": str(source), "duration": 2})
            meta = {"h3_size": {"width": 96, "height": 160}, "beat_motion_guide":
                    {"source_span": [0, 1], "source_sha256": video_qa.file_sha256(source)}}
            output = h3_submit._masked_beat_motion(film, meta, film / "guide.mp4")
            self.assertTrue(video_qa.has_audio_stream(source))
            self.assertFalse(video_qa.has_audio_stream(output))
            self.assertAlmostEqual(video_qa.ffprobe_duration(output), 1, places=2)


    def test_still_framing_feedback_keeps_the_concrete_crop_correction(self):
        from replica_pipeline import review_policy

        response = {"shot_size_delta": 2,
                    "issues": [review_policy.issue("framing", "全身入镜", "收紧到前袋和两手")]}
        issues = review_policy.shot_size_issues(response, {"shot_size": "close_up", "subject": "前袋"})
        self.assertEqual(issues[0]["check"], "shot_size")
        self.assertEqual(issues[0]["fix"], "收紧到前袋和两手")


    def test_late_beat_cannot_be_rejected_as_an_opening_hook(self):
        from replica_pipeline import review_policy, shot_review

        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        evidence = {**dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
                    "visual_hook_match": False, "opening_composition_match": False, "shot_size_delta": 0, "identity_ok": [True],
                    "scale": [scale], "product_visible": [True],
                    "issues": [review_policy.issue("hook_strength", "首帧不足", "改首帧")]}
        inputs = {"beat": {"t0": 9.36, "t1": 11.52, "product_visible": True,
                           "visual_hook_type": "画面冲击"}, "closeness": "other",
                  "strict_hook": False, "actual_sec": 2.33, "generated_times": [0], "size": {}}
        self.assertEqual(shot_review.beat_decision(evidence, inputs)["status"], "PASS")
        inputs["beat"].update(t0=0, t1=2.16)
        self.assertIn("hook_strength", shot_review.beat_decision(evidence, inputs)["failure_categories"])

    def test_spoken_h3_prompt_keeps_size_labels_out_of_dialogue_and_prompt(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, script_lint, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            vlm_review.write_json(film / "qa/SIZE-LOCK.json",
                                 {"phrase": "迷你款，实物 26×27×13 cm"})
            row = {"id": "S01", "beat": {"shot_size": "close_up", "visual_hook_type": ""},
                   "spoken": "这个包好看。", "job": "Close up on the bag front."}
            prompt = h3_submit.shot_prompt(film, row, "beat", 3)
            self.assertEqual(script_lint.extract_dialogue_segments(prompt), ["这个包好看。"])
            self.assertNotIn("迷你款", prompt)
            self.assertNotIn("26", prompt)
            self.assertIn("Read only the text between the dialogue tags exactly once", prompt)

    def test_repeat_asr_retries_change_delivery_without_changing_dialogue(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, script_lint

        spoken = "肩带长短能调，蝴蝶结也挺俏皮。"
        row = {"id": "S05", "beat": {"shot_size": "medium", "visual_hook_type": ""},
               "job": "Show the bag and its strap.", "spoken": spoken}
        digest = "b" * 64
        failure = {"failure_categories": ["asr_meaning"], "video_sha256": "a" * 64, "prompt_sha256": digest}
        take1 = {**failure, "task_id": "id1"}
        take2 = {**failure, "task_id": "id2"}
        self.assertEqual(h3_submit._beat_retry_version(row, [take1, take1], digest), h3_submit.BEAT_PROMPT_VERSION)
        self.assertEqual(h3_submit._beat_retry_version(row, [take1, take2], digest), h3_submit.BEAT_RETRY_VERSION)
        self.assertEqual(h3_submit._beat_retry_version(row, [take1, take2], "c" * 64), h3_submit.BEAT_PROMPT_VERSION)
        self.assertEqual(h3_submit._beat_retry_version({**row, "spoken": ""}, [take1, take2], digest),
                         h3_submit.BEAT_PROMPT_VERSION)
        with TemporaryDirectory() as directory:
            film = Path(directory)
            retry = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=h3_submit.BEAT_RETRY_VERSION)
            self.assertEqual(script_lint.extract_dialogue_segments(retry), [spoken])
            self.assertIn("enunciate each syllable of the final phrase", retry)
            self.assertIn("same physical size", retry)
            self.assertIn("both straps over the shoulders", retry)
            self.assertNotIn("natural phrase pauses brief", retry)
            self.assertNotIn("蝴蝶", retry.split("<d>")[0])

    def test_h3_english_directions_are_translated_once_and_bound_to_the_job(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import h3_submit, script_lint

        with TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S01", "beat": {"shot_size": "medium_wide", "visual_hook_type": "动作冲击"},
                   "job": "中广景，让出镜人把包举到面前。", "spoken": "你看这个包。"}
            with patch.object(h3_submit, "invoke_vlm",
                              return_value=({"directions": "Lift the bag into view and hold its front toward the camera."},
                                            "codex:test")) as invoke:
                h3_submit._ensure_english_directions(film, row, "codex")
                h3_submit._ensure_english_directions(film, row, "codex")
            prompt = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=5)
            self.assertFalse(h3_submit.CJK_TEXT.search(prompt.replace("<d>你看这个包。</d>", "")))
            self.assertEqual(script_lint.extract_dialogue_segments(prompt), ["你看这个包。"])
            new = h3_submit.shot_prompt(film, row, "beat", 2)
            self.assertIn("Maintain the specified shot size throughout", new)
            self.assertIn("natural phrase pauses brief", new)
            self.assertIn("both straps over the shoulders", new)
            self.assertIn("keep it in the hands", new)
            self.assertNotIn("both straps over the shoulders", h3_submit.shot_prompt(film, row, "beat", 2, beat_version=6))
            self.assertEqual(script_lint.extract_dialogue_segments(new), ["你看这个包。"])
            self.assertNotIn("natural phrase pauses brief", prompt)
            invoke.assert_called_once()
            with self.assertRaises(ValueError):
                h3_submit._english_directions(film, {**row, "job": "展示拉链"})

    def test_restarting_queued_h3_reports_missing_take_without_probing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import shot_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            with patch.object(shot_review, "ffprobe_duration") as probe:
                with self.assertRaises(FileNotFoundError):
                    shot_review._beat_inputs(film, {"id": "S01"}, film / "pending.mp4", [], {})
            probe.assert_not_called()

    def test_script_asr_blocks_intro_adlibs_and_size_text_below_cer_limit(self):
        from replica_pipeline import asr_verify

        script = "我知道你们出门得带个包。这个是粉格美乐蒂双肩包，平时上学背，出去玩也能背。"
        for phrase in ("中广景", "迷你款"):
            heard = phrase + script
            self.assertEqual(asr_verify.compare_meaning(script, heard)["verdict"], "PASS")
            strict = asr_verify.compare_meaning(script, heard, strict_additions=True)
            self.assertEqual(strict["verdict"], "FAIL")
            self.assertTrue(any(s.startswith("added spoken words:") for s in strict["issues"]))
        self.assertEqual(asr_verify.compare_meaning(script, script, strict_additions=True)["verdict"], "PASS")

    def test_script_asr_treats_only_observed_interrogative_erhua_as_fused(self):
        from replica_pipeline import asr_verify

        ok = asr_verify.compare_meaning("先看哪儿？看这浅粉白格。", "先 看 哪 看 着 浅 粉 白 隔",
                                        strict_additions=True)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertGreater(ok["glyph_cer"], 0)
        self.assertEqual(asr_verify.compare_meaning("我女儿。", "我 女",
                                                    strict_additions=True)["verdict"], "FAIL")
        self.assertEqual(asr_verify.compare_meaning("美乐蒂贴布", "美 乐 壁 贴 布",
                                                    strict_additions=True)["verdict"], "FAIL")

    def test_autorun_keeps_the_previous_sample_selection_on_cli_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, pipeline

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("sample"), "closeness": "other", "selected_beat": "B03"}
            pipeline.save(film, state)
            with patch.object(automation, "_run_stage"), patch.object(pipeline, "_validate_stage", return_value=[]):
                self.assertEqual(automation.autorun(film, through_stage=1)["verdict"], "PASS")
            self.assertEqual(pipeline.load(film)["selected_beat"], "B03")
            with self.assertRaisesRegex(ValueError, "changed source beat"):
                automation.autorun(film, through_stage=1, selected_beat="B04")

    def test_silent_grid_normalization_preserves_final_action_frame(self):
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg required")
        with TemporaryDirectory() as directory:
            film = Path(directory)
            part = film / "take.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=96x160:r=24",
                            "-vf", "drawbox=color=white:thickness=fill:enable='gte(n,20)'",
                            "-frames:v", "22", "-c:v", "libx264", str(part)], check=True)
            row = {"id": "S01", "beat": {"t0": 0, "t1": .633}, "sec": .633, "closeness": "other", "silent": True}
            trim = h3_submit._normalize_beat_download(film, row, part, "remote")["duration_trim"]
            self.assertEqual(trim["method"], "retime")
            self.assertAlmostEqual(trim["output_sec"], .625, places=3)
            frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", "0.58", "-i", str(part),
                                             "-frames:v", "1", "-vf", "scale=1:1", "-f", "rawvideo",
                                             "-pix_fmt", "gray", "-"])
            self.assertGreater(frame[0], 200)

    def test_subsecond_audio_is_padded_for_classifier_without_bypassing_coverage(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from replica_pipeline import asr_verify

        windows = '[{"start":0,"duration":3,"speech":0.9,"whispering":0,"singing":0,"shout":0,"music":0}]'
        with TemporaryDirectory() as directory:
            video = Path(directory) / "short.mp4"
            with patch.object(asr_verify, "has_audio_stream", return_value=True), \
                    patch.object(asr_verify, "audio_db_bins", return_value=[-20] * 12), \
                    patch.object(asr_verify, "_sound_classifier", return_value="sound-analyzer"), \
                    patch.object(asr_verify.subprocess, "run", side_effect=[None, SimpleNamespace(stdout=windows)]) as run:
                result = asr_verify.speech_activity(video, "fake-sha")
            self.assertIn("apad=whole_dur=3.1", run.call_args_list[0].args[0][run.call_args_list[0].args[0].index("-af") + 1])
            self.assertEqual(result["windows"][0]["speech"], 0.9)


    def test_repeat_h3_pronunciation_preserves_history_and_reopens_other_vo_once(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import automation, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            first_five = list(state["stages"].values())[:5]
            for stage in first_five:
                stage["status"] = "pass"
            first_five[-1]["status"] = "fail"
            pipeline.save(film, state)
            vlm_review.write_json(film / automation.PLAN_NAME,
                                  {"shots": [{"id": "S01", "spoken": "这款包挺合适。"}]})
            failed = {"issues": ["S01: ASR meaning failed: changed words: 款 → 床"],
                      "failure_categories": ["asr_meaning"]}
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": [failed, failed]}})
            old = (film / automation.PLAN_NAME).read_bytes()
            self.assertNotEqual(automation._prepare_vo_repair(film, state, 83), 83)
            marker = state["vo_pronunciation_repair"]
            self.assertEqual(marker["feedback"][0]["repeated_misread"], ["款"])
            archive = film / marker["archive"]
            self.assertEqual((archive / Path(automation.PLAN_NAME).name).read_bytes(), old)
            self.assertEqual(first_five[0]["status"], "pass")
            self.assertEqual(state["stages"]["2_vo_adapt"]["status"], "pending")
            self.assertEqual(automation._prepare_vo_repair(film, state, 83), marker["seed"])
            self.assertEqual(automation._prepare_vo_repair(film, state, 23), 23)
            state.pop("vo_pronunciation_repair")
            state["closeness"] = "own"
            state["stages"]["5_h3"]["status"] = "fail"
            self.assertEqual(automation._prepare_vo_repair(film, state, 83), 83)

    def test_repeat_pronunciation_of_unaccepted_shot_keeps_previous_beat_jobs_and_vo(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            state["stages"]["5_h3"]["status"] = "fail"
            state["vo_pronunciation_repair"] = {"feedback": [{"id": "S01"}], "seed": 83, "base_seed": 42}
            rows = [{"id": "S01", "job": "Lift the bag", "adaptation_reason": "", "spoken": "你看这个包。"},
                    {"id": "S02", "job": "Show the straps", "adaptation_reason": "", "spoken": "蝴蝶结真好看。"}]
            vlm_review.write_json(film / automation.PLAN_NAME, {"shots": rows})
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            failure = {"issues": ["S02: ASR meaning failed: changed words: 蝴 → 活"],
                       "failure_categories": ["asr_meaning"]}
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S02": [failure, failure]}})
            draft = {"shots": [{"id": row["id"], "spoken": row["spoken"]} for row in rows]}
            with patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "_prior_vo_response", return_value=draft):
                choice = automation._prepare_vo_repair(film, state, 42)
                marker = state["vo_pronunciation_repair"]
                self.assertEqual(marker["protected_vo"], draft["shots"][:1])
                self.assertEqual(marker["visual_jobs"], [{key: row[key] for key in ("id", "job", "adaptation_reason")}
                                                         for row in rows])
                self.assertEqual([item["id"] for item in marker["feedback"]], ["S02"])
                self.assertTrue(marker["partial"])
                self.assertEqual(automation._prepare_vo_repair(film, state, 42), choice)

    def test_speech_repair_rebinds_unchanged_shot_and_refuses_changed_asr(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import h3_submit, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            asr = film / "qa/asr/S01.json"
            vlm_review.write_json(asr, {"words": []})
            video = film / "shots/S01.mp4"
            video.parent.mkdir()
            video.write_bytes(b"checked video")
            row = {"id": "S01", "spoken": "你看这个包。"}
            asr_hash, video_hash = map(h3_submit.file_sha256, (asr, video))
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "PASS", "sha256": video_hash,
                                                                 "acceptance_asr_sha256": asr_hash})
            vlm_review.write_json(film / "qa/H3-MEANING.json", {"shots": {"S01": {
                "asr_path": str(asr.relative_to(film)), "expected_spoken": row["spoken"], "verdict": "PASS",
                "asr_sha256": asr_hash, "video_sha256": video_hash}}})
            with patch.object(h3_submit, "_validate_task_inputs"), \
                    patch.object(h3_submit, "validate_visual_lock_data", return_value=[]) as visual, \
                    patch.object(h3_submit, "verify_shot_meaning") as meaning, \
                    patch.object(h3_submit, "accepted_shot_errors", return_value=[]) as accepted:
                h3_submit._rebind_passed_beat(film, row)
                visual.assert_called_once()
                meaning.assert_called_once_with(film, "S01", asr_path=asr)
                accepted.assert_called_once_with(film, row)
                vlm_review.write_json(asr, {"words": ["changed"]})
                with self.assertRaisesRegex(ValueError, "ASR changed"):
                    h3_submit._rebind_passed_beat(film, row)
                meaning.assert_called_once()


    def test_only_own_blocks_reported_hook_composition(self):
        from replica_pipeline import review_policy, shot_review

        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        evidence = {**dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
                    "opening_composition_match": False, "shot_size_delta": 0, "identity_ok": [True], "scale": [scale],
                    "product_visible": [True],
                    "issues": [review_policy.issue("hook_composition", "包的位置不同", "移动包到左侧")]}
        inputs = {"beat": {"t0": 0, "t1": 2, "product_visible": True, "visual_hook_type": "商品快速亮相"},
                  "closeness": "other", "strict_hook": False, "actual_sec": 2, "generated_times": [0], "size": {}}
        self.assertEqual(shot_review.beat_decision(evidence, inputs)["status"], "PASS")
        own = {**inputs, "closeness": "own", "strict_hook": True}
        self.assertEqual(shot_review.beat_decision(evidence, own)["failure_categories"], ["hook_composition"])
        evidence["visual_hook_match"] = False
        self.assertIn("hook_strength", shot_review.beat_decision(evidence, inputs)["failure_categories"])


    def test_voiced_grid_normalization_keeps_late_audio_with_mild_retiming(self):
        from pathlib import Path
        import shutil
        import subprocess
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, video_qa

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg required")
        with TemporaryDirectory() as directory:
            film = Path(directory)
            part = film / "take.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=96x160:r=24:d=1.625",
                            "-f", "lavfi", "-i", "aevalsrc=if(gte(t\\,1.35)\\,0.5*sin(t*2000)\\,0):d=1.625",
                            "-c:v", "libx264", "-c:a", "aac", str(part)], check=True)
            row = {"id": "S01", "beat": {"t0": 0, "t1": 1.3}, "sec": 1.3, "closeness": "other", "silent": False}
            trim = h3_submit._normalize_beat_download(film, row, part, "remote")["duration_trim"]
            self.assertEqual(trim["method"], "retime")
            self.assertAlmostEqual(trim["output_sec"], 1.333, places=2)
            self.assertGreater(max(video_qa.audio_db_bins(part)[-5:]), -35)
