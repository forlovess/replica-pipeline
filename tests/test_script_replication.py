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
        self.assertEqual([item["check"] for item in review_policy.vo_review(observed)["blocking_issues"]], ["fake_urgency"])

    def test_vo_draft_allows_only_mapped_script_omissions(self):
        from copy import deepcopy

        from replica_pipeline import automation

        retained = "来看看这个包，肩带还能调节。侧边也有口袋。"
        fragment = "了我准备"
        inputs = [retained, fragment, ""]
        rows = beats.plan_base({"beats": [
            {"id": f"B{index:02d}", "kind": "content", "t0": start, "t1": end, "source_line": line}
            for index, (start, end, line) in enumerate(zip((0, 6, 8), (6, 8, 10), inputs), 1)
        ]})["shots"]
        rows[1]["id"], rows[2]["id"] = "S09", "S19"
        kept = {"source_clause": retained, "remake_clause": retained, "status": "kept", "reason": ""}
        omitted = {"source_clause": fragment, "remake_clause": "", "status": "substituted",
                   "reason": "context_not_applicable"}
        response = {"shots": [
            {"id": "S01", "spoken": retained, "role": "HOST", "hook": "来看看这个包", "hook_reason": "",
             "clause_mapping": [kept]},
            {"id": "S09", "spoken": "", "role": "", "hook": "", "hook_reason": "", "clause_mapping": [omitted]},
            {"id": "S19", "spoken": "", "role": "", "hook": "", "hook_reason": "", "clause_mapping": []},
        ], "facts_exhausted": False, "density_reason": ""}
        source_chars = sum(len(automation.speech_chars(line)) for line in inputs)

        added = {**response["shots"][2], "spoken": "看这里", "role": "HOST"}
        # Silent source shot: auto-clear illicit speech instead of aborting the film.
        silent_plan = {"shots": [deepcopy(rows[2])]}
        text, density = automation._vo_draft(
            silent_plan, {**response, "shots": [added]}, [""], {}, 0,
        )
        self.assertTrue(silent_plan["shots"][0]["silent"])
        self.assertEqual(silent_plan["shots"][0]["spoken"], "")
        self.assertEqual(density["per_shot"]["S19"]["remake_chars"], 0)
        self.assertNotIn("S19:", text)

        cases = (
            ("kept clause", {"clause_mapping": [{**omitted, "status": "kept", "reason": ""}]},
             r"S09: VO response .*dropped all speech"),
            ("invalid reason", {"clause_mapping": [{**omitted, "reason": ""}]},
             r"S09: VO response .*dropped all speech"),
            ("empty mapping", {"clause_mapping": []}, r"S09: VO response .*dropped all speech"),
            ("silent role", {"role": "HOST"}, r"S09: silent VO must have an empty role"),
            ("unmapped source", {"clause_mapping": [{**omitted, "source_clause": "了我"}]},
             r"S09: .*unmapped text"),
        )
        for name, changes, message in cases:
            with self.subTest(name=name):
                invalid = deepcopy(response)
                invalid["shots"][1].update(changes)
                with self.assertRaisesRegex(automation.StageFailure, message):
                    automation._vo_draft({"shots": deepcopy(rows)}, invalid, inputs, {}, source_chars)

        non_script = deepcopy(rows)
        non_script[1].pop("beat")
        with self.assertRaisesRegex(automation.StageFailure, r"S09: VO response .*dropped all speech"):
            automation._vo_draft({"shots": non_script}, response, inputs, {}, source_chars)

        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft({"shots": [deepcopy(rows[1])]}, {**response, "shots": [response["shots"][1]]},
                                 [fragment], {}, len(fragment))

        plan = {"shots": deepcopy(rows)}
        text, density = automation._vo_draft(plan, response, inputs, {}, source_chars)
        self.assertNotIn("S09:", text)
        self.assertTrue(plan["shots"][1]["silent"])
        self.assertEqual(plan["shots"][1]["clause_mapping"], [omitted])
        self.assertEqual(density["per_shot"]["S09"]["remake_chars"], 0)
        self.assertGreaterEqual(density["ratio"], 0.8)

    def test_vo_prompts_cover_handling_pronunciation_omission_and_review_context(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, pipeline, vlm_review

        beat = {"id": "B01", "kind": "content", "t0": 0, "t1": 4, "source_line": "来看看这只深色包。",
                "action_category": "正面口播与提包亮相", "subject": "手提深色双肩包的口播者",
                "opening_composition": "包低垂在画面左下", "copy_visual_sync": "提包到上身旁"}
        base = beats.plan_base({"closeness": "other", "beats": [beat]})
        spoken = "来看看这款粉格包。"
        feedback = [{"id": "S01", "prior_line": "我已经背上了。来看看这只粉格包。", "repeated_misread": ["只"],
                     "visual_conflicts": ["worn_rule"]}]
        responses = {
            "vo-adapt": {"shots": [{"id": "S01", "spoken": spoken, "hook": spoken, "hook_reason": "", "role": "HOST",
                                    "clause_mapping": [{"source_clause": beat["source_line"], "remake_clause": spoken,
                                                        "status": "kept", "reason": ""}]}],
                         "facts_exhausted": False, "density_reason": ""},
            "vo-review": {**dict.fromkeys(("structure_match", "rhythm_match", "facts_supported",
                                          "hook_kept", "cta_kept", "own_changes_necessary"), True),
                          "reason": "", "issues": []},
        }
        prompts = {}

        def model(images, prompt, schema, *, kind, **kwargs):
            prompts[kind] = prompt
            return responses[kind], "codex:test"

        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source fixture")
            pipeline.save(film, {**pipeline.blank_state("test"), "closeness": "other",
                                 "vo_pronunciation_repair": {"feedback": feedback}})
            vlm_review.write_json(film / "qa/source.json", {"path": source.name, "duration": 4})
            vlm_review.write_json(film / "qa/source-asr.json", {"segments": []})
            vlm_review.write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["浅粉白格"]})
            with patch.object(beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model):
                automation.vo_adapt(film)

        adapt, review = prompts["vo-adapt"], prompts["vo-review"]
        for rule in ("Keep spoken product-handling claims consistent", "action_category, subject, opening_composition",
                     "copy_visual_sync", "Make wearing or use claims only when the beat shows",
                     "Describe worn actions as worn and hand-held actions as hand-held",
                     "unambiguous Chinese wording for TTS/ASR", "这只", "这款", "这个",
                     "Use visual_conflicts", "worn_rule", 'set both spoken and role to ""',
                     "multiple sentence or clause pauses", "leave comfortable tail headroom", "the final 1.0 seconds"):
            with self.subTest(adapt_rule=rule):
                self.assertIn(rule, adapt)
        for rule in ("spoken contradicts", "action_category and copy_visual_sync",
                     "Report contradictions under structure", "structure_match=false",
                     "3_beat_plan", "source product's appearance", "target product appearance details supported by brief",
                     "outside the brief", "t0 and t1 are immutable source timestamps", "set_beat_duration",
                     'duration_adjustment (reason: "vo_time")', "±20% for other and ±10% for own",
                     "Do not flag sec != t1 - t0 or a valid duration_adjustment as a cadence error",
                     "Never request shifts to the t0 or t1 cut points",
                     "density shows the spoken line fits within sec, do not ask vo-adapt to remove"):
            with self.subTest(review_rule=rule):
                self.assertIn(rule, review)

    def test_vo_review_accepts_brief_supported_hook_topic_substitutions(self):
        from replica_pipeline import automation

        for rule in (
            "hook_type relies on a banned, unverified, or inapplicable claim",
            "contrast, curiosity cue, or question grounded in facts supported by brief",
            "preserves the opening's hook function and beat sync, set hook_kept=true",
            "Do not set structure_match=false solely because the source hook topic changed",
            "Set hook_kept=false if the remake drops the hook function",
            "flat or passive intro",
            "self-contradictory phrasing in the hook",
        ):
            with self.subTest(rule=rule):
                self.assertIn(rule, automation.SCRIPT_VO_REVIEW)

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
                               ("BRIEF-RULES", {"product_name": "粉格双肩包", "allowed_claims": ["浅粉白格"]}),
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
                self.assertNotIn("both straps over the shoulders", prompt)
                self.assertIn("keep it held as directed", prompt)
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
                    self.assertNotIn("both straps over the shoulders", body["prompt"])
                    self.assertIn("keep it held as directed", body["prompt"])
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
            spec = root / "kit.json"
            vlm_review.write_json(spec, {"root": kit.name, **{"presenter": {"traits": {"outfit": "Plain linen shirt", "gender": "female", "apparent_age": "adult", "hair": "Brown curls"}, "place": "Daylit studio"}}})
            result = automation.autorun(film, source=source, product_kit=spec, closeness="own", assemble=True)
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

    def test_backpack_carry_direction_uses_explicit_visual_fields(self):
        hand_held = "Keep the bag held in the hands or resting as directed"
        wearing = "Place both straps over the shoulders"
        cases = (
            ({"beat": {"opening_composition": "桌面上展示前袋"}}, hand_held),
            ({"beat": {"copy_visual_sync": "提包到上身旁"}}, hand_held),
            ({"beat": {"subject": "手持双肩背包"}}, hand_held),
            ({"job": "Unzip the pocket while holding the bag."}, hand_held),
            ({"job": "Hold the bag open and point high on the back lining."}, hand_held),
            ({"job": "Hold the bag at chest height and point on the back rim."}, hand_held),
            ({"job": "Open the bag on the table to show detail on the back panel."}, hand_held),
            ({"job": "The presenter is wearing a blue shirt and lifts the bag."}, hand_held),
            ({"job": "Lift the bag without wearing it."}, hand_held),
            ({"beat": {"action_category": "上身展示"}}, wearing),
            ({"beat": {"action_category": "侧袋展示", "subject": "背着包的出镜者"}}, wearing),
            ({"job": "Lift the bag, then place it on the back with both straps."}, wearing),
            ({"job": "Wear on the back."}, wearing),
            ({"job": "The presenter is wearing the blue backpack and opens a pocket."}, wearing),
        )
        for row, expected in cases:
            with self.subTest(row=row):
                self.assertTrue(beats.carry_direction(row).startswith(expected))
        for row in ({}, {"beat": {"action_category": "展示"}},
                    {"job": "Opening shot shows the bag. Hold the camera steady."}):
            with self.subTest(row=row):
                self.assertEqual(beats.carry_direction(row), beats.BACKPACK_CARRY_DIRECTION)

    def test_accepted_beat_task_keeps_legacy_back_noun_prompt_hash(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S01", "sec": 4, "t0": 0, "t1": 4, "spoken": "",
                   "beat": {"shot_size": "medium"}, "generation_mode": beats.SCRIPT_STILL_MODE,
                   "job": "Hold the bag open and point to the detail on the back rim."}
            vlm_review.write_json(film / "qa/REBEAT-PLAN.json", {"shots": [row]})
            vlm_review.write_json(film / "qa/BRIEF-RULES.json", {"product_name": "Backpack"})
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", {})
            vlm_review.write_json(film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"]})
            (film / "product.jpg").write_bytes(b"product")
            frame = film / "first-frames/h3/S01-first.jpg"
            frame.parent.mkdir(parents=True)
            frame.write_bytes(b"opening")

            prompt, _, _, new = h3_submit._generation_inputs(film, row)
            self.assertIn("Keep the bag held in the hands", prompt)
            self.assertNotIn("generic_carry", new)
            self.assertEqual(new["prompt_sha256"], "1fa7521f9c2184062e7617abdeeeffd177dccab04f37681c2b332c73dabc082a")
            self.assertEqual(h3_submit._validate_task_inputs(
                film, "S01", {**new, "duration_requested": 4, "acceptance": "PASS"}), {})

            size = {"worn_rule": "Fit high against the body.", "phrase": "Compact profile",
                    "user_spec_text": "Show the two-tone trim."}
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", size)
            fresh, _, _, submitted = h3_submit._generation_inputs(film, row, new_request=True)
            self.assertIs(submitted["generic_carry"], True)
            self.assertIn("Keep it held as directed", fresh)
            for spec in size.values():
                self.assertIn(spec, fresh)
            self.assertNotRegex(fresh, r"both straps|above the waist|near-square|backpack on the back|bag small")
            self.assertEqual(h3_submit._validate_task_inputs(
                film, "S01", {**submitted, "duration_requested": 4, "acceptance": "PASS"}), {})
            self.assertEqual(h3_submit._generation_inputs(film, row)[3]["prompt_sha256"], new["prompt_sha256"])

            legacy_prompt, _, _, old = h3_submit._generation_inputs(film, row, legacy_back_noun=True)
            self.assertIn("Place both straps over the shoulders", legacy_prompt)
            self.assertEqual(old.keys(), new.keys())
            self.assertEqual({k for k in old if old[k] != new[k]}, {"prompt_sha256"})
            task = film / "tasks/S01.task.json"
            vlm_review.write_json(task, {**old, "duration_requested": 4, "acceptance": "PASS"})
            saved = vlm_review.read_strict_json(task)
            self.assertEqual(h3_submit._validate_task_inputs(film, "S01", saved), {})
            for changed, options in ((saved, {"candidate": True}),
                                     ({**saved, "acceptance": "FAIL"}, {}),
                                     ({**saved, "duration_requested": 5}, {}),
                                     ({**saved, "prompt_sha256": "a" * 64}, {})):
                with self.subTest(changed=changed, options=options), self.assertRaises(ValueError):
                    h3_submit._validate_task_inputs(film, "S01", changed, **options)

            frame.write_bytes(b"different opening")
            with self.assertRaises(h3_submit.BeatPromptOrFrameChanged):
                h3_submit._validate_task_inputs(film, "S01", saved)

    def test_target_casting_requires_kit_or_preserves_existing_presenter_lock(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import automation, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            with self.assertRaisesRegex(automation.StageFailure, "Missing presenter traits and place"):
                automation.target_casting(film)

            traits = {"gender": "male", "apparent_age": "adult", "hair": "Grey curls", "outfit": "Olive shirt"}
            lock = film / "qa/PERSON-LOCK.json"
            vlm_review.write_json(lock, {"traits": traits, "place": "Workshop", "shots": {"S01": {"status": "PASS"}}})
            before = lock.read_bytes()
            self.assertEqual(automation.target_casting(film), (traits, "Workshop"))
            (film / beats.SHEET).touch()
            automation._init_person(film, "auto")
            self.assertEqual(lock.read_bytes(), before)

            kit_traits = {**traits, "outfit": "Denim jacket"}
            vlm_review.write_json(film / automation.KIT_RECEIPT,
                                  {"presenter": {"traits": kit_traits, "place": "Daylit studio"}})
            self.assertEqual(automation.target_casting(film), (kit_traits, "Daylit studio"))

    def test_product_kit_controls_carry_and_opening_prompt_wording(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import beats, h3_submit, vlm_review

        self.assertFalse(beats.product_is_backpack(rules={"product_name": "Dress", "allowed_claims": ["可调节肩带"]}))
        self.assertTrue(beats.product_is_backpack(size={"worn_rule": "包底在腰以上"}))
        cases = (
            ({"subject": "手持商品"}, "Hold the target product facing the camera.",
             "Keep the bag held in the hands or resting as directed with its decorated front visible through the end "
             "of the shot, maintaining the intended stance and camera-facing posture.",
             "Keep the target product held or resting naturally as directed with its key front details visible"),
            ({"action_category": "上身展示"}, "Show how the product fits.",
             "Place both straps over the shoulders and wear the backpack on the back cleanly above the waist. "
             "Never sling it on one shoulder in front of the body.",
             "Wear or position the target product cleanly as specified"),
            ({}, "Show the front of the product.", beats.BACKPACK_CARRY_DIRECTION,
             "Present, wear, or handle the target product naturally as directed"),
        )
        for backpack, receipt_only in ((False, False), (True, False), (True, True)):
            with self.subTest(backpack=backpack, receipt_only=receipt_only), TemporaryDirectory() as directory:
                film = Path(directory)
                size = {"worn_rule": "包底在腰以上。"} if backpack else {"phrase": "桌面水瓶"}
                rules = {"product_name": "粉格美乐蒂双肩包" if backpack else "Steel bottle",
                         "allowed_claims": ["可调节肩带"] if backpack else ["Twist-lock lid"]}
                if receipt_only:
                    vlm_review.write_json(film / "qa/PRODUCT-KIT.json", {"size": size, "rules": rules})
                else:
                    vlm_review.write_json(film / "qa/SIZE-LOCK.json", size)
                    vlm_review.write_json(film / "qa/BRIEF-RULES.json", rules)
                for beat, job, legacy, generic in cases:
                    row = {"id": "S01", "beat": {"shot_size": "medium", **beat}, "job": job, "spoken": ""}
                    carry = beats.carry_direction(row, film=film)
                    if backpack:
                        self.assertEqual(carry, legacy)
                    else:
                        self.assertTrue(carry.startswith(generic), carry)
                    for version in (h3_submit.BEAT_PROMPT_VERSION, h3_submit.BEAT_OPENING_VERSION,
                                    h3_submit.BEAT_OPENING_HOLD_VERSION):
                        prompt = h3_submit._beat_prompt(film, row, 2, version=version)
                        if version != h3_submit.BEAT_OPENING_HOLD_VERSION:
                            self.assertIn(carry, prompt)
                        if version != h3_submit.BEAT_PROMPT_VERSION:
                            self.assertIn("full outline and straps visible" if backpack else
                                          "full outline and structure visible", prompt)
                        if not backpack:
                            self.assertNotRegex(prompt, r"backpack|straps")
                    if not backpack:
                        self.assertNotRegex(h3_submit.shot_prompt(film, row, "beat", 2), r"backpack|straps")

    def test_silent_h3_directions_remove_spoken_clauses_from_locked_jobs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import h3_submit, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            row = {"id": "S26", "beat": {"shot_size": "close_up"}, "silent": True, "spoken": "",
                   "silent_speech_repair": {"prior_vo": {"spoken": "这个。"}}}
            for job in ('Show the lid. The presenter says “这个”.', 'Show the lid; says "这个".',
                        'Show the lid and say "这个".'):
                with self.subTest(job=job):
                    row["job"] = job
                    self.assertEqual(h3_submit._english_directions(film, row), "Show the lid.")
                    self.assertEqual(row["job"], job)
            row["job"] = "展示瓶盖。 The presenter says “这个”."
            raw = vlm_review.save_raw(film, row["id"], "english", "h3-english",
                                     {"directions": "Show the lid. The presenter says the scripted line."},
                                     "codex:test", {"job": row["job"]})
            vlm_review.write_json(h3_submit._direction_path(film, row), {"provider": "codex:test", "raw": raw})
            with patch.object(h3_submit, "invoke_vlm") as invoke:
                h3_submit._ensure_english_directions(film, row, "codex")
            invoke.assert_not_called()
            self.assertEqual(h3_submit._english_directions(film, row), "Show the lid.")

    def test_explicit_backpack_carry_stays_consistent_in_h3_and_still_prompts(self):
        from pathlib import Path
        from shutil import copyfile
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, h3_submit, vlm_review

        def edit(images, prompt, destination, **kwargs):
            destination.write_bytes(b"\xff\xd8\xffgenerated still fixture")
            return {}, "openai:test"

        def normalize(source, destination, **kwargs):
            copyfile(source, destination)

        cases = (
            ("正面口播与提包亮相", "出镜人手提拼色双肩包", "Lift the bag and face the camera.", "提包后保持正面朝向。",
             "Keep the bag held in the hands or resting as directed with its decorated front visible through the end "
             "of the shot, maintaining the intended stance and camera-facing posture.",
             ("wearing a backpack", "both straps over the shoulders", "on the back")),
            ("上身背戴展示", "出镜人展示拼色双肩包", "Show the fit of the bag.", "展示上身效果。",
             "Place both straps over the shoulders and wear the backpack on the back cleanly above the waist. "
             "Never sling it on one shoulder in front of the body.",
             ("Keep the bag held in the hands", "keep it in the hands")),
        )
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source fixture")
            vlm_review.write_json(film / "qa/source.json", {"path": source.name, "duration": 4})
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", {"worn_rule": "包底在腰以上"})
            for action, subject, job, fallback_job, expected, forbidden in cases:
                row = {"id": "S01", "t0": 0, "t1": 4, "closeness": "other", "job": job,
                       "beat": {"t0": 0, "shot_size": "medium", "action_category": action, "subject": subject,
                                "intent": "展示拼色包正面", "presenter_visible": True, "product_visible": True}}
                version = h3_submit.BEAT_PROMPT_VERSION
                with patch.object(automation, "_gather_still_refs", return_value=([], {})), \
                        patch.object(automation, "edit_image", side_effect=edit) as edit_image, \
                        patch.object(automation, "extract_video_jpeg", side_effect=normalize):
                    automation._draw_still(film, row, "first", "", provider="openai:test")

                prompts = {
                    "versioned H3": h3_submit._beat_prompt(film, row, 2, version=version),
                    "fallback H3": h3_submit.shot_prompt(film, {**row, "job": fallback_job}, "beat", 2),
                    "still": edit_image.call_args.args[1],
                }
                for path, prompt in prompts.items():
                    with self.subTest(action=action, path=path):
                        if path == "still":
                            self.assertIn("Follow the described action and opening pose", prompt)
                            self.assertIn(job, prompt)
                            self.assertNotIn("both straps over the shoulders", prompt)
                        else:
                            self.assertIn(expected, prompt)
                        for phrase in forbidden:
                            self.assertNotIn(phrase, prompt)

    def test_repeat_asr_retries_change_delivery_without_changing_dialogue(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, script_lint, vlm_review

        spoken = "肩带长短能调，蝴蝶结也挺俏皮。"
        from replica_pipeline import spoken_normalize
        expected_dialogue = spoken_normalize.normalize_spoken(spoken)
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
            vlm_review.write_json(film / "qa/BRIEF-RULES.json", {"product_name": "Backpack"})
            retry = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=h3_submit.BEAT_RETRY_VERSION)
            self.assertEqual(script_lint.extract_dialogue_segments(retry), [expected_dialogue])
            self.assertIn("enunciate each syllable of the final phrase", retry)
            self.assertIn("same physical size", retry)
            self.assertIn("both straps over the shoulders", retry)
            self.assertNotIn("natural phrase pauses brief", retry)
            self.assertNotIn("蝴蝶", retry.split("<d>")[0])

    def test_repeat_opening_crop_retries_require_distinct_matching_takes(self):
        from replica_pipeline import h3_submit

        row = {"beat": {}, "spoken": "你看这个包。"}
        digest = "b" * 64
        take1 = {"task_id": "id1", "video_sha256": "a" * 64, "prompt_sha256": digest,
                 "failure_categories": ["beat_intent"], "issues": ["0.000s: the bag is cropped."]}
        take2 = {**take1, "task_id": "id2", "video_sha256": "c" * 64}
        for issue in ("首帧包身被裁切", "The bag is cropped in the Opening Frame.", "The bag is cut off at the left edge."):
            with self.subTest(issue=issue):
                self.assertEqual(h3_submit._beat_retry_version(row, [take1, {**take2, "issues": [issue]}], digest), 10)

        cases = {
            "one take": [take1],
            "duplicate task": [take1, take1],
            "different prompt": [take1, {**take2, "prompt_sha256": "d" * 64}],
            "missing video": [take1, {**take2, "video_sha256": None}],
            "other failure category": [take1, {**take2, "failure_categories": ["hook_strength"]}],
            "later moment": [take1, {**take2, "issues": ["10.000s: the bag turns away."]}],
        }
        for reason, candidates in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(h3_submit._beat_retry_version(row, candidates, digest), h3_submit.BEAT_PROMPT_VERSION)

        categories = ["beat_intent", "asr_meaning"]
        asr_take1, asr_take2 = ({**take, "failure_categories": categories} for take in (take1, take2))
        self.assertEqual(h3_submit._beat_retry_version(row, [asr_take1, take2], digest), 10)
        self.assertEqual(h3_submit._beat_retry_version(row, [asr_take1, asr_take2], digest), h3_submit.BEAT_RETRY_VERSION)

    def test_opening_retry_adds_pose_direction_without_changing_dialogue(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, script_lint, vlm_review

        spoken = "你看这个包。"
        row = {"id": "S01", "beat": {"shot_size": "medium"}, "spoken": spoken, "speech_pace": "fast",
               "job": "The presenter immediately lifts the bag clear of the table."}
        opening = ("Begin already in <Picture 1>'s pose, with the product fully inside the opening frame and its full "
                   "outline and straps visible as shown (never start with the product cropped, resting on a surface, "
                   "or outside the frame), and only then continue the described motion.")
        with TemporaryDirectory() as directory:
            film = Path(directory)
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", {"worn_rule": "包底在腰以上"})
            original = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=h3_submit.BEAT_PROMPT_VERSION)
            retry = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=10)
        self.assertIn(opening + "\nKeep the frame clean", retry)
        self.assertEqual(retry.replace(opening + "\n", ""), original)
        self.assertEqual(script_lint.extract_dialogue_segments(retry), [spoken])
        self.assertEqual(retry.count(spoken), 1)
        self.assertIn("Speak briskly and naturally.", retry)
        self.assertNotIn("enunciate each syllable", retry)

    def test_opening_hold_replaces_the_job_and_keeps_dialogue(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import h3_submit, script_lint, vlm_review

        spoken = "你看这个包。"
        row = {"id": "S01", "beat": {"shot_size": "medium"}, "spoken": spoken, "speech_pace": "fast",
               "job": "She immediately lifts the bag clear of the table."}
        with TemporaryDirectory() as directory:
            film = Path(directory)
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", {"worn_rule": "包底在腰以上"})
            prompt = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=11)
            untranslated = h3_submit.shot_prompt(film, {**row, "job": "从桌上提起包。"}, "beat", 2, beat_version=11)
        self.assertIn("Begin already in <Picture 1>'s pose, with the product held up and fully inside the frame", prompt)
        self.assertIn("its full outline and straps visible", prompt)
        self.assertIn("Keep that pose.", prompt)
        self.assertIn("Do not start with the product on a surface, cropped by the frame, or outside it", prompt)
        self.assertIn("do not play a lift into view", prompt)
        self.assertIn("Maintain the specified shot size throughout.", prompt)
        self.assertIn("Keep the frame clean and unlettered throughout.", prompt)
        self.assertIn("Speak briskly and naturally.", prompt)
        self.assertEqual(script_lint.extract_dialogue_segments(prompt), [spoken])
        self.assertEqual(prompt.count(spoken), 1)
        for phrase in ("immediately lifts", "resting", "enunciate each syllable"):
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, prompt)
        self.assertEqual(untranslated, prompt)
        self.assertEqual(script_lint.non_dialogue_cjk(prompt), [])
        self.assertIsNone(h3_submit.CJK_TEXT.search(prompt.replace(spoken, "")))

    def test_generic_carry_kit_specs_are_english_outside_dialogue(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import beats, h3_submit, script_lint, vlm_review

        spoken = "看这款美乐蒂双肩包，日常出门带小物，包里有分区。"
        row = {
            "id": "S01", "beat": {"shot_size": "medium_wide", "product_visible": True},
            "spoken": spoken, "speech_pace": "fast",
            "job": "Medium wide. Sweep the backpack in from the left and hold its front toward the camera.",
        }
        size = {
            "phrase": "迷你款，正面近正方形，约 26×27×13 cm",
            "worn_rule": "上身镜按实物与上身比例参考图，包底在腰以上。手持、开袋按近正方形迷你包相对成年前臂和躯干的实际比例。",
            "user_spec_text": "实物约 26×27×13 cm（宽×高×厚），迷你款，正面近正方形。",
        }
        carry = beats.kit_carry_direction(row, size)
        self.assertIn("bag bottom at or above the waist", carry)
        self.assertIn("worn-scale reference", carry)
        self.assertNotRegex(carry, r"(?i)\bcm\b|厘米|\d+\s*[×x]")
        self.assertEqual(script_lint.non_dialogue_cjk(carry), [])
        with TemporaryDirectory() as directory:
            film = Path(directory)
            vlm_review.write_json(film / "qa/SIZE-LOCK.json", size)
            vlm_review.write_json(film / "qa/BRIEF-RULES.json", {"product_name": "Backpack"})
            prompt = h3_submit.shot_prompt(film, row, "beat", 2, beat_version=8, generic_carry=True)
        self.assertIn("bag bottom at or above the waist", prompt)
        self.assertEqual(script_lint.extract_dialogue_segments(prompt), [spoken])
        self.assertEqual(script_lint.non_dialogue_cjk(prompt), [])
        self.assertEqual(h3_submit._require_english_outside_dialogue(prompt), prompt)
        with self.assertRaisesRegex(ValueError, "Chinese outside"):
            h3_submit._require_english_outside_dialogue(
                "Silent note 包底在腰以上.\n(S1) <d>看看这款包。</d>")

    def test_h3_english_directions_are_translated_once_and_bound_to_the_job(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import h3_submit, script_lint, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            vlm_review.write_json(film / "qa/BRIEF-RULES.json", {"product_name": "Backpack"})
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

    def test_short_line_meaning_preserves_all_blocked_comparison_issues(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import asr_verify

        # Mild ASR forgives 正→封; keep a non-near swap so blocked issues stay visible.
        expected, recognized = "看正面。", "要 看 蓝 面"
        with TemporaryDirectory() as directory:
            asr = Path(directory) / "asr.json"
            asr.write_text("{}")
            video = asr.with_name("take.mp4")
            result = asr_verify._meaning_comparison(expected, recognized, asr, video, "a" * 64,
                                                     strict_additions=True)
            passing = asr_verify._meaning_comparison(expected, "看 正 面", asr, video, "a" * 64,
                                                      strict_additions=True)

        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(len(result["blocking_issues"]), 1)
        self.assertEqual(result["issues"],
                         asr_verify.compare_meaning(expected, recognized, strict_additions=True)["issues"])
        self.assertTrue({"low ordered speech coverage", "added spoken words: 要",
                         "changed words: 正 → 蓝"}.issubset(result["issues"]))
        self.assertEqual(passing["verdict"], "PASS")
        self.assertEqual(passing["issues"], [])

    def test_script_asr_treats_only_observed_interrogative_erhua_as_fused(self):
        from replica_pipeline import asr_verify

        ok = asr_verify.compare_meaning("先看哪儿？看这浅粉白格。", "先 看 哪 看 着 浅 粉 白 隔",
                                        strict_additions=True)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertGreater(ok["glyph_cer"], 0)
        self.assertEqual(asr_verify.compare_meaning("我女儿。", "我 女",
                                                    strict_additions=True)["verdict"], "FAIL")
        # Mild ASR forgives 蒂→壁; a novel non-near swap must still FAIL.
        self.assertEqual(asr_verify.compare_meaning("美乐蒂贴布", "美 乐 猫 贴 布",
                                                    strict_additions=True)["verdict"], "FAIL")

    def test_script_asr_accepts_mandarin_near_homophones(self):
        from replica_pipeline import asr_verify

        for expected, recognized in (("凑近", "丑经"), ("凑", "丑"), ("早", "找"), ("苏", "书"),
                                     ("班", "帮"), ("陈", "成"), ("先", "香"), ("关", "光")):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
                self.assertEqual(result["verdict"], "PASS", result["issues"])
                self.assertEqual(result["homophones_accepted"], [f"{a}→{b}" for a, b in zip(expected, recognized)])
                self.assertEqual(result["cer"], 0)

    def test_script_asr_prefers_glyph_then_exact_pinyin_in_alignment(self):
        from replica_pipeline import asr_verify

        self.assertEqual(asr_verify.align_tokens(["近"], ["经"]), [])
        for recognized, homophones in (("经进", ["近→进"]), ("经进近", [])):
            with self.subTest(recognized=recognized):
                result = asr_verify.compare_meaning("近", recognized)
                self.assertEqual(result["coverage"], 1.0)
                self.assertEqual(result["homophones_accepted"], homophones)

    def test_script_asr_accepts_one_noncritical_omission_in_a_short_clause(self):
        from replica_pipeline import asr_verify

        expected = "你们看，包上有美乐蒂贴布。做工挺扎实的。来，再凑近看看贴布边上。"
        recognized = "你 看 包 上 有 美 乐 地 贴 布 左 供 挺 扎 实 的 来 再 丑 近 看 看 贴 布 边"
        result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result["issues"])
        self.assertEqual(result["homophones_accepted"], ["蒂→地", "做→左", "工→供", "凑→丑"])

        for expected, recognized in (("你们看，包内有拉链。", "你看，包内有拉链。"),
                                     ("包内有拉链。", "包有拉链。")):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
                self.assertEqual(result["verdict"], "PASS", result["issues"])

    def test_script_asr_keeps_non_homophones_strict(self):
        from replica_pipeline import asr_verify

        # Drop same-onset mild pairs (打开→打卡, 蒂→壁); keep clearly non-near red lines.
        for expected, recognized in (("块", "猫"), ("正", "粉"), ("正", "蓝"), ("正", "分"), ("蒂", "猫"),
                                     ("打开", "关门"), ("只", "狗"), ("上", "边"), ("上", "架")):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["homophones_accepted"], [])
                self.assertTrue(any(issue.startswith("changed words:") for issue in result["issues"]))

    def test_script_asr_keeps_numbers_and_negations_strict(self):
        from replica_pipeline import asr_verify

        for expected, recognized in (("四只", "似只"), ("不能", "能"), ("別看", "看")):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertIn("number or negation changed", result["issues"])

    def test_script_asr_keeps_clause_omission_limits(self):
        from replica_pipeline import asr_verify

        for expected, recognized, issue in (
            ("我女儿。", "我 女", "low ordered speech coverage"),
            ("近看，包内有拉链。", "看，包内有拉链。", "missing or altered clause: 近看"),
            ("你沒看，包内有拉链。", "你看，包内有拉链。", "missing or altered clause: 你沒看"),
            ("包内有拉链，你看这个包很轻，平时上学也能背，出门逛街一样好用。",
             "你看这个包很轻，平时上学也能背，出门逛街一样好用。",
             "missing or altered clause: 包内有拉链"),
        ):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertIn(issue, result["issues"])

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
            video.write_bytes(b"not-empty-media")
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

    def test_repeat_pronunciation_protects_other_vo_before_any_h3_acceptance(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import automation, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            state["stages"]["5_h3"]["status"] = "fail"
            rows = [{"id": "S01", "spoken": "看看包的正面。"},
                    {"id": "S02", "spoken": "喜欢的拍一个。", "role": "HOST"}]
            jobs = [{"id": "S01", "job": "Show the front of the bag", "adaptation_reason": ""},
                    {"id": "S02", "job": "Hold the bag toward the camera", "adaptation_reason": "改为手提展示"}]
            draft = {"shots": rows, "facts_exhausted": False, "density_reason": ""}
            vlm_review.write_json(film / automation.PLAN_NAME, {"shots": [
                {**row, **job} for row, job in zip(rows, jobs)
            ]})
            raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", draft, "codex:test", {})
            vlm_review.write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "FAIL"})
            failures = [{"issues": [f"S01: ASR meaning failed: changed words: 面 → {word}"],
                         "failure_categories": ["asr_meaning"]} for word in ("观", "半", "边")]
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": failures}})

            repair_seed = automation._prepare_vo_repair(film, state, 83)
            marker = state["vo_pronunciation_repair"]
            self.assertEqual(marker["feedback"], [
                {"id": "S01", "prior_line": rows[0]["spoken"], "repeated_misread": ["面"]},
            ])
            self.assertEqual(marker.get("protected_vo"), rows[1:])
            self.assertIs(marker.get("partial"), True)
            self.assertEqual(marker.get("visual_jobs"), jobs)
            self.assertEqual(state["stages"]["2_vo_adapt"]["status"], "pending")
            state["stages"]["5_h3"]["status"] = "fail"
            self.assertEqual(automation._prepare_vo_repair(film, state, 83), repair_seed)
            self.assertIs(state["vo_pronunciation_repair"], marker)

    def test_new_h3_misread_on_rewritten_line_gets_one_protected_followup(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import automation, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            state["stages"]["5_h3"]["status"] = "fail"
            prior_line = "看看包的正面，蝴蝶结在这儿。"
            protected = {"id": "S02", "spoken": "喜欢的拍一个。", "role": "HOST"}
            recorded = {"seed": 10056, "base_seed": 83, "partial": True, "protected_vo": [protected],
                        "feedback": [{"id": "S01", "prior_line": prior_line, "repeated_misread": ["面"]}]}
            state["vo_pronunciation_repair"] = recorded
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "FAIL"})
            failures = [{"issues": [f"S01: ASR meaning failed: changed words: 蝶 结 → {word}"],
                         "failure_categories": ["asr_meaning"]} for word in ("多 给", "特 贝", "德 格")]
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": failures}})
            rows = [{"id": "S01", "spoken": prior_line}, {"id": "S02", "spoken": protected["spoken"]}]
            jobs = [{"id": "S01", "job": "Show the bow on the bag", "adaptation_reason": "改为展示蝴蝶结"},
                    {"id": "S02", "job": "Hold the bag toward the camera", "adaptation_reason": ""}]

            def save_passing_vo():
                vlm_review.write_json(film / automation.PLAN_NAME, {"shots": [
                    {**row, **job} for row, job in zip(rows, jobs)
                ]})
                raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", {"shots": [rows[0], protected]},
                                          "codex:test", {})
                vlm_review.write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})

            save_passing_vo()
            self.assertEqual(automation._prepare_vo_repair(film, state, 83), recorded["seed"])
            self.assertIs(state["vo_pronunciation_repair"], recorded)

            rows[0]["spoken"] = "你看这个包，蝴蝶结在这儿。"
            save_passing_vo()
            repair_seed = automation._prepare_vo_repair(film, state, 83)
            self.assertNotEqual(repair_seed, recorded["seed"])
            marker = state["vo_pronunciation_repair"]
            self.assertIs(marker["followup"], True)
            self.assertIs(marker["partial"], True)
            self.assertEqual(marker["protected_vo"], [protected])
            self.assertEqual(marker.get("visual_jobs"), jobs)
            self.assertEqual(marker["feedback"], [
                {"id": "S01", "prior_line": rows[0]["spoken"], "repeated_misread": ["蝶结"]},
            ])
            self.assertEqual(state["stages"]["2_vo_adapt"]["status"], "pending")

            state["stages"]["5_h3"]["status"] = "fail"
            rows[0]["spoken"] = "你看包上的花饰。"
            save_passing_vo()
            failure = {"issues": ["S01: ASR meaning failed: changed words: 花饰 → 发式"],
                       "failure_categories": ["asr_meaning"]}
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": [failure, failure]}})
            self.assertEqual(automation._prepare_vo_repair(film, state, 83), repair_seed)
            self.assertIs(state["vo_pronunciation_repair"], marker)

    def test_later_shot_gets_first_protected_repair_but_cannot_retry_the_same_misread(self):
        from copy import deepcopy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import asr_verify, automation, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            state["vo_pronunciation_repair"] = {
                "seed": 20029, "base_seed": 83, "partial": True, "followup": True,
                "feedback": [{"id": "S02", "prior_line": "看看这只包。", "repeated_misread": ["只"]}],
            }
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            state["stages"]["5_h3"]["status"] = "fail"
            spoken = "正面这个口袋很好找。"
            rows = [{"id": f"S{n:02}", "spoken": line, "role": "HOST"} for n, line in enumerate(
                ("包拿给你看。", "这个包挺轻。", spoken, "喜欢的拍一个。"), 1)]
            jobs = [{"id": row["id"], "job": job, "adaptation_reason": ""} for row, job in zip(rows, (
                "Lift the bag", "Hold it with one hand", "Point to the front pocket", "Hold the bag up"))]

            def save_vo():
                vlm_review.write_json(film / automation.PLAN_NAME, {"shots": [
                    {**row, **job} for row, job in zip(rows, jobs)
                ]})
                raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", {"shots": rows}, "codex:test", {})
                vlm_review.write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})

            def failure(issues):
                return {"issues": issues, "failure_categories": ["asr_meaning"]}

            failures = {"S01": [failure(["changed words: 包 → 跑"])] * 2,
                        "S02": [failure(["changed words: 轻 → 金"])] * 2,
                        "S03": []}
            # Use non-near onset misreads (正→蓝/黑). Same-onset pairs like 正→缝 are
            # forgiven by mild ASR acoustic-near policy and would PASS.
            for heard in ("蓝", "黑"):
                result = asr_verify.compare_meaning(spoken, f"{heard}面这个口带很好找。", strict_additions=True)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["homophones_accepted"], ["袋→带"])
                self.assertEqual(result["issues"], [f"changed words: 正 → {heard}"])
                failures["S03"].append(failure(result["issues"]))
            added_word = asr_verify.compare_meaning(spoken, "正面这个口带要很好找。", strict_additions=True)
            self.assertEqual(added_word["verdict"], "FAIL")
            self.assertIn("added spoken words: 要", added_word["issues"])
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": failures})
            save_vo()

            with patch.object(pipeline, "_validate_stage", return_value=[]), patch.object(automation, "ask") as ask:
                repair_seed = automation._prepare_vo_repair(film, state, 83)
                self.assertNotEqual(repair_seed, 20029)
                marker = state["vo_pronunciation_repair"]
                self.assertEqual(marker["feedback"], [{"id": "S03", "prior_line": spoken, "repeated_misread": ["正"]}])
                self.assertEqual(marker["repaired_shot_ids"], ["S02", "S03"])
                self.assertEqual(marker["protected_vo"], rows[:2] + rows[3:])
                self.assertEqual(marker["accepted"], ["S01"])
                self.assertEqual(marker["visual_jobs"], jobs)
                self.assertIs(marker["partial"], True)
                self.assertIs(marker["followup"], True)
                self.assertEqual([state["stages"][s]["status"] for s in pipeline.STAGE_ORDER[:5]],
                                 ["pass", "pending", "pending", "pending", "pending"])

                rows[2]["spoken"] = "这个口袋就在正面。"
                save_vo()
                failures["S03"] = [failure(["changed words: 正 → 缝"])] * 2
                vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": failures})
                for stage in pipeline.STAGE_ORDER[1:4]:
                    state["stages"][stage]["status"] = "pass"
                state["stages"]["5_h3"]["status"] = "fail"
                pipeline.refresh_locks(state)
                pipeline.save(film, state)
                state = pipeline.load(film)
                before = deepcopy(state)

                self.assertEqual(automation._prepare_vo_repair(film, state, 83), repair_seed)
                self.assertEqual(state, before)
                ask.assert_not_called()

    def test_pronunciation_feedback_includes_carry_failures_for_the_same_shot(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from replica_pipeline import automation, vlm_review

        worn = "frame 4: The worn bag bottom is at or below the waist."
        carry = "frame 5: scale.carry=unnatural"
        attempts = [
            {"issues": [f"S01: ASR meaning failed: changed words: 只 → 种; VLM video review failed: {worn}, {carry}"],
             "failure_categories": ["asr_meaning", "worn_rule", "carry_pose", "captions"]},
            {"issues": ["S01: ASR meaning failed: changed words: 只 → 則; VLM video review failed: " + worn],
             "failure_categories": ["asr_meaning", "worn_rule"]},
        ]
        with TemporaryDirectory() as directory:
            film = Path(directory)
            spoken = "我已经背上了。来看看这只包。"
            vlm_review.write_json(film / automation.PLAN_NAME,
                                  {"shots": [{"id": sid, "spoken": spoken} for sid in ("S01", "S02")]})
            vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": attempts, "S02": attempts[:1]}})
            self.assertEqual(automation._pronunciation_feedback(film), [
                {"id": "S01", "prior_line": spoken, "repeated_misread": ["只"],
                 "visual_conflicts": ["carry_pose", "worn_rule"], "visual_evidence": [f"{worn}, {carry}", worn]},
            ])

    def test_autorun_repairs_repeated_h3_misreads_in_process_at_most_once(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, pipeline, vlm_review

        for assemble, second_failure in ((False, False), (True, False), (False, True)):
            with self.subTest(assemble=assemble, second_failure=second_failure), TemporaryDirectory() as directory:
                film = Path(directory)
                runs, h3_seeds = [], []
                ref = film / automation.REPORT_NAME
                original_seed = 83

                def execute(film, stage, *, seed, **kwargs):
                    runs.append(stage)
                    if stage == "2_vo_adapt" and h3_seeds:
                        report = automation.read_strict_json(ref)
                        self.assertEqual(report["verdict"], "RUNNING")
                        self.assertNotIn("failure_stage", report)
                        self.assertEqual(report["stages"]["2_vo_adapt"], {"status": "running", "attempts": 2})
                        self.assertEqual(report["stages"]["5_h3"], {"status": "pending", "attempts": 1})
                        if assemble:
                            self.assertEqual(report["stages"]["6_assemble"], {"status": "pending", "attempts": 0})
                    if stage != "5_h3":
                        return
                    h3_seeds.append(seed)
                    self.assertLessEqual(len(h3_seeds), 2)
                    if len(h3_seeds) == 1 or second_failure:
                        vlm_review.write_json(film / automation.PLAN_NAME,
                                              {"shots": [{"id": "S01", "spoken": "来看看这只包。"}]})
                        attempt = {"issues": ["S01: ASR meaning failed: changed words: 只 → 种"],
                                   "failure_categories": ["asr_meaning"]}
                        vlm_review.write_json(film / "qa/SHOT-FAILURES.json", {"shots": {"S01": [attempt, attempt]}})
                        raise automation.StageFailure(f"H3 misread on pass {len(h3_seeds)}", "asr_meaning")

                with patch.object(automation, "_run_stage", side_effect=execute), \
                        patch.object(automation, "generation_attempt_counts",
                                     side_effect=lambda film, seed: {"S01": 4 if seed == original_seed else 1}), \
                        patch.object(pipeline, "_validate_stage", return_value=[]), \
                        patch.object(automation, "_prepare_vo_repair", wraps=automation._prepare_vo_repair) as prepare:
                    result = automation.autorun(film, closeness="other", through_stage=5, resume_after=0,
                                                assemble=assemble, seed=original_seed)

                self.assertEqual(result["verdict"], "FAIL" if second_failure else "PASS", result)
                self.assertEqual(automation.read_strict_json(ref), result)
                self.assertEqual(prepare.call_count, 1)
                state = pipeline.load(film)
                repair = state["vo_pronunciation_repair"]
                self.assertEqual(h3_seeds, [original_seed, repair["seed"]])
                self.assertNotEqual(h3_seeds[0], h3_seeds[1])
                self.assertEqual(runs, pipeline.STAGE_ORDER[:5] + pipeline.STAGE_ORDER[1:6 if assemble else 5])
                self.assertEqual(result["stages"]["1_read_source"]["attempts"], 1)
                for stage in pipeline.STAGE_ORDER[1:5]:
                    self.assertEqual(result["stages"][stage]["attempts"], 2)
                self.assertEqual(result["stages"]["5_h3"]["shot_attempts"], {"S01": 1})
                archived = automation.read_strict_json(film / repair["archive"] / ref.name)
                self.assertEqual(archived["verdict"], "FAIL")
                self.assertEqual(archived["reason"], "H3 misread on pass 1")
                self.assertEqual(archived["stages"]["5_h3"]["shot_attempts"], {"S01": 4})
                if second_failure:
                    self.assertEqual(result["failure_stage"], "5_h3")
                    self.assertEqual(result["reason"], "H3 misread on pass 2")
                    self.assertEqual(state["stages"]["5_h3"]["status"], "fail")
                else:
                    self.assertNotIn("reason", result)
                    self.assertNotIn("failure_categories", result["stages"]["5_h3"])
                    self.assertEqual(state["stages"]["5_h3"]["status"], "pass")

    def test_autorun_allows_vo_repair_for_a_different_exhausted_shot(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from replica_pipeline import automation, h3_submit, pipeline, vlm_review

        with TemporaryDirectory() as directory:
            film = Path(directory)
            seed = 83
            rows = [{"id": sid, "spoken": line, "job": "Show the product.", "adaptation_reason": ""}
                    for sid, line in (("S01", "看看这个"), ("S02", "旋开盖子"), ("S03", "看看内壁"))]
            vlm_review.write_json(film / automation.PLAN_NAME, {"shots": rows})
            vlm_review.write_json(film / "tasks/S01.task.json", {"acceptance": "PASS"})
            h3_seeds = []

            def execute(film, stage, *, seed, **kwargs):
                if stage != "5_h3":
                    return
                h3_seeds.append(seed)
                if len(h3_seeds) == 3:
                    return
                sid, original, heard = (("S02", "旋", "全") if len(h3_seeds) == 1 else ("S03", "壁", "必"))
                if sid == "S03":
                    vlm_review.write_json(film / "tasks/S02.task.json", {"acceptance": "PASS"})
                failures = [{"issues": [f"changed words: {original} → {heard}"], "failure_categories": ["asr_meaning"]}] * 4
                vlm_review.write_json(film / h3_submit.FAILURES_NAME, {"shots": {sid: failures}})
                raise automation.StageFailure(f"{sid}: H3 attempts exhausted", "asr_meaning",
                                              evidence={"h3_exhaustion": {"ok": False, "shot": sid, "attempts": failures}})

            with patch.object(automation, "_run_stage", side_effect=execute), \
                    patch.object(automation, "_prior_vo_response", return_value={"shots": rows}), \
                    patch.object(automation, "generation_attempt_counts", return_value={}), \
                    patch.object(pipeline, "_validate_stage", return_value=[]):
                result = automation.autorun(film, closeness="other", seed=seed)
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(h3_seeds, [seed, seed + 9973, seed + 2 * 9973])
            repair = pipeline.load(film)["vo_pronunciation_repair"]
            self.assertEqual(repair["repaired_shot_ids"], ["S02", "S03"])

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
