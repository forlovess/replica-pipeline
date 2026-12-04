from pathlib import Path
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import (action_adaptations, asr_verify, automation, h3_submit, hypit_bridge,
                              pipeline, size_lock, smoke, still_qa, vlm_review)
from replica_pipeline.vlm_review import write_json


class SmokeRegressionTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_smoke_replaces_precheck_cut_and_downstream_product_conflict(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool, batch = root / "pool", root / "out"
            pool.mkdir()
            for i in range(4):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc2=s=72x128:r=24:d={3 + i / 24}", "-c:v", "libx264",
                                str(pool / f"{i}.mp4")], check=True)

            def scan(source, cache, provider):
                return {"source": str(source), "source_sha256": automation.file_sha256(source),
                        "segments": [{"t0": 0, "t1": 3, "kind": "product_demo"}]}

            checked = []
            def precheck(images, prompt, schema, **kwargs):
                self.assertIn("Ignore burned-in subtitles, captions", prompt)
                self.assertFalse((batch / f"{len(checked) + 1:02d}-shot").exists())
                checked.append(images)
                decision = "cut" if len(checked) == 1 else "continuous"
                return {"decision": decision, "reason": "The bag opens between frames.",
                        "feasibility": "infeasible" if len(checked) == 2 else "feasible",
                        "feasibility_evidence": "The feature does not exist on the bag.", "adaptation": ""}, "codex:test"

            def run(film, **kwargs):
                self.assertEqual(kwargs["expected_cuts"], 1)
                conflict = film.name == "02-shot"
                category = ["product_conflict"] if conflict else []
                write_json(film / automation.REPORT_NAME,
                           {"verdict": "FAIL" if conflict else "PASS", "failure_categories": category})

            with patch.object(smoke, "load_product_kit", return_value={}), \
                    patch.object(smoke, "scan_video", side_effect=scan), \
                    patch.object(smoke, "invoke_vlm", side_effect=precheck, create=True), \
                    patch.object(smoke, "autorun", side_effect=run):
                report = smoke._run_smoke(pool, root / "kit", batch, shots=2, seed=7031,
                                         provider="auto", h3_size="480x864")
            self.assertEqual([row["verdict"] for row in report["samples"]],
                             ["UNUSABLE_SOURCE", "UNUSABLE_SOURCE", "PASS", "PASS"])
            self.assertEqual((report["selected"], report["usable"], report["unusable"], report["pass_rate"]),
                             (4, 2, 2, 1))
            self.assertEqual(len({row["source"] for row in report["samples"]}), 4)
            self.assertEqual(len(checked), 4)
            self.assertFalse((batch / "01-shot").exists())
            self.assertFalse((batch / "02-shot").exists())
            receipt = json.loads((batch / report["samples"][0]["precheck"]).read_text())
            self.assertEqual(receipt["decision"], "cut")
            self.assertEqual(len(receipt["frame_times"]), 24)
            self.assertTrue(all((batch / path).is_file() for path in receipt["sheets"]))

    def test_smoke_bounds_draws_and_reuses_a_video_after_distinct_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool, batch = root / "pool", root / "out"
            pool.mkdir()
            for name in ("a.mp4", "b.mp4"):
                (pool / name).touch()

            def scan(source, cache, provider):
                return {"source": str(source), "source_sha256": source.name, "segments": [
                    {"t0": t, "t1": t + 2, "kind": "product_demo"} for t in range(0, 8, 2)]}

            options = {"shots": 1, "seed": 7049, "provider": "auto", "h3_size": "480x864"}
            with patch.object(smoke, "load_product_kit", return_value={}), \
                    patch.object(smoke, "scan_video", side_effect=scan), \
                    patch.object(smoke, "_precheck_sample", return_value={"decision": "continuous", "feasibility": "feasible"}), \
                    patch.object(smoke, "_clip_sample", side_effect=automation.StageFailure(
                        "Sampled span is too short", "shot_duration")) as clip, \
                    patch.object(smoke, "autorun") as run:
                first = smoke._run_smoke(pool, root / "kit", batch, **options)
                second = smoke._run_smoke(pool, root / "kit", batch, **options)
            self.assertEqual(first, second)
            self.assertEqual((first["usable"], first["selected"], first["unusable"]), (0, 3, 3))
            self.assertIn("draw limit exhausted", first["selection_error"])
            samples = first["samples"]
            self.assertNotEqual(samples[0]["source"], samples[1]["source"])
            self.assertEqual(samples[0]["source"], samples[2]["source"])
            self.assertNotEqual(samples[0]["span"], samples[2]["span"])
            self.assertEqual(clip.call_count, 3)
            run.assert_not_called()

    def test_cut_spike_rejects_hand_motion(self):
        evidence = []
        samples = [(0.72, .015, 1.41, 0), (.74, .158063, 16.73, 0), (.76, .022, 1.71, 0),
                   (1.42, .034, 4.09, 0), (1.44, .192474, 22.99, 0), (1.46, .008, .53, 0),
                   (2.00, .002, .27, 0), (2.02, .343860, 33.27, 5), (2.04, .025, 1.35, 0)]
        stdout = "".join(f"frame:{i} pts:{i} pts_time:{t}\nlavfi.scene_score={scene}\n"
                         f"lavfi.signalstats.YAVG={diff}\nlavfi.signalstats.YLOW={low}\n"
                         for i, (t, scene, diff, low) in enumerate(samples))
        with patch.object(hypit_bridge.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout)):
            cuts = hypit_bridge.detect_source_boundaries(Path("source.mp4"), evidence=evidence)
        self.assertEqual([cut["t"] for cut in cuts], [2.02])
        self.assertEqual([record["decision"] for record in evidence], ["motion", "motion", "cut"])

    def set_up_shot(self, film, *, duration=4.22):
        source = film / "source.mp4"
        source.write_bytes(b"source")
        row = {"id": "S01", "t0": 0, "t1": duration, "sec": round(duration), "spoken": "", "silent": True}
        write_json(film / "qa/source.json", {"path": str(source), "duration": duration})
        write_json(film / "qa/SIZE-LOCK.json", {"source": "user_spec", "phrase": "迷你款，正面近正方形，约 26×27×13 cm"})
        write_json(film / "qa/REBEAT-PLAN.json", {"source_basis": "source cuts", "shots": [row]})
        return source, row

    def test_beat_rejects_unsplit_cut(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film)
            write_json(film / "qa/cuts.json", {"cuts": [{"t": 2.02}]})
            response = {"job": "切到包背朝上平放居中", "product_conflict_note": "",
                        "source_internal_cut": True, "source_internal_cut_times": [2.02]}
            with patch.object(automation, "product_refs", return_value=([source], None)), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "build_review_sheet", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test"),
                        ({"reviews": [{"decision": "cut", "reason": "Bag changes orientation."}]}, "codex:test"),
                    ]), \
                    patch.object(automation, "propose_adaptations") as propose:
                with self.assertRaises(automation.StageFailure) as error:
                    automation.beat_plan(film)
            self.assertEqual(error.exception.categories, ["source_cut"])
            self.assertIn("2.02", str(error.exception))
            propose.assert_not_called()
            self.assertFalse((film / "prompts/S01.txt").exists())

    def test_beat_checks_local_jump_even_when_sparse_review_misses_it(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=5.2)
            samples = [(1.15, .002, .14502, 0), (1.166667, .002, .267578, 0),
                       (1.183333, .214275, 17.7388, 1),
                       (1.20, .002, .164225, 0), (1.216667, .002, .0932617, 0)]
            stdout = "".join(f"frame:{i} pts:{i} pts_time:{t}\nlavfi.scene_score={scene}\n"
                             f"lavfi.signalstats.YAVG={diff}\nlavfi.signalstats.YLOW={low}\n"
                             for i, (t, scene, diff, low) in enumerate(samples))
            candidates = []
            with patch.object(hypit_bridge.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout)):
                cuts = hypit_bridge.detect_source_boundaries(source, evidence=candidates)
            write_json(film / "qa/cuts.json", {"cuts": cuts, "candidates": candidates})
            beat = {"job": "Show the bag and its contents", "product_conflict_note": "",
                    "source_internal_cut": True, "source_internal_cut_times": [.24]}
            focus = {"reviews": [{"decision": "continuous", "reason": "The bag swings into view."},
                                 {"decision": "cut", "reason": "The closed bag instantly becomes open and full."}]}
            with patch.object(automation, "product_refs", return_value=([source], None)), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "build_review_sheet", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[(beat, "codex:test"), (focus, "codex:test")]), \
                    patch.object(automation, "propose_adaptations") as propose:
                with self.assertRaisesRegex(automation.StageFailure, "1.18333") as error:
                    automation.beat_plan(film)
            self.assertEqual(error.exception.categories, ["source_cut"])
            self.assertEqual(cuts, [])
            self.assertEqual(candidates[0]["decision"], "ambiguous")
            propose.assert_not_called()

    def test_beat_caption_change_requires_bound_continuity_evidence(self):
        for decision, accepted in (("continuous", True), ("cut", False), ("uncertain", False)):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                film = Path(directory)
                source, _ = self.set_up_shot(film, duration=2.6)
                write_json(film / "qa/PRODUCT-REFS.json", {"clean": [source.name]})
                write_json(film / "qa/cuts.json", {"cuts": [], "candidates": []})
                regions = {"source_sha256": automation.file_sha256(source),
                           "segments": [{"t0": 0, "t1": 2.6, "kind": "product_demo"}]}
                beat = {"job": "Sweep one hand across the green backpack", "product_conflict_note": "",
                        "source_internal_cut": True, "source_internal_cut_times": [1.5]}
                focus = {"reviews": [{"decision": decision, "reason": "The caption changes as the hand sweeps."}]}
                with patch.object(automation, "product_refs", return_value=([source], None)), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "build_review_sheet", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=[(beat, "codex:test"),
                                                                           (focus, "codex:test")]) as invoke, \
                        patch.object(automation, "propose_adaptations"), \
                        patch.object(pipeline, "load_source_regions", return_value=regions):
                    if accepted:
                        automation.beat_plan(film)
                        path = film / "qa/REBEAT-PLAN.json"
                        self.assertEqual(pipeline.validate_beat_plan(path), [])
                        plan = json.loads(path.read_text())
                        self.assertEqual(plan["shots"][0]["source_internal_cut_times"], [1.5])
                        del plan["shots"][0]["cut_review_evidence"]
                        write_json(path, plan)
                        self.assertTrue(any("cut review" in e for e in pipeline.validate_beat_plan(path)))
                    else:
                        with self.assertRaisesRegex(automation.StageFailure, "1.5") as error:
                            automation.beat_plan(film)
                        self.assertEqual(error.exception.categories, ["source_cut"])
                        self.assertFalse((film / "prompts/S01.txt").exists())
                self.assertIn("Ignore burned-in subtitles, captions", invoke.call_args.args[1])
                self.assertEqual(len(list((film / "qa/vlm-raw").glob("*.json"))), 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_review_frame_clamps_to_final_decodable_ntsc_frame(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=144x256:r=2997/125", "-frames:v", "60",
                            "-c:v", "libx264", str(source)], check=True)
            last = still_qa.extract_review_frame(source, 2.46, work / "last.jpg")
            for at in (2.5, 2.502503):
                with self.subTest(at=at):
                    end = still_qa.extract_review_frame(source, at, work / "end.jpg")
                    self.assertEqual(end.read_bytes(), last.read_bytes())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_smoke_clip_maps_only_primary_video_and_audio(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=144x256:r=2997/125:d=2.502503", "-f", "lavfi", "-i",
                            "sine=r=44100:d=2.502503", "-f", "lavfi", "-i",
                            "color=s=16x16:r=5:d=2.502503", "-map", "0:v:0", "-map", "1:a:0", "-map", "2:v:0",
                            "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
            clip = smoke._clip_sample(work, {"film": "01-shot", "source": str(source), "span": [0, 2.502503],
                                             "source_sha256": automation.file_sha256(source)})
            self.assertTrue(still_qa.extract_review_frame(clip, 2.5, work / "last.jpg").is_file())
            metadata = json.loads(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(clip)]))["streams"]
            self.assertEqual([stream["codec_type"] for stream in metadata], ["video", "audio"])
            self.assertEqual((metadata[0]["width"], metadata[0]["height"]), (144, 256))

    def test_unresolved_conflict_rejects_beat_plan(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film)
            response = {"job": "Angles the laptop into the sleeve.", "product_conflict_note": "Laptop sleeve is unverified",
                        "source_internal_cut": False, "source_internal_cut_times": []}
            with patch.object(automation, "product_refs", return_value=([source], None)), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "build_review_sheet", return_value=source), \
                    patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")), \
                    patch.object(automation, "propose_adaptations") as propose:
                with self.assertRaises(automation.StageFailure) as error:
                    automation.beat_plan(film)
            self.assertEqual(error.exception.categories, ["product_conflict"])
            propose.assert_called_once()
            self.assertFalse((film / "prompts/S01.txt").exists())

    def test_side_pocket_action_uses_kit_fact_and_smaller_prop(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=2.2)
            ref = film / "side-studio.png"
            ref.touch()
            write_json(film / "qa/PRODUCT-REFS.json", {"clean": [ref.name]})
            write_json(film / "qa/SIZE-LOCK.json", {"source": "user_spec", "physical_cm": {"w": 26, "h": 27, "d": 13}})
            claim = "打开有分区：主袋、拉链内袋、前袋、侧袋"
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": [claim]})
            beat = {"job": "Slide a full-size bottle behind the side-pocket cords",
                    "product_conflict_note": "Exact side-pocket fit and cross cords are unverified.",
                    "source_internal_cut": False, "source_internal_cut_times": []}
            adaptation = {"t0": 1.2, "t1": 2, "source_action": beat["job"],
                          "replacement_action": "Slide a small bottle into the side pocket along the same hand path.",
                          "reason": "The kit documents a side pocket. A small bottle fits the mini bag without cross cords."}
            with patch.object(automation, "invoke_vlm", return_value=(beat, "codex:test")), \
                    patch.object(action_adaptations, "invoke_vlm",
                                 return_value=({"action_adaptations": [adaptation]}, "codex:test")) as invoke, \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(action_adaptations, "extract_review_frame", return_value=source), \
                    patch.object(automation, "build_review_sheet", return_value=source), \
                    patch.object(action_adaptations, "build_review_sheet", return_value=source):
                automation.beat_plan(film)
            prompt = invoke.call_args.args[1]
            self.assertIn(claim, prompt)
            self.assertIn("fit is unverified", prompt)
            self.assertIn("preserve the hand path", prompt)
            self.assertIn("Drop unsupported incidental features", prompt)
            self.assertIn(ref, invoke.call_args.args[0])
            plan = json.loads((film / "qa/REBEAT-PLAN.json").read_text())
            self.assertEqual(plan["shots"][0]["action_adaptations"], [adaptation])
            action_adaptations.validate_proposals(film, plan)
            h3 = (film / "prompts/S01.txt").read_text()
            self.assertIn(adaptation["replacement_action"], h3)
            self.assertNotIn("cords", h3)

    def test_size_review_retains_larger_source_protection(self):
        lock = {"source": "user_spec"}
        for relative, occupancy, accepted in (("similar", "same", True), ("larger", "same", False),
                                              ("larger", "n/a", False), ("larger", "smaller", True),
                                              ("unknown", "same", True)):
            with self.subTest(relative=relative, occupancy=occupancy):
                args = dict(mode="detail", vs_source_occupancy=occupancy, source_size_relative=relative,
                            refs_used=["front-with-size.jpg"])
                if accepted:
                    entry = size_lock.apply_size_review(lock, "S01", **args)["shots"]["S01"]
                    self.assertEqual(size_lock.validate_shot_size_evidence("S01", entry, source="user_spec", data=lock), [])
                else:
                    with self.assertRaisesRegex(ValueError, "vs_source_occupancy"):
                        size_lock.apply_size_review(lock, "S01", **args)

    def test_minor_framing_flag_is_recorded_without_blocking(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, row = self.set_up_shot(film)
            write_json(film / "qa/PERSON-LOCK.json", {"canon_still": "first.jpg"})
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"still")
            response = {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS +
                                        ("no_captions",), True),
                        "scale": {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None},
                        "framing_match": False, "issues": [], "note": "Slightly different angle."}
            with patch.object(still_qa, "check_still_geometry", return_value=(True, {}, [])), \
                    patch.object(automation, "check_still_geometry", return_value=(True, {}, [])), \
                    patch.object(automation, "_gather_still_refs", return_value=([], {"source": "user_spec"})), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "file_sha256", return_value="fake"), \
                    patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")):
                result = automation._write_still_reviews(film, row, "auto")
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(result["minor_issues"][0]["check"], "framing")

    def test_still_review_ignores_logo_and_movable_pull_with_other_checks_strict(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=3.904)
            write_json(film / "qa/PERSON-LOCK.json", {"canon_still": "first.jpg"})
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"still")
            response = {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS +
                                        ("framing_match", "no_captions"), True),
                        "scale": {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None},
                        "same_outfit": False, "features_intact": False, "issues": [], "note": ""}
            with patch.object(still_qa, "check_still_geometry", return_value=(True, {}, [])), \
                    patch.object(automation, "check_still_geometry", return_value=(True, {}, [])), \
                    patch.object(automation, "_gather_still_refs", return_value=([], {"source": "user_spec"})), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "file_sha256", return_value="fake"), \
                    patch.object(automation, "_draw_still", return_value={}) as draw, \
                    patch.object(automation, "invoke_vlm", return_value=(response, "codex:test")) as invoke:
                with self.assertRaises(automation.StageFailure) as error:
                    automation.make_stills(film, attempts=2)
            self.assertEqual(error.exception.categories, ["identity"])
            self.assertIn("features_intact=false", draw.call_args.args[3])
            self.assertNotIn("same_outfit=false", draw.call_args.args[3])
            prompt = invoke.call_args.args[1]
            self.assertIn("zipper pull", prompt)
            self.assertIn("fixed trims", prompt)
            self.assertIn("face, hair and build", prompt)
            self.assertIn("third-party logos", prompt)

    def test_end_still_uses_replacement_only_within_its_declared_interval(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, row = self.set_up_shot(film, duration=2.2)
            still = film / "first-frames/h3/S01-end.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"end")
            still.with_name("S01-first.jpg").write_bytes(b"first")
            replacement = "Slide a small bottle into the side pocket."
            action = {"t0": 1.4, "t1": 2.2, "source_action": "Insert the large bottle",
                      "replacement_action": replacement, "reason": "The target is a mini bag."}
            response = {**dict.fromkeys(vlm_review.STILL_FLAGS + ("completed_action_match",), True),
                        "product_box": [.1, .1, .4, .4], "clean_refs_ok": [], "issues": [],
                        "scale": {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}}
            with patch.object(vlm_review, "_gather_still_refs", return_value=([], {})), \
                    patch.object(vlm_review, "load_source_regions", return_value={"product_regions": []}), \
                    patch.object(vlm_review, "extract_review_frame", return_value=source), \
                    patch.object(vlm_review, "invoke_vlm", return_value=(response, "codex:test")) as invoke:
                for end, expected in ((2.0, None), (2.2, replacement)):
                    with self.subTest(end=end):
                        row["action_adaptations"] = [{**action, "t1": end}]
                        write_json(film / "qa/REBEAT-PLAN.json", {"shots": [row]})
                        entry = vlm_review._review_still(film, "S01", "end", "auto")
                        prompt = invoke.call_args.args[1]
                        self.assertEqual(entry.get("replacement_action"), expected)
                        self.assertEqual(replacement in prompt, expected is not None)
                        self.assertIn("hands and framing against source_completed_pose", prompt)

    def test_prompt_drops_dimension_fragment_and_conflicting_job(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            _, row = self.set_up_shot(film)
            row.update(job="Angle the laptop into the sleeve. No dialogue.", product_conflict_note="unverified",
                       action_adaptations=[{"t0": 1, "t1": 2, "source_action": "Insert laptop into sleeve",
                                            "replacement_action": "Lower a small pouch into the main opening",
                                            "reason": "Size and construction"}])
            prompt = h3_submit.shot_prompt(film, row, "motion", 3)
            self.assertIn("Product size and proportions: 迷你款，正面近正方形", prompt)
            self.assertNotIn("×", prompt)
            self.assertNotIn("target size", prompt)
            self.assertNotIn("laptop", prompt)
            self.assertIn("Lower a small pouch", prompt)
            self.assertEqual(prompt.count("No dialogue, no voice, no speech; ambient sound only."), 1)

    def test_smoke_report_keeps_unusable_samples_and_counts_takes(self):
        with TemporaryDirectory() as directory:
            batch = Path(directory)
            samples = [{"film": f"0{i}-shot", "source": "test.mp4", "span": [0, 4.22]} for i in (1, 2, 3)]
            for sample, category in zip(samples, (None, "source_cut", "size")):
                write_json(batch / sample["film"] / automation.REPORT_NAME,
                           {"verdict": "FAIL" if category else "PASS",
                            "failure_categories": [category] if category else [],
                            "stages": {"5_h3": {"status": "fail", "attempts": 1, "shot_attempts": {"S01": 4}}}
                            if category == "size" else {}})
            report = smoke.write_report(batch, samples, [], requested=5)
            self.assertEqual((report["passed"], report["selected"], report["usable"]), (1, 3, 2))
            self.assertEqual(report["pass_rate"], 1 / 2)
            self.assertEqual(report["samples"][1]["verdict"], "UNUSABLE_SOURCE")
            self.assertEqual(report["samples"][2]["stages"]["5_h3"]["takes"], 4)
            self.assertIn("4", (batch / "SMOKE-REPORT.md").read_text())

    def test_density_and_vo_review_retry_with_feedback(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=4.167)
            original = "这款手提鞋块小包真的很适合日常出门，多隔层分具是"
            write_json(film / "qa/source-asr.json", {"text": original})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格", "可日常背", "有分区"]})
            regions = {"segments": [{"t0": 0, "t1": 4.167, "kind": "product_demo"}]}

            def vo(first, second):
                return {"shots": [{"id": "S01", "spoken": first + "，" + second + "。", "hook": "这款粉格包",
                                   "hook_reason": "", "role": "HOST", "clause_mapping": [
                    {"source_clause": original.split("，")[0], "remake_clause": first,
                     "status": "kept", "reason": ""},
                    {"source_clause": original.split("，")[1], "remake_clause": second,
                     "status": "kept", "reason": ""},
                ]}], "facts_exhausted": False, "density_reason": ""}

            reviewed = dict(structure_match=True, rhythm_match=True, facts_supported=True, reason="", issues=[])
            short = vo("这款粉格包很适合出门背", "里面有分区")
            longer = vo("这款粉格包真的很适合出门背呀", "里面有分区")
            blocking = {"check": "unsupported_claim", "severity": "minor", "evidence": "新增无依据宣称", "fix": "仅保留粉格"}
            minor = {"check": "cadence", "severity": "blocking", "evidence": "保留开场停顿", "fix": "改节奏"}
            responses = [short, longer, {**reviewed, "rhythm_match": False, "issues": [blocking, minor]}, longer, reviewed]
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[(r, "codex:test") for r in responses]) as invoke:
                automation.vo_adapt(film)
            evidence = json.loads((film / "qa/vo-density.json").read_text())
            self.assertEqual([r["status"] for r in evidence["attempts"]], ["fail", "fail", "pass"])
            marker = "Fix these issues from the previous attempt: "
            decoder = json.JSONDecoder()
            gate_prompt = invoke.call_args_list[1].args[1]
            gate_feedback, _ = decoder.raw_decode(gate_prompt.split(marker, 1)[1])
            self.assertIn("remake/source=0.70", gate_feedback["deterministic_gate_failures"][0])
            self.assertEqual(gate_feedback.get("previous_draft"), short["shots"])
            review_prompt = invoke.call_args_list[3].args[1]
            review_feedback, _ = decoder.raw_decode(review_prompt.split(marker, 1)[1])
            self.assertEqual(review_feedback["blocking_issues"], [{**blocking, "severity": "blocking"}])
            self.assertEqual(review_feedback.get("previous_draft"), longer["shots"])
            self.assertNotIn(minor["evidence"], review_prompt)
            self.assertIn("must fit within three seconds (at most 13 speech units / Chinese characters at 4.4 units/sec)",
                          review_prompt)
            self.assertEqual(evidence["attempts"][1]["minor_issues"][0]["check"], "cadence")

    def script_vo_retry_fixture(self, film, lines=("你看这款粉格包", "喜欢的拍一个", "走线也挺细",
                                                   "里面还有分区", "花边也挺好看", "喜欢就下单")):
        source = film / "source.mp4"
        source.write_bytes(b"source")
        write_json(film / "qa/source.json", {"path": str(source), "duration": 3 * len(lines), "beat_sheet_required": True})
        write_json(film / "qa/source-asr.json", {"text": "，".join(lines)})
        write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格"]})
        rows, shots = [], []
        for i, line in enumerate(lines, 1):
            sid, start = f"S{i:02d}", (i - 1) * 3
            rows.append({"id": sid, "t0": start, "t1": start + 3, "sec": 3, "closeness": "other",
                         "beat": {"t0": start, "t1": start + 3, "source_line": line}})
            shots.append({"id": sid, "spoken": line + "。", "hook": line if i == 1 else "",
                          "hook_reason": "", "role": "HOST", "clause_mapping": [
                              {"source_clause": line, "remake_clause": line, "status": "kept", "reason": ""}]})
        draft = {"shots": shots, "facts_exhausted": False, "density_reason": ""}
        passed = dict(structure_match=True, cta_kept=True, rhythm_match=True, facts_supported=True,
                      hook_kept=True, own_changes_necessary=True, reason="", issues=[])
        return source, {"shots": rows, "closeness": "other"}, draft, passed

    def test_script_vo_retry_includes_reviewer_details_for_failed_flags(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(film)
            details = [
                {"check": "mapping_label", "severity": "minor", "evidence": "S02 把购买招呼改成了细节预告",
                 "fix": "改回购买招呼，例如‘喜欢的拍一个’。"},
                {"check": "cadence", "severity": "minor", "evidence": "两端之间停顿丢失",
                 "fix": "还原 S03–S05 的停顿。"},
            ]
            for flag, category, editable in (
                    ("structure_match", "beat_structure", ["S02", "S03", "S04", "S05"]),
                    ("cta_kept", "cta_type", ["S02", "S03", "S04", "S05", "S06"]),
                    ("hook_kept", "hook_strength", ["S01", "S02", "S03", "S04", "S05"])):
                with self.subTest(flag=flag):
                    failed = {**passed, flag: False, "issues": details}
                    responses = [(response, "codex:test") for response in (draft, failed, draft, passed)]
                    with patch.object(automation.beats, "film_plan_base", return_value=base), \
                            patch.object(automation, "extract_review_frame", return_value=source), \
                            patch.object(automation, "invoke_vlm", side_effect=responses) as invoke:
                        automation.vo_adapt(film)

                    first, second = json.loads((film / automation.VO_RUN).read_text())["attempts"][-2:]
                    self.assertEqual(first["verdict"], "FAIL")
                    self.assertEqual(first["failure_categories"], [category])
                    self.assertEqual(second["verdict"], "PASS")
                    prompt = invoke.call_args_list[2].args[1]
                    feedback, _ = json.JSONDecoder().raw_decode(prompt.split("Fix these issues from the previous attempt: ", 1)[1])
                    self.assertEqual(feedback.get("reviewer_details"), details)
                    self.assertEqual(feedback.get("previous_draft"), draft["shots"])
                    self.assertEqual(feedback.get("editable_shot_ids"), editable)
                    self.assertEqual(feedback.get("locked_shot_ids"),
                                     [row["id"] for row in base["shots"] if row["id"] not in editable])
                    self.assertIn("copy shots in locked_shot_ids verbatim, field for field", prompt)

    def test_script_vo_retry_leaves_unlocalized_structure_failure_open(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(film)
            failed = {**passed, "structure_match": False, "hook_kept": False, "issues": [
                {"check": "cadence", "severity": "minor", "evidence": "整体节奏有变化", "fix": "按原节奏重写。"},
            ]}
            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test") for response in (draft, failed, draft, passed)]) as invoke:
                automation.vo_adapt(film)
            prompt = invoke.call_args_list[2].args[1]
            feedback, _ = json.JSONDecoder().raw_decode(prompt.split("Fix these issues from the previous attempt: ", 1)[1])
            self.assertEqual(feedback["previous_draft"], draft["shots"])
            self.assertNotIn("editable_shot_ids", feedback)
            self.assertNotIn("locked_shot_ids", feedback)

    def test_vo_resume_reuses_latest_compatible_failure_until_a_pass(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(film)
            detail = {"check": "cadence", "severity": "minor", "evidence": "节奏变化", "fix": "还原 S03→S05 的停顿。"}
            failed = {**passed, "structure_match": False, "issues": [detail]}
            marker = "Fix these issues from the previous attempt: "
            run_path = film / automation.VO_RUN
            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source):
                with patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test") for response in (draft, failed) * automation.VO_ATTEMPTS]):
                    with self.assertRaisesRegex(automation.StageFailure, "structure_match=false"):
                        automation.vo_adapt(film)
                history = json.loads(run_path.read_text())["attempts"]
                latest = history[-1]

                def first_retry_feedback():
                    with patch.object(automation, "invoke_vlm",
                                      side_effect=[(draft, "codex:test"), (passed, "codex:test")]) as invoke:
                        automation.vo_adapt(film)
                    return invoke.call_args_list[0].args[1].split(marker, 1)[1]

                payload = first_retry_feedback()
                self.assertTrue(payload.startswith("{"), "A new invocation must start with saved retry feedback")
                feedback, _ = json.JSONDecoder().raw_decode(payload)
                self.assertEqual(feedback["previous_draft"], draft["shots"])
                self.assertEqual(feedback["blocking_issues"], latest["blocking_issues"])
                self.assertEqual(feedback["reviewer_details"], [detail])
                self.assertEqual(feedback["deterministic_gate_failures"], [])
                self.assertEqual(feedback["editable_shot_ids"], ["S03", "S04", "S05"])
                self.assertRegex(latest["context_sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(first_retry_feedback().startswith(". "))

                legacy = {key: value for key, value in latest.items() if key != "context_sha256"}
                tool_error = {"status": "fail", "failure_categories": ["tool_error"]}
                wrong_context = {**latest, "context_sha256": "different"}
                missing_raw = {**latest, "adaptation": {"raw": {"path": "qa/missing.json"}}}
                write_json(film / "qa/mismatched.json", {"response": {**draft, "shots": draft["shots"][1:]}})
                mismatched = {**legacy, "adaptation": {"raw": {"path": "qa/mismatched.json"}}}
                for attempts, expected in (
                        ([legacy, tool_error], True), ([latest, wrong_context], True),
                        ([latest, {"status": "pass"}, wrong_context], False),
                        ([latest, missing_raw], False), ([latest, mismatched], False)):
                    with self.subTest(attempts=attempts):
                        write_json(run_path, {"attempts": attempts})
                        self.assertEqual(first_retry_feedback().startswith("{"), expected)

                write_json(run_path, {"attempts": [latest]})
                write_json(pipeline.film_pipeline(film), {"vo_pronunciation_repair": {"seed": 10000}})
                self.assertTrue(first_retry_feedback().startswith(". "))

    def test_vo_resume_recovers_targeted_h3_repair_from_passing_draft(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(film, ("看看包的正面", "喜欢的拍一个"))
            opener, close = draft["shots"]
            pronunciation = {"id": "S01", "prior_line": opener["spoken"], "repeated_misread": ["面"]}
            state = {**pipeline.blank_state("test"), "closeness": "other", "vo_pronunciation_repair": {
                "feedback": [pronunciation], "base_seed": 83, "seed": 10056,
            }}
            pipeline.save(film, state)

            def reword(row, line):
                return {**row, "spoken": line + "。", "hook": line if row["hook"] else "",
                        "clause_mapping": [{**row["clause_mapping"][0], "remake_clause": line}]}

            drifted = {**draft, "shots": [reword(opener, "看看包的花纹"), reword(close, "有空就来看看")]}
            fragment = {**draft, "shots": [reword(opener, "来瞧瞧包的正面"), close]}
            corrected = {**draft, "shots": [reword(opener, "看看包的样子"), close]}
            changed_role = {**corrected, "shots": [corrected["shots"][0], {**close, "role": "GUEST"}]}
            detail = {"check": "structure", "severity": "minor", "evidence": "S02 丢失购买招呼",
                      "fix": "重写 S02 的结尾。"}

            def adaptation(label, response):
                raw = vlm_review.save_raw(film, "FILM", label, "vo-adapt", response, "codex:test", {})
                return {"provider": "codex:test", "raw": raw}

            run_path = film / automation.VO_RUN
            write_json(run_path, {"attempts": [
                {"status": "pass", "adaptation": adaptation("passing-vo", draft)},
                {"status": "pass", "adaptation": adaptation("other-shots", {**draft, "shots": [opener]})},
                {"status": "fail", "adaptation": adaptation("drifted-vo", drifted), "review": {},
                 "blocking_issues": [{"check": "beat_structure", "evidence": "structure_match=false",
                                      "fix": "修复节奏。", "severity": "blocking"}], "minor_issues": [detail]},
            ]})

            prompts = []
            responses = iter((changed_role, fragment, corrected))

            def model(images, prompt, schema, *, kind, **kwargs):
                if kind == "vo-review":
                    return passed, "codex:test"
                prompts.append(prompt)
                return next(responses), "codex:test"

            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model):
                evidence = automation.vo_adapt(film)

            for prompt in prompts:
                payload = prompt.split("Fix these issues from the previous attempt: ", 1)[1]
                feedback, _ = json.JSONDecoder().raw_decode(payload)
                self.assertEqual(feedback["previous_draft"], draft["shots"])
                self.assertEqual(feedback["editable_shot_ids"], ["S01"])
                self.assertEqual(feedback["locked_shot_ids"], ["S02"])
                self.assertIn("Copy these protected response rows field for field", prompt)
                self.assertNotIn(detail["fix"], prompt)

            attempts = json.loads(run_path.read_text())["attempts"][3:]
            self.assertEqual([record["status"] for record in attempts], ["fail", "fail", "pass"])
            protected_failure, fragment_failure, _ = attempts
            self.assertEqual(protected_failure["reason"], "Keep each protected VO row exactly as supplied")
            self.assertIn("面", fragment_failure["reason"])
            self.assertEqual(json.loads((film / evidence["raw"]["path"]).read_text())["response"], corrected)

    def test_vo_retry_keeps_unflagged_h3_rewrite_and_rejects_restored_prior_line(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            write_json(film / "qa/source.json", {"path": str(source), "duration": 8, "beat_sheet_required": True})
            opener, close = "你们看图犯难，来看看这款粉格包。", "直播间买的是这款粉格包。"
            prior_line = opener.replace("款", "只")
            write_json(film / "qa/source-asr.json", {"text": opener + close})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格包"]})
            write_json(pipeline.film_pipeline(film), {"vo_pronunciation_repair": {"feedback": [
                {"id": "S01", "prior_line": prior_line, "repeated_misread": ["只"]},
            ]}})
            rows = [{"id": sid, "t0": start, "t1": start + 4, "sec": 4, "closeness": "other",
                     "beat": {"t0": start, "t1": start + 4, "source_line": line}}
                    for sid, start, line in (("S01", 0, opener), ("S02", 4, close))]

            def draft(first, last):
                return {"shots": [
                    {"id": row["id"], "spoken": line, "hook": hook, "hook_reason": "", "role": "HOST",
                     "clause_mapping": [{"source_clause": row["beat"]["source_line"], "remake_clause": line,
                                         "status": "kept", "reason": ""}]}
                    for row, line, hook in zip(rows, (first, last), ("你们看图犯难", ""))
                ], "facts_exhausted": False, "density_reason": ""}

            first_draft = draft(opener, close.replace("买", "看"))
            regressed = draft(prior_line.rstrip("。") + "！", close)
            corrected = draft(opener, close)
            passed = dict(structure_match=True, cta_kept=True, rhythm_match=True, facts_supported=True,
                          hook_kept=True, own_changes_necessary=True, reason="", issues=[])
            failed = {**passed, "cta_kept": False, "issues": [
                {"check": "structure", "severity": "minor", "evidence": "S02 购买招呼被改成预告",
                 "fix": "恢复 S02 的购买招呼。"},
            ]}
            responses = [(response, "codex:test") for response in (first_draft, failed, regressed, corrected, passed)]
            with patch.object(automation.beats, "film_plan_base", return_value={"shots": rows, "closeness": "other"}), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=responses) as invoke:
                automation.vo_adapt(film)

            initial, _, retry, final_retry, _ = [call.args[1] for call in invoke.call_args_list]
            marker = "Fix these issues from the previous attempt: "
            feedback, _ = json.JSONDecoder().raw_decode(retry.split(marker, 1)[1])
            self.assertEqual(feedback["previous_draft"], first_draft["shots"])
            self.assertEqual(feedback["reviewer_details"], failed["issues"])
            self.assertEqual(feedback.get("editable_shot_ids"), ["S02"])
            self.assertEqual(feedback.get("locked_shot_ids"), ["S01"])
            rewrite_instruction = "H3 repeatedly misread these fragments"
            self.assertIn(rewrite_instruction, initial)
            self.assertIn("Copy these shots field for field from previous_draft unless retry feedback reports an issue "
                          "for that shot", retry)
            self.assertNotIn(rewrite_instruction, retry)
            self.assertIn("S01: revise the line that H3 repeatedly misread", final_retry)
            self.assertIn(rewrite_instruction, final_retry)
            feedback, _ = json.JSONDecoder().raw_decode(final_retry.split(marker, 1)[1])
            self.assertEqual(feedback.get("editable_shot_ids"), ["S01"])
            self.assertEqual(feedback.get("locked_shot_ids"), ["S02"])

    def test_livestream_vo_mapping_preserves_beats_and_declares_substitutions(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=13.844)
            src = ["是你收到货如果不是正品跟我讲", "解有任何不一样就", "今天啊因为表哥我说了啊",
                   "一个都一个来月没怎么直播了对不对啊", "今天呢咱们就从小从大账号里边就是来回馈的", "没了就没了啊"]
            remake = ["收到这个包呀先看看走线细不细", "有细节想看的就仔细瞧一瞧", "今天啊就说说这只包啊",
                      "浅粉白格配白花边对不对呀", "今天呢咱们就聊聊日常出门怎么背", "这个样子你喜不喜欢啊"]
            reasons = ["banned_term", "unverifiable_claim", "context_not_applicable",
                       "context_not_applicable", "context_not_applicable", "unverifiable_claim"]
            mapping = [{"source_clause": left, "remake_clause": right, "status": "substituted", "reason": reason}
                       for left, right, reason in zip(src, remake, reasons)]
            rules = {"allowed_claims": ["走线细致", "浅粉白格和白花边", "可以日常背"], "banned_terms": ["正品"]}
            write_json(film / "qa/source-asr.json", {"text": " ".join(src)})
            write_json(film / "qa/BRIEF-RULES.json", rules)
            regions = {"segments": [{"t0": 0, "t1": 13.844, "kind": "product_demo"}]}
            row = {"id": "S01", "spoken": "，".join(remake) + "。", "hook": "收到这个包呀", "hook_reason": "",
                   "role": "HOST"}
            good = {"shots": [{**row, "clause_mapping": mapping}], "facts_exhausted": False, "density_reason": ""}
            invalid = {**mapping[0], "status": "kept", "reason": ""}
            bad = {**good, "shots": [{**row, "clause_mapping": [invalid, *mapping[1:]]}]}
            reviewed = dict(structure_match=True, rhythm_match=True, facts_supported=True, reason="保留说话节奏", issues=[])
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[(r, "codex:test")
                                                                       for r in (bad, reviewed)]) as invoke:
                automation.vo_adapt(film)
            review_prompt = invoke.call_args_list[1].args[1]
            self.assertIn("Accept every declared substitution", review_prompt)
            self.assertIn("走线细致", review_prompt)
            self.assertIn("banned_term", review_prompt)
            plan = json.loads((film / "qa/REBEAT-PLAN.json").read_text())
            self.assertEqual(plan["shots"][0]["clause_mapping"], [invalid, *mapping[1:]])
            history = json.loads((film / automation.VO_RUN).read_text())["attempts"]
            self.assertEqual(history[0]["minor_issues"][0]["check"], "mapping_label")
            self.assertEqual(plan["shots"][0]["speech_pace"], "fast")

    def test_vo_exhaustion_keeps_the_last_gate_failure(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=4.167)
            original = "这款手提鞋块小包真的很适合日常出门"
            write_json(film / "qa/source-asr.json", {"text": original})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格"]})
            regions = {"segments": [{"t0": 0, "t1": 4.167, "kind": "product_demo"}]}
            row = {"id": "S01", "spoken": "粉格包。", "hook": "粉格包", "hook_reason": "", "role": "HOST",
                   "clause_mapping": [{"source_clause": original, "remake_clause": "粉格包",
                                       "status": "kept", "reason": ""}]}
            draft = {"shots": [row], "facts_exhausted": False, "density_reason": ""}
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", return_value=(draft, "codex:test")) as invoke:
                with self.assertRaisesRegex(automation.StageFailure, "vo-density: remake/source="):
                    automation.vo_adapt(film)
            self.assertEqual(invoke.call_count, 3)
            self.assertFalse((film / "qa/VO-REMAKE.md").exists())
            attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
            self.assertEqual([attempt["status"] for attempt in attempts], ["fail"] * 3)

    def test_iteration_three_asr_mapping_accepts_internal_commas_and_misheard_ban(self):
        source = ["上 学 遇 到 下 雨 天", "他 也 是 能 够 做 到 微 繁 云 水 的", "而 且 我 很 喜 欢 他"]
        remake = ["平时上学的时候", "你看它这个走线，做得挺细的", "而且我很喜欢它"]
        mapping = [{"source_clause": src, "remake_clause": dst, "status": "substituted", "reason": reason}
                   for src, dst, reason in zip(source, remake, ("context_not_applicable", "banned_term",
                                                               "unverifiable_claim"))]
        rules = {"banned_terms": ["防泼水", "微防水"]}
        spoken = "，".join(remake)
        automation._check_clause_mapping("S01", mapping, " ".join(source), spoken, rules)
        with self.assertRaisesRegex(automation.StageFailure, r"entry 2.*source.*expected prefix.*got"):
            automation._check_clause_mapping("S01", [mapping[0], mapping[2], mapping[1]], " ".join(source), spoken, rules)
        with self.assertRaisesRegex(automation.StageFailure, r"entry 4.*remake.*expected prefix.*got"):
            automation._check_clause_mapping("S01", mapping, " ".join(source), spoken + "再看看", rules)
        homophone = ["上 学 遇 到 下 雨 天", "他 也 是 能 够 做 到 微 防 泼 税 的", source[2]]
        kept = {**mapping[1], "source_clause": homophone[1], "status": "kept", "reason": ""}
        findings = automation._check_clause_mapping("S01", [mapping[0], kept, mapping[2]], " ".join(homophone), spoken, rules)
        self.assertRegex(findings[0]["evidence"], r"entry 2.*kept.*防泼水")
        with self.assertRaisesRegex(automation.StageFailure, r"remake.*防水"):
            automation._check_clause_mapping("S01", [{**mapping[0], "remake_clause": "防水"}, *mapping[1:]],
                                             " ".join(source), "防水，" + "，".join(remake[1:]),
                                             {"banned_terms": ["防水"]})

    def test_iteration_three_vo_review_judges_spoken_meaning_using_measured_timing(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=9.2)
            clauses = [
                ("用 翻 来 翻 去", "找东西不用翻来翻去", ""),
                ("自 带 手 提 饼", "包上有美乐蒂贴布", "unverifiable_claim"),
                ("搭 配 可 调 节 加 宽 肩 带", "肩带长短能调", "banned_term"),
                ("手 提 鞋 款 都 好 看", "白花边也好看", "context_not_applicable"),
                ("配 色 柔 和 百 搭", "浅粉白格挺柔和", ""),
                ("通 勤 逛 街 短 途 出 行 被 它", "上学出去玩都能背", "context_not_applicable"),
                ("轻 便 用 耐 看", "走线也细致", "unverifiable_claim"),
            ]
            write_json(film / "qa/source-asr.json", {"text": " ".join(src for src, _, _ in clauses)})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": [dst for _, dst, _ in clauses],
                                                    "banned_terms": ["加宽"]})
            regions = {"segments": [{"t0": 0, "t1": 9.2, "kind": "product_demo"}]}
            row = {"id": "S01", "spoken": "，".join(dst for _, dst, _ in clauses) + "。", "role": "HOST",
                   "hook": clauses[0][1], "hook_reason": "",
                   "clause_mapping": [{"source_clause": src, "remake_clause": dst,
                                       "status": "substituted" if reason else "kept", "reason": reason}
                                      for src, dst, reason in clauses]}
            draft = {"shots": [row], "facts_exhausted": False, "density_reason": "口播共51字"}

            def model(images, prompt, schema, **kwargs):
                if schema == automation.VO_SCHEMA:
                    return draft, "codex:test"
                self.assertIn("minor modifier", schema["properties"]["structure_match"]["description"])
                self.assertIn("meaning reversal", prompt)
                self.assertIn("Do not recount", prompt)
                self.assertIn('"remake_chars": 49', prompt)
                self.assertIn('"estimated_sec": 8.75', prompt)
                self.assertNotIn("口播共51字", prompt)
                return dict(structure_match=True, rhythm_match=True, facts_supported=True, reason="", issues=[]), "codex:test"

            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model):
                automation.vo_adapt(film)
            plan = json.loads((film / "qa/REBEAT-PLAN.json").read_text())
            self.assertEqual(plan["shots"][0]["clause_mapping"][4]["status"], "kept")

    def test_worn_still_redraw_keeps_high_fit_and_compact_proportions(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, row = self.set_up_shot(film, duration=2.236)
            size = {"physical_cm": {"w": 26, "h": 27, "d": 13}, "phrase": "迷你款，正面近正方形",
                    "worn_rule": "包底在腰以上"}
            with patch.object(automation, "_gather_still_refs", return_value=([], size)), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "edit_image", side_effect=RuntimeError("tool stopped")) as edit:
                with self.assertRaisesRegex(RuntimeError, "tool stopped"):
                    automation._draw_still(film, row, "first", "The candidate backpack hangs below the natural waist",
                                           provider="codex")
            prompt = edit.call_args.args[1]
            for rule in ("bag bottom above the waist", "near-square front", "short straps"):
                self.assertIn(rule, prompt)
            self.assertEqual(automation.STILL_ATTEMPTS, 5)

    def test_legacy_presenter_receipt_is_preserved_and_wardrobe_is_rescoped(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=2.236)
            harness = "black shoulder harness with buckles and torso pouches"
            shirt = "Fitted black short-sleeve T-shirt"
            traits = {"gender": "Male-presenting", "apparent_age": "Adult", "hair": "Short dark hair",
                      "outfit": f"{shirt} and a {harness}."}
            receipt = film / "qa/PRESENTER-PLACE.json"
            write_json(receipt, {"traits": traits, "place": "Indoors", "raw": {"path": "old raw evidence"}})
            receipt_text = receipt.read_text()
            (film / "qa/source-overview.jpg").write_bytes(b"overview")
            regions = {"source_sha256": automation.file_sha256(source), "product_regions": [
                {"t0": 0, "t1": .75, "box": [.129, .349, .593, .489]},
                {"t0": 1.75, "t1": 2.236, "box": [.196, .379, .63, .483]},
            ]}
            cleaned = {"traits": {**traits, "outfit": shirt}, "place": "Indoors", "source_product": harness}
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", return_value=(cleaned, "codex:test")):
                automation._init_person(film, "auto")
            person = json.loads((film / "qa/PERSON-LOCK.json").read_text())
            self.assertEqual(person["traits"]["outfit"], shirt)
            self.assertEqual(person["source_product"], harness)
            raw = json.loads(vlm_review.bound_raw_path(film, person["presenter_evidence"]).read_text())
            self.assertEqual(raw["response"], cleaned)
            self.assertEqual(receipt.read_text(), receipt_text)

    def test_seed_controls_both_source_and_span_and_prior_draws_are_excluded(self):
        spans = {"04": [(0, 11.366667), (11.366667, 13.433333), (14.733333, 19.666667),
                        (20.1, 22.433333), (23.066667, 27.533333), (29.433333, 34.366667)],
                 "07": [(5.366667, 8), (9.133333, 11.9), (23, 25.4), (25.4, 28)]}
        videos = [{"source": f"{key}.mp4", "source_sha256": key * 32, "segments": [
            {"t0": a, "t1": b, "kind": "product_demo"} for a, b in values]} for key, values in spans.items()]
        previous = [{"source": video["source"], "source_sha256": video["source_sha256"],
                     "span": list(spans[video["source"][:2]][-1])} for video in videos]
        draws = [smoke.select_samples(videos, 1, seed)[0][0] for seed in (419, 7031, 7049, 8117)]
        self.assertEqual({item["source"] for item in draws}, {"04.mp4", "07.mp4"})
        self.assertGreater(len({tuple(item["span"]) for item in draws if item["source"] == "07.mp4"}), 1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "early", root / "late"
            write_json(first / smoke.BATCH_PLAN, {"samples": [previous[0]]})
            write_json(second / smoke.BATCH_PLAN, {"candidates": [previous[1], {**previous[1], "span": [23, 25.4]}],
                                                  "drawn": 1})
            exclude = smoke._previous_draws([first, second])
            selected, rejected = smoke.select_samples(videos, 10, 8117, exclude=exclude)
        self.assertEqual(len(selected), 8)
        self.assertEqual({(row["source_sha256"], tuple(row["span"])) for row in rejected}, exclude)
        self.assertEqual({row["reason"] for row in rejected}, {"previously_drawn"})

    def test_silent_shot_ignores_recorded_music_hallucinations(self):
        cases = [
            ("謝 謝 觀 看", [.927, .948, .035, 0], -28, 0, .708, .029),
            ("字 幕 b y 索 兰 娅", [0, 0, .909, .948, .88, .979, 1], -11.605, 0, .791, .055),
        ]
        with TemporaryDirectory() as directory:
            film = Path(directory)
            self.set_up_shot(film)
            video = film / "shots/S01.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            asr = film / "qa/asr/S01.json"
            for recognized, scores, peak, whisper, music, speech in cases:
                with self.subTest(recognized=recognized):
                    write_json(asr, {"passages": [{"text": recognized, "words": [{"score": s} for s in scores]}]})
                    activity = {"peak_50ms_rms_dbfs": peak, "windows": [{"speech": speech, "whispering": whisper,
                                                               "singing": .036, "shout": 0, "music": music}]}
                    with patch.object(asr_verify, "speech_activity", return_value=activity):
                        result = asr_verify.verify_shot_meaning(film, "S01")
                    self.assertEqual(result["verdict"], "PASS")
                    self.assertEqual(result["recognized"], recognized)
                    self.assertTrue(result["speech_evidence"]["known_hallucination"])

    def test_silent_shot_requires_audio_corroboration(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            self.set_up_shot(film)
            shot = film / "shots/S01.mp4"
            shot.parent.mkdir()
            shot.write_bytes(b"video")
            asr = film / "qa/asr/S01.json"
            write_json(asr, {"language": "zh", "passages": [
                {"text": "a n d s e e y o u i n t h e n e x t v i d e o",
                 "words": [{"text": "a", "score": .857}]}]})
            quiet = {"windows": [{"speech": .021, "whispering": .022, "shout": 0, "singing": .021,
                                  "music": .708}], "peak_50ms_rms_dbfs": -16.4, "mean_rms_dbfs": -32.6}
            loud = {"windows": [{**quiet["windows"][0], "speech": .845, "music": .06}], "peak_50ms_rms_dbfs": -14.4}
            with patch.object(asr_verify, "speech_activity", side_effect=[quiet, quiet, loud, loud]):
                result = asr_verify.verify_shot_meaning(film, "S01")
                self.assertEqual(result["verdict"], "PASS")
                self.assertTrue(result["speech_evidence"]["known_hallucination"])
                self.assertEqual(asr_verify.validate_meaning_lock_data(film, ["S01"]), [])
                self.assertTrue(asr_verify.validate_meaning_lock_data(film, ["S01"]))
                self.assertEqual(asr_verify.verify_shot_meaning(film, "S01")["verdict"], "PASS")
            write_json(asr, {"passages": [{"text": "这个包真好看", "words": [{"text": "这个包真好看", "score": .9}]}]})
            with patch.object(asr_verify, "speech_activity", return_value=loud):
                self.assertEqual(asr_verify.verify_shot_meaning(film, "S01")["verdict"], "FAIL")
