from pathlib import Path
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import (action_adaptations, asr_verify, automation, h3_submit, hypit_bridge,
                              pipeline, review_policy, size_lock, smoke, still_qa, vlm_review)
from replica_pipeline.vlm_review import write_json


def short_line_asr(prefix="都", *, fragment_end=.273, fragment_score=.5):
    words = [
        {"word": prefix, "start": .031, "end": .132, "score": .801},
        {"word": "看", "start": .15, "end": .23, "score": .95},
        {"word": "一", "start": .233, "end": fragment_end, "score": fragment_score},
        {"word": "下", "start": .29, "end": .4, "score": .95},
        {"word": "包", "start": .41, "end": .6, "score": .95},
        {"word": "面", "start": .61, "end": .8, "score": .95},
    ]
    return {"passages": [{"text": " ".join(word["word"] for word in words), "words": words}]}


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
                    patch.object(automation, "invoke_vlm", side_effect=[(beat, "codex:test"), (focus, "codex:test")] * 2), \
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
                responses = [(beat, "codex:test"), (focus, "codex:test")]
                with patch.object(automation, "product_refs", return_value=([source], None)), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "build_review_sheet", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=responses * (1 if accepted else 2)) as invoke, \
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
                self.assertEqual(len(list((film / "qa/vlm-raw").glob("*.json"))), 2 if accepted else 4)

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
            self.assertEqual(propose.call_count, 2)
            self.assertFalse((film / "prompts/S01.txt").exists())

    def test_side_pocket_action_uses_kit_fact_and_smaller_prop(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, _ = self.set_up_shot(film, duration=2.2)
            write_json(film / "qa/cuts.json", {"cuts": []})
            write_json(film / "qa/source-regions.json", {
                "source_sha256": automation.file_sha256(source), "text_regions": [], "product_regions": [],
                "segments": [{"t0": 0, "t1": 2.2, "kind": "product_demo"}],
            })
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
            self.assertIn("Product size and proportions: Mini size near-square front panel", prompt)
            self.assertNotIn("×", prompt)
            self.assertEqual(__import__("replica_pipeline.script_lint", fromlist=["non_dialogue_cjk"])
                             .non_dialogue_cjk(prompt), [])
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
            source, _ = self.set_up_shot(film, duration=5.0)
            original = "这款手提鞋块小包真的很适合日常出门，多隔层分具是"
            write_json(film / "qa/source-asr.json", {"text": original})
            write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格", "可日常背", "有分区"]})
            regions = {"segments": [{"t0": 0, "t1": 5.0, "kind": "product_demo"}]}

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
            self.assertIn("must fit within three seconds (at most 13.2 pronunciation units at 4.4 units/sec)",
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

    def test_meaning_ignores_only_short_low_score_asr_fragments(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01", "beat": {}, "spoken": "看下包面。"}]})
            video = film / "shots/S01.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            asr = film / "qa/asr/S01.json"
            unfiltered_issues = ["excessive speech edit distance", "number or negation changed",
                                 "added spoken words: 都", "added spoken words: #1"]
            for prefix, end, score, expected in (
                ("", .273, .5, []),
                ("都", .273, .5, ["added spoken words: 都"]),
                ("都", .283, .5, unfiltered_issues),
                ("都", .273, .51, unfiltered_issues),
            ):
                with self.subTest(prefix=prefix, end=end, score=score):
                    write_json(asr, short_line_asr(prefix, fragment_end=end, fragment_score=score))
                    result = asr_verify.verify_shot_meaning(film, "S01", asr_path=asr)
                    self.assertEqual(result["verdict"], "FAIL" if expected else "PASS")
                    self.assertIn("一", result["recognized"])
                    self.assertEqual(result["issues"], expected)

    def test_meaning_keeps_short_low_score_numeral_in_scripted_line(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            spoken = "一眼就能看出来，走线再细一点。"
            write_json(film / automation.PLAN_NAME, {"shots": [{"id": "S01", "beat": {}, "spoken": spoken}]})
            video = film / "shots/S01.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            asr = film / "qa/asr/S01.json"
            write_json(asr, {"passages": [{"text": spoken, "words": [
                {"word": "一眼就能看出来，走线再细"},
                {"word": "一", "start": 5.687, "end": 5.727, "score": .5},
                {"word": "点。"},
            ]}]})

            result = asr_verify.verify_shot_meaning(film, "S01", asr_path=asr)

            self.assertEqual(result["issues"], [])
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ["S01"]), [])

    def test_autorun_silences_only_short_rewritten_shots_with_consistent_added_speech(self):
        # MAX_ATTEMPTS is 3 — exhaustion fixtures must use exactly that many consistent adds.
        for sec, prefixes, resumed in ((.9, "都都都", True), (.9, "都都都", False),
                                        (1, "都都都", True), (1.2, "都都都", True),
                                        (.9, "都都就", True)):
            with self.subTest(sec=sec, prefixes=prefixes, resumed=resumed), TemporaryDirectory() as directory:
                film = Path(directory)
                sid, seed, repaired_seed = "S02", 83, 10056
                source, base, draft, passed = self.script_vo_retry_fixture(
                    film, ("你看这款粉格包", "看下包面", "喜欢的拍一个"))
                base["source_basis"] = "beat sheet"
                for row in base["shots"]:
                    row["beat"]["shot_size"] = "medium"
                base["shots"][1].update(sec=sec, t1=3 + sec)
                base["shots"][1]["beat"]["t1"] = 3 + sec
                write_json(film / automation.beats.SHEET, {})
                write_json(film / "qa/SIZE-LOCK.json", {"physical_cm": {"w": 20, "h": 30, "d": 10}})
                write_json(film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"], "size_diagram": "diagram.jpg"})
                for rel in ("product.jpg", "diagram.jpg", "first-frames/h3/S02-first.jpg",
                            "shots/S01.mp4", "qa/voice-lock/S01-voice.wav"):
                    asset = film / rel
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    asset.write_bytes(rel.encode())
                # Accepted HOST bank so later-shot prompt rebuild during silent repair can verify.
                write_json(film / "qa/VOICE-LOCK.json", {"roles": {"HOST": {
                    "source_shot": "S01",
                    "source_sha256": automation.file_sha256(film / "shots/S01.mp4"),
                    "wav": "qa/voice-lock/S01-voice.wav",
                    "wav_sha256": automation.file_sha256(film / "qa/voice-lock/S01-voice.wav"),
                }}})
                state = {**pipeline.blank_state("test"), "closeness": "other"}
                state["vo_pronunciation_repair"] = {
                    "base_seed": seed, "seed": repaired_seed, "repaired_shot_ids": [sid],
                    "feedback": [{"id": sid, "prior_line": "看看包面。", "repeated_added_word": "都",
                                  "repeated_misread": []}],
                }
                for stage in pipeline.STAGE_ORDER[:4]:
                    state["stages"][stage]["status"] = "pass"
                if resumed:
                    state["stages"]["5_h3"]["status"] = "fail"
                pipeline.save(film, state)
                plan_path = film / automation.PLAN_NAME
                with patch.object(automation.beats, "film_plan_base", side_effect=lambda _: json.loads(json.dumps(base))), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=[(draft, "codex:test"), (passed, "codex:test")]):
                    # The draft here is the already-approved rewrite.
                    with patch.object(pipeline, "load", return_value={"vo_pronunciation_repair": {}}):
                        automation.vo_adapt(film)
                plan = json.loads(plan_path.read_text())
                for row in plan["shots"]:
                    row["generation_mode"] = {"mode": "beat"}
                jobs = {"shots": [{"id": row["id"], "job": "Show the front of the bag.", "adaptation_reason": ""}
                                  for row in plan["shots"]]}
                job_inputs = {**automation._beat_job_inputs(film, plan["shots"]),
                              "image_sha256": [automation.file_sha256(film / "product.jpg")]}
                raw = vlm_review.save_raw(film, "FILM", "passing-jobs", "beat-jobs", jobs, "codex:test", job_inputs)
                automation._apply_beat_jobs(plan, jobs, {"provider": "codex:test", "raw": raw})
                write_json(plan_path, plan)
                row = plan["shots"][1]
                meta = h3_submit._generation_inputs(film, row, beat_version=9)[3]
                prompt = film / f"prompts/{sid}.txt"
                prompt.parent.mkdir()
                prompt.write_text(h3_submit.shot_prompt(film, row, "beat", 2) + "\n")
                active = film / f"shots/{sid}.mp4"
                task_path = film / f"tasks/{sid}.task.json"
                attempts, rejected = [], []
                for slot, prefix in enumerate(prefixes):
                    active.parent.mkdir(exist_ok=True)
                    active.write_bytes(f"rejected video {slot}".encode())
                    digest = automation.file_sha256(active)
                    task = {**meta, "shot": sid, "task_id": f"rejected-{slot}", "state": "DOWNLOADED",
                            "sha256": digest, "acceptance": "FAIL", "duration_requested": sec,
                            "seed": repaired_seed + slot * 1000, "failure_categories": ["asr_meaning"],
                            "generation": {"base_seed": repaired_seed, "attempt": slot}}
                    write_json(task_path, task)
                    write_json(film / f"qa/asr/{sid}.json", {**short_line_asr(prefix), "video_sha256": digest})
                    meaning = asr_verify.verify_shot_meaning(film, sid)
                    self.assertEqual(meaning["verdict"], "FAIL")
                    issues = [f"{sid}: ASR meaning failed: excessive speech edit distance"]
                    item = h3_submit.archive_current_shot(
                        film, sid, issues=issues, clear_active=slot < h3_submit.MAX_ATTEMPTS - 1)
                    rejected.append(item["task"])
                    attempts.append({"seed": task["seed"], "candidate": item["video"], "task_id": task["task_id"],
                                     "issues": issues, "failure_categories": ["asr_meaning"]})
                failure = {"ok": False, "shot": sid, "attempts": attempts, "prompt_sha256": meta["prompt_sha256"]}

                def exhausted():
                    write_json(film / h3_submit.FAILURES_NAME, {"shots": {sid: attempts}})
                    return failure

                if resumed:
                    exhausted()
                original_validate = pipeline._validate_stage

                def validate(film, stage, **kwargs):
                    return original_validate(film, stage, **kwargs) if stage in pipeline.STAGE_ORDER[1:3] else []

                def generate(film, *, base_seed, provider, **_kwargs):
                    self.assertEqual(base_seed, repaired_seed)
                    updated_rows = json.loads(plan_path.read_text())["shots"]
                    updated = updated_rows[1]
                    if not updated["silent"]:
                        return exhausted()
                    self.assertEqual(updated["spoken"], "")
                    self.assertEqual(updated["job"], row["job"])
                    self.assertEqual(updated["sec"], row["sec"])
                    self.assertFalse(active.exists())
                    self.assertFalse(task_path.exists())
                    self.assertIn("Dialogue: none.", prompt.read_text())
                    self.assertNotIn("<d>", prompt.read_text())
                    new_prompt, _, voice, inputs = h3_submit._generation_inputs(film, updated)
                    self.assertIn("Dialogue: none.", new_prompt)
                    self.assertEqual(inputs["role"], "")
                    self.assertIsNone(voice)
                    self.assertEqual(updated_rows[2], plan["shots"][2])
                    with patch.object(h3_submit, "pipeline_require"), \
                            patch.object(h3_submit, "_check_downloaded_shot") as check:
                        self.assertIsNone(h3_submit._recheck_shot(film, updated, provider)["candidate_id"])
                    check.assert_not_called()
                    return {"ok": True, "complete": True}

                with patch.object(automation.beats, "film_plan_base", side_effect=lambda _: json.loads(json.dumps(base))), \
                        patch.object(automation, "invoke_vlm") as invoke, patch.object(h3_submit, "req") as request, \
                        patch.object(automation, "generate", side_effect=generate) as h3:
                    for stage in pipeline.STAGE_ORDER[1:3]:
                        self.assertEqual(original_validate(film, stage, record=True, state=state["stages"][stage]), [])
                    pipeline.save(film, state)
                    with patch.object(pipeline, "_validate_stage", side_effect=validate):
                        result = automation.autorun(film, resume_after=4 if resumed else 1)
                invoke.assert_not_called()
                request.assert_not_called()
                silent = sec < 1 and prefixes == "都都都"
                self.assertEqual(result["verdict"], "PASS" if silent else "FAIL", result)
                self.assertEqual(h3.call_count, 2 if silent != resumed else 1)
                self.assertEqual(json.loads(plan_path.read_text())["shots"][1]["silent"], silent)
                for archived in rejected:
                    self.assertEqual(json.loads((film / archived).read_text())["acceptance"], "FAIL")
                self.assertEqual(json.loads((film / "qa/H3-MEANING.json").read_text())["shots"][sid]["verdict"], "FAIL")

    def test_autorun_silences_subsecond_asr_only_exhaustion_without_vo_repair(self):
        cases = [(None, False), (None, True)] + [(problem, False) for problem in (
            "visual failure", "different prompt", "different seed", "different size",
            "stale ASR", "missing retry slot", "different active video")]
        for problem, resumed in cases:
            with self.subTest(problem=problem, resumed=resumed), TemporaryDirectory() as directory:
                film = Path(directory)
                seed, short_ids = 83, ("S26", "S27")
                source, base, draft, passed = self.script_vo_retry_fixture(film, ("看看这款", "这个", "这个"))
                base["source_basis"] = "beat sheet"
                for index, (sid, row, vo) in enumerate(zip(("S01", *short_ids), base["shots"], draft["shots"])):
                    row["id"] = vo["id"] = sid
                    row["beat"]["shot_size"] = "medium"
                    if index:
                        row["t1"] = row["beat"]["t1"] = row["t0"] + .367
                        row["sec"] = .367
                        vo["spoken"] = "这个"
                write_json(film / automation.beats.SHEET, {})
                write_json(film / "qa/SIZE-LOCK.json", {"physical_cm": {"w": 20, "h": 30, "d": 10}})
                write_json(film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"], "size_diagram": "diagram.jpg"})
                for rel in ("product.jpg", "diagram.jpg", "first-frames/h3/S26-first.jpg",
                            "first-frames/h3/S27-first.jpg", "shots/S01.mp4", "qa/voice-lock/S01-voice.wav"):
                    asset = film / rel
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    asset.write_bytes(rel.encode())
                write_json(film / "qa/VOICE-LOCK.json", {"roles": {"HOST": {
                    "source_shot": "S01",
                    "source_sha256": automation.file_sha256(film / "shots/S01.mp4"),
                    "wav": "qa/voice-lock/S01-voice.wav",
                    "wav_sha256": automation.file_sha256(film / "qa/voice-lock/S01-voice.wav"),
                }}})
                accepted_task = film / "tasks/S01.task.json"
                write_json(accepted_task, {"acceptance": "PASS", "task_id": "accepted"})
                original_task = accepted_task.read_bytes()
                write_json(film / "qa/H3-VISUAL-LOCK.json", {"shots": {"S01": {"status": "PASS"}}})
                state = {**pipeline.blank_state("test"), "closeness": "other"}
                for stage in pipeline.STAGE_ORDER[:4]:
                    state["stages"][stage]["status"] = "pass"
                pipeline.save(film, state)
                plan_path = film / automation.PLAN_NAME

                with patch.object(automation.beats, "film_plan_base", side_effect=lambda _: json.loads(json.dumps(base))), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=[(draft, "codex:test"), (passed, "codex:test")]):
                    automation.vo_adapt(film)
                plan = json.loads(plan_path.read_text())
                for row in plan["shots"]:
                    row["generation_mode"] = {"mode": "beat"}
                job = "Show the product front. The presenter says “这个”."
                jobs = {"shots": [{"id": row["id"], "job": job if row["id"] in short_ids else "Show the product.",
                                  "adaptation_reason": ""} for row in plan["shots"]]}
                job_inputs = {**automation._beat_job_inputs(film, plan["shots"]),
                              "image_sha256": [automation.file_sha256(film / "product.jpg")]}
                raw = vlm_review.save_raw(film, "FILM", "passing-jobs", "beat-jobs", jobs, "codex:test", job_inputs)
                automation._apply_beat_jobs(plan, jobs, {"provider": "codex:test", "raw": raw})
                write_json(plan_path, plan)
                accepted_prompt = film / "prompts/S01.txt"
                accepted_prompt.parent.mkdir()
                for row in plan["shots"]:
                    (accepted_prompt.parent / f"{row['id']}.txt").write_text(h3_submit.shot_prompt(film, row, "beat", 2) + "\n")
                original_prompt = accepted_prompt.read_bytes()

                def exhaust(row):
                    sid = row["id"]
                    video, task_path = film / f"shots/{sid}.mp4", film / f"tasks/{sid}.task.json"
                    meta = h3_submit._generation_inputs(film, row, beat_version=h3_submit.BEAT_RETRY_VERSION)[3]
                    attempts = []
                    for slot in range(h3_submit.MAX_ATTEMPTS):
                        video.write_bytes(f"{sid} video {slot}".encode())
                        digest = automation.file_sha256(video)
                        task = {**meta, "shot": sid, "task_id": f"{sid}-{slot}", "state": "NEEDS_ACCEPTANCE",
                                "download_sha256": digest, "acceptance": "FAIL", "duration_requested": row["sec"],
                                "seed": seed + slot * 1000, "failure_categories": ["asr_meaning"],
                                "generation": {"base_seed": seed, "attempt": slot}}
                        if slot == 1:
                            if problem == "visual failure":
                                task["failure_categories"].append("beat_action")
                            elif problem == "different prompt":
                                task["prompt_sha256"] = "0" * 64
                            elif problem == "different seed":
                                task["generation"]["base_seed"] += 1
                            elif problem == "different size":
                                task["h3_size"] = {"width": 720, "height": 1280}
                            elif problem == "missing retry slot":
                                task["generation"]["attempt"] = 0
                        write_json(task_path, task)
                        asr_path = film / f"qa/asr/{sid}.json"
                        write_json(asr_path, {"text": "謝謝大家" if slot % 2 else "take off", "video_sha256": digest})
                        meaning = asr_verify.verify_shot_meaning(film, sid)
                        self.assertIn("low ordered speech coverage", meaning["issues"])
                        item = h3_submit.archive_current_shot(
                            film, sid, issues=meaning["issues"], clear_active=slot < h3_submit.MAX_ATTEMPTS - 1,
                            visual_status="FAIL" if task["failure_categories"] != ["asr_meaning"] else "PASS")
                        if slot == 1 and problem == "stale ASR":
                            write_json((film / item["video"]).with_name("asr.json"), {"text": "take off", "video_sha256": "0" * 64})
                        attempts.append({"candidate": item["video"], "task_id": task["task_id"],
                                         "issues": meaning["issues"], "failure_categories": task["failure_categories"]})
                    if problem == "different active video":
                        video.write_bytes(b"other video")
                    write_json(film / h3_submit.FAILURES_NAME, {"shots": {sid: attempts}})
                    return {"ok": False, "shot": sid, "attempts": attempts, "prompt_sha256": meta["prompt_sha256"]}

                def generate(film, *, base_seed, provider, **_kwargs):
                    self.assertEqual(base_seed, seed)
                    rows = json.loads(plan_path.read_text())["shots"]
                    for row in rows[1:]:
                        sid = row["id"]
                        if not row["silent"]:
                            return exhaust(row)
                        self.assertEqual(row["job"], job)
                        self.assertEqual(row["silent_speech_repair"]["reason"], "subsecond_asr_exhausted")
                        self.assertEqual(len(row["silent_speech_repair"]["attempts"]), h3_submit.MAX_ATTEMPTS)
                        self.assertFalse((film / f"tasks/{sid}.task.json").exists())
                        self.assertFalse((film / f"shots/{sid}.mp4").exists())
                        generated = h3_submit._generation_inputs(film, row)[0]
                        for prompt in (generated, (film / f"prompts/{sid}.txt").read_text()):
                            self.assertNotRegex(prompt, r"这个|presenter says|<d>")
                            self.assertIn("Dialogue: none.", prompt)
                    return {"ok": True, "complete": True}

                original_validate = pipeline._validate_stage

                def validate(film, stage, **kwargs):
                    return original_validate(film, stage, **kwargs) if stage in pipeline.STAGE_ORDER[1:3] else []

                with patch.object(automation.beats, "film_plan_base", side_effect=lambda _: json.loads(json.dumps(base))), \
                        patch.object(automation, "generate", side_effect=generate) as h3:
                    for stage in pipeline.STAGE_ORDER[1:3]:
                        self.assertEqual(original_validate(film, stage, record=True, state=state["stages"][stage]), [])
                    if resumed:
                        exhaust(plan["shots"][1])
                        state["stages"]["5_h3"]["status"] = "fail"
                    pipeline.save(film, state)
                    with patch.object(pipeline, "_validate_stage", side_effect=validate):
                        result = automation.autorun(film, resume_after=4, seed=seed)
                    saved = pipeline.load(film)
                    self.assertEqual(original_validate(film, "3_beat_plan", state=saved["stages"]["3_beat_plan"]), [])

                self.assertEqual(result["verdict"], "PASS" if problem is None else "FAIL", result)
                # problem=None silences both short shots across generate rounds; problems retry once then stop.
                self.assertEqual(h3.call_count, (3 - resumed) if problem is None else 2)
                self.assertNotIn("vo_pronunciation_repair", saved)
                self.assertEqual(accepted_task.read_bytes(), original_task)
                self.assertEqual(accepted_prompt.read_bytes(), original_prompt)
                self.assertEqual((film / "shots/S01.mp4").read_bytes(), b"shots/S01.mp4")

    def test_autorun_repairs_repeated_added_word_only_after_exact_dialogue_exhaustion(self):
        cases = (
            ("repair", 15, (2, 3), ("都", "都"), "瞧瞧包面。", "3_beat_plan"),
            ("still contains extra word", 15, (2, 3), ("都", "都"), "都瞧瞧包面。", "2_vo_adapt"),
            ("same dialogue", 15, (2, 3), ("都", "都"), "看看包面！", "2_vo_adapt"),
            ("budget remains", 15, (0, 1), ("都", "都"), None, "5_h3"),
            ("earlier version", 9, (2, 3), ("都", "都"), None, "5_h3"),
            ("different words", 15, (2, 3), ("都", "就"), None, "5_h3"),
            ("word changes after a matching pair", 15, (1, 2, 3), ("都", "都", "就"), None, "5_h3"),
            ("multiple added characters", 15, (2, 3), ("这 都", "这 都"), None, "5_h3"),
            ("duplicate task", 15, (2, 3), ("都", "都"), None, "5_h3"),
            ("different prompts", 15, (2, 3), ("都", "都"), None, "5_h3"),
            ("additional ASR issue", 15, (2, 3), ("都", "都"), None, "5_h3"),
            ("additional category", 15, (2, 3), ("都", "都"), None, "5_h3"),
        )
        for case, version, slots, words, replacement, expected_stage in cases:
            with self.subTest(case=case), TemporaryDirectory() as directory:
                film = Path(directory)
                source, base, draft, passed = self.script_vo_retry_fixture(
                    film, ("你看这款粉格包", "看看包面", "喜欢的拍一个"))
                state = {**pipeline.blank_state("test"), "closeness": "other"}
                for stage in pipeline.STAGE_ORDER[:4]:
                    state["stages"][stage]["status"] = "pass"
                state["stages"]["5_h3"]["status"] = "fail"
                pipeline.save(film, state)

                plan = {"shots": [{**row, **vo, "job": "Show the front of the bag.", "adaptation_reason": "",
                                   "generation_mode": {"mode": "beat"}, "silent": False,
                                   "beat": {**row["beat"], "shot_size": "medium"}}
                                  for row, vo in zip(base["shots"], draft["shots"])]}
                write_json(film / automation.PLAN_NAME, plan)
                raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", draft, "codex:test", {})
                write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})
                write_json(film / "qa/SIZE-LOCK.json", {"physical_cm": {"w": 20, "h": 30, "d": 10}})
                write_json(film / "qa/PRODUCT-REFS.json", {"clean": ["product.jpg"], "size_diagram": "diagram.jpg"})
                for rel in ("product.jpg", "diagram.jpg", "first-frames/h3/S02-first.jpg", "qa/voice-lock/S01-voice.wav"):
                    asset = film / rel
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    asset.write_bytes(rel.encode())
                first, target, last = draft["shots"]
                for sid in (first["id"], last["id"]):
                    write_json(film / f"tasks/{sid}.task.json", {"acceptance": "PASS"})
                meta = h3_submit._generation_inputs(film, plan["shots"][1], beat_version=version)[3]
                failures = []
                for i, (slot, word) in enumerate(zip(slots, words)):
                    task_id = f"h3-{0 if case == 'duplicate task' else i}"
                    candidate = Path(f"shots/candidates/S02/attempt-{7 + i:03d}/S02.mp4")
                    issues = [f"S02: ASR meaning failed: added spoken words: {word}"]
                    categories = ["asr_meaning"]
                    if i and case == "additional ASR issue":
                        issues[0] += ", low ordered speech coverage"
                    if i and case == "additional category":
                        categories.append("beat_intent")
                    failures.append({"seed": 83 + slot * 1000, "candidate": str(candidate), "task_id": task_id,
                                     "issues": issues, "failure_categories": categories})
                    write_json(film / candidate.with_suffix(".task.json"), {
                        **meta, "shot": "S02", "task_id": task_id, "acceptance": "FAIL",
                        "generation": {"base_seed": 83, "attempt": slot},
                        "prompt_sha256": "a" * 64 if i and case == "different prompts" else meta["prompt_sha256"],
                    })
                    (film / candidate).write_bytes(b"rejected video")
                rejected_task = film / candidate.with_suffix(".task.json")
                write_json(film / "tasks/S02.task.json", json.loads(rejected_task.read_text()))
                write_json(film / h3_submit.FAILURES_NAME, {"shots": {"S02": failures}})

                spoken = replacement or target["spoken"]
                revised = {**target, "spoken": spoken,
                           "clause_mapping": [{**target["clause_mapping"][0], "remake_clause": spoken}]}
                proposed = {**draft, "shots": [first, revised, last]}

                def run_stage(film, stage, **kwargs):
                    if stage == "2_vo_adapt":
                        return automation.vo_adapt(film, provider=kwargs["provider"])
                    raise automation.StageFailure("Stop after checking the VO path")

                def model(images, prompt, schema, *, kind, **kwargs):
                    return (proposed if kind == "vo-adapt" else passed), "codex:test"

                with patch.object(automation.beats, "film_plan_base", return_value=base), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=model) as invoke, \
                        patch.object(pipeline, "_validate_stage", return_value=[]), \
                        patch.object(automation, "_run_stage", side_effect=run_stage):
                    result = automation.autorun(film, resume_after=1)

                self.assertEqual(result.get("failure_stage"), expected_stage, result)
                repair = pipeline.load(film).get("vo_pronunciation_repair")
                if replacement is None:
                    self.assertIsNone(repair)
                    invoke.assert_not_called()
                else:
                    item, = repair["feedback"]
                    self.assertEqual(item["id"], "S02")
                    self.assertEqual(item["prior_line"], "看看包面。")
                    self.assertEqual(item["repeated_added_word"], "都")
                    self.assertEqual(repair["accepted"], ["S01", "S03"])
                    self.assertEqual(repair["protected_vo"], [first, last])
                    self.assertIn("都", invoke.call_args_list[0].args[1])
                    if expected_stage == "2_vo_adapt":
                        self.assertIn("都" if case == "still contains extra word" else "revise the line", result["reason"])
                        self.assertEqual(invoke.call_count, automation.VO_ATTEMPTS + 1)
                    else:
                        saved = json.loads((film / automation.PLAN_NAME).read_text())["shots"]
                        self.assertEqual([row["spoken"] for row in saved], [first["spoken"], "瞧瞧包面。", last["spoken"]])
                        self.assertIn('"prior_line": "看看包面。"', invoke.call_args_list[1].args[1])
                self.assertEqual(json.loads((film / "tasks/S02.task.json").read_text())["acceptance"], "FAIL")
                self.assertEqual((film / candidate).read_bytes(), b"rejected video")

    def test_autorun_rewrites_only_the_previously_repaired_shot_for_a_new_misread(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            prior_line = "再看正面这块贴布。"
            current_line = "再看包上这块贴布。"
            new_line = "再看包上的贴布。"
            source, base, draft, passed = self.script_vo_retry_fixture(
                film, ("你看这款粉格包",) * 21 + ("", prior_line.rstrip("。"), "喜欢就下单"))
            draft["shots"][21].update(spoken="", role="", clause_mapping=[])
            sid, seed = "S23", 83
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            state["stages"]["5_h3"]["status"] = "fail"
            previous_repair = {
                "seed": seed + 9973, "base_seed": seed, "repaired_shot_ids": [sid],
                "feedback": [{"id": sid, "prior_line": prior_line, "repeated_misread": ["正面"]}],
            }
            archive = "qa/vo-repair-history/previous"
            write_json(film / archive / "PIPELINE.json", {"vo_pronunciation_repair": previous_repair})
            state["vo_pronunciation_repair"] = {
                **previous_repair, "seed": seed + 2 * 9973, "archive": archive, "repaired_shot_ids": ["S21", sid],
                "feedback": [{"id": "S21", "prior_line": "你瞧这只粉格包。", "repeated_misread": ["只"]}],
            }
            pipeline.save(film, state)
            protected = draft["shots"][:22]
            target, last = draft["shots"][22:]

            def reword(line):
                revised = {**target, "spoken": line, "clause_mapping": [
                    {**target["clause_mapping"][0], "remake_clause": line}]}
                return {**draft, "shots": [*protected, revised, last]}

            jobs = [{"id": row["id"], "job": "Show the bag", "adaptation_reason": ""} for row in base["shots"]]
            current = reword(current_line)
            write_json(film / automation.PLAN_NAME, {"shots": [
                {**row, **vo, **job} for row, vo, job in zip(base["shots"], current["shots"], jobs)]})
            raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", current, "codex:test", {})
            write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})
            for row in protected:
                write_json(film / f"tasks/{row['id']}.task.json", {"acceptance": "PASS"})
            accepted_tasks = {path: path.read_bytes() for path in (film / "tasks").glob("*.task.json")}
            # Mild ASR forgives same-onset near pairs (块→款); use a non-near misread.
            compared = asr_verify.compare_meaning(current_line, current_line.replace("块", "猫"), strict_additions=True)
            self.assertEqual(compared["verdict"], "FAIL")
            self.assertEqual(compared["issues"], ["changed words: 块 → 猫"])
            self.assertEqual(compared["homophones_accepted"], [])

            def save_exhaustion(issue):
                detail = f"{sid}: ASR meaning failed: {issue}; VLM video review failed: side lighting, patch seam, carry pose"
                attempts = [{"task_id": f"take-{slot}", "issues": [detail],
                             "failure_categories": ["asr_meaning", "carry_pose"]} for slot in range(4)]
                write_json(film / h3_submit.FAILURES_NAME, {"shots": {sid: attempts}})
                return {"ok": False, "shot": sid, "attempts": attempts}

            exhausted = save_exhaustion(compared["issues"][0])
            failures = json.loads((film / h3_submit.FAILURES_NAME).read_text())
            failures["shots"]["S24"] = [{"issues": ["S24: ASR meaning failed: changed words: 喜 → 几"],
                                         "failure_categories": ["asr_meaning"]}] * 2
            write_json(film / h3_submit.FAILURES_NAME, failures)
            write_json(film / automation.REPORT_NAME, {"verdict": "FAIL", "failure_stage": "5_h3"})
            failed_task = film / f"tasks/{sid}.task.json"
            write_json(failed_task, {"acceptance": "FAIL", "generation_version": 9, "task_id": "take-3"})
            rejected = film / f"shots/{sid}.mp4"
            rejected.parent.mkdir()
            rejected.write_bytes(b"failed take")
            old_task = failed_task.read_bytes()
            draft_rounds = [current, reword("你看包正面的贴布。"), reword(new_line)]
            vo_groups = len(automation.vo_shot_groups(base["shots"]))
            adapt_calls = {"n": 0}

            real_run_stage = automation._run_stage

            def run_stage(film, stage, **kwargs):
                if stage in {"2_vo_adapt", "5_h3"}:
                    return real_run_stage(film, stage, **kwargs)

            def model(images, prompt, schema, *, kind, **kwargs):
                if kind == "vo-adapt":
                    round_idx = min(adapt_calls["n"] // vo_groups, len(draft_rounds) - 1)
                    adapt_calls["n"] += 1
                    return draft_rounds[round_idx], "codex:test"
                return passed, "codex:test"

            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model) as invoke, \
                    patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", side_effect=lambda *args, **kwargs: exhausted), \
                    patch.object(automation, "_run_stage", side_effect=run_stage):
                result = automation.autorun(film, resume_after=1, seed=seed)
                self.assertEqual(result.get("failure_stage"), "5_h3", result)
                # Grouped VO: each rewrite round issues one adapt+review call per group.
                self.assertEqual(invoke.call_count % (vo_groups * 2), 0)
                self.assertGreaterEqual(invoke.call_count, vo_groups * 2)
                repair = pipeline.load(film)["vo_pronunciation_repair"]
                item, = repair["feedback"]
                self.assertEqual((item["id"], item["prior_line"], item["repeated_misread"]), (sid, current_line, ["块"]))
                self.assertEqual(repair["second_repair_shot_id"], sid)
                self.assertEqual(repair["accepted"], [row["id"] for row in protected])
                self.assertEqual(repair["protected_vo"], [*protected, last])
                self.assertEqual(repair["visual_jobs"], jobs)
                archived = json.loads((film / repair["archive"] / "AUTORUN.json").read_text())
                self.assertEqual(archived["verdict"], "FAIL")
                attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
                self.assertIn("revise the line", attempts[0]["reason"])
                self.assertIn("avoid the fragment '正面'", attempts[1]["reason"])
                for call in invoke.call_args_list:
                    if call.kwargs["kind"] == "vo-adapt":
                        self.assertIn('"avoid_fragments": ["正面", "块"]', call.args[1])
                saved_plan = (film / automation.PLAN_NAME).read_bytes()
                self.assertEqual([row["spoken"] for row in json.loads(saved_plan)["shots"]],
                                 [row["spoken"] for row in reword(new_line)["shots"]])

                for issue in ("changed words: 块 → 猫", "changed words: 贴 → 鞋"):
                    with self.subTest(issue=issue):
                        exhausted = save_exhaustion(issue)
                        result = automation.autorun(film, resume_after=1, seed=seed)
                        self.assertEqual(result.get("failure_stage"), "5_h3", result)
                        self.assertEqual(invoke.call_count % (vo_groups * 2), 0)
                        self.assertEqual(pipeline.load(film)["vo_pronunciation_repair"], repair)
                        self.assertEqual((film / automation.PLAN_NAME).read_bytes(), saved_plan)

            self.assertEqual({path: path.read_bytes() for path in accepted_tasks}, accepted_tasks)
            self.assertEqual(failed_task.read_bytes(), old_task)
            self.assertEqual(rejected.read_bytes(), b"failed take")

    def test_autorun_corrects_a_second_rewrite_that_restored_an_old_fragment(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            sid, seed = "S23", 83
            first_line = "你看包正面这块贴布。"
            second_line = "你看包上这块贴布。"
            current_line = "你们看，包正面有美乐蒂贴布。"
            new_line = "你看包上有美乐蒂贴布。"
            source, base, draft, passed = self.script_vo_retry_fixture(
                film, ("你看这款粉格包",) * 22 + (first_line.rstrip("。"), "喜欢就下单"))
            index = 22

            def reword(line):
                target = draft["shots"][index]
                revised = {**target, "spoken": line, "clause_mapping": [
                    {**target["clause_mapping"][0], "remake_clause": line}]}
                return {**draft, "shots": [*draft["shots"][:index], revised, *draft["shots"][index + 1:]]}

            first = {"id": sid, "prior_line": first_line, "repeated_misread": ["正面"]}
            second = {"id": sid, "prior_line": second_line, "repeated_misread": ["块"]}
            archive = "qa/vo-repair-history/first"
            write_json(film / archive / "PIPELINE.json", {"vo_pronunciation_repair": {
                "feedback": [first], "repair_history": {sid: {"count": 1, "feedback": first}},
            }})
            state = {**pipeline.blank_state("test"), "closeness": "other"}
            for stage in pipeline.STAGE_ORDER[:4]:
                state["stages"][stage]["status"] = "pass"
            state["stages"]["5_h3"]["status"] = "fail"
            state["vo_pronunciation_repair"] = {
                "feedback": [second], "archive": archive, "repair_history": {sid: {"count": 2, "feedback": second}},
                "second_repair_shot_id": sid, "repaired_shot_ids": [sid], "seed": seed + 2 * 9973, "base_seed": seed,
            }
            pipeline.save(film, state)

            current = reword(current_line)
            write_json(film / automation.PLAN_NAME, {"shots": [
                {**row, **vo, "job": "Show the bag", "adaptation_reason": ""}
                for row, vo in zip(base["shots"], current["shots"])]})
            raw = vlm_review.save_raw(film, "FILM", "passing-vo", "vo-adapt", current, "codex:test", {})
            write_json(film / "qa/vo-density.json", {"provider": "codex:test", "raw": raw})
            protected = [row for row in draft["shots"] if row["id"] != sid]
            accepted_tasks = {film / f"tasks/{row['id']}.task.json": row["id"] for row in protected}
            for task, shot_id in accepted_tasks.items():
                write_json(task, {"acceptance": "PASS", "shot": shot_id})
            failed_task = film / f"tasks/{sid}.task.json"
            write_json(failed_task, {"acceptance": "FAIL", "generation_version": 9, "task_id": "take-3"})
            write_json(film / automation.REPORT_NAME, {"verdict": "FAIL", "failure_stage": "5_h3"})
            old_tasks = {task: task.read_bytes() for task in (*accepted_tasks, failed_task)}

            def save_exhaustion(spoken, original, heard_words):
                attempts = []
                for slot, heard in enumerate(heard_words):
                    result = asr_verify.compare_meaning(spoken, spoken.replace(original, heard), strict_additions=True)
                    self.assertEqual(result["verdict"], "FAIL")
                    self.assertEqual(result["issues"], [f"changed words: {original} → {heard}"])
                    attempts.append({"task_id": f"take-{slot}", "issues": result["issues"],
                                     "failure_categories": ["asr_meaning"]})
                write_json(film / h3_submit.FAILURES_NAME, {"shots": {sid: attempts}})
                return {"ok": False, "shot": sid, "attempts": attempts}

            # Mild ASR forgives some near pairs (正→封); keep clearly non-near misreads.
            exhausted = save_exhaustion(current_line, "正", ("蓝", "黑", "猫", "猫"))
            draft_rounds = [reword("你看包正面有美乐蒂贴布。"), reword(second_line), reword(new_line)]
            vo_groups = len(automation.vo_shot_groups(base["shots"]))
            adapt_calls = {"n": 0}
            real_run_stage = automation._run_stage

            def run_stage(film, stage, **kwargs):
                if stage in {"2_vo_adapt", "5_h3"}:
                    return real_run_stage(film, stage, **kwargs)

            def model(images, prompt, schema, *, kind, **kwargs):
                if kind == "vo-adapt":
                    round_idx = min(adapt_calls["n"] // vo_groups, len(draft_rounds) - 1)
                    adapt_calls["n"] += 1
                    return draft_rounds[round_idx], "codex:test"
                return passed, "codex:test"

            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model) as invoke, \
                    patch.object(pipeline, "_validate_stage", return_value=[]), \
                    patch.object(automation, "generate", side_effect=lambda *args, **kwargs: exhausted), \
                    patch.object(automation, "_run_stage", side_effect=run_stage):
                result = automation.autorun(film, resume_after=1, seed=seed)
                self.assertEqual(result.get("failure_stage"), "5_h3", result)
                self.assertEqual(invoke.call_count % (vo_groups * 2), 0)
                self.assertGreaterEqual(invoke.call_count, vo_groups * 2)
                repair = pipeline.load(film)["vo_pronunciation_repair"]
                self.assertEqual(repair["repair_history"][sid]["count"], 2)
                self.assertEqual([item["id"] for item in repair["feedback"]], [sid])
                self.assertEqual(repair["feedback"][0]["prior_line"], current_line)
                self.assertEqual(repair["protected_vo"], protected)
                self.assertEqual(repair["accepted"], [row["id"] for row in protected])
                attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
                self.assertEqual([attempt["status"] for attempt in attempts], ["fail", "fail", "pass"])
                self.assertIn("avoid the fragment '正面'", attempts[0]["reason"])
                self.assertIn("avoid the fragment '块'", attempts[1]["reason"])
                saved_plan = (film / automation.PLAN_NAME).read_bytes()
                self.assertEqual([row["spoken"] for row in json.loads(saved_plan)["shots"]],
                                 [row["spoken"] for row in reword(new_line)["shots"]])

                exhausted = save_exhaustion(new_line, "贴", ("书",) * 4)
                result = automation.autorun(film, resume_after=1, seed=seed)
                self.assertEqual(result.get("failure_stage"), "5_h3", result)
                self.assertEqual(invoke.call_count % (vo_groups * 2), 0)
                self.assertEqual(pipeline.load(film)["vo_pronunciation_repair"], repair)
                self.assertEqual((film / automation.PLAN_NAME).read_bytes(), saved_plan)

            self.assertEqual({task: task.read_bytes() for task in old_tasks}, old_tasks)
            archived = json.loads((film / repair["archive"] / "AUTORUN.json").read_text())
            self.assertEqual(archived["verdict"], "FAIL")

    def test_script_vo_minor_only_flags_pass_on_first_review(self):
        for flag in ("structure_match", "cta_kept", "hook_kept"):
            with self.subTest(flag=flag), TemporaryDirectory() as directory:
                film = Path(directory)
                source, base, draft, passed = self.script_vo_retry_fixture(film)
                details = [{"check": "cadence", "severity": "minor",
                            "evidence": "S03–S05 停顿变化", "fix": "还原停顿。"}]
                reviewed = {**passed, flag: False, "issues": details}
                with patch.object(automation.beats, "film_plan_base", return_value=base), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=[
                            (draft, "codex:test"), (reviewed, "codex:test")]) as invoke:
                    automation.vo_adapt(film)
                    pipeline._generated_evidence(film, "2_vo_adapt")
                self.assertEqual(invoke.call_count, 2)
                attempt, = json.loads((film / automation.VO_RUN).read_text())["attempts"]
                self.assertEqual(attempt["verdict"], "PASS")
                self.assertEqual(attempt["minor_issues"], details)

    def test_vo_retry_scope_uses_range_endpoints(self):
        shot_ids = [f"S{i:02d}" for i in range(1, 41)]
        for separator in ("-", "–", "→", " 至 ", " 到 "):
            with self.subTest(separator=separator):
                self.assertEqual(automation._vo_retry_shot_ids(f"S29{separator}S34", shot_ids),
                                 {"S29", "S34"})
        for text, flags, editable in (
                ("S16 和 S39", {"structure_match", "hook_kept", "cta_kept"}, ["S16", "S39"]),
                ("整体有变化", {"structure_match", "hook_kept", "cta_kept"}, ["S01", "S40"]),
                ("整体有变化", {"structure_match"}, [])):
            with self.subTest(text=text, flags=flags):
                feedback = {"previous_draft": [{"id": sid} for sid in shot_ids],
                            "blocking_issues": [], "deterministic_gate_failures": [text]}
                automation._vo_retry_scope(feedback, shot_ids, flags)
                self.assertEqual(feedback["editable_shot_ids"], editable)
                self.assertEqual(feedback["locked_shot_ids"], [sid for sid in shot_ids if sid not in editable])

    def test_vo_retry_scope_unlocks_from_reviewer_details_and_avoids_deadlock(self):
        shot_ids = [f"S{i:02d}" for i in range(1, 6)]
        generic = {"check": "beat_structure", "severity": "blocking", "evidence": "structure_match=false",
                   "fix": "Correct beat_structure."}
        detail = {"check": "structure", "severity": "minor",
                  "evidence": "S05 将「通勤逛街短途出行」映射为空。",
                  "fix": "在 S05 补回上学、出去玩都能背。"}
        draft = [{"id": sid} for sid in shot_ids]

        with self.subTest("reviewer_details_names_S05"):
            feedback = {"previous_draft": draft, "blocking_issues": [generic],
                        "deterministic_gate_failures": [], "reviewer_details": [detail]}
            automation._vo_retry_scope(feedback, shot_ids, {"structure_match"})
            self.assertEqual(feedback["editable_shot_ids"], ["S05"])
            self.assertEqual(feedback["locked_shot_ids"], ["S01", "S02", "S03", "S04"])

        with self.subTest("blocking_without_named_shots_unlocks_all"):
            feedback = {"previous_draft": draft, "blocking_issues": [generic],
                        "deterministic_gate_failures": [], "reviewer_details": []}
            automation._vo_retry_scope(feedback, shot_ids, {"structure_match"})
            self.assertEqual(feedback["editable_shot_ids"], shot_ids)
            self.assertEqual(feedback["locked_shot_ids"], [])

    def test_vo_content_recovery_empty_editable_list_falls_back_to_named_shots(self):
        shot_ids = [f"S{i:02d}" for i in range(1, 6)]
        feedback_data = {
            "editable_shot_ids": [],
            "blocking_issues": [{"check": "beat_structure", "severity": "blocking",
                                 "evidence": "structure_match=false", "fix": "Correct beat_structure."}],
            "reviewer_details": [{"check": "structure", "severity": "minor",
                                  "evidence": "S05 omits the outing beat",
                                  "fix": "Restore a school or outing cue in S05."}],
        }
        findings = feedback_data["blocking_issues"]
        details = feedback_data.get("reviewer_details") or []
        named = "\n".join([
            "structure_match=false",
            *(f"{issue['evidence']} {issue['fix']}" for issue in findings),
            *(f"{issue.get('evidence', '')} {issue.get('fix', '')}" for issue in details),
        ])
        recovery_ids = set(feedback_data.get("editable_shot_ids") or automation._vo_retry_shot_ids(named, shot_ids))
        if not recovery_ids and findings:
            recovery_ids = set(shot_ids)
        self.assertEqual(recovery_ids, {"S05"})

        feedback_data["reviewer_details"] = []
        named = "\n".join([
            "structure_match=false",
            *(f"{issue['evidence']} {issue['fix']}" for issue in findings),
        ])
        recovery_ids = set(feedback_data.get("editable_shot_ids") or automation._vo_retry_shot_ids(named, shot_ids))
        if not recovery_ids and findings:
            recovery_ids = set(shot_ids)
        self.assertEqual(recovery_ids, set(shot_ids))

    def test_vo_adapt_retries_unlock_s05_from_structure_reviewer_details(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(
                film, ("看这款粉格包", "先看前袋", "小物分开放", "东西也好找", "花边也挺好看"))
            detail = {"check": "structure", "severity": "blocking",
                      "evidence": "S05 将「通勤逛街短途出行」映射为空。",
                      "fix": "在 S05 补回上学、出去玩都能背。"}
            failed = {**passed, "structure_match": False, "issues": [detail]}
            fixed = json.loads(json.dumps(draft))
            fixed["shots"][4]["spoken"] = "上学出去玩都能背。"
            fixed["shots"][4]["clause_mapping"] = [{
                "source_clause": "花边也挺好看", "remake_clause": "上学出去玩都能背",
                "status": "substituted", "reason": "context_not_applicable"}]
            responses = [draft, failed, fixed, passed]
            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test") for response in responses]) as invoke:
                automation.vo_adapt(film)
                pipeline._generated_evidence(film, "2_vo_adapt")
            retry = invoke.call_args_list[2].args[1].split("Fix these issues from the previous attempt: ", 1)[1]
            feedback, _ = json.JSONDecoder().raw_decode(retry)
            self.assertEqual(feedback["editable_shot_ids"], ["S05"])
            self.assertEqual(feedback["locked_shot_ids"], ["S01", "S02", "S03", "S04"])
            self.assertEqual(feedback["reviewer_details"][0]["evidence"], detail["evidence"])
            self.assertIn("use-case or occasion clauses", invoke.call_args_list[0].args[1])
            attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
            self.assertEqual([item["status"] for item in attempts], ["fail", "pass"])

    def test_vo_mapping_prefix_error_retries_without_using_content_budget(self):
        for repeat in (False, True):
            with self.subTest(repeat=repeat), TemporaryDirectory() as directory:
                film = Path(directory)
                source, base, draft, passed = self.script_vo_retry_fixture(film)
                bad = json.loads(json.dumps(draft))
                bad["shots"][1]["clause_mapping"][0]["source_clause"] = "不匹配"
                responses = [bad] * 3 if repeat else [bad, draft, passed]
                with patch.object(automation.beats, "film_plan_base", return_value=base), \
                        patch.object(automation, "extract_review_frame", return_value=source), \
                        patch.object(automation, "invoke_vlm", side_effect=[
                            (response, "codex:test") for response in responses]) as invoke:
                    if repeat:
                        with self.assertRaisesRegex(automation.StageFailure, "S02: clause_mapping.*expected prefix"):
                            automation.vo_adapt(film)
                    else:
                        automation.vo_adapt(film)
                        pipeline._generated_evidence(film, "2_vo_adapt")
                attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
                self.assertEqual([item.get("format_retry", False) for item in attempts],
                                 [True, True, True] if repeat else [True, False])
                retry = invoke.call_args_list[1].args[1].split("Fix these issues from the previous attempt: ", 1)[1]
                feedback, _ = json.JSONDecoder().raw_decode(retry)
                self.assertRegex(feedback["deterministic_gate_failures"][0], "S02: clause_mapping.*expected prefix")
                self.assertEqual(feedback["editable_shot_ids"], ["S02"])

    def test_vo_resume_reuses_latest_compatible_failure_until_a_pass(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(film)
            detail = {"check": "cadence", "severity": "minor", "evidence": "节奏变化", "fix": "还原 S03→S05 的停顿。"}
            claim = {"check": "unsupported_claim", "severity": "blocking", "evidence": "S03 needs evidence",
                     "fix": "Replace the unsupported claim."}
            failed = {**passed, "structure_match": False, "issues": [claim, detail]}
            marker = "Fix these issues from the previous attempt: "
            run_path = film / automation.VO_RUN
            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source):
                with patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test") for response in (draft, failed) * (automation.VO_ATTEMPTS + 1)]):
                    with self.assertRaisesRegex(automation.StageFailure, "S03 needs evidence"):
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
                # Blocking names S03; cadence reviewer_details also unlocks the S03→S05 range ends.
                self.assertEqual(feedback["editable_shot_ids"], ["S03", "S05"])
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

    def test_vo_extra_adaptation_locks_unnamed_rows_and_replays_pass(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            lines = ("你看这款粉格包", *("走线也挺细",) * 38, "喜欢就下单")
            source, base, draft, passed = self.script_vo_retry_fixture(film, lines)
            claim = {"check": "unsupported_claim", "severity": "blocking", "evidence": "S16 和 S39 含未证实承诺",
                     "fix": "改成有依据的描述。"}
            failed = {**passed, "structure_match": False, "issues": [claim]}
            recovered = {**passed, "structure_match": False, "hook_kept": False, "cta_kept": False}
            bad_mapping = json.loads(json.dumps(draft))
            bad_mapping["shots"][15]["clause_mapping"][0]["remake_clause"] = "不匹配"
            responses = [*([draft, failed] * automation.VO_ATTEMPTS), bad_mapping, draft, recovered]
            # Forty shots are split into groups of at most 10. Each logical adapt or
            # review response is returned once per group; the merge rebuilds the film.
            group_count = len(automation.vo_shot_groups(draft["shots"]))
            grouped_responses = [response for response in responses for _ in range(group_count)]
            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=[
                        (response, "codex:test") for response in grouped_responses]) as invoke:
                automation.vo_adapt(film)
                pipeline._generated_evidence(film, "2_vo_adapt")
            adapt_calls = [call for call in invoke.call_args_list
                           if call.args[1].startswith("Rewrite timed Chinese")]
            self.assertEqual(group_count, 4)
            self.assertGreater(len(adapt_calls), group_count)
            for call in adapt_calls[group_count:]:
                retry = call.args[1].split("Fix these issues from the previous attempt: ", 1)[1]
                feedback, _ = json.JSONDecoder().raw_decode(retry)
                self.assertEqual(feedback["editable_shot_ids"], ["S16", "S39"])
                self.assertEqual(feedback["locked_shot_ids"],
                                 [row["id"] for row in draft["shots"] if row["id"] not in {"S16", "S39"}])
                self.assertEqual(feedback["previous_draft"], draft["shots"])
            attempts = json.loads((film / "qa/vo-density.json").read_text())["attempts"]
            self.assertEqual(len(attempts), automation.VO_ATTEMPTS + 2)
            self.assertTrue(attempts[-2]["format_retry"])
            self.assertEqual([item["attempt"] for item in attempts if item.get("content_recovery")],
                             [automation.VO_ATTEMPTS + 2])
            self.assertTrue(all(claim in item["blocking_issues"] for item in attempts[:-2]))

    def test_vo_resume_recovers_targeted_h3_repair_from_passing_draft(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source, base, draft, passed = self.script_vo_retry_fixture(
                film, ("看看包的正面", "走线也挺细", "喜欢的拍一个"))
            opener, detail_shot, close = draft["shots"]
            pronunciation = {"id": "S01", "prior_line": opener["spoken"], "repeated_misread": ["面"]}
            state = {**pipeline.blank_state("test"), "closeness": "other", "vo_pronunciation_repair": {
                "feedback": [pronunciation], "base_seed": 83, "seed": 10056,
            }}
            pipeline.save(film, state)

            def reword(row, line):
                return {**row, "spoken": line + "。", "hook": line if row["hook"] else "",
                        "clause_mapping": [{**row["clause_mapping"][0], "remake_clause": line}]}

            drifted = {**draft, "shots": [reword(opener, "看看包的花纹"), detail_shot, reword(close, "有空就来看看")]}
            fragment = {**draft, "shots": [reword(opener, "来瞧瞧包的正面"), detail_shot, close]}
            corrected = {**draft, "shots": [reword(opener, "看看包的样子"), detail_shot, close]}
            changed_role = {**corrected, "shots": [*corrected["shots"][:-1], {**close, "role": "GUEST"}]}
            detail = {"check": "structure", "severity": "minor", "evidence": "S03 丢失购买招呼",
                      "fix": "重写 S03 的结尾。"}
            locked_review = {**passed, "structure_match": False, "reason": "S02–S03 的结构有变化", "issues": [detail]}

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
            responses = iter((fragment, changed_role))

            def model(images, prompt, schema, *, kind, **kwargs):
                if kind == "vo-review":
                    return locked_review, "codex:test"
                prompts.append(prompt)
                return next(responses), "codex:test"

            with patch.object(automation.beats, "film_plan_base", return_value=base), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=model):
                evidence = automation.vo_adapt(film)
                pipeline._generated_evidence(film, "2_vo_adapt")

            for prompt in prompts:
                payload = prompt.split("Fix these issues from the previous attempt: ", 1)[1]
                feedback, _ = json.JSONDecoder().raw_decode(payload)
                self.assertEqual(feedback["previous_draft"], draft["shots"])
                self.assertEqual(feedback["editable_shot_ids"], ["S01"])
                self.assertEqual(feedback["locked_shot_ids"], ["S02", "S03"])
                self.assertIn("Copy these protected response rows field for field", prompt)
                self.assertNotIn(detail["fix"], prompt)

            attempts = json.loads(run_path.read_text())["attempts"][3:]
            self.assertEqual([record["status"] for record in attempts], ["fail", "pass"])
            fragment_failure, accepted = attempts
            self.assertIn("locked_retry_response", json.loads((film / evidence["raw"]["path"]).read_text())["inputs"])
            self.assertIn("面", fragment_failure["reason"])
            self.assertEqual(json.loads((film / evidence["raw"]["path"]).read_text())["response"], corrected)
            raw_review = json.loads((film / accepted["review"]["raw"]["path"]).read_text())
            self.assertEqual(raw_review["response"], locked_review)
            self.assertEqual(raw_review["inputs"]["locked_shot_ids"], ["S02", "S03"])
            self.assertEqual(review_policy.replay_review(raw_review)["verdict"], "PASS")

    def test_vo_retry_restores_locked_h3_rewrite_before_review(self):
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
            passed = dict(structure_match=True, cta_kept=True, rhythm_match=True, facts_supported=True,
                          hook_kept=True, own_changes_necessary=True, reason="", issues=[])
            failed = {**passed, "cta_kept": False, "issues": [
                {"check": "structure", "severity": "blocking", "evidence": "S02 购买招呼被改成预告",
                 "fix": "恢复 S02 的购买招呼。"},
            ]}
            responses = [(response, "codex:test") for response in (first_draft, failed, regressed, passed)]
            with patch.object(automation.beats, "film_plan_base", return_value={"shots": rows, "closeness": "other"}), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm", side_effect=responses) as invoke:
                automation.vo_adapt(film)

            initial, _, retry, _ = [call.args[1] for call in invoke.call_args_list]
            marker = "Fix these issues from the previous attempt: "
            feedback, _ = json.JSONDecoder().raw_decode(retry.split(marker, 1)[1])
            self.assertEqual(feedback["previous_draft"], first_draft["shots"])
            self.assertEqual(feedback["reviewer_details"], [{**failed["issues"][0], "severity": "minor"}])
            self.assertEqual(feedback.get("editable_shot_ids"), ["S02"])
            self.assertEqual(feedback.get("locked_shot_ids"), ["S01"])
            rewrite_instruction = "H3 repeatedly misread these fragments"
            self.assertIn(rewrite_instruction, initial)
            self.assertIn("Copy these shots field for field from previous_draft unless retry feedback reports an issue "
                          "for that shot", retry)
            self.assertNotIn(rewrite_instruction, retry)
            rows = json.loads((film / automation.PLAN_NAME).read_text())["shots"]
            self.assertEqual([row["spoken"] for row in rows], [opener, close])

    def test_livestream_vo_mapping_preserves_beats_and_declares_substitutions(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            # Duration must clear the 30% sayable budget. Source ASR is shortened so a
            # remake that still fits 15s (MAX_SHOT_SEC) can clear the 0.80 density floor.
            source, _ = self.set_up_shot(film, duration=15.0)
            src = ["如果不是正品跟我讲", "有任何不一样就", "今天表哥说了啊",
                   "一个来月没直播对不对", "今天就来回馈的", "没了就没了"]
            remake = ["收到这个包先看走线", "有细节就仔细瞧呀", "今天就说说这只包啊",
                      "浅粉白格配白花边对不对", "今天聊聊日常怎么背", "这个样子你喜不喜欢"]
            reasons = ["banned_term", "unverifiable_claim", "context_not_applicable",
                       "context_not_applicable", "context_not_applicable", "unverifiable_claim"]
            mapping = [{"source_clause": left, "remake_clause": right, "status": "substituted", "reason": reason}
                       for left, right, reason in zip(src, remake, reasons)]
            rules = {"allowed_claims": ["走线细致", "浅粉白格和白花边", "可以日常背"], "banned_terms": ["正品"]}
            write_json(film / "qa/source-asr.json", {"text": " ".join(src)})
            write_json(film / "qa/BRIEF-RULES.json", rules)
            regions = {"segments": [{"t0": 0, "t1": 15.0, "kind": "product_demo"}]}
            row = {"id": "S01", "spoken": "，".join(remake) + "。", "hook": "收到这个包", "hook_reason": "",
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
                self.assertEqual(invoke.call_count, automation.VO_ATTEMPTS + 1)
                invoke.reset_mock()
                with self.assertRaisesRegex(automation.StageFailure, "vo-density: remake/source="):
                    automation.vo_adapt(film)
                self.assertEqual(invoke.call_count, automation.VO_ATTEMPTS)
            self.assertFalse((film / "qa/VO-REMAKE.md").exists())
            attempts = json.loads((film / automation.VO_RUN).read_text())["attempts"]
            self.assertEqual([attempt["status"] for attempt in attempts], ["fail"] * (2 * automation.VO_ATTEMPTS + 1))
            self.assertEqual([attempt["attempt"] for attempt in attempts if attempt.get("content_recovery")],
                             [automation.VO_ATTEMPTS + 1])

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
            # 30% sayable reserve needs ~12.5s for this 8.75s-fast remake (11.8s fit the old 25% derate).
            source, _ = self.set_up_shot(film, duration=12.5)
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
            regions = {"segments": [{"t0": 0, "t1": 12.5, "kind": "product_demo"}]}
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
            self.assertIn(size["worn_rule"], prompt)
            self.assertIn(size["phrase"], prompt)
            # Target scale keeps Chinese SIZE-LOCK; kit_carry is English-only silent direction.
            self.assertIn("Bag bottom at or above the waist", prompt)
            self.assertIn("Mini size near-square front panel", prompt)
            self.assertNotRegex(prompt, r"short straps")
            self.assertEqual(automation.STILL_ATTEMPTS, 3)
            self.assertEqual(automation.STILL_HARD_CAP, 4)
            self.assertEqual(automation.STILL_ANCHOR_ATTEMPTS, 4)

    def test_apparel_still_uses_product_fit_without_backpack_instructions(self):
        with TemporaryDirectory() as directory:
            film = Path(directory)
            _, row = self.set_up_shot(film, duration=2.236)
            row.update(closeness="other", beat={"t0": 0, "shot_size": "medium", "subject": "Jacket",
                       "intent": "Show the fit", "action_category": "上身展示", "product_visible": True,
                       "presenter_visible": True}, job="Show the jacket on the presenter.", adaptation_reason="")
            size = {"worn_rule": "Wear the jacket at its natural length.",
                    "user_spec_text": "Keep the cuffs in view."}
            write_json(film / "qa/BRIEF-RULES.json", {"product_name": "Jacket"})
            with patch.object(automation, "_gather_still_refs", return_value=([], size)), \
                    patch.object(automation, "edit_image", side_effect=RuntimeError("tool stopped")) as edit:
                with self.assertRaisesRegex(RuntimeError, "tool stopped"):
                    automation._draw_still(film, row, "first", "", provider="codex")
            prompt = edit.call_args.args[1]
            self.assertIn(size["worn_rule"], prompt)
            self.assertIn(size["user_spec_text"], prompt)
            self.assertIn("keep the target product's true physical scale", prompt)
            self.assertIn("Wear the product in the specified fit", prompt)
            self.assertNotRegex(prompt, r"backpack|straps|bag bottom|near-square front")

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
