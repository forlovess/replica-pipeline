from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replica_pipeline import automation, pipeline, recovery
from replica_pipeline.script_lint import read_strict_json
from replica_pipeline.video_qa import file_sha256
from replica_pipeline.vlm_review import write_json


class BeatContentRepairTests(unittest.TestCase):
    def setUp(self):
        self.film = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.film / automation.PLAN_NAME
        self.source = self.film / "source.mp4"
        self.source.write_bytes(b"source")
        self.digest = file_sha256(self.source)
        self.jobs = ["Invalid opening job", "Keep  this job\nexactly."]
        self.failure = "S01: invalid opening job"
        self.replacement = "Show the bag already in view."
        write_json(self.film / "qa/source.json", {"path": str(self.source), "duration": 4})
        write_json(self.film / "qa/PRODUCT-KIT.json", {"presenter": {"traits": {"outfit": "Plain linen shirt", "gender": "female", "apparent_age": "adult", "hair": "Brown curls"}, "place": "Daylit studio"}})
        write_json(self.film / "qa/SIZE-LOCK.json", {})
        write_json(self.film / "qa/cuts.json", {"cuts": []})
        self.write_plan()
        self.enterContext(patch.object(automation, "source_info", return_value=(self.source, 4)))
        self.enterContext(patch.object(pipeline, "source_info", return_value=(self.source, 4)))
        self.enterContext(patch.object(automation, "product_refs", return_value=([], None)))
        self.enterContext(patch.object(automation, "extract_review_frame", return_value=self.source))
        self.enterContext(patch.object(automation, "build_review_sheet", return_value=self.source))
        self.enterContext(patch.object(automation, "propose_adaptations"))
        self.enterContext(patch.object(automation, "shot_prompt", side_effect=lambda film, row, *args, **kwargs: row["job"]))
        self.enterContext(patch.object(automation, "lint_film_prompts", return_value={"ok": True}))
        write_json(self.film / "qa/source-regions.json", {
            "source_sha256": self.digest, "text_regions": [], "product_regions": [],
            "segments": [{"t0": 0, "t1": 4, "kind": "product_demo"}],
        })
        self.real_validate = pipeline.validate_beat_plan
        self.validate = self.enterContext(patch.object(pipeline, "validate_beat_plan", side_effect=self.validate_jobs))
        self.model = self.enterContext(patch.object(automation, "invoke_vlm", side_effect=self.model_response))

    def write_plan(self, closeness="other"):
        write_json(self.path, {"source_basis": "cuts", "closeness": closeness, "shots": [
            {"id": f"S{i + 1:02d}", "sec": 2, "t0": i * 2, "t1": i * 2 + 2, "closeness": closeness}
            for i in range(2)
        ]})

    def model_response(self, images, prompt, schema, **kwargs):
        self.assertEqual(schema, automation.BEAT_SCHEMA)
        if self.failure in prompt:
            self.assertIn("only", prompt.lower())
            self.assertIn("S01", prompt)
            self.assertIn(self.jobs[0], prompt)
            self.assertNotIn("S02", prompt)
            self.assertNotIn("Keep  this job", prompt)
            job = self.replacement
        else:
            job = self.jobs[(self.model.call_count - 1) % 2]
        return {"job": job, "product_conflict_note": "", "source_internal_cut": False,
                "source_internal_cut_times": []}, "codex:test"

    def validate_jobs(self, path):
        errors = self.real_validate(path)
        if read_strict_json(path)["shots"][0]["job"] != self.replacement:
            errors.append(self.failure)
        return errors

    def test_repairs_only_named_job_and_passes_validation(self):
        automation.beat_plan(self.film)
        self.assertEqual(self.model.call_count, 3)
        self.assertEqual(self.validate.call_count, 2)
        self.assertEqual([r["job"] for r in read_strict_json(self.path)["shots"]],
                         [self.replacement, self.jobs[1]])
        signature = recovery.failure_signature(
            "3_beat_plan", "S01", recovery.plan_identity(self.digest, self.jobs[0]), ["beat_plan"],
        )
        self.assertEqual(recovery.load_ledger(self.film)["uses"], [
            {"signature": signature, "action": "beat_content_repair", "verdict": "pass"},
        ])

    def test_same_signature_skips_repair_model(self):
        automation.beat_plan(self.film)
        self.model.reset_mock()
        with self.assertRaisesRegex(automation.StageFailure, self.failure):
            automation.beat_plan(self.film)
        self.assertEqual(self.model.call_count, 1)
        self.assertEqual(len(recovery.load_ledger(self.film)["uses"]), 1)

    def test_own_content_failure_skips_repair(self):
        self.write_plan(closeness="own")
        with self.assertRaisesRegex(automation.StageFailure, self.failure):
            automation.beat_plan(self.film)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(recovery.load_ledger(self.film)["uses"], [])

    def test_failed_repair_records_failure_and_preserves_original_error(self):
        self.validate.side_effect = [[self.failure], ["S01: repair introduced another error"]]
        with self.assertRaisesRegex(automation.StageFailure, self.failure):
            automation.beat_plan(self.film)
        self.assertEqual(self.model.call_count, 3)
        self.assertEqual(recovery.load_ledger(self.film)["uses"][0]["verdict"], "fail")
        self.assertEqual(read_strict_json(self.path)["shots"][0]["job"], self.jobs[0])

    def test_script_film_replays_scoped_repair_evidence(self):
        from replica_pipeline import beats

        plan = read_strict_json(self.path)
        for row in plan["shots"]:
            row["beat"] = {"t0": row["t0"], "t1": row["t1"]}
            row["spoken"] = ""
        write_json(self.path, plan)
        write_json(self.film / beats.SHEET, {})
        self.enterContext(patch.object(beats, "film_plan_base", return_value=plan))
        self.enterContext(patch.object(automation, "set_beat_duration"))
        self.enterContext(patch.object(automation, "lint_film_prompts", side_effect=[
            {"ok": False, "errors": [self.failure]}, {"ok": True},
        ]))
        self.validate.side_effect = self.real_validate
        initial = {"shots": [{"id": row["id"], "job": job, "adaptation_reason": ""}
                             for row, job in zip(plan["shots"], self.jobs)]}
        self.model.side_effect = lambda images, prompt, schema, **kwargs: (
            (initial, "codex:test") if schema == automation.SCRIPT_PLAN_SCHEMA
            else self.model_response(images, prompt, schema, **kwargs)
        )
        automation.beat_plan(self.film)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(self.real_validate(self.path), [])
        self.assertEqual([r["job"] for r in read_strict_json(self.path)["shots"]],
                         [self.replacement, self.jobs[1]])

    def test_tool_error_retries_beat_plan_once_without_content_repair(self):
        pipeline.save(self.film, pipeline.blank_state(self.film.name))
        failure = automation.StageFailure(self.failure, "tool_error")
        self.model.side_effect = failure
        with patch.object(automation, "beat_plan", wraps=automation.beat_plan) as plan:
            with self.assertRaises(automation.StageFailure) as error:
                automation._run_stage(self.film, "3_beat_plan", source=None, kit=None,
                                      provider="codex", seed=83, assemble=False)
        self.assertEqual(error.exception.categories, ["tool_error"])
        self.assertEqual(plan.call_count, 2)
        self.assertEqual(self.model.call_count, 2)
        self.validate.assert_not_called()
        self.assertEqual(recovery.load_ledger(self.film)["uses"], [])
