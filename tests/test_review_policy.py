import copy
import json
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import automation, review_policy, script_lint, shot_review, smoke, vlm_review


class ReviewPolicyTests(unittest.TestCase):
    def test_severity_and_replay(self):
        issues = [
            {"check": "outfit_logo", "severity": "blocking", "evidence": "logo gone", "fix": "restore"},
            {"check": "new_check", "severity": "blocking", "evidence": "detail", "fix": "adjust"},
        ]
        response = {"issues": issues, "facts_supported": True, "structure_match": True, "rhythm_match": True}
        result = review_policy.vo_review(response)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["unknown_checks"], ["new_check"])
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "vo.json"
            raw.write_text(json.dumps({"inputs": {"review_kind": "vo"}, "response": response}))
            labels = raw.with_name("labels.json")
            labels.write_text(json.dumps([{"raw": raw.name, "usable": False}]))
            self.assertEqual(review_policy.calibrate(labels)["agreement"], 0)
            policy = copy.deepcopy(review_policy.load_policy())
            policy["checks"]["outfit_logo"]["severity"] = "blocking"
            self.assertEqual(review_policy.calibrate(labels, policy=policy)["agreement"], 1)
        issues.append({"check": "reversed_meaning", "severity": "minor", "evidence": "opposite", "fix": "reverse"})
        self.assertEqual(review_policy.vo_review(response)["verdict"], "FAIL")

    def test_vo_structure_review_uses_locked_shot_ids_in_live_and_replay(self):
        locked = ["S01", "S03", "S04", "S05"]
        locked_finding = review_policy.issue("structure", "S03–S05 侧袋展示顺序变化", "恢复原顺序。", "blocking")
        cases = (
            ("locked range", locked_finding, "", []),
            ("editable range interior", {**locked_finding, "evidence": "S01–S03 漏掉前袋"}, "", ["beat_structure"]),
            ("editable fix", {**locked_finding, "fix": "恢复 S02 的介绍。"}, "", ["beat_structure"]),
            ("editable reason", locked_finding, "S02 漏掉前袋", ["beat_structure"]),
            ("unlisted reference", locked_finding, "S99 漏掉前袋", ["beat_structure"]),
            ("no references", {**locked_finding, "evidence": "侧袋展示顺序变化"}, "整体结构有变化", []),
            ("reason only", {**locked_finding, "evidence": "侧袋展示顺序变化"}, "S04 展示顺序变化", []),
        )
        for name, finding, reason, expected in cases:
            with self.subTest(name=name):
                response = dict(facts_supported=True, structure_match=False, rhythm_match=True,
                                hook_kept=True, cta_kept=True, own_changes_necessary=True,
                                issues=[finding], reason=reason)
                result = review_policy.vo_review(response, locked_shot_ids=locked)
                self.assertEqual([item["check"] for item in result["blocking_issues"]], expected)
                self.assertEqual(result["verdict"], "FAIL" if expected else "PASS")
                self.assertEqual(review_policy.replay_review({
                    "inputs": {"review_kind": "vo", "locked_shot_ids": locked},
                    "response": response,
                    "verdict": "FAIL" if result["verdict"] == "PASS" else "PASS",
                }), result)
                self.assertIs(response["structure_match"], False)
                self.assertEqual(response["issues"], [finding])

    def test_vo_named_findings_use_policy_severity_on_locked_shots(self):
        structure = review_policy.issue("beat_structure", "S01 开头结构不同", "恢复 S01 的介绍。", "blocking")
        minor = [review_policy.issue(check, "S01 有差异", "调整 S01。", "blocking")
                 for check in ("cadence", "ai_taste", "oral_language", "mapping_label", "outfit")]
        response = dict(facts_supported=True, structure_match=False, rhythm_match=True,
                        hook_kept=True, cta_kept=True, own_changes_necessary=True, issues=[structure, *minor])
        result = review_policy.vo_review(response, locked_shot_ids=["S01"])
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["minor_issues"], [{**item, "severity": "minor"} for item in response["issues"]])

        claim = review_policy.issue("unsupported_claim", "S01 含未证实承诺", "删除承诺。", "blocking")
        response["issues"].append(claim)
        result = review_policy.vo_review(response, locked_shot_ids=["S01"])
        self.assertEqual(result["blocking_issues"], [claim])

    def test_vo_bare_flags_preserve_independent_gates(self):
        response = dict(facts_supported=True, structure_match=False, rhythm_match=True,
                        hook_kept=False, cta_kept=False, own_changes_necessary=True, issues=[])
        for flag, check in (("facts_supported", "unsupported_claim"), ("rhythm_match", "cadence"),
                            ("own_changes_necessary", "own_verbatim")):
            with self.subTest(flag=flag):
                result = review_policy.vo_review({**response, flag: False})
                field = "minor_issues" if flag == "rhythm_match" else "blocking_issues"
                self.assertEqual([item["check"] for item in result[field]], [check])
        banned = review_policy.issue("banned_term", "S01 使用禁用词", "删掉禁用词。")
        result = review_policy.vo_review({**response, "issues": [banned]}, locked_shot_ids=["S01"])
        self.assertEqual([item["check"] for item in result["blocking_issues"]], ["banned_term"])
        result = review_policy.replay_review({
            "inputs": {"review_kind": "vo", "locked_shot_ids": ["S01"],
                       "brief": {"required_product_name": "粉格包"}, "rows": []},
            "response": response,
        })
        self.assertEqual([item["check"] for item in result["blocking_issues"]], ["required_product_name"])

    def test_model_can_escalate_only_enabled_check(self):
        policy = review_policy.load_policy()
        policy["checks"]["other"]["model_may_escalate"] = True
        issue = review_policy.issue("other", "observed", "fix", "blocking")
        self.assertEqual(review_policy.evaluate([issue], policy=policy)["verdict"], "FAIL")
        self.assertEqual(review_policy.evaluate([issue])["verdict"], "PASS")

    def test_numeric_size(self):
        size = {"physical_cm": {"height": 27, "width": 26}, "worn_rule": "包底在腰以上"}
        scale = {"mode": "worn", "measurements": [{"dimension": "height", "cue": "head_height", "ratio": 1.25}],
                 "bottom_above_waist": True}
        self.assertEqual(review_policy.evaluate([], review_policy.size_issues(scale, size))["verdict"], "PASS")
        scale["measurements"][0]["ratio"] = 2
        self.assertEqual(review_policy.evaluate([], review_policy.size_issues(scale, size))["verdict"], "FAIL")
        scale.update(measurements=[], bottom_above_waist=None)
        report = review_policy.evaluate([], review_policy.size_issues(scale, size))
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["minor_issues"][0]["check"], "not_measurable")
        scale["bottom_above_waist"] = False
        self.assertEqual(review_policy.evaluate([], review_policy.size_issues(scale, size))["verdict"], "FAIL")

    def test_numeric_size_keeps_each_out_of_range_dimension_in_redraw_feedback(self):
        size = {"physical_cm": {"height": 27, "width": 26}}
        scale = {"mode": "worn", "bottom_above_waist": True, "measurements": [
            {"dimension": "height", "cue": "torso_width", "ratio": .35},
            {"dimension": "width", "cue": "torso_width", "ratio": .30},
        ]}
        result = review_policy.evaluate([], review_policy.size_issues(scale, size))
        self.assertEqual(result["verdict"], "FAIL")
        issues = result["blocking_issues"]
        self.assertEqual([issue["check"] for issue in issues], ["size_out_of_tolerance", "size_out_of_tolerance"])
        self.assertIn("214%", issues[0]["fix"])
        self.assertIn("241%", issues[1]["fix"])

    def test_numeric_size_tolerance_bands(self):
        size = {"physical_cm": {"height": 27}}
        for ratio, minor, blocking in (
            (.5625, [], []), (.9375, [], []), (.94, ["size_off"], []),
            (.375, ["size_off"], []), (1.125, ["size_off"], []),
            (.374, [], ["size_out_of_tolerance"]), (1.5, [], ["size_out_of_tolerance"]),
        ):
            with self.subTest(ratio=ratio):
                scale = {"mode": "held", "carry": "in_hands", "bottom_above_waist": None, "measurements": [
                    {"dimension": "height", "cue": "torso_width", "ratio": ratio},
                ]}
                result = review_policy.evaluate([], review_policy.size_issues(scale, size))
                self.assertEqual([item["check"] for item in result["minor_issues"]], minor)
                self.assertEqual([item["check"] for item in result["blocking_issues"]], blocking)
                self.assertEqual(result["verdict"], "FAIL" if blocking else "PASS")

    def visual_review_cases(self):
        scale = {"mode": "worn", "carry": "both_shoulders", "bottom_above_waist": True, "measurements": [
            {"dimension": "height", "cue": "torso_width", "ratio": .75},
        ]}
        beat = {"t0": 0, "t1": 3, "product_visible": True, "shot_size": "medium", "subject": "包和出镜人"}
        context = {"beat": beat, "strict_hook": True, "closeness": "own", "size": {"physical_cm": {"height": 27}}}
        opening = {"opening_composition_match": True, "shot_size_delta": 0, "issues": []}
        yield (review_policy.still_review, {**context, "review_kind": "still-locks"},
               {**dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS + ("no_captions",), True),
                "scale": scale, "note": "", "shot_size_delta": 0, "issues": []})
        yield (review_policy.still_review,
               {**context, "review_kind": "still-first", "clean_count": 1, "product_required": True},
               {**dict.fromkeys(vlm_review.STILL_FLAGS, True), "scale": scale,
                "product_box": [.1, .1, .4, .4], "clean_refs_ok": [True], **opening})
        yield (shot_review.beat_decision,
               {**context, "review_kind": "h3-beat", "actual_sec": 3, "generated_times": [0]},
               {**dict.fromkeys(("beat_intent_shown", "action_category_present", "visual_hook_match",
                                 *shot_review.PRODUCT_FLAGS), True), "scale": [scale],
                "identity_ok": [True], "product_visible": [True], **opening})

    def test_carry_only_blocks_unnatural_and_is_required_for_fresh_reviews(self):
        for decide, context, response in self.visual_review_cases():
            scale = response["scale"][0] if context["review_kind"] == "h3-beat" else response["scale"]
            for carry in ("both_shoulders", "in_hands", "not_worn", "unnatural"):
                with self.subTest(kind=context["review_kind"], carry=carry):
                    scale["carry"] = carry
                    result = decide(response, context)
                    checks = ["carry_pose"] if carry == "unnatural" else []
                    self.assertEqual([item["check"] for item in result["blocking_issues"]], checks)
                    self.assertEqual(result["verdict"], "FAIL" if checks else "PASS")
            del scale["carry"]
            with self.assertRaisesRegex(ValueError, "carry"):
                decide(response, context)
            raw = {"inputs": context, "response": response}
            self.assertEqual(review_policy.replay_review(raw)["verdict"], "PASS")
            current = {**raw, "inputs": {**context, "visual_review_schema": 2}}
            with self.assertRaisesRegex(ValueError, "carry"):
                review_policy.replay_review(current)
            scale["carry"] = None
            with self.assertRaisesRegex(ValueError, "carry"):
                review_policy.replay_review(raw)

    def test_carry_pose_fix_follows_review_prompt_generation(self):
        for decide, context, response in self.visual_review_cases():
            scale = response["scale"][0] if context["review_kind"] == "h3-beat" else response["scale"]
            scale["carry"] = "unnatural"
            old = decide(response, {**context, "visual_review_schema": review_policy.LEGACY_SCALE_SCHEMA_VERSION})
            new = decide(response, {**context, "visual_review_schema": review_policy.VISUAL_REVIEW_SCHEMA_VERSION})
            self.assertEqual(old["verdict"], new["verdict"])
            self.assertIn("Wear the backpack on the back with both straps over the shoulders",
                          old["blocking_issues"][0]["fix"])
            self.assertEqual(new["blocking_issues"][0]["fix"],
                             "Follow the kit worn rule and the beat's intended handling.")

    def test_shot_size_delta_controls_severity_and_is_required(self):
        for decide, context, response in self.visual_review_cases():
            response["issues"] = [review_policy.issue("shot_size", "Different framing.", "Move closer.", "blocking")]
            for delta, minor, blocking in ((0, [], []), (1, ["shot_size"], []), (2, [], ["shot_size"]),
                                            (3, [], ["shot_size"])):
                with self.subTest(kind=context["review_kind"], delta=delta):
                    response["shot_size_delta"] = delta
                    result = decide(response, context)
                    self.assertEqual([item["check"] for item in result["minor_issues"]], minor)
                    self.assertEqual([item["check"] for item in result["blocking_issues"]], blocking)
                    self.assertEqual(result["verdict"], "FAIL" if blocking else "PASS")
            for delta in (True, 1.0, "1", -1, None):
                response["shot_size_delta"] = delta
                with self.assertRaisesRegex(ValueError, "shot_size_delta"):
                    decide(response, context)
            del response["shot_size_delta"]
            with self.assertRaises(ValueError):
                decide(response, context)
            legacy_flag = "framing_match" if context["review_kind"] == "still-locks" else "shot_size_match"
            response[legacy_flag] = True
            raw = {"inputs": context, "response": response}
            self.assertEqual(review_policy.replay_review(raw)["verdict"], "PASS")
            response[legacy_flag] = False
            self.assertEqual([item["check"] for item in review_policy.replay_review(raw)["blocking_issues"]],
                             ["shot_size"])

    def test_livestream_ctas_remain_allowed_and_cta_kept_is_required(self):
        response = {**dict.fromkeys(("facts_supported", "structure_match", "rhythm_match", "hook_kept",
                                     "own_changes_necessary", "cta_kept"), True), "issues": []}
        self.assertIn("cta_kept", automation.SCRIPT_VO_REVIEW_SCHEMA["required"])
        for cta in ("来一个", "拍一个"):
            self.assertEqual(script_lint.lint_claims(cta, {}), [])
        self.assertEqual(review_policy.vo_review(response)["verdict"], "PASS")
        self.assertEqual(review_policy.vo_review({**response, "cta_kept": False})["verdict"], "PASS")
        del response["cta_kept"]
        with self.assertRaisesRegex(ValueError, "cta_kept"):
            review_policy.vo_review(response)

    def test_codex_vlm_retries_transient_failures(self):
        retry = subprocess.TimeoutExpired("codex", 1)
        with patch.object(vlm_review, "_call_codex_vlm", side_effect=[retry, RuntimeError("exit 1"), ({}, "codex:cli")]) as call:
            self.assertEqual(vlm_review.invoke_vlm([], "prompt", {}, provider="codex"), ({}, "codex:cli"))
            self.assertEqual(call.call_count, 3)
        with patch.object(vlm_review, "_call_codex_vlm", side_effect=retry) as call:
            with self.assertRaises(subprocess.TimeoutExpired):
                vlm_review.invoke_vlm([], "prompt", {}, provider="codex")
            self.assertEqual(call.call_count, 3)

    def test_vlm_timeout_scales_with_review_rows(self):
        cases = (
            ("vo-adapt", "source_rows", 39, 352),
            ("vo-review", "rows", 39, 352),
            ("beat-sheet", "source_rows", 20, 200),
            ("vo-adapt", "source_rows", 500, 600),
            ("vo-adapt", "source_rows", 3, 120),
            ("still-locks", "source_rows", 1, 120),
        )
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", clear=True), \
                patch.object(vlm_review, "_call_codex_vlm", return_value=({}, "codex:cli")) as call:
            for kind, key, count, expected in cases:
                with self.subTest(kind=kind, count=count):
                    rows = [{"id": f"S{i + 1:02d}"} for i in range(count)]
                    automation.ask(Path(directory), "FILM", kind, [], "prompt", vlm_review.object_schema(),
                                   "codex", {key: rows})
                    self.assertEqual(call.call_args.kwargs.get("timeout", 120), expected)

    def test_openai_vlm_uses_scaled_timeout_and_environment_override(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", clear=True), \
                patch.object(vlm_review, "_call_openai_vlm", return_value=({}, "openai:test")) as call:
            for override, expected in (({}, 352), ({"REPLICA_VLM_TIMEOUT_SEC": "240"}, 240),
                                       ({"REPLICA_VLM_TIMEOUT_SEC": "1000"}, 600)):
                with self.subTest(override=override), patch.dict("os.environ", override):
                    automation.ask(Path(directory), "FILM", "vo-review", [], "prompt", vlm_review.object_schema(),
                                   "openai", {"rows": [{}] * 39})
                    self.assertEqual(call.call_args.kwargs.get("timeout", 120), expected)

    def test_exhausted_vlm_timeout_is_a_tool_error(self):
        timeout = subprocess.TimeoutExpired("codex", 352)
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", clear=True), \
                patch.object(vlm_review, "_call_codex_vlm", side_effect=timeout) as call:
            with self.assertRaises(automation.StageFailure) as failure:
                automation.ask(Path(directory), "FILM", "vo-adapt", [], "prompt", vlm_review.object_schema(),
                               "codex", {"source_rows": [{}] * 39})
        self.assertEqual(failure.exception.categories, ["tool_error"])
        self.assertIs(failure.exception.__cause__, timeout)
        self.assertEqual(call.call_count, 3)

    def test_codex_vlm_can_select_and_audit_a_responsive_model(self):
        def run(args, **kwargs):
            Path(args[args.index("-o") + 1]).write_text('{"ok": true}')
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.dict("os.environ", {"REPLICA_VLM_CODEX_MODEL": "gpt-6.1-sol"}), \
                patch.object(vlm_review.shutil, "which", return_value="codex"), \
                patch.object(vlm_review.subprocess, "run", side_effect=run) as launch:
            response = vlm_review._call_codex_vlm([], "prompt", vlm_review.object_schema(ok={"type": "boolean"}))
        args = launch.call_args.args[0]
        self.assertEqual(args[args.index("--model") + 1], "gpt-6.1-sol")
        self.assertEqual(response, ({"ok": True}, "codex:cli:gpt-6.1-sol"))

    def test_vo_draft_replay_covers_opening_hook_script_gate(self):
        source, spoken = "看这一款颜色", "对，这款是浅粉白格。"
        row = {"id": "S01", "sec": 3, "t0": 0, "t1": 3, "asr": source, "source_chars": len(source)}
        context = {"source_rows": [row], "source_chars": len(source), "brief": {"allowed_claims": ["浅粉白格"]}}
        proposed = {"id": "S01", "spoken": spoken, "hook": "这款是浅粉白格", "hook_reason": "", "role": "HOST",
                    "clause_mapping": [{"source_clause": source, "remake_clause": spoken, "status": "kept", "reason": ""}]}
        draft = {"shots": [proposed], "facts_exhausted": False, "density_reason": ""}
        policy = review_policy.load_policy()
        replay = automation.replay_vo_draft(draft, context, policy=policy)
        self.assertEqual(replay["verdict"], "FAIL")
        self.assertIn("contradictory opening hook", replay["blocking_issues"][0]["evidence"])
        proposed["hook"] = "对，这款是浅粉白格"
        with self.assertRaisesRegex(ValueError, "label its VO review"):
            automation.replay_vo_draft(draft, context, policy=policy)

    def test_still_retry_uses_candidate_as_primary_and_records_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            source, product = film / "source.jpg", film / "product.jpg"
            source.write_bytes(b"source")
            product.write_bytes(b"product")
            row = {"id": "S01", "t0": 0, "t1": 3}
            vlm_review.write_json(film / "qa/source.json", {"path": source.name, "duration": 3})
            vlm_review.write_json(film / automation.PLAN_NAME, {"shots": [row]})

            calls = []
            def edit(images, prompt, output, **kwargs):
                calls.append(([image.read_bytes() for image in images], prompt))
                output.write_bytes(f"candidate {len(calls)}".encode())
                return {}, "openai:test"

            def normalize(raw, output, **kwargs):
                output.write_bytes(raw.read_bytes())

            findings = review_policy.evaluate([
                review_policy.issue("identity", "Wrong pocket layout.", "Restore one front pocket."),
                review_policy.issue("outfit_logo", "Logo absent.", "Restore the shirt logo.", "blocking"),
            ])
            failed = automation.StageFailure("wrong pocket", "identity", evidence=findings)
            with patch.object(automation, "_init_person"), \
                    patch.object(automation, "_gather_still_refs", return_value=([("clean-1", product)], {})), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "edit_image", side_effect=edit), \
                    patch.object(automation, "extract_video_jpeg", side_effect=normalize), \
                    patch.object(automation, "_write_still_reviews", side_effect=[failed, {}]), \
                    patch.object(automation, "inspect_film_stills", return_value={"ok": True}), \
                    patch.object(automation, "review_still_with_vlm", return_value={"verdict": "PASS"}):
                result = automation.make_stills(film, attempts=2)
            first, second = result["history"]
            self.assertEqual(calls[0][0], [b"source", b"product"])
            self.assertEqual(calls[1][0], [b"candidate 1"])
            self.assertIn("Restore one front pocket.", calls[1][1])
            self.assertNotIn("Restore the shirt logo.", calls[1][1])
            self.assertIsNone(first["parent_sha256"])
            self.assertEqual(second["parent_sha256"], first["generation"]["still_sha256"])
            raw = json.loads((film / second["generation"]["raw"]["path"]).read_text())
            self.assertEqual(raw["inputs"]["image_sha256"][0], second["parent_sha256"])

    def test_stage_rates_and_issue_rankings(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            ids = ("01-shot", "02-shot", "03-shot", "04-shot", "05-shot")
            samples = [{"film": film, "span": [0, 3], "source": "a.mp4"} for film in ids]
            passed = {"status": "pass", "attempts": 1}
            vo = "2_vo_adapt"
            stage1 = "1_read_source"
            minor = review_policy.issue("cadence", "different rhythm", "restore pauses")
            blocking = review_policy.issue("unsupported_claim", "new claim", "remove claim", "blocking")
            rows = (
                ("PASS", [], {stage1: passed, vo: {**passed, "candidate_attempts": 1, "minor_issues": [minor]}}),
                ("PASS", [], {stage1: passed, vo: {**passed, "candidate_attempts": 2, "blocking_issues": [blocking]}}),
                ("FAIL", ["tool_error"], {stage1: passed, vo: {"status": "fail", "attempts": 1, "failure_categories": ["tool_error"]}}),
                ("FAIL", ["product_conflict"], {stage1: passed, vo: passed}),
                ("FAIL", ["unsupported_claim"], {stage1: passed, vo: {"status": "fail", "attempts": 1, "failure_categories": ["unsupported_claim"]}}),
            )
            for film, (verdict, categories, stages) in zip(ids, rows):
                vlm_review.write_json(batch / film / automation.REPORT_NAME,
                                      {"verdict": verdict, "stages": stages, "failure_categories": categories})
            report = smoke.write_report(batch, samples, [], target_stage=4)
            stats = report["stages"][vo]
            self.assertEqual((stats["attempted"], stats["passed"], stats["tool_errors"]), (4, 2, 1))
            self.assertEqual((stats["pass_rate"], stats["quality_pass_rate"]), (.5, 2 / 3))
            self.assertEqual((stats["first_try_pass_rate"], stats["after_retries_passed"]), (1 / 3, 1))
            self.assertEqual(stats["attempts"], [1, 2, 1, 1])
            self.assertEqual(stats["blocking_checks"], {"unsupported_claim": 2})
            self.assertEqual(stats["minor_checks"], {"cadence": 1})
            self.assertNotIn("5_h3", report["stages"])

    def test_stage_five_resumes_only_passing_stills(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pool, batch, kit = root / "pool", root / "batch", root / "kit"
            pool.mkdir()
            for i in (1, 2):
                (pool / f"{i}.mp4").write_bytes(bytes([i]))

            def scan(path, cache, provider):
                return {"source": str(path), "source_sha256": automation.file_sha256(path),
                        "segments": [{"t0": 0, "t1": 3, "kind": "product_demo"}]}

            def run(film, **options):
                start_only = options.get("through_stage") == 4
                failed = film.name == "02-shot"
                statuses = {"4_stills": {"status": "fail" if failed else "pass", "attempts": 1}}
                if not start_only:
                    self.assertFalse(failed)
                    self.assertEqual(options["resume_after"], 4)
                    statuses["5_h3"] = {"status": "pass", "attempts": 1}
                vlm_review.write_json(film / automation.REPORT_NAME, {
                    "stages": statuses, "verdict": "FAIL" if failed else "PASS", "through_stage": 4 if start_only else 5,
                })

            with patch.object(smoke, "load_product_kit", return_value={"kit": str(kit)}), \
                    patch.object(smoke, "scan_video", side_effect=scan) as scan_tool, \
                    patch.object(smoke, "_precheck_sample", return_value={"decision": "continuous", "feasibility": "feasible"}), \
                    patch.object(smoke, "_clip_sample", return_value=pool / "1.mp4"), \
                    patch.object(smoke, "autorun", side_effect=run) as autorun:
                report = smoke._run_smoke(pool, kit, batch, shots=2, seed=8127, provider="auto",
                                         h3_size="480x864", stages="1-4")
                self.assertEqual(report["passed"], 1)
                self.assertEqual(autorun.call_count, 2)
                report = smoke._continue_saved_smoke(batch, json.loads((batch / smoke.BATCH_CONFIG).read_text()))
                self.assertEqual(report["stages"]["5_h3"]["attempted"], 1)
                self.assertEqual(autorun.call_count, 3)
                self.assertEqual(scan_tool.call_count, 2)

    def test_silent_shot_corroboration(self):
        decide = review_policy.silent_speech
        self.assertFalse(decide("and see you in the next video", "zh", .90, .90))
        self.assertFalse(decide("真的很好看", "zh", .90, None))
        self.assertFalse(decide("真的很好看", "zh", .10, .90))
        self.assertTrue(decide("真的很好看", "zh", .90, .90))
