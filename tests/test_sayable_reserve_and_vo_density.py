"""Tighter sayable reserve and vo-density floor / sparse-facts exhaustion."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from replica_pipeline import automation, pipeline
from replica_pipeline.script_lint import (
    SPEECH_COMFORT_FRACTION,
    SPEECH_PLANNING_DERATE,
    SPEECH_TAIL_HEADROOM_SEC,
    SHORT_SHOT_PROPORTIONAL_SEC,
    estimate_zh_speech,
    film_speech_budget_cap_chars,
    lint_prompt,
    shot_max_speech_chars,
    shot_speech_budget_feedback,
    speech_headroom_sec,
    speech_sayable_budget,
    speech_tail_pad_sec,
    spoken_fits_sayable,
    vo_speech_timing,
)


class SayableReserveTests(unittest.TestCase):
    def test_normal_shots_keep_about_fifteen_percent_and_old_edge_band_is_not_comfortable(self) -> None:
        self.assertAlmostEqual(SPEECH_PLANNING_DERATE, 0.70)
        self.assertAlmostEqual(SPEECH_COMFORT_FRACTION, 0.85)
        shot = 6.0
        sayable = speech_sayable_budget(shot)
        self.assertAlmostEqual(sayable, round(shot * 0.70, 3))
        self.assertGreaterEqual(shot - sayable, shot * 0.29)
        # Previous planning budget was shot × 0.88. A normal estimate in that
        # budget's 92–100% band must not stay on a comfortable normal pace.
        old_sayable = round(shot * 0.88, 3)
        spoken = "啊" * 22  # 22 / 4.4 = 5.0s
        normal = estimate_zh_speech(spoken)["estimated_sec"]
        self.assertGreater(normal, old_sayable * 0.92)
        self.assertLessEqual(normal, old_sayable + 1e-9)
        self.assertGreater(normal, sayable * SPEECH_COMFORT_FRACTION)
        row = {"id": "S01", "sec": shot, "t0": 0.0, "t1": shot}
        timing = vo_speech_timing(row, spoken)
        self.assertEqual(timing["pace"], "fast")
        self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)
        prompt = f"<Picture 1> product.\n<d>{spoken}</d>"
        lint = lint_prompt(prompt, shot_id="S01", shot_sec=shot, silent=False, mode="beat",
                           expect_audio_tag=False)
        self.assertTrue(lint["ok"], lint["errors"])
        self.assertTrue(any("tight timing" in warning for warning in lint["warnings"]))

        comfortable = "这款包日常出门很合适"
        comfortable_timing = vo_speech_timing(row, comfortable)
        self.assertEqual(comfortable_timing["pace"], "normal")
        self.assertLessEqual(
            comfortable_timing["normal_sec"], sayable * SPEECH_COMFORT_FRACTION + 1e-9
        )

    def test_empty_spoken_still_fits(self) -> None:
        for shot in (1.5, 6.0):
            self.assertTrue(spoken_fits_sayable("", shot))
            self.assertTrue(spoken_fits_sayable("", shot, pace="normal"))
            timing = vo_speech_timing({"id": "S02", "sec": shot, "t0": 0.0, "t1": shot}, "")
            self.assertEqual(timing["pace"], "normal")
            self.assertLessEqual(timing["estimated_sec"], timing["budget_sec"] + 1e-9)


class VoDensityFloorTests(unittest.TestCase):
    def test_displayed_point_eight_zero_passes_and_point_seven_nine_fails(self) -> None:
        shown_as_floor = pipeline.vo_density_errors({
            "source_chars": 10000,
            "remake_chars": 7996,
            "ratio": 7996 / 10000,
            "facts_exhausted": False,
            "looped_claims": False,
        })
        self.assertEqual(shown_as_floor, [])
        self.assertEqual(pipeline.displayed_density_ratio(7996 / 10000), 0.80)

        below = pipeline.vo_density_errors({
            "source_chars": 1000,
            "remake_chars": 794,
            "ratio": 794 / 1000,
            "facts_exhausted": False,
            "looped_claims": False,
        })
        self.assertEqual(len(below), 1)
        self.assertIn("remake/source=0.79 < 0.80", below[0])
        self.assertNotIn("0.80 < 0.80", below[0])

        # facts_exhausted can waive the 0.80 floor inside the sparse band, but not
        # the hard 0.55 collapse floor.
        exhausted = pipeline.vo_density_errors({
            "source_chars": 1000,
            "remake_chars": 760,
            "ratio": 0.76,
            "facts_exhausted": True,
            "looped_claims": False,
        })
        self.assertEqual(exhausted, [])
        too_short = pipeline.vo_density_errors({
            "source_chars": 1000,
            "remake_chars": 500,
            "ratio": 0.5,
            "facts_exhausted": True,
            "looped_claims": False,
        })
        self.assertTrue(any("0.55 hard floor" in item for item in too_short))

        looped = pipeline.vo_density_errors({
            "source_chars": 100,
            "remake_chars": 90,
            "ratio": 0.9,
            "facts_exhausted": True,
            "looped_claims": True,
        })
        self.assertTrue(any("looped_claims" in item for item in looped))

    def test_budget_constrained_floor_passes_field_ratio_but_keeps_hard_floor(self) -> None:
        self.assertAlmostEqual(pipeline.VO_DENSITY_BUDGET_RELIEF, 0.85)
        # Brown bucket FAIL site: budget_cap/source≈0.78 < 0.80, remake 0.77.
        bucket = {
            "source_chars": 122,
            "remake_chars": 94,
            "ratio": 94 / 122,
            "budget_cap_chars": 95,
            "facts_exhausted": False,
            "looped_claims": False,
        }
        self.assertLess(95 / 122, 0.80)
        self.assertEqual(pipeline.vo_density_errors(bucket), [])
        floor, constrained = pipeline.effective_vo_density_floor(bucket)
        self.assertTrue(constrained)
        self.assertLess(floor, 0.80)
        self.assertGreaterEqual(floor, 0.55)

        # Letter-bag site: budget_cap/source=0.70 → floor 0.595; remake 0.63 passes, 0.50 hard-fails.
        letter = {
            "source_chars": 201,
            "remake_chars": 127,  # 0.6318
            "ratio": 127 / 201,
            "budget_cap_chars": int(201 * 0.70),
            "facts_exhausted": False,
            "looped_claims": False,
        }
        budget_ratio = letter["budget_cap_chars"] / letter["source_chars"]
        self.assertLess(budget_ratio, 0.80)
        self.assertEqual(pipeline.vo_density_errors(letter), [])
        floor, constrained = pipeline.effective_vo_density_floor(letter)
        self.assertTrue(constrained)
        self.assertAlmostEqual(floor, max(0.55, budget_ratio * 0.85), places=4)
        collapsed = {
            **letter,
            "remake_chars": 100,
            "ratio": 100 / 201,
        }
        self.assertTrue(any("0.55 hard floor" in item for item in pipeline.vo_density_errors(collapsed)))

    def test_short_shot_proportional_pad_keeps_long_shot_headroom(self) -> None:
        self.assertAlmostEqual(SHORT_SHOT_PROPORTIONAL_SEC, 3.0)
        self.assertAlmostEqual(SPEECH_TAIL_HEADROOM_SEC, 0.85)
        # Mid 2–3s cuts: proportional pad opens sayable vs the old fixed 0.85s.
        mid = 2.41667
        self.assertAlmostEqual(speech_tail_pad_sec(mid), round(max(0.45, mid * 0.25), 3))
        self.assertGreater(speech_sayable_budget(mid), mid - 0.85)
        self.assertAlmostEqual(
            speech_sayable_budget(mid),
            round(min(mid * SPEECH_PLANNING_DERATE, mid - speech_tail_pad_sec(mid)), 3),
        )
        # Long cuts keep the fixed 0.85s anti-hard-cut pad.
        long = 6.58333
        self.assertAlmostEqual(speech_tail_pad_sec(long), 0.85)
        self.assertAlmostEqual(speech_headroom_sec(long), round(long - speech_sayable_budget(long), 3))
        self.assertGreaterEqual(speech_headroom_sec(long), 0.85 - 1e-9)
        # Sub-2s showcase stays derate-only (no absolute pad collapse).
        short = 1.2
        self.assertEqual(speech_tail_pad_sec(short), 0.0)
        self.assertAlmostEqual(speech_sayable_budget(short), round(short * 0.85, 3))

    def test_speech_budget_feedback_carries_max_chars_and_overflow(self) -> None:
        info = shot_speech_budget_feedback("S04", 2.41667, "啊" * 16)
        self.assertEqual(info["id"], "S04")
        self.assertEqual(info["max_chars"], shot_max_speech_chars(2.41667))
        self.assertEqual(info["current_chars"], 16)
        self.assertGreater(info["overflow_chars"], 0)
        self.assertIn(f"at most {info['max_chars']} chars", info["fix"])
        self.assertIn(f"remove at least {info['overflow_chars']}", info["fix"])

        issues = automation.vo_requirements(
            [{"id": "S04", "sec": 2.41667, "t0": 0.0, "t1": 2.41667, "spoken": "啊" * 16}],
            {"allowed_claims": ["粉格包"]},
        )
        budget = [item for item in issues if item["check"] == "speech_budget"]
        self.assertEqual(len(budget), 1)
        self.assertIn(f"max_chars={info['max_chars']}", budget[0]["evidence"])
        self.assertIn(f"current_chars={info['current_chars']}", budget[0]["evidence"])
        self.assertIn(f"remove>={info['overflow_chars']}", budget[0]["evidence"])
        self.assertEqual(budget[0]["fix"], info["fix"])

        record = {
            "status": "fail",
            "reason": budget[0]["evidence"],
            "blocking_issues": budget,
        }
        response = {
            "shots": [{
                "id": "S04", "spoken": "啊" * 16, "hook": "", "hook_reason": "",
                "role": "HOST", "clause_mapping": [],
            }],
            "facts_exhausted": False,
            "density_reason": "",
        }
        feedback, _, _ = automation._vo_retry_feedback(
            record, response,
            [{"id": "S04", "sec": 2.41667, "t0": 0.0, "t1": 2.41667}],
            [], None, script=False,
        )
        self.assertEqual(feedback["speech_budget_limits"][0]["max_chars"], info["max_chars"])
        self.assertEqual(feedback["speech_budget_limits"][0]["overflow_chars"], info["overflow_chars"])
        self.assertIn(str(info["max_chars"]), feedback["speech_budget_limits"][0]["fix"])

        # Field letter-bag / bucket caps: sum of per-shot max_chars stays under 0.80 source.
        letter_secs = [
            2.933333, 1.05, 1.116667, 2.416667, 0.833333, 2.033333, 1.15, 1.583333, 1.15,
            1.483333, 2.033333, 1.416667, 0.75, 1.516667, 3.433333, 1.516667, 0.616667, 5.9, 1.95,
        ]
        bucket_secs = [6.583333, 6.583333, 7.291667, 4.45875]
        self.assertLess(film_speech_budget_cap_chars(letter_secs) / 201, 0.80)
        self.assertLess(film_speech_budget_cap_chars(bucket_secs) / 122, 0.80)


def _near_floor_draft(remake: str, source: str, *, sec: float = 12.0) -> tuple[dict, dict, dict]:
    plan = {"shots": [{"id": "S01", "t0": 0.0, "t1": sec, "sec": sec}]}
    response = {
        "shots": [{
            "id": "S01",
            "spoken": remake,
            "hook": "粉格包",
            "hook_reason": "",
            "role": "HOST",
            "clause_mapping": [{
                "source_clause": source,
                "remake_clause": remake,
                "status": "kept",
                "reason": "",
            }],
        }],
        "facts_exhausted": False,
        "density_reason": "",
    }
    rules = {"allowed_claims": ["粉格包"]}
    return plan, response, rules


class SparseFactsExhaustionTests(unittest.TestCase):
    def test_near_floor_retry_can_be_marked_exhausted_but_half_ratio_cannot(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 28  # 31/40 = 0.775
        plan, response, rules = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(plan, response, [source], rules, len(source))

        text, density = automation._vo_draft(
            {"shots": [dict(plan["shots"][0])]}, response, [source], rules, len(source),
            repeated_density_failure=True,
        )
        self.assertGreaterEqual(density["ratio"], 0.75)
        self.assertLess(pipeline.displayed_density_ratio(density["ratio"]), 0.80)
        self.assertTrue(density["facts_exhausted"])
        self.assertFalse(density["looped_claims"])
        self.assertIn("product fact already spoken", density["reason"])
        self.assertTrue(response["facts_exhausted"])
        self.assertIn("S01:", text)

        short_source = "啊" * 20
        short_remake = "粉格包" + "呀" * 7  # 10/20 = 0.50
        short_plan, short_response, short_rules = _near_floor_draft(short_remake, short_source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source=0.50"):
            automation._vo_draft(
                short_plan, short_response, [short_source], short_rules, len(short_source),
                repeated_density_failure=True,
            )
        self.assertFalse(short_response["facts_exhausted"])

    def test_unused_claims_and_required_name_block_exhaustion(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 28
        plan, response, rules = _near_floor_draft(remake, source)
        rules = {**rules, "allowed_claims": ["粉格包", "可调节肩带"]}
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(
                plan, response, [source], rules, len(source), repeated_density_failure=True,
            )
        self.assertFalse(response["facts_exhausted"])

        named = {**rules, "allowed_claims": ["粉格包"], "required_product_name": "别的名字"}
        plan, response, _ = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(
                plan, response, [source], named, len(source), repeated_density_failure=True,
            )
        self.assertIsNone(automation._sparse_facts_exhaustion_reason(
            {"ratio": 0.77, "facts_exhausted": False, "looped_claims": True},
            remake, {"allowed_claims": ["粉格包"]},
        ))

    def test_stalled_retry_exhausts_even_when_optional_claims_remain(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 27  # 30/40 = 0.75; prior displayed ratio 0.79 did not improve
        plan, response, rules = _near_floor_draft(remake, source)
        rules = {**rules, "allowed_claims": ["粉格包", "可调节肩带"]}
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(plan, response, [source], rules, len(source), repeated_density_failure=True)
        text, density = automation._vo_draft(
            {"shots": [dict(plan["shots"][0])]}, response, [source], rules, len(source),
            repeated_density_failure=True, prior_density_shown=[0.79],
        )
        self.assertTrue(density["facts_exhausted"])
        self.assertIn("did not improve", density["reason"])
        self.assertIn("S01:", text)
        self.assertFalse(density["looped_claims"])

    def test_spoken_wardrobe_must_match_the_presenter_outfit(self) -> None:
        outfit = "米杏色针织衫，深色长裤"
        remake = "绿上衣配棕色水桶包，短裤球鞋都穿好了。"
        conflicts = automation.presenter_wardrobe_conflicts(remake, outfit)
        self.assertIn("绿上衣", conflicts)
        self.assertTrue(any("短裤" in item for item in conflicts))
        self.assertEqual(automation.presenter_wardrobe_conflicts("这个棕色水桶包容量很大", outfit), [])
        self.assertEqual(automation.presenter_wardrobe_conflicts("", outfit), [])
        self.assertIn("绿上衣", automation.presenter_wardrobe_conflicts(remake, "与参考源片出镜人一致"))
        source = remake
        plan, response, rules = _near_floor_draft(remake, source, sec=8.0)
        with self.assertRaisesRegex(automation.StageFailure, r"spoken wardrobe"):
            automation._vo_draft(
                plan, response, [source], {**rules, "presenter_outfit": outfit}, len(source),
            )

    def test_bie_de_mishear_passes_but_omitted_claim_phrase_fails(self) -> None:
        from replica_pipeline.asr_verify import compare_meaning
        expected = "凑近看，包面有鳄鱼压纹。我挑胸包，还想看看别的细节。"
        heard = "凑近看，包面有鳄鱼压纹。我挑胸包，还想看看鐵的细节。"
        ok = compare_meaning(expected, heard)
        self.assertEqual("PASS", ok["verdict"], ok["issues"])
        dropped = compare_meaning(expected, "我挑胸包，还想看看鐵的细节。")
        self.assertEqual("FAIL", dropped["verdict"])
        self.assertTrue(any("凑近看" in issue or "鳄鱼" in issue or "omitted" in issue or "missing" in issue
                            for issue in dropped["issues"]))
        negation = compare_meaning("别买这个包", "鐵买这个包")
        self.assertEqual("FAIL", negation["verdict"])
        self.assertTrue(any("negation" in issue or "changed words" in issue for issue in negation["issues"]))

    def test_vo_adapt_accepts_repeated_near_floor_density_failure(self) -> None:
        source_line = "啊" * 40
        remake = "粉格包" + "呀" * 28
        _, draft, _ = _near_floor_draft(remake, source_line)
        reviewed = dict(structure_match=True, rhythm_match=True, facts_supported=True, reason="", issues=[])
        with TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            automation.write_json(film / "qa/source.json", {"path": str(source), "duration": 12.0})
            automation.write_json(film / "qa/source-asr.json", {"text": source_line})
            automation.write_json(film / "qa/BRIEF-RULES.json", {"allowed_claims": ["粉格包"]})
            automation.write_json(film / "qa/SIZE-LOCK.json", {"source": "user_spec", "phrase": "迷你款"})
            regions = {"segments": [{"t0": 0, "t1": 12.0, "kind": "product_demo"}]}
            with patch.object(automation, "load_source_regions", return_value=regions), \
                    patch.object(automation, "extract_review_frame", return_value=source), \
                    patch.object(automation, "invoke_vlm",
                                 side_effect=[(item, "codex:test") for item in (draft, draft, reviewed)]) as invoke:
                automation.vo_adapt(film)
            self.assertEqual(invoke.call_count, 3)
            evidence = json.loads((film / "qa/vo-density.json").read_text())
            self.assertEqual([item["status"] for item in evidence["attempts"]], ["fail", "pass"])
            self.assertIn("vo-density", evidence["attempts"][0]["reason"])
            self.assertTrue(evidence["facts_exhausted"])
            self.assertFalse(evidence["looped_claims"])
            self.assertGreaterEqual(evidence["ratio"], 0.75)
            self.assertLess(pipeline.displayed_density_ratio(evidence["ratio"]), 0.80)
            raw = json.loads((film / evidence["raw"]["path"]).read_text())
            self.assertTrue(raw["response"]["facts_exhausted"])
            self.assertEqual(raw["response"]["density_reason"], evidence["reason"])
            self.assertIn("product fact already spoken", evidence["reason"])

    def test_source_hanging_accessory_is_rejected_unless_brief_allows_it(self) -> None:
        job = ("Medium shot. The gray tote stands front-on with the olive round pouch "
               "and mint cord hanging across the front.")
        reason = "用图中已确认的橄榄绿圆形挂包替换绿色玩偶，保留挂件亮相。"
        rules = {"product_name": "灰尼龙字母包",
                 "allowed_claims": ["灰色尼龙，正面有一行字母", "包口有抽绳", "可折叠、耐脏"]}
        leak = automation.source_accessory_leak_in_job(job, reason, rules=rules)
        self.assertIsNotNone(leak)
        self.assertIn("hanging accessory", leak)
        allowed = {**rules, "allowed_claims": rules["allowed_claims"] + ["正面有挂件"]}
        self.assertIsNone(automation.source_accessory_leak_in_job(job, reason, rules=allowed))
        clean = "Medium shot. The gray nylon tote stands front-on with the letter print readable."
        self.assertIsNone(automation.source_accessory_leak_in_job(clean, "", rules=rules))

    def test_hands_only_limb_added_presenter_is_demoted(self) -> None:
        from replica_pipeline import shot_review
        decision = {
            "verdict": "FAIL",
            "blocking_issues": [
                {"check": "added_presenter", "severity": "blocking",
                 "evidence": "The presenter's hand, forearm, trouser legs, and shoes appear throughout.",
                 "fix": "Frame the tote alone."},
                {"check": "beat_intent", "severity": "blocking",
                 "evidence": "The planned front-on still is missing.",
                 "fix": "Hold the still."},
            ],
            "minor_issues": [],
        }
        demoted = shot_review.demote_hands_only_limb_presenter(decision)
        self.assertEqual(demoted["verdict"], "FAIL")
        self.assertEqual([item["check"] for item in demoted["blocking_issues"]], ["beat_intent"])
        self.assertEqual(demoted["minor_issues"][0]["check"], "added_presenter")
        face = {
            "verdict": "FAIL",
            "blocking_issues": [
                {"check": "added_presenter", "severity": "blocking",
                 "evidence": "A face enters the product-only beat.",
                 "fix": "Keep the face out."},
            ],
            "minor_issues": [],
        }
        kept = shot_review.demote_hands_only_limb_presenter(face)
        self.assertEqual(kept["verdict"], "FAIL")
        self.assertEqual([item["check"] for item in kept["blocking_issues"]], ["added_presenter"])


def _shot_row(sid: str, sec: float, line: str) -> dict:
    return {"id": sid, "t0": 0.0, "t1": sec, "sec": sec, "spoken": line,
            "clause_mapping": [{
                "source_clause": line, "remake_clause": line, "status": "kept", "reason": "",
            }]}


def _vo_shot(sid: str, spoken: str, *, hook: str = "") -> dict:
    return {
        "id": sid, "spoken": spoken, "hook": hook or spoken[:4], "hook_reason": "",
        "role": "HOST",
        "clause_mapping": [{
            "source_clause": spoken, "remake_clause": spoken, "status": "kept", "reason": "",
        }],
    }


class SpeechBudgetTargetedTrimTests(unittest.TestCase):
    def test_letter_only_s15_overflow_triggers_trim_and_preserves_others(self) -> None:
        # Desensitized letter-bag shape: 19 shots, only S15 over budget (18 > 13).
        secs = [
            2.933333, 1.05, 1.116667, 2.416667, 0.833333, 2.033333, 1.15, 1.583333, 1.15,
            1.483333, 2.033333, 1.416667, 0.75, 1.516667, 3.433333, 1.516667, 0.616667, 5.9, 1.95,
        ]
        plan_rows = []
        shots = []
        sources = []
        for i, sec in enumerate(secs, 1):
            sid = f"S{i:02d}"
            max_chars = shot_max_speech_chars(sec)
            line = "啊" * max(1, max_chars - 1)
            if sid == "S15":
                line = "啊" * 18  # field overflow: max_chars=13
            plan_rows.append(_shot_row(sid, sec, line))
            shots.append(_vo_shot(sid, line, hook=line[:2]))
            sources.append(line)
        response = {"shots": shots, "facts_exhausted": False, "density_reason": ""}
        limits = automation._speech_budget_overflow_limits(shots, plan_rows)
        self.assertEqual([item["id"] for item in limits], ["S15"])
        self.assertGreaterEqual(limits[0]["overflow_chars"], 5)
        exc = automation.StageFailure(limits[0]["fix"], "speech_budget")
        self.assertEqual(
            [item["id"] for item in automation._eligible_speech_budget_trim(exc, response, plan_rows)],
            ["S15"],
        )

        trimmed_line = "啊" * shot_max_speech_chars(secs[14])
        trimmed = {
            "shots": [_vo_shot("S15", trimmed_line)],
            "facts_exhausted": False,
            "density_reason": "",
        }
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            with patch.object(automation, "ask", return_value=(trimmed, {"provider": "codex:test", "raw": {"path": "x"}})) as ask:
                out, evidence = automation._targeted_speech_budget_trim(
                    film, response, plan_rows, sources, {"allowed_claims": ["粉格包"]},
                    limits, provider="auto", opener=None, binding={"review_kind": "vo-adapt"},
                )
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(ask.call_args.args[2], "vo-adapt-trim")
        prompt = ask.call_args.args[4]
        self.assertIn("85%", prompt)
        self.assertIn("95%", prompt)
        self.assertEqual(evidence["trimmed_shot_ids"], ["S15"])
        self.assertEqual(len(out["shots"]), 19)
        for idx, (before, after) in enumerate(zip(shots, out["shots"])):
            if before["id"] == "S15":
                self.assertEqual(after["spoken"], trimmed_line)
                self.assertLessEqual(
                    shot_speech_budget_feedback("S15", secs[14], after["spoken"])["overflow_chars"], 0
                )
            else:
                self.assertEqual(after, before)
                self.assertEqual(after["clause_mapping"], before["clause_mapping"])

    def test_bucket_only_s02_overflow_trims_to_budget(self) -> None:
        secs = [6.583333, 6.583333, 7.291667, 4.45875]
        plan_rows, shots, sources = [], [], []
        for i, sec in enumerate(secs, 1):
            sid = f"S{i:02d}"
            max_chars = shot_max_speech_chars(sec)
            line = "啊" * max(1, max_chars - 1)
            if sid == "S02":
                line = "啊" * 31  # field overflow vs max_chars=25
            plan_rows.append(_shot_row(sid, sec, line))
            shots.append(_vo_shot(sid, line))
            sources.append(line)
        response = {"shots": shots, "facts_exhausted": False, "density_reason": ""}
        limits = automation._speech_budget_overflow_limits(shots, plan_rows)
        self.assertEqual([item["id"] for item in limits], ["S02"])
        exc = automation.StageFailure(limits[0]["fix"], "speech_budget")
        self.assertIsNotNone(automation._eligible_speech_budget_trim(exc, response, plan_rows))

        fitted = "啊" * shot_max_speech_chars(secs[1])
        trimmed = {"shots": [_vo_shot("S02", fitted)], "facts_exhausted": False, "density_reason": ""}
        with TemporaryDirectory() as directory:
            film = Path(directory)
            (film / "qa").mkdir(parents=True)
            with patch.object(automation, "ask", return_value=(trimmed, {"provider": "codex:test", "raw": {"path": "x"}})):
                out, _ = automation._targeted_speech_budget_trim(
                    film, response, plan_rows, sources, {"allowed_claims": ["粉格包"]},
                    limits, provider="auto", opener=None, binding={},
                )
        self.assertEqual(out["shots"][1]["spoken"], fitted)
        self.assertEqual(out["shots"][0], shots[0])
        self.assertEqual(out["shots"][2], shots[2])
        self.assertEqual(out["shots"][3], shots[3])

    def test_unsupported_claim_or_broad_overflow_skips_targeted_trim(self) -> None:
        plan_rows = [_shot_row(f"S{i:02d}", 3.0, "啊" * 8) for i in range(1, 5)]
        shots = [_vo_shot(row["id"], "啊" * 20) for row in plan_rows]  # all over budget
        response = {"shots": shots, "facts_exhausted": False, "density_reason": ""}
        claim = automation.StageFailure(
            "unsupported claim", "unsupported_claim", "speech_budget",
            evidence={"blocking_issues": [
                {"check": "unsupported_claim", "evidence": "x"},
                {"check": "speech_budget", "evidence": "S02 over"},
            ]},
        )
        self.assertIsNone(automation._eligible_speech_budget_trim(claim, response, plan_rows))

        structure = automation.StageFailure("structure_match=false", "beat_structure")
        self.assertIsNone(automation._eligible_speech_budget_trim(structure, response, plan_rows))

        # Broad overflow: 4/4 shots (>3 and >35%) must not take the micro-trim path.
        broad = automation.StageFailure("many over", "speech_budget")
        limits = automation._speech_budget_overflow_limits(shots, plan_rows)
        self.assertEqual(len(limits), 4)
        self.assertIsNone(automation._eligible_speech_budget_trim(broad, response, plan_rows))


class VoDensitySoftPassTests(unittest.TestCase):
    def test_last_attempt_mild_under_floor_soft_passes_with_warning(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 22  # 25/40 = 0.625 (>=0.55, <0.80)
        plan, response, rules = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"vo-density: remake/source="):
            automation._vo_draft(plan, response, [source], rules, len(source))

        text, density = automation._vo_draft(
            {"shots": [dict(plan["shots"][0])]}, response, [source], rules, len(source),
            density_soft_pass=True,
        )
        self.assertIn("S01:", text)
        self.assertTrue(density.get("soft_pass"))
        self.assertIn("vo_density_soft_warning", density)
        self.assertIn("vo-density:", density["vo_density_soft_warning"])
        self.assertGreaterEqual(
            pipeline.displayed_density_ratio(density["ratio"]), pipeline.VO_DENSITY_HARD_FLOOR
        )
        self.assertLess(
            pipeline.displayed_density_ratio(density["ratio"]), pipeline.VO_DENSITY_FLOOR
        )

    def test_hard_floor_still_blocks_even_with_soft_pass(self) -> None:
        source = "啊" * 40
        remake = "粉格包" + "呀" * 17  # 20/40 = 0.50
        plan, response, rules = _near_floor_draft(remake, source)
        with self.assertRaisesRegex(automation.StageFailure, r"0\.55 hard floor"):
            automation._vo_draft(
                plan, response, [source], rules, len(source), density_soft_pass=True,
            )
        self.assertFalse(response.get("facts_exhausted"))


class DryrunStage45GuardTests(unittest.TestCase):
    def test_stop_after_stage_rejects_stage_4_and_5(self) -> None:
        from replica_pipeline import dryrun_stage1_to_3 as dryrun

        self.assertEqual(dryrun.assert_stop_after_stage(3), 3)
        with self.assertRaises(ValueError):
            dryrun.assert_stop_after_stage(4)
        with self.assertRaises(ValueError):
            dryrun.assert_stop_after_stage(5)

    def test_hard_guards_block_make_stills_and_h3_generate(self) -> None:
        from replica_pipeline import dryrun_stage1_to_3 as dryrun
        from replica_pipeline import h3_submit

        previous = dryrun.install_stage45_hard_guards()
        try:
            with self.assertRaises(dryrun.Stage45HardGuardError):
                automation.make_stills(Path("/tmp/no-film"))
            with self.assertRaises(dryrun.Stage45HardGuardError):
                automation.generate(Path("/tmp/no-film"))
            with self.assertRaises(dryrun.Stage45HardGuardError):
                h3_submit.generate(Path("/tmp/no-film"))
            calls = {"stills": 0, "h3": 0}

            def counting_stills(*_a, **_k):
                calls["stills"] += 1
                raise AssertionError("make_stills should not run")

            def counting_h3(*_a, **_k):
                calls["h3"] += 1
                raise AssertionError("H3 generate should not run")

            dryrun.restore_stage45_hard_guards(previous)
            previous = dryrun.install_stage45_hard_guards(
                make_stills=counting_stills, generate=counting_h3,
            )
            with TemporaryDirectory() as directory:
                film = Path(directory)
                (film / "qa").mkdir()
                with patch.object(
                    automation, "autorun", return_value={"verdict": "PASS", "stages": {}}
                ) as autorun:
                    result = automation.autorun(film, through_stage=3, assemble=False)
                self.assertEqual(result["verdict"], "PASS")
                self.assertEqual(autorun.call_args.kwargs.get("through_stage"), 3)
                self.assertEqual(calls["stills"], 0)
                self.assertEqual(calls["h3"], 0)
                with self.assertRaises(AssertionError):
                    automation.make_stills(film)
                with self.assertRaises(AssertionError):
                    automation.generate(film)
                with self.assertRaises(AssertionError):
                    h3_submit.generate(film)
                self.assertEqual(calls["stills"], 1)
                self.assertEqual(calls["h3"], 2)
        finally:
            dryrun.restore_stage45_hard_guards(previous)


if __name__ == "__main__":
    unittest.main()
