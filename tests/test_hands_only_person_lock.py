"""Hands-only presenter lock and product-only person_consistent demotion."""
from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from replica_pipeline import automation, h3_submit, person_lock, review_policy, shot_review
from replica_pipeline.video_qa import file_sha256


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def _script_film(root: Path, rows: list[dict]) -> Path:
    film = root / "film"
    (film / "qa").mkdir(parents=True)
    _write(film / "qa/source.json", {"path": "source.mp4", "duration": 4, "beat_sheet_required": True})
    _write(film / automation.PLAN_NAME, {"shots": rows})
    return film


def _beat(visible: bool) -> dict:
    return {
        "t0": 0, "t1": 2, "shot_size": "close_up", "subject": "bottle", "intent": "show the bottle",
        "action_category": "展示", "presenter_visible": visible, "product_visible": True,
    }


def _product(person_consistent: bool) -> dict:
    scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
    return {
        "identity_ok": [True],
        "scale": [scale],
        "issues": [],
        "person_consistent": person_consistent,
        "no_baked_captions": True,
        "no_hallucinated_tags": True,
    }


class HandsOnlyPersonLockTests(unittest.TestCase):
    def test_all_hidden_shots_write_hands_only_lock_without_traits(self):
        with tempfile.TemporaryDirectory() as directory:
            film = _script_film(Path(directory), [
                {"id": "S01", "beat": _beat(False)},
                {"id": "S02", "beat": _beat(False)},
            ])
            rows = json.loads((film / automation.PLAN_NAME).read_text())["shots"]
            self.assertTrue(automation.film_hands_only(film, rows))
            self.assertIn("film_hands_only", inspect.getsource(automation._init_person))
            automation._init_person(film, "auto")
            lock = json.loads((film / "qa/PERSON-LOCK.json").read_text())
            self.assertEqual(lock["presenter_mode"], "hands_only")
            self.assertIs(lock["presenter_required"], False)
            self.assertEqual(lock["canon_still"], "first-frames/h3/S01-first.jpg")
            for trait in person_lock.REQUIRED_TRAITS:
                self.assertEqual(lock["traits"][trait], person_lock.TRAIT_NOT_VISIBLE)
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True, exist_ok=True)
            still.write_bytes(b"still")
            reviewed = person_lock.apply_person_review(
                lock, "S01", same_person=False, same_outfit=False, same_place=False, film=film,
            )
            errs = person_lock.validate_person_lock_data(reviewed, film, [{"id": "S01"}])
            self.assertFalse(any("traits." in err or "same_person" in err or "same_outfit" in err
                                 or "same_place" in err for err in errs), errs)
            self.assertEqual(errs, [])

    def test_explicit_kit_marker_is_hands_only_even_without_inferring_from_one_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            film = _script_film(Path(directory), [
                {"id": "S01", "beat": _beat(False)},
                {"id": "S02", "beat": _beat(True)},
            ])
            self.assertFalse(automation.film_hands_only(film))
            with self.assertRaises(automation.StageFailure):
                automation.target_casting(film)
            _write(film / "qa/PRODUCT-KIT.json", {"presenter_mode": "hands_only", "presenter_required": False})
            self.assertTrue(automation.film_hands_only(film))
            traits, place = automation.target_casting(film)
            self.assertEqual(place, person_lock.TRAIT_NOT_VISIBLE)
            self.assertTrue(all(value == person_lock.TRAIT_NOT_VISIBLE for value in traits.values()))

    def test_face_film_still_fails_closed_and_requires_same_person(self):
        traits = {"gender": "female", "apparent_age": "adult", "hair": "brown", "outfit": "linen shirt"}
        with self.assertRaises(ValueError):
            person_lock.build_person_lock(canon_still="first-frames/h3/S01-first.jpg", traits={}, shots={})
        with tempfile.TemporaryDirectory() as directory:
            film = _script_film(Path(directory), [
                {"id": "S01", "beat": _beat(True)},
                {"id": "S02", "beat": _beat(False)},
            ])
            with self.assertRaises(automation.StageFailure):
                automation.target_casting(film)
            (film / "qa/presenter-place.md").write_text("presenter\n")
            still = film / "first-frames/h3/S01-first.jpg"
            still.parent.mkdir(parents=True, exist_ok=True)
            still.write_bytes(b"face")
            lock = person_lock.build_person_lock(
                canon_still="first-frames/h3/S01-first.jpg", traits=traits, shots={}, place="studio",
            )
            lock = person_lock.apply_person_review(lock, "S01", film=film)
            lock["shots"]["S01"]["same_person"] = False
            errs = person_lock.validate_person_lock_data(lock, film, [{"id": "S01"}])
            self.assertTrue(any("same_person must be true" in err for err in errs), errs)
            self.assertEqual(file_sha256(still), lock["shots"]["S01"]["still_sha256"])

    def test_hands_only_anchor_does_not_force_serial_stills(self):
        hands = {"presenter_mode": "hands_only", "presenter_required": False, "shots": {}}
        face = {"traits": {"gender": "female"}, "shots": {}}
        ready = {"shots": {"S01": {"status": "PASS"}}}
        self.assertFalse(automation.anchor_requires_serial_stills(hands, "S01"))
        self.assertTrue(automation.anchor_requires_serial_stills(face, "S01"))
        self.assertFalse(automation.anchor_requires_serial_stills(ready, "S01"))

    def test_person_consistent_false_blocks_only_when_presenter_is_visible(self):
        hidden = shot_review._product_checks(_product(False), 1, {}, presenter_visible=False)
        shown = shot_review._product_checks(_product(False), 1, {}, presenter_visible=True)
        self.assertEqual(shot_review.person_consistency_check(False), "person_unseen")
        self.assertEqual(shot_review.person_consistency_check(True), "person")
        hidden_decision = review_policy.evaluate([], hidden)
        shown_decision = review_policy.evaluate([], shown)
        self.assertNotIn("person", [item["check"] for item in hidden_decision["blocking_issues"]])
        self.assertEqual(hidden_decision["verdict"], "PASS")
        self.assertIn("person_unseen", [item["check"] for item in hidden_decision["minor_issues"]])
        self.assertIn("person", [item["check"] for item in shown_decision["blocking_issues"]])
        self.assertEqual(shown_decision["verdict"], "FAIL")
        self.assertEqual(review_policy.load_policy()["checks"]["person"]["severity"], "blocking")

    def test_beat_decision_and_subclip_gate_follow_presenter_visible(self):
        scale = {"mode": "detail", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        response = {
            **dict.fromkeys((*shot_review.BEAT_FLAGS, *shot_review.PRODUCT_FLAGS), True),
            "person_consistent": False,
            "opening_composition_match": True,
            "shot_size_delta": 0,
            "identity_ok": [True],
            "product_visible": [True],
            "scale": [scale],
            "issues": [],
        }
        base = {
            "review_kind": "h3-beat", "closeness": "own", "strict_hook": False, "actual_sec": 2,
            "generated_times": [0], "size": {},
            "beat": {**_beat(False), "t0": 0, "t1": 2, "shot_size": "close_up"},
        }
        hidden = shot_review.beat_decision(response, base)
        shown = shot_review.beat_decision(response, {**base, "beat": {**base["beat"], "presenter_visible": True}})
        self.assertNotIn("person", hidden["failure_categories"])
        self.assertEqual(hidden["status"], "PASS")
        self.assertIn("person", shown["failure_categories"])
        self.assertEqual(shown["status"], "FAIL")

        flags = dict(h3_submit.SUBCLIP_VISUAL_FLAGS, person_consistent=False)
        row = {"id": "S01", "beat": {"presenter_visible": False, "product_visible": True}}
        self.assertNotIn("person_consistent", h3_submit._subclip_visual_failures(row, flags))
        row["beat"]["presenter_visible"] = True
        self.assertIn("person_consistent", h3_submit._subclip_visual_failures(row, flags))
        prompt = inspect.getsource(h3_submit._review_subclip)
        self.assertIn("Absence of a face or presenter is correct", prompt)
        self.assertIn("set person_consistent true", inspect.getsource(shot_review._review_beat).lower())


class StillHandsOnlyDemotionTests(unittest.TestCase):
    def test_hands_only_still_can_pass_without_same_person(self):
        scale = {"mode": "desk", "carry": "not_worn", "measurements": [], "bottom_above_waist": None}
        response = {
            **dict.fromkeys(automation.PERSON_FLAGS + automation.PRODUCT_FLAGS + ("no_captions",), True),
            "same_person": False,
            "scale": scale,
            "shot_size_delta": 0,
            "issues": [],
            "note": "",
        }
        context = {
            "review_kind": "still-locks",
            "strict_hook": False,
            "size": {"physical_cm": {"height": 12}},
            "beat": _beat(False),
            "target_person": {
                "presenter_mode": "hands_only",
                "presenter_required": False,
                "traits": {},
                "place": "not visible",
                "canon_still": "first-frames/h3/S01-first.jpg",
            },
        }
        hidden = review_policy.still_review(response, context)
        self.assertEqual(hidden["verdict"], "PASS")
        self.assertNotIn("person", [item["check"] for item in hidden["blocking_issues"]])
        face = review_policy.still_review(response, {**context, "target_person": {"traits": {}, "place": "studio"}})
        self.assertEqual(face["verdict"], "FAIL")
        self.assertIn("person", [item["check"] for item in face["blocking_issues"]])


if __name__ == "__main__":
    unittest.main()
