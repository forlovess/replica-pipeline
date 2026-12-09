"""Unit tests for native H3 zero-touch: ASR near-homophone, presenter bootstrap, assemble QC, night batch."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import asr_verify, assemble_tools, night_batch, presenter_bootstrap


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _tone_wav(path: Path, *, sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}",
         "-ac", "1", "-ar", "16000", str(path)],
        check=True, capture_output=True,
    )


def _color_mp4(path: Path, *, sec: float = 1.0, color: str = "red", silent: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=320x560:d={sec}"]
    if silent:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={sec}"]
    else:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}"]
    cmd += ["-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)


class AcousticNearHomophoneTests(unittest.TestCase):
    def test_kuan_chuang_single_char_passes(self):
        result = asr_verify.compare_meaning("这款包很好", "这床包很好", strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertIn("款→床", result["homophones_accepted"])

    def test_two_char_changes_still_fail(self):
        # 款→床 is acoustic-near, but 包→盒 is a real meaning swap → still FAIL.
        result = asr_verify.compare_meaning("这款包很好看", "这床盒很好看", strict_additions=True)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertTrue(any(issue.startswith("changed words:") for issue in result["issues"]))

    def test_negation_and_number_still_fail(self):
        neg = asr_verify.compare_meaning("这个包不好", "这个包好", strict_additions=True)
        self.assertEqual(neg["verdict"], "FAIL")
        num = asr_verify.compare_meaning("只要 29 块", "只要 39 块", strict_additions=True)
        self.assertEqual(num["verdict"], "FAIL")

    def test_de_di_near_pair_helper(self):
        self.assertTrue(asr_verify._acoustic_near_pair("的", "地"))

    def test_lian_jian_short_line_passes(self):
        # 4-glyph zipper lines often dip below min_coverage on a single WhisperX miss.
        result = asr_verify.compare_meaning("拉链内袋", "拉键内袋", strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertIn("链→键", result["homophones_accepted"])
        self.assertTrue(asr_verify._acoustic_near_pair("链", "键"))

    def test_short_line_edge_garble_passes(self):
        # 3-glyph lines keep full coverage when WhisperX pads a 2-char garble prefix.
        for pad in ("恭喜", "多喜"):
            with self.subTest(pad=pad):
                result = asr_verify.compare_meaning("分开放", pad + "分开放", strict_additions=True)
                self.assertEqual(result["verdict"], "PASS", result)

    def test_short_line_red_lines_still_fail(self):
        # Core product / brand deformation is not a near-homophone pass.
        brand = asr_verify.compare_meaning("美乐蒂双肩包", "迪奥双肩包", strict_additions=True)
        self.assertEqual(brand["verdict"], "FAIL", brand)
        # Multi-char kit/size garble prefix stays blocked.
        kit = asr_verify.compare_meaning("分开放", "中广景迷你款分开放", strict_additions=True)
        self.assertEqual(kit["verdict"], "FAIL", kit)
        self.assertTrue(any(issue.startswith("added spoken words:") for issue in kit["issues"]))
        # Longer WhisperX scramble around a short line still fails.
        scramble = asr_verify.compare_meaning("分开放", "分開出分獎開放", strict_additions=True)
        self.assertEqual(scramble["verdict"], "FAIL", scramble)
        # Negation on a short line remains a hard fail.
        neg = asr_verify.compare_meaning("不好看", "好看", strict_additions=True)
        self.assertEqual(neg["verdict"], "FAIL", neg)




class PresenterBootstrapTests(unittest.TestCase):
    def test_seeds_person_lock_place_canon_and_voice_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "template"
            film = root / "film"
            qa = template / "qa"
            qa.mkdir(parents=True)
            still = template / "first-frames" / "h3" / "S01-first.jpg"
            still.parent.mkdir(parents=True)
            still.write_bytes(b"jpeg-bytes")
            (qa / "presenter-place.md").write_text("# place\n- gender: 女性\n", encoding="utf-8")
            _write_json(qa / "PERSON-LOCK.json", {
                "traits": {
                    "gender": "女性", "apparent_age": "成年青年",
                    "hair": "黑色短发", "outfit": "浅蓝上衣",
                },
                "place": "浅灰工作室",
                "presenter_place_md": "qa/presenter-place.md",
                "canon_still": "first-frames/h3/S01-first.jpg",
                "shots": {"S01": {"status": "PASS"}},
            })
            bank = root / "master_voice_bank"
            _tone_wav(bank / "S01-voice.wav")
            _write_json(bank / "VOICE-LOCK.json", {
                "source_shot": "S01",
                "wav": "S01-voice.wav",
                "roles": {"HOST": {"source_shot": "S01", "wav": "S01-voice.wav", "master": True}},
            })

            first = presenter_bootstrap.bootstrap_film_presenter(
                film, presenter_template=template, master_voice_bank=bank)
            self.assertIn("qa/PERSON-LOCK.json", first["created"])
            self.assertIn("qa/presenter-place.md", first["created"])
            self.assertIn("qa/canon_still.jpg", first["created"])
            self.assertTrue((film / "qa/PERSON-LOCK.json").is_file())
            self.assertTrue((film / "qa/voice-lock/S01-voice.wav").is_file())
            person = json.loads((film / "qa/PERSON-LOCK.json").read_text())
            self.assertEqual(person["traits"]["gender"], "女性")
            self.assertEqual(person["shots"], {})

            (film / "qa/PERSON-LOCK.json").write_text('{"keep": true}\n', encoding="utf-8")
            second = presenter_bootstrap.bootstrap_film_presenter(
                film, presenter_template=template, master_voice_bank=bank)
            self.assertNotIn("qa/PERSON-LOCK.json", second["created"])
            self.assertEqual(json.loads((film / "qa/PERSON-LOCK.json").read_text()), {"keep": True})

    def test_promote_master_voice_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            film = root / "film"
            dest = root / "global-bank"
            _tone_wav(film / "qa/voice-lock/S01-voice.wav")
            _write_json(film / "qa/VOICE-LOCK.json", {
                "source_shot": "S01",
                "wav": "qa/voice-lock/S01-voice.wav",
                "roles": {"HOST": {"source_shot": "S01", "wav": "qa/voice-lock/S01-voice.wav"}},
            })
            out = presenter_bootstrap.promote_master_voice_bank(film, master_voice_bank=dest)
            self.assertEqual(out, dest.resolve())
            self.assertTrue((dest / "S01-voice.wav").is_file())
            self.assertTrue((dest / "VOICE-LOCK.json").is_file())


class AssembleQcExportTests(unittest.TestCase):
    def test_sanitize_export_name_strips_banned_tokens(self):
        name = assemble_tools.sanitize_export_name("美乐蒂-大容量29元防水包")
        self.assertNotIn("大容量", name)
        self.assertNotIn("元", name)
        self.assertNotIn("防水", name)


    def test_qc_and_export_pass_for_valid_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film"
            _write_json(film / "qa/REBEAT-PLAN.json", {
                "shots": [{"id": "S01", "visual_sec": 1.0, "silent": True}],
            })
            video = film / "qa/captioned.mp4"
            _color_mp4(video, sec=1.0, color="blue")
            _write_json(film / "qa/assemble-check.json", {"total_duration": 1.0})
            qc = assemble_tools.qc_assembled_film(film, duration_tolerance=0.5)
            self.assertTrue(qc["ok"], qc)
            export_dir = film.parent / "exports"
            out = assemble_tools.export_assembled_film(film, export_dir)
            self.assertTrue(out.is_file())
            self.assertEqual(out.parent, export_dir)


    def test_qc_fails_on_missing_video(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film"
            (film / "qa").mkdir(parents=True)
            qc = assemble_tools.qc_assembled_film(film)
            self.assertFalse(qc["ok"])


class NightBatchTests(unittest.TestCase):
    def test_discover_and_serial_continue_on_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "a"
            b = root / "b"
            for film in (a, b):
                (film / "qa").mkdir(parents=True)
                (film / "source-excerpt.mp4").write_bytes(b"x")
            calls = []

            def fake_autorun(film, **kwargs):
                calls.append(Path(film).name)
                if Path(film).name == "a":
                    return {"verdict": "FAIL", "failure_stage": "5_h3", "reason": "boom"}
                return {"verdict": "PASS", "export": str(film / "qa/captioned.mp4")}

            with mock.patch.object(night_batch.automation, "autorun", side_effect=fake_autorun):
                report = night_batch.batch_autorun([root], assemble=True, report_dir=root)
            self.assertEqual(calls, ["a", "b"])
            self.assertEqual(report["total"], 2)
            self.assertEqual(report["passed"], 1)
            self.assertEqual(report["failed"], 1)
            self.assertTrue((root / "BATCH_REPORT.json").is_file())
            self.assertTrue((root / "BATCH_REPORT.md").is_file())


if __name__ == "__main__":
    unittest.main()
