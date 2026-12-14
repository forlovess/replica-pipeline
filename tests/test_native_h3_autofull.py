"""Unit tests for native H3 zero-touch: ASR near-homophone, presenter bootstrap, assemble QC, night batch."""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from replica_pipeline import asr_verify, assemble_tools, h3_submit, night_batch, presenter_bootstrap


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
        # Negation red line (别买) must stay hard.
        bie = asr_verify.compare_meaning("别买这个包", "快买这个包", strict_additions=True)
        self.assertEqual(bie["verdict"], "FAIL", bie)

    def test_spaced_arabic_digits_match_chinese_numeral_thirty(self):
        # Live bucket S01: planned 三十多块…; Hypit ASR wrote "3 0 多 块…" and was
        # mis-serialized as changed words: #3E+1 → #3 #0.
        expected = "三十多块的包，背着像几百吧？就这么出门，今天就想显得干练一点。"
        recognized = "3 0 多 块 的 包 背 着 像 几 百 吧 就 这 么 出 门 今 天 就 想 显 得 干 练 一 点"
        result = asr_verify.compare_meaning(expected, recognized, strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertNotIn("number or negation changed", result["issues"])
        self.assertTrue(all(not issue.startswith("changed words:") for issue in result["issues"]))
        # Token encoding must stay fixed-point, not Decimal scientific notation.
        self.assertEqual(asr_verify._number("三十"), "30")
        self.assertEqual(asr_verify._tokens("三十多块")[0], "#30")
        self.assertEqual(asr_verify._tokens("3 0 多块")[0], "#30")

    def test_de_di_near_pair_helper(self):
        self.assertTrue(asr_verify._acoustic_near_pair("的", "地"))

    def test_lian_jian_short_line_passes(self):
        # 4-glyph zipper lines often dip below min_coverage on a single WhisperX miss.
        result = asr_verify.compare_meaning("拉链内袋", "拉键内袋", strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertIn("链→键", result["homophones_accepted"])
        self.assertTrue(asr_verify._acoustic_near_pair("链", "键"))

    def test_shang_sha_single_char_passes(self):
        result = asr_verify.compare_meaning(
            "上班、逛商场都合适", "上班、逛沙场都合适", strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertIn("商→沙", result["homophones_accepted"])
        self.assertTrue(asr_verify._acoustic_near_pair("商", "沙"))

    def test_single_echo_insertion_jie_passes(self):
        # WhisperX often echoes the 节 in 调节 as an extra glyph.
        result = asr_verify.compare_meaning(
            "肩带可调节。日常", "肩带可调节节。日常", strict_additions=True)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(result["issues"], [])
        # Novel single-char insertion that is not in expected still fails.
        novel = asr_verify.compare_meaning(
            "正面这个口带很好找", "正面这个口带要很好找", strict_additions=True)
        self.assertEqual(novel["verdict"], "FAIL", novel)
        self.assertIn("added spoken words: 要", novel["issues"])

    def test_mild_single_char_helper(self):
        self.assertTrue(asr_verify.is_mild_single_char_asr_issues(["changed words: 商 → 沙"]))
        self.assertTrue(asr_verify.is_mild_single_char_asr_issues(["added spoken words: 节"]))
        self.assertTrue(asr_verify.is_mild_single_char_asr_issues(
            ["changed words: 绒 → 乳", "added spoken words: 人"]))
        self.assertFalse(asr_verify.is_mild_single_char_asr_issues(
            ["changed words: 商 → 沙", "number or negation changed"]))

    def test_rong_ru_and_edge_pad_pass(self):
        # Same-onset WhisperX drift + trailing redundant glyph (night-batch S05).
        result = asr_verify.compare_meaning(
            "你会怎么搭？包上两团毛绒挺俏皮",
            "你会怎么搭？包上两团毛乳挺俏皮人",
            strict_additions=True,
        )
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertIn("绒→乳", result["homophones_accepted"])
        self.assertTrue(asr_verify._acoustic_near_pair("绒", "乳"))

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


class QueueFullRetryTests(unittest.TestCase):
    def _film(self, root: Path) -> Path:
        film = root / "film"
        for folder in ("shots", "tasks", "qa"):
            (film / folder).mkdir(parents=True)
        return film

    def _queue_full(self) -> HTTPError:
        return HTTPError("/v1/videos", 429, "Too Many Requests", {}, io.BytesIO(b'{"error":"QUEUE_FULL"}'))

    def test_queue_full_retries_then_submits_without_rejected_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            film = self._film(Path(directory))
            taskf = film / "tasks/S01.task.json"
            video = film / "shots/S01.mp4"
            row = {"id": "S01", "sec": 4, "spoken": "分开放。", "generation_mode": {"mode": "beat"}}
            state = {"state": "SUBMITTING", "shot": "S01", "generation_mode": {"mode": "beat"}}
            download = Path(directory) / "h3-download.mp4"
            _color_mp4(download, sec=0.5)
            responses = [
                self._queue_full(),
                self._queue_full(),
                b'{"taskId":"queue-ok-1"}',
                b'{"status":"SUCCEEDED"}',
                download.read_bytes(),
            ]
            with mock.patch.object(h3_submit, "api_key", return_value="fake"), \
                    mock.patch.object(h3_submit, "poll_timeout_sec", return_value=600), \
                    mock.patch.object(h3_submit, "req", side_effect=responses) as req, \
                    mock.patch.object(h3_submit.time, "sleep") as sleep, \
                    mock.patch.object(h3_submit, "_normalize_beat_download", return_value={}):
                out = h3_submit._submit_and_download(film, row, taskf, video, state, {"prompt": "x"},
                                                     normalize=False)
            self.assertEqual(out["task_id"], "queue-ok-1")
            self.assertEqual(out["state"], "NEEDS_ACCEPTANCE")
            self.assertTrue(video.is_file())
            self.assertGreaterEqual(sleep.call_count, 2)
            self.assertTrue(any(call.args == (30,) for call in sleep.call_args_list))
            saved = json.loads(taskf.read_text())
            self.assertNotEqual(saved.get("state"), "REJECTED")
            self.assertEqual(req.call_count, 5)

    def test_queue_full_deadline_raises_poll_timeout_not_attempt_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            film = self._film(Path(directory))
            taskf = film / "tasks/S01.task.json"
            video = film / "shots/S01.mp4"
            row = {"id": "S01", "sec": 4, "spoken": "分开放。", "generation_mode": {"mode": "beat"}}
            state = {"state": "SUBMITTING", "shot": "S01", "generation_mode": {"mode": "beat"}}
            # First QUEUE_FULL starts the wait clock; second call is already past a 0s budget.
            with mock.patch.object(h3_submit, "api_key", return_value="fake"), \
                    mock.patch.object(h3_submit, "poll_timeout_sec", return_value=0), \
                    mock.patch.object(h3_submit, "req", side_effect=[self._queue_full()]), \
                    mock.patch.object(h3_submit.time, "sleep"):
                with self.assertRaises(h3_submit.PollTimeout) as raised:
                    h3_submit._submit_and_download(film, row, taskf, video, state, {"prompt": "x"},
                                                   normalize=False)
            self.assertIsInstance(raised.exception, h3_submit.PollTimeout)
            self.assertEqual(raised.exception.categories, ["infra_poll_timeout"])
            saved = json.loads(taskf.read_text())
            self.assertEqual(saved["state"], "ERROR")
            self.assertEqual(saved.get("failure_categories"), ["infra_poll_timeout"])
            self.assertNotEqual(saved.get("state"), "REJECTED")
            self.assertFalse(video.is_file())
            # Capacity timeout does not archive a burned shot attempt.
            self.assertFalse((film / "qa/CANDIDATES.json").is_file())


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

    def test_projected_alignment_accepts_acoustic_near_tokens(self):
        # WhisperX 链→键 must still project phrase timings for Stage 6 caption sync.
        chars = [
            {"text": ch, "start": i * 0.4, "end": i * 0.4 + 0.35}
            for i, ch in enumerate("拉键内袋")
        ]
        phrases = [{"spoken": "拉链内袋", "display": "拉链内袋"}]
        aligned = assemble_tools._projected_alignment(phrases, chars, shot="S03")
        self.assertEqual(len(aligned), 1)
        display, first, last, _ = aligned[0]
        self.assertEqual(display, "拉链内袋")
        self.assertEqual(first["text"], "拉")
        self.assertEqual(last["text"], "袋")
        self.assertAlmostEqual(first["start"], 0.0)
        self.assertAlmostEqual(last["end"], 1.55)

    def test_script_caption_text_ignores_asr_glyphs(self):
        # Burned captions must keep plan orthography even when ASR heard 键.
        self.assertEqual(
            assemble_tools.script_caption_text({"spoken": "拉链内袋", "display": "拉链内袋"}),
            "拉链内袋",
        )
        self.assertEqual(
            assemble_tools.script_caption_text("<d>拉链内袋</d>"),
            "拉链内袋",
        )
        self.assertEqual(
            assemble_tools.script_caption_text("<d>拉链内袋。</d>"),
            "拉链内袋",
        )
        # Dual-text display side wins for on-screen glyphs (<display|spoken>).
        self.assertEqual(
            assemble_tools.script_caption_text("<d><¥19.9|十九块九></d>"),
            "¥19.9",
        )
        chars = [
            {"text": ch, "start": i * 0.35, "end": i * 0.35 + 0.3}
            for i, ch in enumerate("拉键内袋")
        ]
        phrases = [{"spoken": "拉链内袋", "display": "拉链内袋"}]
        dbs = [-12.0] * 40
        with mock.patch.object(assemble_tools, "audio_db_bins", return_value=dbs):
            cues = assemble_tools.align_phrases_to_asr(
                Path("dummy.mp4"), chars, phrases,
                trim_t0=0.0, clip_dur=2.0, shot="S03",
            )
        self.assertEqual(cues[0]["text"], "拉链内袋")
        self.assertEqual(cues[0]["source"], "script")
        self.assertNotIn("键", cues[0]["text"])

    def test_detect_trim_window_cuts_trailing_silence(self):
        chars = [
            {"text": "分", "start": 0.50, "end": 0.70},
            {"text": "开", "start": 0.70, "end": 0.90},
            {"text": "放", "start": 0.90, "end": 2.00},
        ]
        # 0.50s of limp hold after the last glyph (> 0.20s threshold).
        audio = {
            "duration": 2.50,
            "segments": [(0.50, 2.00)],
            "leading_glitch": None,
        }
        with mock.patch.object(assemble_tools, "scan_audio_glitches", return_value=audio):
            win = assemble_tools.detect_trim_window(Path("dummy.mp4"), chars)
        self.assertTrue(win["trimmed_tail"])
        self.assertAlmostEqual(win["last_word_end"], 2.00)
        self.assertAlmostEqual(win["trailing_silence"], 0.50)
        self.assertAlmostEqual(win["t1"], 2.40)  # last_word_end + 0.40 speech-tail pad
        self.assertGreaterEqual(win["tail_pad_applied"], assemble_tools.SPEECH_TAIL_PAD_SEC - 1e-6)
        self.assertGreaterEqual(win["t1"] - win["t0"], assemble_tools.MIN_CLIP_SEC - 1e-6)

    def test_detect_trim_window_honors_min_clip_floor(self):
        chars = [
            {"text": "好", "start": 0.50, "end": 0.70},
            {"text": "看", "start": 0.70, "end": 0.85},
        ]
        audio = {
            "duration": 2.00,
            "segments": [(0.50, 0.85)],
            "leading_glitch": None,
        }
        with mock.patch.object(assemble_tools, "scan_audio_glitches", return_value=audio):
            win = assemble_tools.detect_trim_window(Path("dummy.mp4"), chars)
        self.assertTrue(win["trimmed_tail"])
        # last_word_end+0.40 would be 1.25, but floor keeps clip >= 1.2s from t0.
        self.assertAlmostEqual(win["t1"], round(win["t0"] + assemble_tools.MIN_CLIP_SEC, 3))

    def test_detect_trim_window_keeps_short_tail_hold(self):
        chars = [
            {"text": "好", "start": 0.20, "end": 0.40},
            {"text": "看", "start": 0.40, "end": 0.60},
        ]
        audio = {
            "duration": 0.75,
            "segments": [(0.20, 0.60)],
            "leading_glitch": None,
        }
        with mock.patch.object(assemble_tools, "scan_audio_glitches", return_value=audio):
            win = assemble_tools.detect_trim_window(Path("dummy.mp4"), chars)
        self.assertFalse(win["trimmed_tail"])
        self.assertAlmostEqual(win["trailing_silence"], 0.15)
        # Short leftover uses pad_out / tail_keep path (restores full clip when tiny).
        self.assertAlmostEqual(win["t1"], 0.75)

    def test_qc_and_export_pass_for_valid_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film"
            _write_json(film / "qa/REBEAT-PLAN.json", {
                "shots": [
                    {"id": "S01", "visual_sec": 2.0, "silent": False},
                    {"id": "S02", "visual_sec": 2.0, "silent": False},
                ],
            })
            video = film / "qa/captioned.mp4"
            _color_mp4(video, sec=4.0, color="blue")
            _write_json(film / "qa/assemble-check.json", {
                "total_duration": 4.0,
                "explicit_silent": False,
            })
            qc = assemble_tools.qc_assembled_film(film, duration_tolerance=0.2)
            self.assertTrue(qc["ok"], qc)
            self.assertAlmostEqual(qc["duration"], 4.0, delta=0.35)
            self.assertAlmostEqual(qc["planned_duration"], 4.0, delta=0.01)
            export_dir = film.parent / "exports"
            out = assemble_tools.export_assembled_film(film, export_dir)
            self.assertTrue(out.is_file())
            self.assertEqual(out.parent, export_dir)

    def test_qc_fails_on_duration_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory) / "film"
            _write_json(film / "qa/REBEAT-PLAN.json", {
                "shots": [{"id": "S01", "visual_sec": 8.0, "silent": True}],
            })
            _color_mp4(film / "qa/captioned.mp4", sec=1.0, color="blue")
            _write_json(film / "qa/assemble-check.json", {
                "total_duration": 8.0, "explicit_silent": True,
            })
            qc = assemble_tools.qc_assembled_film(film, duration_tolerance=0.15)
            self.assertFalse(qc["ok"], qc)
            self.assertTrue(any("duration mismatch" in issue for issue in qc["issues"]))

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
                report = night_batch.batch_autorun(
                    [root], assemble=True, report_dir=root, overlap_stages=False,
                )
            self.assertEqual(calls, ["a", "b"])
            self.assertEqual(report["total"], 2)
            self.assertEqual(report["passed"], 1)
            self.assertEqual(report["failed"], 1)
            self.assertTrue((root / "BATCH_REPORT.json").is_file())
            self.assertTrue((root / "BATCH_REPORT.md").is_file())


if __name__ == "__main__":
    unittest.main()
