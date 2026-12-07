import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from replica_pipeline import audio_stem, hypit_bridge
from replica_pipeline.video_qa import file_sha256


class SourceStemCacheTests(unittest.TestCase):
    def test_partial_stems_are_removed_before_separation(self):
        for stale in (("source-vocals.wav",), ("bgm.wav",), ("source-vocals.wav", "bgm.wav")):
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as directory:
                film = Path(directory)
                source = film / "source.mp4"
                source.write_bytes(b"source")
                qa = film / "qa"
                qa.mkdir()
                for name in stale:
                    (qa / name).write_bytes(b"partial")

                def check_cleanup(*args, **kwargs):
                    self.assertFalse((qa / "source-vocals.wav").exists())
                    self.assertFalse((qa / "bgm.wav").exists())
                    raise InterruptedError

                with (
                    patch.object(audio_stem, "probe_audio_stream", return_value={"has_audio": True, "channels": 2}),
                    patch.object(audio_stem, "_extract_source_wav"),
                    patch.object(audio_stem, "_separate_with_center_cancel", side_effect=check_cleanup),
                    self.assertRaises(InterruptedError),
                ):
                    audio_stem.extract_source_stems(film, source, engine="center-cancel")

    def test_matching_stems_are_reused_until_a_file_hash_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            qa = film / "qa"
            qa.mkdir()
            source = film / "source.mp4"
            source.write_bytes(b"source")
            vocals = film / audio_stem.VOCALS_REL
            bgm = film / audio_stem.BGM_REL
            vocals.write_bytes(b"vocals")
            bgm.write_bytes(b"bgm")
            manifest = {
                "source_sha256": file_sha256(source),
                "vocals": audio_stem.VOCALS_REL,
                "vocals_sha256": file_sha256(vocals),
                "usable_bgm": True,
                "bgm": audio_stem.BGM_REL,
                "bgm_sha256": file_sha256(bgm),
            }
            (film / audio_stem.STEM_MANIFEST_NAME).write_text(json.dumps(manifest))

            def check_cleanup(*args):
                self.assertFalse(vocals.exists())
                self.assertFalse(bgm.exists())
                raise InterruptedError

            with patch.object(audio_stem, "probe_audio_stream", side_effect=check_cleanup) as probe:
                self.assertEqual(audio_stem.extract_source_stems(film, source), manifest)
                probe.assert_not_called()
                self.assertEqual(vocals.read_bytes(), b"vocals")
                self.assertEqual(bgm.read_bytes(), b"bgm")
                bgm.write_bytes(b"corrupted")
                with self.assertRaises(InterruptedError):
                    audio_stem.extract_source_stems(film, source)


class SourcePrepResumeTests(unittest.TestCase):
    def test_resume_after_cuts_and_restart_after_source_change(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"first")
            qa = film / "qa"
            checkpoint = qa / "SOURCE-PREP.json"
            cuts_path = qa / "cuts.json"
            with (
                patch.object(hypit_bridge, "probe_source_video", return_value={"duration": 8}) as probe,
                patch.object(hypit_bridge, "detect_source_boundaries",
                             side_effect=[[{"t": 2}], [{"t": 4}], [{"t": 6}]]) as detect,
                patch.object(hypit_bridge, "extract_source_stems", side_effect=InterruptedError),
                patch.object(hypit_bridge, "build_source_overview"),
            ):
                with self.assertRaises(InterruptedError):
                    hypit_bridge.prepare_source(film, source, script=True)
                steps = json.loads(checkpoint.read_text())
                self.assertEqual(list(steps), ["probe", "cuts"])
                for step in steps.values():
                    self.assertEqual(step["source_sha256"], file_sha256(source))
                original = cuts_path.stat().st_mtime_ns

                hypit_bridge.prepare_source(film, source, script=True, extract_bgm=False)
                self.assertEqual(cuts_path.stat().st_mtime_ns, original)
                probe.assert_called_once()
                detect.assert_called_once()

                source.write_bytes(b"second")
                hypit_bridge.prepare_source(film, source, script=True, extract_bgm=False)
                self.assertEqual(json.loads(cuts_path.read_text())["cuts"], [{"t": 4}])
                self.assertEqual(probe.call_count, 2)

                cuts_path.unlink()
                hypit_bridge.prepare_source(film, source, script=True, extract_bgm=False)
                self.assertEqual(json.loads(cuts_path.read_text())["cuts"], [{"t": 6}])
                self.assertEqual(probe.call_count, 2)

    def test_completed_stems_and_asr_are_reused_while_artifacts_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            source = film / "source.mp4"
            source.write_bytes(b"source")
            manifest_path = film / audio_stem.STEM_MANIFEST_NAME
            asr_path = film / "qa/source-asr.json"

            def separate(*args, **kwargs):
                manifest = {"source_sha256": file_sha256(source), "has_audio": False}
                manifest_path.write_text(json.dumps(manifest))
                return manifest

            def transcribe(_film, _shot, _source, output, _language):
                output.write_text('{"text": "hello"}')

            with (
                patch.object(hypit_bridge, "probe_source_video", return_value={"duration": 8}),
                patch.object(hypit_bridge, "detect_source_boundaries", return_value=[]),
                patch.object(hypit_bridge, "extract_source_stems", side_effect=separate) as stems,
                patch.object(hypit_bridge, "build_source_overview"),
                patch("replica_pipeline.asr_verify._transcribe", side_effect=transcribe) as asr,
            ):
                options = {"script": True, "transcribe": True, "project_asr": True}
                hypit_bridge.prepare_source(film, source, **options)
                steps = json.loads((film / "qa/SOURCE-PREP.json").read_text())
                self.assertEqual(list(steps), ["probe", "cuts", "stems", "asr"])
                self.assertEqual({step["source_sha256"] for step in steps.values()}, {file_sha256(source)})

                hypit_bridge.prepare_source(film, source, **options)
                stems.assert_called_once()
                asr.assert_called_once()

                manifest_path.unlink()
                asr_path.unlink()
                hypit_bridge.prepare_source(film, source, **options)
                self.assertEqual(stems.call_count, 2)
                self.assertEqual(asr.call_count, 2)


class SourceCutEligibilityTests(unittest.TestCase):
    def test_platform_only_source_raises_no_eligible_cut(self):
        from replica_pipeline import automation, smoke

        with self.assertRaises(automation.StageFailure) as failure:
            automation.cut_plan([{"t0": 0, "t1": 4, "kind": "platform_endcard"}])
        self.assertEqual(failure.exception.categories[0], "no_eligible_cut")
        self.assertIn(failure.exception.categories[0], smoke.UNUSABLE_SOURCE)
