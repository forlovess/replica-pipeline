import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from replica_pipeline import action_adaptations, assemble_tools, asr_verify, h3_submit, hypit_bridge, matrix_audit, pipeline, script_lint, still_qa, superres, vlm_review, voice_lock
from replica_pipeline import review_policy, video_qa


def write_json(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False))


def make_video(path, duration, frequency=440, color='red'):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color={color}:s=144x256:r=25:d={duration}',
                    '-f', 'lavfi', '-i', f'sine=frequency={frequency}:duration={duration}', '-c:v', 'libx264', '-c:a', 'aac',
                    '-metadata', 'comment=generator signature', '-shortest', str(path)], check=True)


class ScriptContractTests(unittest.TestCase):
    def test_dual_projection(self):
        result = script_lint.compile_shot_text('<HOST><d>只要<99元|九十九元>。</d>')
        self.assertEqual(result['display'], '只要99元。')
        self.assertEqual(result['spoken'], '只要九十九元。')
        self.assertEqual(result['role'], 'HOST')

    def test_malformed_dialogue(self):
        with self.assertRaises(ValueError):
            script_lint.compile_shot_text('</d><d>你好')

    def test_generic_hook(self):
        self.assertTrue(script_lint.lint_hook({'spoken': '大家好，来看这个包。'}))
        self.assertFalse(script_lint.lint_hook({'spoken': '大家好，来看这个包。', 'allow_generic_hook': True,
                                               'allow_generic_hook_reason': 'Required series intro'}))
        self.assertTrue(script_lint.lint_hook({'spoken': '先看做工。', 'hook_start_sec': 3.1}))

    def test_upstream_lock_rejects_source_and_script_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            qa = film / 'qa'
            qa.mkdir()
            (film / 'prompts').mkdir()
            (film / 'source.mp4').write_bytes(b'source')
            write_json(qa / 'source.json', {'path': 'source.mp4', 'duration': 6, 'cuts_count': 1})
            write_json(qa / 'cuts.json', {'cuts': [{'t': 4}]})
            write_json(qa / 'source-regions.json', {
                'source_sha256': hashlib.sha256(b'source').hexdigest(),
                'text_regions': [], 'product_regions': [],
                'segments': [{'t0': start, 't1': end, 'kind': 'product_demo'}
                             for start, end in ((0, 4), (4, 6))],
            })
            (qa / 'presenter-place.md').write_text('Presenter and location')
            self.assertIn('silent_source', pipeline.validate_source(film)[0])
            write_json(qa / 'source-asr.json', {'segments': [{'text': '先看做工。'}]})
            (qa / 'VO-REMAKE.md').write_text('# VO\nS01: 先看做工。\n')
            write_json(qa / 'vo-density.json', {'source_chars': 4, 'remake_chars': 4, 'ratio': 1})
            plan = {'source_basis': 'scene_merge', 'shots': [{'id': 'S01', 'sec': 4, 't0': 0, 't1': 4, 'spoken': '先看做工。'}]}
            write_json(qa / 'REBEAT-PLAN.json', plan)
            (film / 'product.jpg').write_bytes(b'product')
            write_json(qa / 'PRODUCT-REFS.json', {'clean': ['product.jpg']})
            write_json(qa / 'SIZE-LOCK.json', {'source': 'first_frame'})
            with (
                mock.patch.object(action_adaptations, 'extract_review_frame', side_effect=lambda *args: args[-1]),
                mock.patch.object(action_adaptations, 'build_review_sheet', side_effect=lambda _, path, **kw: path),
                mock.patch.object(action_adaptations, 'invoke_vlm',
                                  return_value=({'action_adaptations': []}, 'codex:cli')),
            ):
                action_adaptations.propose_adaptations(film)
            prompt = film / 'prompts/S01.txt'
            prompt.write_text('<Picture 1><d>先看做工。</d>')
            pipeline.save(film, pipeline.blank_state(film.name))
            for stage in pipeline.STAGE_ORDER[:3]:
                self.assertEqual(pipeline.cmd_set(argparse.Namespace(film=str(film), stage=stage, status='pass', note='')), 0)
            args = argparse.Namespace(film=str(film), before='stills', shot='S01')
            self.assertEqual(pipeline.cmd_preflight(args), 0)
            prompt.write_text('<Picture 1> new camera move <d>先看做工。</d>')
            self.assertEqual(pipeline.cmd_preflight(args), 2)
            prompt.write_text('<Picture 1><d>先看做工。</d>')
            (qa / 'BRIEF-RULES.json').write_text('{oops}')
            with self.assertRaisesRegex(ValueError, 'BRIEF-RULES'):
                script_lint.compile_script_contract(film)
            (qa / 'BRIEF-RULES.json').unlink()
            write_json(qa / 'cuts.json', {'cuts': [{'t': 3}]})
            self.assertEqual(pipeline.cmd_preflight(args), 2)
            write_json(qa / 'vo-density.json', {'source_chars': 99, 'remake_chars': 99, 'ratio': 1})
            self.assertIn('expected source_chars=4', pipeline.validate_vo_density(film)[0])

    def test_review_detects_changed_and_new_reference_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / 'qa').mkdir()
            (film / 'first-frames/h3').mkdir(parents=True)
            still = film / 'first-frames/h3/S01-first.jpg'
            still.write_bytes(b'still')
            board = film / still_qa.STILL_SHEET_NAME
            board.write_bytes(b'board')
            diagram = film / 'diagram.jpg'
            diagram.write_bytes(b'diagram')
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            write_json(film / still_qa.SHEET_MANIFEST_NAME, {'sheet_sha256': digest(board), 'stills': {'S01': digest(still)},
                       'cells': [{'label': 'SIZE-DIAGRAM', 'source_sha256': digest(diagram)}]})
            spec = film / 'qa/SIZE-LOCK.json'
            write_json(spec, {'size_diagram': diagram.name})
            shots = [{'id': 'S01'}]
            self.assertEqual(still_qa.validate_still_sheet(film, shots), [])
            diagram.write_bytes(b'new')
            self.assertIn('SIZE-DIAGRAM changed', still_qa.validate_still_sheet(film, shots)[0])
            worn = film / 'worn.jpg'
            worn.write_bytes(b'worn')
            write_json(spec, {'size_diagram': diagram.name, 'worn_scale_ref': worn.name})



class ShotMeaningTests(unittest.TestCase):
    def test_hypit_passages_prefer_text_and_fall_back_to_words_in_order(self):
        transcript = {'schema': 'hypit.transcript@1', 'passages': [
            {'text': '這 個 包', 'words': [{'text': '不用這個'}]},
            {'text': ' ', 'words': [{'word': '只要'}, {'text': '９９'}, {'text': '元'}]},
        ]}
        recognized = asr_verify.transcript_text(transcript)
        self.assertEqual(recognized, '這 個 包 只要 ９９ 元')
        self.assertEqual(asr_verify.compare_meaning('這個包只要九十九元', recognized)['coverage'], 1.0)

    def test_empty_hypit_passages_represent_silence(self):
        self.assertEqual(asr_verify.transcript_text({'schema': 'hypit.transcript@1', 'passages': []}), '')

    def test_invalid_asr_is_a_tool_error_not_a_meaning_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr'):
                (film / folder).mkdir(parents=True)
            (film / 'shots/S01.mp4').write_bytes(b'shot')
            (film / 'prompts/S01.txt').write_text('<HOST><d>這個包好看。</d>')
            asr_path = film / 'qa/asr/S01.json'
            for output in ('{invalid', '{"passages": null}', '{"passages": [{"words": [{}]}]}'):
                with self.subTest(output=output):
                    asr_path.write_text(output)
                    with self.assertRaisesRegex(asr_verify.ASRToolError, r'S01: .*S01\.json'):
                        asr_verify.verify_shot_meaning(film, 'S01')
                    self.assertFalse((film / 'qa/H3-MEANING.json').exists())

    def test_hypit_transcribes_using_configured_project_outside_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            film = root / 'film'
            project = root / 'hypit-project'
            project.mkdir()
            write_json(project / 'package.json', {'hypit': {'project': True}})
            for folder in ('shots', 'prompts', 'qa'):
                (film / folder).mkdir(parents=True)
            video = film / 'shots/S01.mp4'
            video.write_bytes(b'shot')
            (film / 'prompts/S01.txt').write_text('<HOST><d>這個包好看。</d>')

            def transcribe(command, **kwargs):
                self.assertEqual(command[command.index('--project') + 1], str(project))
                self.assertIn(str(video), command)
                write_json(Path(command[command.index('--to') + 1]), {
                    'schema': 'hypit.transcript@1', 'passages': [{'text': '這 個 包 好 看。'}],
                })

            with mock.patch.dict(os.environ, {'REPLICA_HYPIT_PROJECT': str(project)}), mock.patch.object(
                asr_verify.shutil, 'which', return_value='/mock/bin/hypit'
            ), mock.patch.object(asr_verify.subprocess, 'run', side_effect=transcribe) as run:
                self.assertEqual(asr_verify.verify_shot_meaning(film, 'S01')['verdict'], 'PASS')
            run.assert_called_once()
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ['S01']), [])

    def test_hypit_tool_errors_are_distinct_from_meaning_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory).resolve()
            video = film / 'shot.mp4'
            asr = film / 'asr.json'
            manifest = film / 'package.json'
            with mock.patch.dict(os.environ, {'REPLICA_HYPIT_PROJECT': str(film)}), mock.patch.object(
                asr_verify.shutil, 'which', return_value=None
            ) as which, mock.patch.object(asr_verify.subprocess, 'run') as run:
                with self.assertRaisesRegex(asr_verify.ASRToolError, 'hypit executable not found'):
                    asr_verify._transcribe(film, 'S01', video, asr, 'zh')
                run.assert_not_called()

                which.return_value = '/mock/bin/hypit'
                write_json(manifest, {'hypit': {'project': False}})
                with self.assertRaisesRegex(asr_verify.ASRToolError, 'REPLICA_HYPIT_PROJECT.*not a Hypit project'):
                    asr_verify._transcribe(film, 'S01', video, asr, 'zh')
                run.assert_not_called()

                write_json(manifest, {'hypit': {'project': True}})
                run.side_effect = subprocess.CalledProcessError(1, 'hypit', output='CLI_ERROR runtime not configured')
                with self.assertRaisesRegex(asr_verify.ASRToolError, 'CLI_ERROR runtime not configured'):
                    asr_verify._transcribe(film, 'S01', video, asr, 'zh')
                run.assert_called_once()
                self.assertFalse(asr.exists())

                def invalid_transcript(command, **kwargs):
                    write_json(Path(command[command.index('--to') + 1]), {
                        'schema': 'hypit.transcript@1', 'passages': [{'words': [{}]}],
                    })

                run.side_effect = invalid_transcript
                with self.assertRaisesRegex(asr_verify.ASRToolError, 'passages contain no readable text or words'):
                    asr_verify._transcribe(film, 'S01', video, asr, 'zh')
                self.assertFalse(asr.exists())
                self.assertFalse(asr.with_suffix('.transcribing.json').exists())

    def test_asr_accepts_traditional_transcript_for_simplified_script(self):
        expected = '这扇门开了，这双鞋不会打滑，只要两百元。'
        recognized = '這扇門開了，這雙鞋不會打滑，只要兩百元。'
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr'):
                (film / folder).mkdir(parents=True)
            (film / 'shots/S01.mp4').write_bytes(b'shot')
            (film / 'prompts/S01.txt').write_text(f'<HOST><d>{expected}</d>')
            asr_path = film / 'qa/asr/S01.json'
            transcript = {'schema': 'hypit.transcript@1', 'passages': [{'text': recognized}]}
            write_json(asr_path, transcript)

            result = asr_verify.verify_shot_meaning(film, 'S01', asr_path=asr_path)
            self.assertEqual(result['verdict'], 'PASS')
            self.assertEqual(result['coverage'], 1.0)
            self.assertEqual(result['cer'], 0.0)
            self.assertEqual(result['issues'], [])
            self.assertEqual(result['recognized'], recognized)
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ['S01']), [])

    def test_asr_accepts_homophones_and_reports_glyph_differences(self):
        expected = '出门就看中这一只。粉格美乐蒂双肩包，打开有主袋和拉链内袋，前袋、侧袋也清楚。'
        recognized = '出门就看重这一纸。粉格美乐地双肩包，打开有主带和拉鍊内带，前带、側带也清楚。'
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr'):
                (film / folder).mkdir(parents=True)
            (film / 'shots/S01.mp4').write_bytes(b'shot')
            (film / 'prompts/S01.txt').write_text(f'<HOST><d>{expected}</d>')
            write_json(film / 'qa/asr/S01.json', {'text': recognized})
            result = asr_verify.verify_shot_meaning(film, 'S01')
            self.assertEqual(result['issues'], [])
            self.assertEqual(result['verdict'], 'PASS')
            self.assertEqual((result['coverage'], result['cer']), (1.0, 0.0))
            self.assertAlmostEqual(result['glyph_cer'], 9 / 33)
            self.assertEqual(result['homophones_accepted'], ['中→重', '只→纸', '蒂→地', '袋→带', '链→鍊', '侧→側'])
            self.assertIn('链→鍊', (film / 'qa/H3-MEANING.md').read_text())
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ['S01']), [])
            lock = film / 'qa/H3-MEANING.json'
            row = json.loads(lock.read_text())['shots']['S01']
            row.pop('homophones_accepted')
            row.pop('glyph_cer')
            write_json(lock, {'shots': {'S01': row}})
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ['S01']), [])
            row['cer'] = 9 / 33
            write_json(lock, {'shots': {'S01': row}})
            self.assertTrue(asr_verify.validate_meaning_lock_data(film, ['S01']))

    def test_asr_critical_words_stay_strict(self):
        for expected, recognized in (('一只', '一纸'), ('一只', '1纸'), ('只要9.9元', '只要九点九元'), ('不能', '布能'),
                                     ('非卖品', '飞卖品'), ('拉链和侧袋', '拉鍊和側带')):
            with self.subTest(expected=expected, recognized=recognized):
                self.assertEqual(asr_verify.compare_meaning(expected, recognized)['verdict'], 'PASS')
        for expected, recognized in (('一只', '两只'), ('四只', '似只'), ('能', '不能'),
                                     ('不能', '能'), ('布能', '不布能'), ('这是非卖品', '这是卖品')):
            with self.subTest(expected=expected, recognized=recognized):
                result = asr_verify.compare_meaning(expected, recognized)
                self.assertEqual(result['verdict'], 'FAIL')
                self.assertIn('number or negation changed', result['issues'])
        self.assertEqual(asr_verify.compare_meaning('拉链和侧袋', '今天外面下大雨')['verdict'], 'FAIL')

    def test_caption_alignment_uses_hypit_word_timings_and_homophones(self):
        with tempfile.TemporaryDirectory() as directory:
            asr = Path(directory) / 'asr.json'
            write_json(asr, {'format': 'hypit.transcript@1', 'passages': [{'words': [
                {'text': char, 'start_seconds': i, 'end_seconds': i + 0.5}
                for i, char in enumerate('看重这一纸')
            ]}]})
            chars = assemble_tools.asr_chars(asr)
            phrases = [{'spoken': '看中这一只', 'display': '看中这一只'}]
            aligned = assemble_tools._projected_alignment(phrases, chars, shot='S01')
            self.assertEqual(aligned, [('看中这一只', chars[0], chars[4], None)])
            self.assertEqual((chars[0]['start'], chars[4]['end']), (0, 4.5))

    def test_asr_detects_substitutions_omissions_and_tampering(self):
        expected = '只要九十九元，包内有拉链，不能水洗。'
        for bad in ('只要九十八元，包内有拉链，不能水洗。', '只要99元，包内有磁扣，不能水洗。',
                    '只要99元，不能水洗。', '只要99元，包内有拉链，能水洗。', '包内有拉链，只要99元，不能水洗。'):
            with self.subTest(bad=bad):
                self.assertEqual(asr_verify.compare_meaning(expected, bad)['verdict'], 'FAIL')
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr'):
                (film / folder).mkdir(parents=True)
            (film / 'shots/S01.mp4').write_bytes(b'shot')
            (film / 'prompts/S01.txt').write_text('<HOST><d>只要<99元|九十九元>，包内有拉链，不能水洗。</d>')
            asr_path = film / 'qa/asr/S01.json'
            write_json(asr_path, {'text': '只要99元，包内有拉链，不能水洗。'})
            self.assertEqual(asr_verify.verify_shot_meaning(film, 'S01')['verdict'], 'PASS')
            self.assertEqual(asr_verify.validate_meaning_lock_data(film, ['S01']), [])
            asr_path.write_text(asr_path.read_text() + '\n')
            self.assertIn('stale', asr_verify.validate_meaning_lock_data(film, ['S01'])[0])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_failed_acceptance_preserves_task_and_does_not_publish_voice(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr', 'tasks'):
                (film / folder).mkdir(parents=True)
            make_video(film / 'shots/S01.mp4', 4)
            (film / 'prompts/S01.txt').write_text('<Picture 1><d>这个包好看。</d>')
            write_json(film / 'qa/REBEAT-PLAN.json', {'shots': [{'id': 'S01', 'sec': 4, 'spoken': '这个包好看。'}]})
            task = film / 'tasks/S01.task.json'
            write_json(task, {'task_id': 'same-id', 'state': 'NEEDS_ACCEPTANCE'})
            asr = film / 'qa/asr/S01.json'
            write_json(asr, {'text': '这个包好看。'})
            from replica_pipeline import review_policy
            rejected = review_policy.evaluate([review_policy.issue("action_match", "wrong action", "match the action")])
            with mock.patch.object(h3_submit, 'pipeline_require'), mock.patch.object(
                h3_submit, 'review_shot', return_value={**rejected, 'status': 'FAIL', 'issues': ['wrong action']}
            ):
                with self.assertRaisesRegex(ValueError, 'wrong action'):
                    h3_submit.accept_downloaded_shot(film, 'S01')
            self.assertFalse(voice_lock.voice_meta_path(film).exists())
            self.assertEqual(json.loads(task.read_text())['state'], 'NEEDS_ACCEPTANCE')
            with mock.patch.object(h3_submit, 'pipeline_require'), mock.patch.object(
                h3_submit, 'review_shot', return_value={**review_policy.evaluate([]), 'status': 'PASS', 'issues': []}
            ) as review, mock.patch.object(h3_submit, 'accepted_shot_errors', return_value=[]), \
                    mock.patch.object(h3_submit, 'record_shot_review'):
                # review_shot is mocked, so the visual lock is not written; the bootstrap
                # durability check is covered by tests.test_night_batch_exit2_fixes.
                result = h3_submit.accept_downloaded_shot(film, 'S01')
                review.assert_called_once_with(film.resolve(), 'S01', provider='auto')
            self.assertTrue(result['ok'])
            self.assertTrue(voice_lock.voice_lock_path(film).is_file())
            self.assertEqual(json.loads(task.read_text())['task_id'], 'same-id')


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
class H3AudioAcceptanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.film = Path(directory.name)
        for folder in ('shots', 'prompts', 'qa/asr'):
            (self.film / folder).mkdir(parents=True)
        self.video = self.film / 'shots/S18.mp4'
        make_video(self.video, 6)
        (self.film / 'prompts/S18.txt').write_text('<HOST><d>这个包好看。</d>')
        write_json(self.film / 'qa/REBEAT-PLAN.json', {'shots': [{'id': 'S18', 'sec': 6, 'spoken': '这个包好看。'}]})
        write_json(self.film / 'qa/asr/S18.json', {'text': '这个包好看。'})

    def check_audio(self, segments):
        dbs = [-60.0] * 120
        for start, end, level in segments:
            first_bin, end_bin = round(start * 20), round(end * 20)
            dbs[first_bin:end_bin] = [level] * (end_bin - first_bin)
        review = {**review_policy.evaluate([]), 'status': 'PASS', 'issues': []}
        with (mock.patch.object(video_qa, 'audio_db_bins', return_value=dbs),
              mock.patch.object(h3_submit, 'review_shot', return_value=review)):
            return h3_submit._check_downloaded_shot(self.film, 'S18', self.video, {}, 'HOST', 'auto')

    def assert_audio_rejected(self, segments):
        with self.assertRaisesRegex(h3_submit.AttemptFailed, 'missing audio or unrecoverable mid-speech glitches') as error:
            self.check_audio(segments)
        self.assertEqual(error.exception.categories, ['audio'])

    def test_accepts_long_pause_after_leading_glitch(self):
        meaning, review = self.check_audio([(0.05, 0.2, -15), (1.8, 3.65, -12), (4.05, 5.85, -12)])
        self.assertEqual(meaning['verdict'], 'PASS')
        self.assertEqual(review['status'], 'PASS')

    def test_rejects_speech_pause_at_or_above_threshold(self):
        for speech_start in (4.0, 4.1):
            for leading in ([], [(0.05, 0.2, -15)]):
                with self.subTest(speech_start=speech_start, has_leading_glitch=bool(leading)):
                    self.assert_audio_rejected([*leading, (1.8, 2.5, -12), (speech_start, 5.85, -12)])

    def test_rejects_audio_without_speech_segments(self):
        self.assert_audio_rejected([])

    def test_rejects_mid_speech_glitch(self):
        self.assert_audio_rejected([(0, 0.6, -12), (1, 1.1, -5), (1.5, 2.5, -12)])


class AssemblyTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_mixed_h3_sizes_keep_default_delivery_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'qa'):
                (film / folder).mkdir()
            shots = [{'id': 'S01', 'sec': 2, 'silent': True}, {'id': 'S02', 'sec': 2, 'silent': True}]
            write_json(film / 'qa/REBEAT-PLAN.json', {'shots': shots})
            for row, size, color in zip(shots, ('480x864', '576x1024'), ('red', 'blue')):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color={color}:s={size}:r=24:d=2',
                                '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-shortest',
                                '-c:v', 'libx264', '-c:a', 'aac', str(film / 'shots' / f'{row["id"]}.mp4')], check=True)
            with mock.patch('sys.stdout', new_callable=io.StringIO) as stdout:
                self.assertEqual(pipeline.cmd_inspect_shots(argparse.Namespace(film=film, shot=None)), 0)
            self.assertEqual([entry['shot'] for entry in json.loads(stdout.getvalue())['shots']], ['S01', 'S02'])
            output = assemble_tools.assemble_film(film, skip_gate=True, allow_uncaptioned=True)
            captioned = Path(output['captioned'])
            self.assertEqual(output['assemble_check']['caption_font_px'], 56)
            clips = film / 'qa/assemble-work/clips'
            for path in (captioned, clips / 'S01.mp4', clips / 'S02.mp4'):
                info = superres._probe(path)
                self.assertEqual((info['width'], info['height']), (1152, 2048))
            self.assertAlmostEqual(superres._probe(captioned)['duration'], 4, delta=0.1)
            upscaled = film / 'upscaled.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(captioned), '-vf', 'scale=iw*2:ih*2',
                            '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'copy', str(upscaled)], check=True)
            info = superres._verify_video(captioned, upscaled)
            self.assertEqual((info['width'], info['height']), (2304, 4096))

    def test_lookahead_and_timeline_validation(self):
        graph = assemble_tools.build_ducking_filter(total_dur=7, lookahead_ms=190)
        self.assertEqual(graph.count('adelay=190'), 2)
        self.assertIn('[bgm_delayed][vo_detect]sidechaincompress=', graph)
        self.assertIn('release=800', graph)
        self.assertIn('atrim=start=0.190000:end=7.190000', graph)
        # Spanning audio merge requires non-silent owner VO; empty spoken is treated
        # as planned-silent and intentionally refuses to merge into one mux window.
        shots = [
            {'id': 'S01', 'sec': 4, 'spoken': '只要九十九元'},
            {'id': 'S02', 'sec': 4, 'audio_owner': 'S01', 'audio_in': 4, 'audio_out': 8, 'spoken': '包内有拉链'},
        ]
        result = assemble_tools.build_assembly_timeline(Path('.'), shots, durations={'S01': 8, 'S02': 4})
        self.assertEqual([(row['audio_in'], row['audio_out']) for row in result['audio']], [(0.0, 8.0)])
        with self.assertRaisesRegex(ValueError, 'out-of-range'):
            assemble_tools.build_assembly_timeline(Path('.'), shots, durations={'S01': 7, 'S02': 4})
        shots[0]['sec'] = 8
        result = assemble_tools.build_assembly_timeline(Path('.'), shots, durations={'S01': 8, 'S02': 4})
        self.assertEqual(result['duration'], 8)
        shots[0]['audio_owner'] = 'S02'
        with self.assertRaisesRegex(ValueError, 'earlier'):
            assemble_tools.build_assembly_timeline(Path('.'), shots, durations={'S01': 8, 'S02': 4})

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_spanning_audio_and_dual_caption_across_cut(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'prompts', 'qa/asr'):
                (film / folder).mkdir(parents=True)
            make_video(film / 'shots/S01.mp4', 8, 440)
            make_video(film / 'shots/S02.mp4', 4, 1500, 'blue')
            write_json(film / 'qa/REBEAT-PLAN.json', {'shots': [
                {'id': 'S01', 'sec': 4, 'audio_source_sec': 8, 'spoken': '<99元|九十九元>'},
                {'id': 'S02', 'sec': 4, 'audio_owner': 'S01', 'audio_in': 4, 'audio_out': 8},
            ]})
            write_json(film / 'qa/asr/S01.json', {'segments': [{'words': [
                {'word': '99', 'start': 3.55, 'end': 4.16}, {'word': '元', 'start': 4.16, 'end': 4.45},
            ]}]})
            with mock.patch.object(assemble_tools, 'burn_subtitles', side_effect=lambda src, cues, dest, **opts: assemble_tools._clean_remux(src, dest)):
                output = assemble_tools.assemble_film(film, skip_gate=True, width=144, height=256, matrix_seed='demo',
                                                      strip_h3_music=False)
            cues = json.loads((film / 'qa/captions.asr-cues.json').read_text())
            self.assertEqual(cues[0]['text'], '99元')
            self.assertLess(cues[0]['start'], 4)
            self.assertGreater(cues[0]['end'], 4)
            self.assertEqual(output['assemble_check']['matrix_variation']['seed'], 'demo')
            cut = film / 'qa/strict-with-bgm.mp4'
            audio = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', '5', '-i', str(cut), '-t', '1', '-vn',
                                             '-ac', '1', '-ar', '8000', '-f', 's8', '-'])
            signs = [sample > 127 for sample in audio]
            crossings = sum(left != right for left, right in zip(signs, signs[1:]))
            self.assertTrue(800 <= crossings <= 960, crossings)
            metadata = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format_tags=comment', '-of', 'json', str(cut)])
            self.assertNotIn(b'generator signature', metadata)
            self.assertIn('-map_metadata', assemble_tools.STRIP_METADATA)
            hypit = hypit_bridge.export_hypit_project(film)
            svml = Path(hypit['svml']).read_text()
            self.assertIn('id="audio-1" from="w-s01.start" for="8s"', svml)
            self.assertNotIn('a-s02', svml)
            if shutil.which('hypit'):
                for path in ('svml', 'svrun'):
                    subprocess.run(['hypit', 'check', str(Path(hypit[path]).name)], cwd=hypit['project_dir'], capture_output=True, check=True)


class MatrixAndSuperresTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_stage_seven_verifies_real_media_and_detects_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / 'qa').mkdir()
            source, output = film / 'qa/captioned.mp4', film / f'{film.name}.mp4'
            for path, size in ((source, '432x768'), (output, '864x1536')):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color=red:s={size}:d=0.16',
                                '-c:v', 'libx264', str(path)], check=True)
            allow = film / 'qa/superres-allow.json'
            write_json(allow, {'allow': True, 'by': 'user'})
            self.assertFalse(pipeline.artifacts_present(film, '7_superres')[0])
            write_json(film / 'qa/SUPERRES.json', {'status': 'PASS', 'scale': 2, 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                       'output_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'output_bytes': output.stat().st_size})
            for author in ('user', 'autorun'):
                with self.subTest(author=author):
                    write_json(allow, {'allow': True, 'by': author})
                    self.assertEqual(pipeline.artifacts_present(film, '7_superres'), (True, []))
            output.write_bytes(b'tampered')
            self.assertFalse(pipeline.artifacts_present(film, '7_superres')[0])

    def test_matrix_duplicate_detection_and_bgm_override(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            for name in ('01-one', '02-two'):
                film = batch / name
                (film / 'qa').mkdir(parents=True)
                (film / 'first-frames/h3').mkdir(parents=True)
                (film / 'qa/bgm.wav').write_bytes(b'shared')
                (film / 'first-frames/h3/S01-first.jpg').write_bytes(b'canon')
                (film / 'qa/VO-REMAKE.md').write_text('先看做工，走线平整又耐磨。')
            first = matrix_audit.audit_matrix([batch])
            self.assertFalse(first['ok'])
            self.assertEqual({row['type'] for row in first['findings']}, {'bgm', 'canon_still', 'vo', 'hook'})
            policy = batch / 'matrix-policy.json'
            write_json(policy, {'allowed_bgm_sha256': [hashlib.sha256(b'shared').hexdigest()]})
            (batch / '02-two/first-frames/h3/S01-first.jpg').write_bytes(b'different')
            (batch / '02-two/qa/VO-REMAKE.md').write_text('背带调起来很方便。')
            adaptation = {'t0': 0.2, 't1': 0.8, 'source_action': 'Fold the bag',
                          'replacement_action': 'Lift the backpack', 'reason': 'Rigid frame'}
            write_json(batch / '02-two/qa/REBEAT-PLAN.json',
                       {'shots': [{'id': 'S01', 'action_adaptations': [adaptation]}]})
            report = matrix_audit.audit_matrix(batch, policy_path=policy)
            self.assertTrue(report['ok'])
            self.assertEqual(report['action_adaptations'], {str((batch / '02-two').resolve()): {'S01': [adaptation]}})
            markdown = (batch / 'MATRIX-AUDIT.md').read_text()
            self.assertIn('Allowed: bgm', markdown)
            self.assertIn('02-two S01 (0.2–0.8 s) Fold the bag → Lift the backpack (Rigid frame)', markdown)

    def test_superres_chunks_resume_and_verified_download(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / 'qa').mkdir()
            (film / 'qa/captioned.mp4').write_bytes(b'0123456789')
            task = '12345678-1234-4321-8234-123456789012'
            output = b'verified upscale bytes'
            sha = hashlib.sha256(output).hexdigest()
            seen, uploaded = [], bytearray()
            running, fail_upload, bad_download = False, True, True

            def request(request, timeout):
                nonlocal running, fail_upload
                method, url = request.get_method(), request.full_url
                self.assertEqual(request.get_header('X-api-key'), 'secret')
                self.assertEqual(request.get_header('User-agent'), superres.USER_AGENT)
                seen.append((method, url))
                if url.endswith('/v1/upscales'):
                    self.assertEqual(json.loads(request.data), {'filename': 'captioned.mp4', 'scale': 2})
                    data = {'taskId': task}
                elif '/input?' in url:
                    offset = int(url.split('=')[-1])
                    self.assertEqual(request.get_header('Content-type'), 'application/octet-stream')
                    self.assertEqual(offset, len(uploaded))
                    if offset == 4 and fail_upload:
                        fail_upload = False
                        raise OSError('upload lost')
                    uploaded.extend(request.data)
                    return io.BytesIO(json.dumps({'data': {'uploadedBytes': len(uploaded)}}).encode())
                elif url.endswith('/start'):
                    self.assertEqual(request.get_header('Content-type'), 'application/json')
                    self.assertEqual(request.data, b'')
                    running = True
                    return io.BytesIO()
                elif url.endswith('/file'):
                    return io.BytesIO(output[:-1] + b'X' if bad_download else output)
                elif running:
                    running = False
                    data = {'status': 'RUNNING'}
                elif len(uploaded) == 10:
                    data = {'status': 'COMPLETED', 'output': {'sha256': sha, 'bytes': len(output)}}
                else:
                    data = {'status': 'UPLOADING', 'uploadedBytes': len(uploaded)}
                return io.BytesIO(json.dumps({'data': data}).encode())

            with (mock.patch.object(superres, 'require') as gate,
                  mock.patch.object(superres.urllib.request, 'urlopen', side_effect=request),
                  mock.patch.object(superres, 'CHUNK_BYTES', 4),
                  mock.patch.object(superres, '_verify_video', return_value={'width': 1152, 'height': 2048}),
                  mock.patch.dict(os.environ, {'SUPERRES_API_KEY': 'secret', 'SUPERRES_BASE_URL': 'http://localhost:9999'})):
                with self.assertRaisesRegex(OSError, 'upload lost'):
                    superres.run_superres(film, poll_interval=0)
                self.assertEqual(json.loads((film / 'qa/superres.task.json').read_text())['task_id'], task)
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    superres.run_superres(film, resume=True, poll_interval=0)
                self.assertFalse((film / f'{film.name}.mp4').exists())
                bad_download = False
                result = superres.run_superres(film, resume=True, poll_interval=0)
                self.assertEqual(superres.run_superres(film, resume=True, poll_interval=0), result)
                gate.assert_called_with(film.resolve(), 'superres')
            self.assertEqual(result['output_sha256'], sha)
            self.assertEqual((film / f'{film.name}.mp4').read_bytes(), output)
            self.assertEqual(bytes(uploaded), b'0123456789')
            self.assertEqual(sum(method == 'POST' and url.endswith('/v1/upscales') for method, url in seen), 1)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_superres_copies_source_audio_onto_silent_upscale(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            (film / 'qa').mkdir()
            source = film / 'qa/captioned.mp4'
            silent = film / 'qa/silent-upscale.mp4'
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=432x768:d=0.2',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.2', '-c:v', 'libx264', '-c:a', 'aac',
                            '-shortest', str(source)], check=True)
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=864x1536:d=0.2',
                            '-c:v', 'libx264', '-an', str(silent)], check=True)
            payload = silent.read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            task = '12345678-1234-4321-8234-123456789012'
            uploaded = bytearray()

            def request(request, timeout):
                method, url = request.get_method(), request.full_url
                if method == 'POST' and url.endswith('/v1/upscales'):
                    data = {'taskId': task}
                elif '/input?' in url:
                    uploaded.extend(request.data)
                    return io.BytesIO(json.dumps({'data': {'uploadedBytes': len(uploaded)}}).encode())
                elif url.endswith('/start'):
                    return io.BytesIO()
                elif url.endswith('/file'):
                    return io.BytesIO(payload)
                elif len(uploaded) == source.stat().st_size:
                    data = {'status': 'COMPLETED', 'output': {'sha256': sha, 'bytes': len(payload)}}
                else:
                    data = {'status': 'UPLOADING', 'uploadedBytes': len(uploaded)}
                return io.BytesIO(json.dumps({'data': data}).encode())

            with (mock.patch.object(superres, 'require'),
                  mock.patch.object(superres.urllib.request, 'urlopen', side_effect=request),
                  mock.patch.dict(os.environ, {'SUPERRES_API_KEY': 'secret', 'SUPERRES_BASE_URL': 'http://localhost:9999'})):
                result = superres.run_superres(film, poll_interval=0)
            final = film / f'{film.name}.mp4'
            self.assertTrue(result['audio_remuxed'])
            self.assertEqual(result['download_sha256'], sha)
            self.assertEqual(result['output_sha256'], hashlib.sha256(final.read_bytes()).hexdigest())
            streams = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type',
                                                '-of', 'csv=p=0', str(final)], text=True)
            self.assertIn('video', streams)
            self.assertIn('audio', streams)


class RoleVoiceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg required')
    def test_host_and_guest_banks_stay_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ('shots', 'qa', 'prompts'):
                (film / folder).mkdir()
            specs = [{'id': 'S01', 'role': 'HOST'}, {'id': 'S02', 'vo': '<GUEST>只要<99元|九十九元>。'},
                     {'id': 'S03', 'role': 'GUEST'}, {'id': 'S04', 'role': 'HOST'}]
            frames = film / 'first-frames/h3'
            frames.mkdir(parents=True)
            for row in specs:
                row['generation_mode'] = {'mode': 'first_frame'}
                for kind in ('first', 'end'):
                    (frames / f"{row['id']}-{kind}.jpg").write_bytes(b'image')
            (film / 'product.jpg').write_bytes(b'product')
            write_json(film / 'qa/PRODUCT-REFS.json', {'clean': ['product.jpg']})
            write_json(film / 'qa/SIZE-LOCK.json', {})
            write_json(film / 'qa/REBEAT-PLAN.json', {'shots': specs})
            guest_prompt = '<Picture 1><GUEST><d>只要<99元|九十九元>。</d>'
            (film / 'prompts/S02.txt').write_text(guest_prompt)
            make_video(film / 'shots/S01.mp4', 1, 440)
            make_video(film / 'shots/S02.mp4', 1, 880)
            host = voice_lock.extract_voice_from_shot(film)
            self.assertEqual(host['wav'], 'qa/voice-lock/S01-voice.wav')
            guest_payload, guest_meta = h3_submit.build_payload(film, 'S02', 4)
            self.assertEqual(guest_meta['mode'], 'ref2v')
            self.assertNotIn('referenceAudiosBase64', guest_payload)
            self.assertIn('九十九元', guest_payload['prompt'])
            self.assertNotIn('<GUEST>', guest_payload['prompt'])
            with self.assertRaisesRegex(ValueError, 'missing GUEST'):
                h3_submit.build_payload(film, 'S03', 4)
            guest = voice_lock.extract_voice_from_shot(film, role='GUEST')
            _, meta = h3_submit.build_payload(film, 'S03', 4)
            self.assertEqual(meta['voice_sha256'], guest['wav_sha256'])
            _, meta = h3_submit.build_payload(film, 'S04', 4)
            self.assertEqual(meta['voice_sha256'], host['wav_sha256'])
            self.assertNotEqual(host['wav_sha256'], guest['wav_sha256'])
            self.assertEqual(json.loads(voice_lock.voice_meta_path(film).read_text())['source_shot'], 'S01')


    def test_unmarked_beat_replays_voice_bank_without_asr_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            film = Path(directory)
            for folder in ("shots", "qa/voice-lock", "first-frames/h3"):
                (film / folder).mkdir(parents=True)
            (film / "shots/S01.mp4").write_bytes(b"guide")
            (film / "first-frames/h3/S02-first.jpg").write_bytes(b"frame")
            voice = voice_lock.voice_lock_path(film)
            voice.write_bytes(b"original bank")
            write_json(voice_lock.voice_meta_path(film), {
                "source_shot": "S01", "source_sha256": video_qa.file_sha256(film / "shots/S01.mp4"),
                "wav_sha256": video_qa.file_sha256(voice),
            })
            row = {"id": "S02", "spoken": "都好", "sec": 4, "job": "Hold still.", "generation_mode": {"mode": "beat"}}
            write_json(film / "qa/REBEAT-PLAN.json", {"shots": [{"id": "S01"}, row]})
            write_json(film / "qa/SIZE-LOCK.json", {})
            with mock.patch.object(h3_submit, "product_refs", return_value=([], [])), mock.patch.object(
                h3_submit, "shot_prompt", return_value="<Picture 1> <d>都好</d>"
            ):
                prompt, _, _, old = h3_submit._generation_inputs(film, row)
                self.assertEqual(old["voice_ref"], str(voice))
                self.assertIn("<Audio 1>", prompt)
                self.assertEqual(h3_submit._validate_task_inputs(film, "S02", {**old, "duration_requested": 4}), {})
                payload, new = h3_submit.build_payload(film, "S02", 4)
                self.assertNotIn("referenceAudiosBase64", payload)
                self.assertNotIn("speech_reference", new)
                self.assertEqual(new["beat_input_binding"]["input_mode"], "no_voice")
                self.assertEqual(h3_submit._validate_task_inputs(film, "S02", {**new, "duration_requested": 4}), {})
                self.assertEqual(h3_submit._validate_task_inputs(film, "S02", {**old, "duration_requested": 4}), {})
