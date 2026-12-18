"""Exercise the speech compiler and importer using synthetic probe metadata only."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'skills/yichen-jianying-edit/scripts')]
import edit_plan
import jy14_headless as headless


class SubtitleTimingTests(unittest.TestCase):
    def setUp(self):
        work = ROOT / 'work'
        work.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        source = self.work / 'synthetic.bin'
        source.write_bytes(b'fixture')
        self.raw = {
            'schema': 'jianying-edit-plan/v1', 'settings_confirmed': True,
            'check_decisions_pending': False, 'source': str(source),
            'source_sha256': edit_plan.digest(source), 'source_duration': 6,
            'fps': 30, 'speed': 7.5,
            'keeps': [{'start': n, 'end': n + .5} for n in range(3)],
        }
        metadata = {'format': {'duration': '6'}, 'streams': [
            {'codec_type': 'video', 'codec_name': 'h264', 'pix_fmt': 'yuv420p',
             'width': 640, 'height': 360}, {'codec_type': 'audio', 'codec_name': 'aac'}]}
        probe = patch('subprocess.check_output', return_value=json.dumps(metadata).encode())
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    def compile(self, start, end, text='cue'):
        self.raw['subtitles'] = [{'text': text, 'start': start, 'end': end}]
        path = self.work / 'input.json'
        path.write_text(json.dumps(self.raw))
        out = Path(tempfile.mkdtemp(dir=self.work)) / 'compiled'
        argv = ['edit_plan.py', 'compile', '--plan', str(path), '--out', str(out)]
        try:
            with patch.object(sys, 'argv', argv), redirect_stdout(StringIO()):
                edit_plan.main()
        except ValueError:
            self.assertFalse(out.exists())
            raise
        return out / 'compiled.json'

    def reject_import(self, plan):
        folder = Path(tempfile.mkdtemp(dir=self.work))
        path, out = folder / 'compiled.json', folder / 'converted.json'
        path.write_text(json.dumps(plan))
        self.probe.reset_mock()
        with patch.object(headless, 'cached_sound', side_effect=ValueError) as cache:
            with self.assertRaises(ValueError):
                headless.from_compiled(path, 'fixture', out, cached_sounds_as_local=True)
            self.probe.assert_not_called()
            cache.assert_not_called()
            self.assertFalse(out.exists())

    def test_source_order_before_projection_and_padding(self):
        for fps, span, expected in [(30, .5, (48000, 133333)), (60, .125, (0, 33333))]:
            self.raw['fps'] = fps
            self.raw['keeps'] = [{'start': n, 'end': n + span} for n in (0, 1)]
            boundary = 1 + span
            with self.subTest(fps=fps):
                cue = headless.read_json(self.compile(1.01, boundary))['subtitles'][0]
                self.assertEqual((cue['start_us'], cue['end_us']), expected)
            with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, 'in the source'):
                self.compile(boundary, boundary - .000001)
            for start, end in [(1.01, 1.01), (1, 1.000001), (span, 1), (-.000001, .1),
                               (False, .1), (.1, True), (float('-inf'), .1),
                               (.1, float('inf')), (float('nan'), .1)]:
                with self.subTest(fps=fps, start=start, end=end), self.assertRaises(ValueError):
                    self.compile(start, end)

    def test_grid_rounding_does_not_move_backwards_at_cuts(self):
        for fps in (30, 60):
            self.raw['fps'] = fps
            with self.subTest(fps=fps):
                starts = [headless.read_json(self.compile(t, 2.125))['subtitles'][0]['start_us']
                          for t in (1.499999, 1.5, 2)]
                self.assertEqual(starts, [113333] * 3)

    def test_nonempty_text_required_in_both_formats(self):
        plan = headless.read_json(self.compile(0, .375))
        for value in (None, 42, False, ' ', '\t\n', 'a\0b'):
            with self.subTest(raw=value), self.assertRaises(ValueError):
                self.compile(0, .375, value)
            with self.subTest(compiled=value):
                plan['subtitles'][0]['text'] = value
                self.reject_import(plan)

    def test_valid_cross_cut_round_trip(self):
        for fps in (30, 60):
            self.raw['fps'] = fps
            with self.subTest(fps=fps):
                path = self.compile(.375, 2.125)
                plan = headless.read_json(path)
                self.assertEqual(plan['subtitles'], [{'text': 'cue', 'start_us': 30000, 'end_us': 190000}])
                out = self.work / ('converted-%d.json' % fps)
                headless.from_compiled(path, 'fixture', out)
                self.assertEqual(headless.read_json(out)['tracks'][1]['segments'],
                                 [{'text': 'cue', 'start_us': 30000, 'duration_us': 160000}])

    def test_invalid_compiled_times_stop_before_media_probe(self):
        plan = headless.read_json(self.compile(0, 2))
        cases = [(-1, 2), (False, 2), (True, 2), (0, True),
                 (0.0, 2), (0, 1.5), (1, 1), (2, 1), (0, plan['duration_us'] + 1),
                 (float('-inf'), 2), (0, float('inf')), (0, float('nan'))]
        for start, end in cases:
            with self.subTest(start=start, end=end):
                plan['subtitles'][0].update(start_us=start, end_us=end)
                self.reject_import(plan)

    def test_neighbours_and_compiled_overlap(self):
        self.raw['subtitles'] = [
            {'start': 0, 'end': .4, 'text': ' first '},
            {'start': 1, 'end': 1.5, 'text': 'second'},
        ]
        plan = edit_plan.compile_plan(self.raw)
        edit_plan.validate_compiled(plan)
        first, second = plan['subtitles']
        self.assertEqual(first['text'], 'first')
        self.assertEqual(first['end_us'], second['start_us'])
        self.assertGreater(first['end_us'], first['start_us'])
        first['end_us'] += 1
        self.reject_import(plan)
        self.raw['subtitles'].reverse()
        with self.assertRaises(ValueError):
            edit_plan.compile_plan(self.raw)

    def test_sound_snap_is_explicit_and_never_bypasses_bounds(self):
        self.raw.update(speed=1, keeps=[{'start': 0, 'end': 2}, {'start': 3, 'end': 6}])
        event = {'name': '啵1', 'source_time': 2.5, 'snap': 'next'}
        self.raw['sfx'] = [event]
        path = self.compile(0, 4)
        plan = headless.read_json(path)
        self.assertEqual(plan['sfx'], [{'name': '啵1', 'start_us': 2000000,
                                        'duration_us': 366666, 'volume': .13, 'reason': ''}])
        with self.assertRaisesRegex(ValueError, 'cached-sounds-as-local'):
            headless.from_compiled(path, 'fixture', self.work / 'unapproved.json')
        for change in [{'snap': None}, {'source_time': -1}, {'source_time': True},
                       {'source_time': 5.99}, {'source_time': float('inf')},
                       {'volume': True}, {'volume': -1}, {'volume': 1.1}, {'name': 'other'}]:
            with self.subTest(raw=change), self.assertRaises(ValueError):
                self.raw['sfx'] = [dict(event, **change)]
                self.compile(0, 4)
        for change in [{'start_us': True}, {'start_us': 1.5}, {'start_us': -1},
                       {'start_us': plan['duration_us']}, {'duration_us': 366666.0},
                       {'duration_us': 0}, {'name': 'other'}, {'volume': True}, {'volume': 1.1}]:
            with self.subTest(compiled=change):
                self.reject_import(dict(plan, sfx=[dict(plan['sfx'][0], **change)]))
