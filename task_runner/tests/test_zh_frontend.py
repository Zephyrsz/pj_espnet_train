"""Mandarin recipe checks that need neither the g2pW model nor a GPU.

Run from the repository root with a Python that has pypinyin, cn2an, numpy,
scipy and soundfile:  python -m unittest task_runner/tests/test_zh_frontend.py
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tts_task.zh import frontend


class FakeG2PW:
    """Stands in for the 600 MB g2pW model: fixed readings for chosen characters."""
    def __init__(self, readings=None):
        self.readings = readings or {}

    def __call__(self, sentences):
        return [[self.readings.get(c) for c in s] for s in sentences]


def setUpModule():
    frontend._converter = FakeG2PW()


def tearDownModule():
    frontend._converter = None


class FrontendTests(unittest.TestCase):
    def test_phrase_dictionary_then_context_then_single_character(self):
        context = FakeG2PW({'行': 'xing2', '长': 'chang2', '得': 'de5'})
        # 银行 is a dictionary phrase, so the context model cannot change it.
        self.assertEqual(frontend.phonemes('银行很长。', context), ['in2', 'h', 'ang2', 'h', 'en3', 'ch', 'ang2', '。'])
        # 行长 is not a phrase: the dictionary alone reads it xing2 zhang3.
        self.assertEqual(frontend.phonemes('行长'), ['x', 'ing2', 'zh', 'ang3'])
        self.assertEqual(frontend.phonemes('银行行长', FakeG2PW({'行': 'hang2'})),
                         ['in2', 'h', 'ang2', 'h', 'ang2', 'zh', 'ang3'])
        self.assertEqual(frontend.phonemes('说得对', context), ['sh', 'uo1', 'd', 'e', 'd', 'uei4'])
        self.assertEqual(frontend.phoneme_text('你好。'), 'n i3 h ao3 。')

    def test_context_reading_unknown_to_the_dictionary_is_ignored(self):
        self.assertEqual(frontend.phonemes('很长', FakeG2PW({'长': 'jue2'})), ['h', 'en3', 'zh', 'ang3'])

    def test_missing_model_is_reported_instead_of_downloaded(self):
        import os
        saved, frontend._converter = frontend._converter, None
        try:
            with tempfile.TemporaryDirectory() as folder:
                os.environ['G2PW_MODEL_DIR'] = folder
                with self.assertRaisesRegex(FileNotFoundError, 'LIUFEI_PLAN'):
                    frontend.phonemes('你好')
        finally:
            os.environ.pop('G2PW_MODEL_DIR', None)
            frontend._converter = saved


class RecipeTests(unittest.TestCase):
    def test_training_text_is_phones_and_espnet_does_not_convert_again(self):
        import numpy as np
        import soundfile as sf
        from tts_task.zh import pipeline_lib, prepare_data
        upstream = {'tts': 'vits', 'tts_conf': {'sampling_rate': 22050},
                    'scheduler_conf': {'gamma': .999875}, 'scheduler2_conf': {'gamma': .999875}}
        config = pipeline_lib.make_config(upstream, '/new/tokens.txt')
        self.assertEqual((config['token_type'], config['g2p'], config['cleaner']), ('phn', None, None))
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder)/'source', Path(folder)/'derived'
            (source/'wav').mkdir(parents=True)
            lines = []
            for i in range(60):
                uid = f'liufei_{i+1:06d}'
                sf.write(source/'wav'/f'{uid}.wav', .2*np.sin(2*np.pi*(220+i)*np.arange(26460)/44100), 44100, subtype='PCM_16')
                lines.append(f'{uid}:第{i+1}句测试。')
            (source/'transcript_utf8.txt').write_text('\n'.join(lines)+'\n')
            _, digest = prepare_data.inventory_source(source, 60)
            report = prepare_data.prepare(source, out, expected_count=60, expected_source_sha256=digest)
            self.assertEqual((report['g2p'], report['frontend_version']), ('g2pw_phrases_v1', 2))
            texts = dict(line.split(' ', 1) for split in ('train', 'dev', 'eval')
                         for line in (out/split/'text').read_text().splitlines())
            self.assertEqual(texts['liufei_000001'], 'd i4 i1 j ü4 c e4 sh i4 。')
            first = json.loads((out/'manifest.jsonl').read_text().splitlines()[0])
            self.assertEqual((first['text'], first['phones']), ('第一句测试。', 'd i4 i1 j ü4 c e4 sh i4 。'))
            # A dataset prepared by the earlier frontend must not be reused.
            settings = json.loads((out/'dataset.json').read_text())
            settings['frontend_version'] = 1
            (out/'dataset.json').write_text(json.dumps(settings))
            with self.assertRaises(ValueError):
                prepare_data.prepare(source, out, expected_count=60, expected_source_sha256=digest)


if __name__ == '__main__':
    unittest.main()
