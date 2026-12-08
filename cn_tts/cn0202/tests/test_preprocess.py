import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class FakeG2PW:
    """Stands in for the 600 MB g2pW model: fixed readings for chosen characters."""
    def __init__(self,readings=None): self.readings=readings or {}
    def __call__(self,sentences): return [[self.readings.get(c) for c in s] for s in sentences]


def setUpModule():
    import frontend
    frontend._converter=FakeG2PW()


def tearDownModule():
    import frontend
    frontend._converter=None


class PreprocessTests(unittest.TestCase):
    def test_normalizer_numbers_punctuation_and_unsupported_english(self):
        from frontend import normalize_text
        self.assertEqual(normalize_text('２０００年，40年。'),'二零零零年，四十年。')
        self.assertEqual(normalize_text('20世纪40年代。'),'二十世纪四十年代。')
        self.assertEqual(normalize_text('2026年11月15日。'),'二零二六年十一月十五日。')
        with self.assertRaisesRegex(ValueError,'Latin'):
            normalize_text('英语color。')
        with self.assertRaises(ValueError): normalize_text('😀')

    def test_phrase_dictionary_then_context_then_single_character(self):
        from frontend import phonemes,phoneme_text
        context=FakeG2PW({'行':'xing2','长':'chang2','得':'de5'})
        # 银行 is a dictionary phrase, so the context model cannot change it.
        self.assertEqual(phonemes('银行很长。',context),['in2','h','ang2','h','en3','ch','ang2','。'])
        # 行长 is not a phrase: the dictionary alone reads it xing2 zhang3.
        self.assertEqual(phonemes('行长'),['x','ing2','zh','ang3'])
        self.assertEqual(phonemes('行长',FakeG2PW({'行':'hang2'})),['h','ang2','zh','ang3'])
        self.assertEqual(phonemes('银行行长',FakeG2PW({'行':'hang2'})),['in2','h','ang2','h','ang2','zh','ang3'])
        # The neutral tone has no digit, as in the original phone inventory.
        self.assertEqual(phonemes('说得对',context),['sh','uo1','d','e','d','uei4'])
        self.assertEqual(phoneme_text('你好。'),'n i3 h ao3 。')

    def test_context_reading_unknown_to_the_dictionary_is_ignored(self):
        import frontend
        before=frontend.STATS['g2pW reading unknown to pypinyin']
        self.assertEqual(frontend.phonemes('很长',FakeG2PW({'长':'jue2'})),['h','en3','zh','ang3'])
        self.assertEqual(frontend.STATS['g2pW reading unknown to pypinyin'],before+1)

    def test_numbers_and_repeated_marks_keep_the_original_symbols(self):
        from frontend import phonemes
        self.assertEqual(phonemes('40年……好？！'),['s','i4','sh','i2','n','ian2','。。。。。。','h','ao3','？！'])
        self.assertEqual(phonemes('绿色战略'),['l','v4','s','e4','zh','an4','l','ve4'])

    def test_missing_model_is_reported_instead_of_downloaded(self):
        import frontend,os
        saved,frontend._converter=frontend._converter,None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ['G2PW_MODEL_DIR']=tmp
                with self.assertRaisesRegex(FileNotFoundError,'bootstrap'): frontend.phonemes('你好')
        finally:
            os.environ.pop('G2PW_MODEL_DIR',None);frontend._converter=saved

    def fixture(self,p):
        import numpy as np,soundfile as sf
        (p/'wav').mkdir(parents=True)
        lines=[]
        for i in range(60):
            uid=f'cn0202_{i+1:06d}'
            audio=.2*np.sin(2*np.pi*(220+i)*np.arange(26460)/44100)
            if i%2: audio=np.stack([audio,audio*.7],axis=1)
            sf.write(p/'wav'/f'{uid}.wav',audio,44100,subtype='PCM_16')
            lines.append(f'{uid}:第{i+1}句测试。')
        (p/'transcript_utf8.txt').write_text('\n'.join(lines)+'\n')

    def test_real_downmix_resample_raw_isolation_and_integrity(self):
        import prepare_data as d
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';out=root/'derived';self.fixture(src)
            before=d.sha256(src/'wav/cn0202_000002.wav')
            rows,digest=d.inventory_source(src,60)
            report=d.prepare(src,out,expected_count=60,expected_source_sha256=digest)
            self.assertEqual(report['source_utterances'],60)
            self.assertEqual(sum(x['utterances'] for x in report['splits'].values()),60)
            self.assertEqual((report['g2p'],report['frontend_version']),('g2pw_phrases_v1',2))
            # ESPnet is given phones; the manifest keeps the characters for review.
            texts=dict(line.rstrip('\n').split(' ',1) for split in ('train','dev','eval') for line in (out/split/'text').read_text().splitlines())
            self.assertEqual(texts['cn0202_000001'],'d i4 i1 j ü4 c e4 sh i4 。')
            first=json.loads((out/'manifest.jsonl').read_text().splitlines()[0])
            self.assertEqual((first['text'],first['phones']),('第一句测试。','d i4 i1 j ü4 c e4 sh i4 。'))
            self.assertEqual(before,d.sha256(src/'wav/cn0202_000002.wav'))
            self.assertEqual(d.prepare(src,out,expected_count=60,expected_source_sha256=digest),report)
            for p in (out/'wav_22050').glob('*.wav'):
                f=sf.info(p);self.assertEqual((f.samplerate,f.channels,f.subtype),(22050,1,'PCM_16'))
                self.assertAlmostEqual(f.duration,.6,places=4)
            wav=next((out/'wav_22050').glob('*.wav'));wav.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'checksum'):d.verify_dataset(out)

    def test_duplicates_grouped_transitively(self):
        from prepare_data import assign_splits
        rows=[dict(utt_id=f'u{i:03d}',text=f'文本{i}',original_sha256=f'h{i}',wav_sha256=f'w{i}') for i in range(60)]
        rows[1]['text']=rows[0]['text'];rows[2]['original_sha256']=rows[1]['original_sha256']
        rows[3]['wav_sha256']=rows[2]['wav_sha256']
        splits=assign_splits(rows)
        self.assertEqual(len({splits[f'u{i:03d}'] for i in range(4)}),1)
        self.assertEqual(splits,assign_splits(list(reversed(rows))))
        self.assertEqual(set(splits.values()),{'train','dev','eval'})

    def test_unsupported_text_is_reported_and_excluded_without_altering_raw(self):
        import prepare_data as d
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'raw';out=Path(tmp)/'out';self.fixture(src)
            transcript=src/'transcript_utf8.txt'
            lines=transcript.read_text().splitlines()
            lines[0]='cn0202_000001:英语color。'
            transcript.write_text('\n'.join(lines)+'\n')
            _,digest=d.inventory_source(src,60)
            report=d.prepare(src,out,expected_count=60,expected_source_sha256=digest)
            self.assertEqual((report['included_utterances'],report['excluded_utterances']),(59,1))
            rejected=json.loads((out/'rejected.json').read_text())
            self.assertEqual(rejected[0]['utt_id'],'cn0202_000001')
            self.assertIn('Latin',rejected[0]['reason'])
            self.assertTrue((src/'wav/cn0202_000001.wav').is_file())
            self.assertNotIn('cn0202_000001',(out/'manifest.jsonl').read_text())

    def test_stereo_cancellation_is_explicitly_rejected(self):
        import prepare_data as d
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'raw';out=Path(tmp)/'out';self.fixture(src)
            wav=src/'wav/cn0202_000001.wav';audio,fs=sf.read(wav)
            sf.write(wav,np.stack([audio,-audio],axis=1),fs,subtype='PCM_16')
            _,digest=d.inventory_source(src,60)
            report=d.prepare(src,out,expected_count=60,expected_source_sha256=digest)
            self.assertEqual(report['excluded_utterances'],1)
            self.assertEqual(json.loads((out/'rejected.json').read_text())[0]['reason'],'Stereo downmix cancellation')

    def test_missing_pairs_and_source_output_overlap_fail(self):
        import prepare_data as d
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'source';self.fixture(src)
            _,digest=d.inventory_source(src,60)
            with self.assertRaisesRegex(ValueError,'separate'):d.prepare(src,src/'out',expected_count=60,expected_source_sha256=digest)
            (src/'wav/cn0202_000001.wav').unlink()
            with self.assertRaisesRegex(ValueError,'IDs'):d.inventory_source(src,60)

if __name__=='__main__':unittest.main()
