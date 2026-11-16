import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class PreprocessTests(unittest.TestCase):
    def test_normalizer_numbers_punctuation_and_unsupported_english(self):
        from frontend import normalize_text
        self.assertEqual(normalize_text('２０００年，40年。'),'二零零零年，四十年。')
        self.assertEqual(normalize_text('20世纪40年代。'),'二十世纪四十年代。')
        self.assertEqual(normalize_text('2026年11月15日。'),'二零二六年十一月十五日。')
        with self.assertRaisesRegex(ValueError,'Latin'):
            normalize_text('英语color。')
        with self.assertRaises(ValueError): normalize_text('😀')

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
