"""Create deterministic, disjoint JSUT subsets for a bounded pipeline check."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path('/app/jp_tts_tr')
ARCHIVE = Path('/app/pj_jp_voice/jsut_ver1.1.zip')


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    data_root = ROOT / 'data/jsut_smoke'
    audio_root = data_root / 'wav_22050'
    audio_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    needed = {'train': 64, 'dev': 8, 'eval': 8}
    with zipfile.ZipFile(ARCHIVE) as z:
        bad_member = z.testzip()
        assert bad_member is None, f'ZIP CRC failed: {bad_member}'
        transcript = z.read('jsut_ver1.1/basic5000/transcript_utf8.txt').decode('utf-8')
        pairs = [line.split(':', 1) for line in transcript.splitlines() if line.strip()]
        assert len(pairs) == 5000 and len({p[0] for p in pairs}) == 5000
        # Hash ordering is stable across Python versions and independent of zip order.
        pairs.sort(key=lambda p: hashlib.sha256(('jsut-smoke-777:' + p[0]).encode()).hexdigest())
        seen_text = set()
        selected = []
        for uid, text in pairs:
            text = text.strip()
            if not text or text in seen_text:
                continue
            member = f'jsut_ver1.1/basic5000/wav/{uid}.wav'
            raw = z.read(member)
            audio, fs = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
            duration = len(audio) / fs
            if not 1.0 <= duration <= 8.0 or audio.shape[1] != 1:
                continue
            assert np.isfinite(audio).all()
            divisor = math.gcd(fs, 22050)
            samples = resample_poly(audio[:, 0], 22050 // divisor, fs // divisor)
            wav_path = audio_root / (uid + '.wav')
            sf.write(wav_path, samples, 22050, subtype='PCM_16')
            info = sf.info(wav_path)
            assert info.samplerate == 22050 and info.channels == 1
            assert abs(info.duration - duration) < 1 / 22050
            selected.append(dict(utt_id=uid, text=text, wav=str(wav_path),
                                 original_member=member, original_fs=fs,
                                 duration=info.duration, samples=info.frames,
                                 original_sha256=hashlib.sha256(raw).hexdigest(),
                                 wav_sha256=sha256(wav_path)))
            seen_text.add(text)
            if len(selected) == sum(needed.values()):
                break
        assert len(selected) == 80
        offset = 0
        summary = {}
        for split, count in needed.items():
            rows = sorted(selected[offset:offset + count], key=lambda r: r['utt_id'])
            offset += count
            out = data_root / split
            out.mkdir(exist_ok=True)
            (out / 'wav.scp').write_text(''.join(f"{r['utt_id']} {r['wav']}\n" for r in rows))
            (out / 'text').write_text(''.join(f"{r['utt_id']} {r['text']}\n" for r in rows))
            (out / 'utt2spk').write_text(''.join(f"{r['utt_id']} JSUT\n" for r in rows))
            (out / 'spk2utt').write_text('JSUT ' + ' '.join(r['utt_id'] for r in rows) + '\n')
            for row in rows:
                manifest.append(dict(split=split, **row))
            summary[split] = dict(utterances=count, duration_seconds=sum(r['duration'] for r in rows))
        assert len({r['utt_id'] for r in manifest}) == 80
        assert len({r['text'] for r in manifest}) == 80
        (data_root / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in manifest))
    report = dict(status='passed', purpose='pipeline smoke test only',
                  corpus='JSUT ver1.1 basic5000', source=str(ARCHIVE),
                  archive_bytes=ARCHIVE.stat().st_size, archive_sha256=sha256(ARCHIVE),
                  zip_crc_checked=True, fs=22050, mono=True, seed=777,
                  min_duration=1.0, max_duration=8.0, splits=summary,
                  disjoint_utterances=True, disjoint_text=True,
                  held_out_from_this_smoke_run_only=True,
                  pretrained_model_may_have_seen_jsut=True)
    (ROOT / 'artifacts/jsut-smoke-data.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
