"""Read-only JSUT archive -> audited basic5000 single-speaker data directories."""
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import unicodedata
import zipfile

ARCHIVE_SHA256 = '081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf'
PREFIX = 'jsut_ver1.1/basic5000/'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def text_key(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def assign_splits(rows, seed=777):
    """Keep transitive text/audio duplicates together, independent of input order."""
    parent = {r['utt_id']: r['utt_id'] for r in rows}

    def find(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    seen = {}
    for row in sorted(rows, key=lambda r: r['utt_id']):
        uid = row['utt_id']
        keys = [('text', text_key(row['text'])), ('audio', row['original_sha256'])]
        if row.get('wav_sha256'):
            keys.append(('converted', row['wav_sha256']))
        for key in keys:
            if key in seen:
                a, b = find(uid), find(seen[key])
                parent[max(a, b)] = min(a, b)
            seen[key] = uid
    groups = defaultdict(list)
    for uid in sorted(parent):
        groups[find(uid)].append(uid)
    ordered = sorted(groups.values(), key=lambda g: hashlib.sha256(
        f'jsut-basic5000:{seed}:{g[0]}'.encode()).hexdigest())
    if len(ordered) < 3:
        raise ValueError('At least three independent text/audio groups are required')
    held_out = max(1, round(len(ordered) * 0.05))
    return {uid: ('dev' if i < held_out else 'eval' if i < 2*held_out else 'train')
            for i, group in enumerate(ordered) for uid in group}


def verify_dataset(out):
    out = Path(out)
    report = json.loads((out/'dataset.json').read_text())
    for name, digest in report['files'].items():
        if not (out/name).is_file() or sha256(out/name) != digest:
            raise ValueError(f'Dataset checksum mismatch: {out/name}')
    rows = [json.loads(s) for s in (out/'manifest.jsonl').read_text().splitlines()]
    if len(rows) != report['source_utterances']:
        raise ValueError('Manifest record count changed')
    for row in rows:
        path = Path(row['wav'])
        if not path.is_file() or sha256(path) != row['wav_sha256']:
            raise ValueError(f'Audio checksum mismatch: {path}')
    return report


def prepare(archive, out, *, expected_count=5000, expected_sha=ARCHIVE_SHA256, seed=777):
    archive, out = Path(archive).resolve(), Path(out).resolve()
    actual_sha = sha256(archive)
    if actual_sha != expected_sha:
        raise ValueError(f'Archive checksum mismatch: expected {expected_sha}, got {actual_sha}')
    settings = dict(archive_sha256=actual_sha, source_utterances=expected_count,
                    subset='basic5000', fs=22050, min_duration=0.38, seed=seed)
    if (out/'dataset.json').exists():
        report = verify_dataset(out)
        if any(report.get(k) != v for k, v in settings.items()):
            raise ValueError('Dataset settings changed; use a new dataset directory')
        return report
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate zip member names')
        pairs = [line.split(':', 1) for line in z.read(PREFIX+'transcript_utf8.txt')
                 .decode('utf-8-sig').splitlines() if line.strip()]
        if len(pairs) != expected_count:
            raise ValueError(f'Expected {expected_count} basic5000 transcripts, got {len(pairs)}')
        if any(len(p) != 2 or not p[0].startswith('BASIC5000_') or not p[1].strip() for p in pairs):
            raise ValueError('Invalid basic5000 transcript')
        if len({p[0] for p in pairs}) != expected_count:
            raise ValueError('Duplicate utterance IDs')
        expected_wavs = {PREFIX+'wav/'+uid+'.wav' for uid, _ in pairs}
        actual_wavs = {n for n in names if n.startswith(PREFIX+'wav/') and n.endswith('.wav')}
        if expected_wavs != actual_wavs:
            raise ValueError('basic5000 WAV and transcript IDs do not match')
        # Read every ZIP member's CRC, but decode/use only basic5000 audio.
        if z.testzip() is not None:
            raise ValueError('Archive CRC failed')
        out.mkdir(parents=True, exist_ok=True)
        settings_file = out/'preparation.json'
        if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
            raise ValueError('Partial dataset belongs to different preparation settings')
        write_json(settings_file, settings)
        audio_dir = out/'wav_22050'
        audio_dir.mkdir(exist_ok=True)
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        rows = []
        for i, (uid, text) in enumerate(sorted(pairs), 1):
            raw = z.read(PREFIX+'wav/'+uid+'.wav')
            audio, fs = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
            if audio.shape[1] != 1 or not len(audio) or not np.isfinite(audio).all():
                raise ValueError(f'Invalid mono audio: {uid}')
            if np.max(np.abs(audio)) < 1e-6:
                raise ValueError(f'Silent audio requires review: {uid}')
            divisor = math.gcd(fs, 22050)
            converted = resample_poly(audio[:, 0], 22050//divisor, fs//divisor)
            if not np.isfinite(converted).all():
                raise ValueError(f'Nonfinite resampled audio: {uid}')
            path = audio_dir/(uid+'.wav')
            temporary = path.with_suffix('.tmp.wav')
            sf.write(temporary, converted, 22050, subtype='PCM_16')
            temporary.replace(path)
            info = sf.info(path)
            rows.append(dict(utt_id=uid, text=text.strip(), wav=str(path), source_fs=fs,
                             samples=info.frames, duration=info.duration,
                             original_sha256=hashlib.sha256(raw).hexdigest(),
                             wav_sha256=sha256(path),
                             peak=float(np.max(np.abs(audio))),
                             clipped_fraction=float(np.mean(np.abs(audio) >= 0.999)),
                             eligible=info.duration >= 0.38))
            if i % 250 == 0:
                print(f'Converted {i}/{expected_count} basic5000 recordings', flush=True)
    splits = assign_splits(rows, seed)
    summary = {}
    for row in rows:
        row['split'] = splits[row['utt_id']] if row['eligible'] else 'excluded'
        if not row['eligible']:
            row['excluded_reason'] = 'duration_below_0.38_seconds'
    for split in ('train', 'dev', 'eval'):
        selected = [r for r in rows if r['split'] == split]
        if not selected:
            raise ValueError(f'Empty {split} split after filtering')
        folder = out/split
        folder.mkdir(exist_ok=True)
        for filename, field in [('wav.scp','wav'), ('text','text')]:
            (folder/filename).write_text(''.join(f"{r['utt_id']} {r[field]}\n" for r in selected), encoding='utf-8')
        (folder/'utt2spk').write_text(''.join(f"{r['utt_id']} JSUT\n" for r in selected))
        (folder/'spk2utt').write_text('JSUT '+' '.join(r['utt_id'] for r in selected)+'\n')
        summary[split] = dict(utterances=len(selected), duration_seconds=sum(r['duration'] for r in selected))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    files = ['manifest.jsonl']+[f'{s}/{n}' for s in summary for n in ('text','wav.scp','utt2spk','spk2utt')]
    report = dict(**settings, archive=str(archive), zip_crc_checked=True, splits=summary,
                  excluded_utterances=sum(not r['eligible'] for r in rows),
                  longer_than_20_seconds=[r['utt_id'] for r in rows if r['duration'] > 20],
                  min_duration_seconds=min(r['duration'] for r in rows),
                  max_duration_seconds=max(r['duration'] for r in rows),
                  files={name:sha256(out/name) for name in files})
    write_json(out/'dataset.json', report)
    return report
