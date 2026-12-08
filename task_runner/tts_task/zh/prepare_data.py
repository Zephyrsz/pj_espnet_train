"""Audited directory corpus -> isolated, immutable 22.05 kHz training data."""
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import re
import unicodedata
from .frontend import FRONTEND_VERSION, G2P, normalize_text, phonemes_batch

SOURCE_SHA256 = None
SOURCE_COUNT = 13958


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def text_key(text):
    return ''.join(unicodedata.normalize('NFKC',text).split())


def assign_splits(rows, seed=777):
    parent = {r['utt_id']:r['utt_id'] for r in rows}
    def find(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid
    seen = {}
    for row in sorted(rows,key=lambda r:r['utt_id']):
        keys = [('text',text_key(row['text'])),('audio',row['original_sha256'])]
        if row.get('wav_sha256'):
            keys.append(('converted',row['wav_sha256']))
        for key in keys:
            if key in seen:
                a,b = find(row['utt_id']),find(seen[key])
                parent[max(a,b)] = min(a,b)
            seen[key] = row['utt_id']
    groups = defaultdict(list)
    for uid in sorted(parent):
        groups[find(uid)].append(uid)
    ordered = sorted(groups.values(),key=lambda g:hashlib.sha256(f'liufei:{seed}:{g[0]}'.encode()).hexdigest())
    if len(ordered) < 3:
        raise ValueError('At least three independent text/audio groups required')
    held_out = max(1,round(len(ordered)*.05))
    return {uid:('dev' if i < held_out else 'eval' if i < 2*held_out else 'train')
            for i,group in enumerate(ordered) for uid in group}


def inventory_source(source, expected_count):
    source = Path(source)
    pairs = []
    for number,line in enumerate((source/'transcript_utf8.txt').read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():
            continue
        fields = line.split(':',1)
        if len(fields)!=2 or not re.fullmatch(r'liufei_[0-9]+',fields[0]) or not fields[1].strip():
            raise ValueError(f'Invalid transcript at line {number}')
        if any(ord(c)<32 for c in fields[1]):
            raise ValueError(f'Control characters in transcript at line {number}')
        pairs.append((fields[0],fields[1].strip()))
    ids = [uid for uid,_ in pairs]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate transcript IDs')
    if len(ids)!=expected_count:
        raise ValueError(f'Expected {expected_count} transcripts, got {len(ids)}')
    wavs = {p.stem:p for p in (source/'wav').glob('*.wav')}
    if set(ids)!=set(wavs):
        raise ValueError('Audio and transcript IDs do not match')
    identity=[]
    for uid,text in sorted(pairs):
        if not wavs[uid].resolve().is_relative_to(source.resolve()):
            raise ValueError('Source WAV must remain inside the corpus directory')
        identity.append(dict(utt_id=uid,text=text,original_sha256=sha256(wavs[uid])))
    metadata = {name:sha256(source/name) for name in ('merge_report.json','merge_manifest.jsonl') if (source/name).is_file()}
    digest = hashlib.sha256(json.dumps(dict(records=identity,metadata=metadata),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return identity,digest


def verify_dataset(out):
    out = Path(out).resolve()
    report = json.loads((out/'dataset.json').read_text())
    for name,digest in report['files'].items():
        if not (out/name).is_file() or sha256(out/name)!=digest:
            raise ValueError(f'Dataset checksum mismatch: {name}')
    rows = [json.loads(s) for s in (out/'manifest.jsonl').read_text().splitlines()]
    if len(rows)!=report['included_utterances']:
        raise ValueError('Manifest record count changed')
    for row in rows:
        path = Path(row['wav'])
        if path.resolve().parent != (out/'wav_22050').resolve():
            raise ValueError('Derived audio escaped dataset directory')
        if not path.is_file() or sha256(path)!=row['wav_sha256']:
            raise ValueError(f'Audio checksum mismatch: {path}')
    return report


def prepare(source, out, *, expected_count=SOURCE_COUNT, expected_source_sha256=SOURCE_SHA256, seed=777, phonemize=None):
    source,out = Path(source).resolve(),Path(out).resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Source and output must be separate directories')
    identity,digest = inventory_source(source,expected_count)
    if expected_source_sha256 is not None and digest != expected_source_sha256:
        raise ValueError(f'Source identity changed: expected {expected_source_sha256}, got {digest}')
    settings = dict(source=str(source),source_manifest_sha256=digest,source_utterances=expected_count,
                    corpus='liufei',fs=22050,min_duration=.4,max_duration=25.0,seed=seed,normalizer_version=1,
                    g2p=G2P,frontend_version=FRONTEND_VERSION)
    if (out/'dataset.json').exists():
        report = verify_dataset(out)
        if any(report.get(k)!=v for k,v in settings.items()):
            raise ValueError('Dataset settings changed; use a new data directory')
        return report
    marker = out/'preparation.json'
    if out.exists() and any(out.iterdir()) and not marker.exists():
        raise ValueError('Refusing unowned data directory')
    if marker.exists() and json.loads(marker.read_text())!=settings:
        raise ValueError('Partial dataset belongs to different settings')
    out.mkdir(parents=True,exist_ok=True)
    write_json(marker,settings)
    (out/'wav_22050').mkdir(exist_ok=True)
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    rows=[];rejected=[]
    provenance = {}
    if (source/'merge_manifest.jsonl').exists():
        for line in (source/'merge_manifest.jsonl').read_text().splitlines():
            entry=json.loads(line)
            uid=Path(entry['output_audio_name']).stem
            if uid in provenance: raise ValueError('Duplicate merge provenance ID')
            provenance[uid]=entry['source_dataset_id']
        if set(provenance)!={r['utt_id'] for r in identity}: raise ValueError('Merge provenance IDs do not match corpus')
    for i,record in enumerate(identity,1):
        uid = record['utt_id']
        try:
            normalized=normalize_text(record['text'])
        except ValueError as error:
            rejected.append(dict(**record,reason=str(error)))
            continue
        raw = (source/'wav'/f'{uid}.wav').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['original_sha256']:
            raise ValueError(f'Source changed during preparation: {uid}')
        audio,fs = sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        if audio.shape[1] not in (1,2) or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f'Invalid mono/stereo audio: {uid}')
        source_channels=audio.shape[1]
        peak=float(np.max(np.abs(audio)));clipped=float(np.mean(np.abs(audio)>=.999))
        duration=len(audio)/fs
        if peak<1e-6 or clipped>.01 or not .4<=duration<=25:
            rejected.append(dict(**record,reason=f'Audio requires review: duration={duration}, clipped={clipped}, peak={peak}'))
            continue
        mono=audio.mean(axis=1)
        if float(np.max(np.abs(mono))) < max(1e-6,peak*.01):
            rejected.append(dict(**record,reason='Stereo downmix cancellation'))
            continue
        divisor=math.gcd(fs,22050)
        converted=resample_poly(mono,22050//divisor,fs//divisor)
        if not np.isfinite(converted).all():
            raise ValueError(f'Nonfinite resampled audio: {uid}')
        converted_peak=float(np.max(np.abs(converted)))
        gain=min(1.0,.999/converted_peak)
        converted*=gain
        path=out/'wav_22050'/f'{uid}.wav';temporary=path.with_suffix('.tmp.wav')
        sf.write(temporary,converted,22050,subtype='PCM_16');temporary.replace(path)
        info=sf.info(path)
        row=dict(record);row.update(text=normalized,original_text=record['text'],source_channels=source_channels,source_dataset_id=provenance.get(uid))
        rows.append(dict(**row,wav=str(path),source_fs=fs,samples=info.frames,duration=info.duration,
                         wav_sha256=sha256(path),peak=peak,clipped_fraction=clipped,resample_gain=gain,eligible=True))
        if i%500==0:
            print(f'Converted {i}/{expected_count} recordings',flush=True)
    write_json(out/'rejected.json',rejected)
    if len(rejected)>max(1,int(expected_count*.01)):
        raise ValueError('More than 1% records require review; see rejected.json')
    # ESPnet reads phones, not characters: the reading of every character is fixed here.
    for row,phones in zip(rows,(phonemize or phonemes_batch)([r['text'] for r in rows])):
        if not phones or any(not p or ' ' in p for p in phones):
            raise ValueError(f"Frontend produced no usable phones: {row['utt_id']}")
        row['phones']=' '.join(phones)
    splits=assign_splits(rows,seed)
    for row in rows:
        row['split']=splits[row['utt_id']]
    summary={}
    for split in ('train','dev','eval'):
        selected=[r for r in rows if r['split']==split]
        folder=out/split;folder.mkdir(exist_ok=True)
        for filename,field in [('text','phones'),('wav.scp','wav')]:
            (folder/filename).write_text(''.join(f"{r['utt_id']} {r[field]}\n" for r in selected),encoding='utf-8')
        (folder/'utt2spk').write_text(''.join(f"{r['utt_id']} LIUFEI\n" for r in selected))
        (folder/'spk2utt').write_text('LIUFEI '+' '.join(r['utt_id'] for r in selected)+'\n')
        summary[split]=dict(utterances=len(selected),duration_seconds=sum(r['duration'] for r in selected))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    names=['manifest.jsonl','rejected.json']+[f'{s}/{n}' for s in summary for n in ('text','wav.scp','utt2spk','spk2utt')]
    report=dict(**settings,splits=summary,excluded_utterances=len(rejected),included_utterances=len(rows),
                source_breakdown={str(k):sum(r['source_dataset_id']==k for r in rows) for k in set(r['source_dataset_id'] for r in rows)},
                gain_adjusted_utterances=sum(r['resample_gain']<1 for r in rows),
                duration_seconds=sum(r['duration'] for r in rows),
                files={name:sha256(out/name) for name in names})
    write_json(out/'dataset.json',report)
    return report
