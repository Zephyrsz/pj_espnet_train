"""Check base and resumed-model CPU inference; timings are Thor-specific."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from espnet2.bin.tts_inference import Text2Speech

ROOT = Path('/app/jp_tts_tr')


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base = json.loads((ROOT / 'artifacts/base-model-paths.json').read_text())
    rows = [json.loads(line) for line in
            (ROOT / 'data/jsut_smoke/manifest.jsonl').read_text().splitlines()
            if json.loads(line)['split'] == 'eval'][:3]
    output = ROOT / 'artifacts/jsut-smoke-audio'
    output.mkdir(exist_ok=True)
    results = []
    candidates = [('base', base['train_config'], base['model_file']),
                  ('smoke_epoch2', str(ROOT / 'exp/jsut_vits_smoke/config.yaml'),
                   str(ROOT / 'exp/jsut_vits_smoke/2epoch.pth'))]
    for name, conf, model in candidates:
        start = time.perf_counter()
        tts = Text2Speech(train_config=conf, model_file=model, device='cpu',
                         always_fix_seed=True, seed=777)
        load_seconds = time.perf_counter() - start
        assert tts.fs == 22050
        # Warm up both G2P and neural inference; exclude this from warmed timing.
        with torch.inference_mode():
            tts('こんにちは。')
            for row in rows:
                start = time.perf_counter()
                waveform = tts(row['text'])['wav'].detach().cpu().numpy()
                elapsed = time.perf_counter() - start
                assert np.isfinite(waveform).all() and waveform.size > 2205
                assert float(np.max(np.abs(waveform))) > 1e-5
                path = output / f"{name}-{row['utt_id']}.wav"
                sf.write(path, waveform, tts.fs, subtype='PCM_16')
                duration = len(waveform) / tts.fs
                results.append(dict(candidate=name,utt_id=row['utt_id'],text=row['text'],
                                    wav=str(path),duration_seconds=duration,
                                    end_to_end_seconds=elapsed,rtf=elapsed/duration,
                                    model_load_seconds=load_seconds,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        del tts
    report = dict(status='passed',device='NVIDIA Thor ARM64 CPU',threads=4,
                  includes_text_frontend=True,cold_start_excluded=True,
                  sentences_per_model=3,results=results,
                  scope='smoke timings only; not an iPhone or general CPU benchmark',
                  quality_evaluation=False,pretrained_model_may_have_seen_jsut=True)
    (ROOT / 'artifacts/jsut-smoke-synthesis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
