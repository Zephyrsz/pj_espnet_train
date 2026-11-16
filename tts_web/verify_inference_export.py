"""Compare full and compact 573k raw FP32 waveforms and persisted PCM16 WAVs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from engine import Evaluator
from registry import Registry, now, write_json

ROOT = Path(__file__).resolve().parent
CASES = [
    {'text': '今日は良い天気ですね。少し散歩に出かけませんか。', 'seed': 777},
    {'text': '十一月八日、日曜日。午前九時三十分に、駅で待ち合わせましょう。料金は千二百八十円です。',
     'seed': 42, 'speed': 1.2, 'noise_scale': .3, 'noise_scale_dur': .5},
    {'text': 'コンピューターをアップデートしてから、コーヒーを飲みながらニュースを確認しました。',
     'seed': 2026, 'speed': .85, 'noise_scale': .8, 'noise_scale_dur': .9},
    {'text': 'こんにちは。日本語の音声合成をテストしています。',
     'seed': 7, 'noise_scale': 0., 'noise_scale_dur': 0.},
]


def verify(data_root, output, original='jsut-573k', compact='jsut-573k-infer-fp32'):
    registry = Registry(data_root)
    evaluator = Evaluator(registry, threads=2)
    baselines, rows, models = [], [], {}
    for version in (original, compact):
        meta = registry.verify(version)
        for index, case in enumerate(CASES):
            result = evaluator.synthesize({'version': version, **case})
            backend = evaluator._backend
            models[version] = {'model_sha256': meta['files']['model.pth'],
                               'bytes': (registry.path(version)/'model.pth').stat().st_size,
                               'parameters': sum(p.numel() for p in backend.tts.model.parameters())}
            # Re-run at the same fixed seed to inspect raw FP32 before WAV rounding.
            with backend.torch.inference_mode():
                generated = backend.tts(case['text'])
                raw = generated['wav'].detach().cpu().numpy().copy()
                duration = generated['duration'].detach().cpu().numpy().copy()
            wav = (evaluator.run_path(result['id'])/'audio.wav').read_bytes()
            record = {'version': version, 'case': index, 'text': case['text'],
                      'params': result['params'], 'run_id': result['id'],
                      'rtf': result['rtf'], 'elapsed_seconds': result['elapsed_seconds'],
                      'load_and_warmup_seconds': result['load_and_warmup_seconds'],
                      'duration_seconds': result['duration_seconds'],
                      'raw_float32_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
                      'wav_sha256': hashlib.sha256(wav).hexdigest(),
                      'raw_dtype': str(raw.dtype), 'samples': int(raw.size)}
            if version == original:
                baselines.append((raw, duration, wav))
            else:
                expected, expected_duration, expected_wav = baselines[index]
                same_shape = raw.shape == expected.shape
                record.update(raw_bit_exact=np.array_equal(raw, expected),
                              duration_bit_exact=np.array_equal(duration, expected_duration),
                              wav_bit_exact=wav == expected_wav,
                              max_absolute_error=float(np.max(np.abs(raw-expected))) if same_shape else None)
            rows.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    tested = [r for r in rows if r['version'] == compact]
    passed = len(tested) == len(CASES) and all(
        r['raw_bit_exact'] and r['wav_bit_exact'] and r['duration_bit_exact'] for r in tested)
    report = {'created_at': now(), 'platform': platform.platform(), 'device': 'cpu', 'threads': 2,
              'models': models, 'cases': rows, 'all_bit_exact': passed,
              'scope': 'Same installed runtime and CPU; not a cross-platform or subjective quality guarantee.'}
    write_json(output, report)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'reports/2026-11-08/inference-equivalence.json')
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.data_root, args.output) else 1)
