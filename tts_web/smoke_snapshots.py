"""Synthesize a fixed Japanese sentence with every locally registered snapshot."""
import argparse
import json
from pathlib import Path
import platform
import time
import wave

from engine import Evaluator
from registry import Registry, now

ROOT = Path(__file__).resolve().parent


def run(data_root, output):
    registry = Registry(data_root)
    evaluator = Evaluator(registry, threads=2)
    rows = []
    sentence = '今日は良い天気ですね。少し散歩に出かけませんか。'
    for model in registry.list():
        version = model['id']
        started = time.perf_counter()
        row = {'version': version, 'model_sha256': model['files']['model.pth'], 'status': 'failed'}
        try:
            result = evaluator.synthesize({'version': version, 'text': sentence, 'seed': 777})
            audio_path = evaluator.run_path(result['id']) / 'audio.wav'
            with wave.open(str(audio_path), 'rb') as audio:
                channels, width, rate, frames = (audio.getnchannels(), audio.getsampwidth(),
                                                audio.getframerate(), audio.getnframes())
            if channels != 1 or width != 2 or rate != 22050 or frames <= 0:
                raise ValueError(f'Unexpected WAV format: {channels=}, {width=}, {rate=}, {frames=}')
            row.update(status='passed', sample_rate=rate, channels=channels, sample_width_bytes=width,
                       duration_seconds=result['duration_seconds'], elapsed_seconds=result['elapsed_seconds'],
                       rtf=result['rtf'], load_and_warmup_seconds=result['load_and_warmup_seconds'],
                       audio=str(audio_path), peak=result['peak'], clipping_fraction=result['clipping_fraction'])
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        row['wall_seconds'] = round(time.perf_counter() - started, 3)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {'created_at': now(), 'platform': platform.platform(), 'device': 'cpu', 'threads': 2,
              'sentence': sentence, 'versions': rows,
              'all_passed': bool(rows) and all(row['status'] == 'passed' for row in rows)}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report['all_passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/2026-11-08/snapshot-smoke.json')
    args = parser.parse_args()
    raise SystemExit(0 if run(args.data_root, args.output) else 1)
