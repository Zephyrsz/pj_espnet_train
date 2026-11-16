"""CPU-only inference, one model in memory, serialized RNG and persistent WAVs."""
import gc
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid

from registry import now, write_json

MAX_TEXT = 200


class BusyError(Exception):
    pass


def validate(payload):
    if not isinstance(payload, dict):
        raise ValueError('请求必须是 JSON 对象。')
    version, text = payload.get('version'), payload.get('text')
    if not isinstance(version, str):
        raise ValueError('请选择模型版本。')
    if not isinstance(text, str) or not text.strip() or len(text.strip()) > MAX_TEXT:
        raise ValueError(f'请输入 1–{MAX_TEXT} 字的日语文本。')
    text = text.strip()
    if any(ord(c) < 32 and c not in '\n\t' for c in text):
        raise ValueError('文本不能包含控制字符。')
    seed = payload.get('seed', 777)
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError('随机种子须为 0–2147483647 的整数。')
    params = {'seed': seed}
    for key, low, high, default in [('speed', 0.7, 1.3, 1.0), ('noise_scale', 0.0, 1.0, 0.667),
                                     ('noise_scale_dur', 0.0, 1.0, 0.8)]:
        value = payload.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{key} 必须在 {low}–{high} 之间。')
        params[key] = float(value)
    return version, text, params


class EspnetBackend:
    def __init__(self, folder, threads):
        import torch
        from espnet2.bin.tts_inference import Text2Speech
        torch.set_num_threads(threads)
        self.torch = torch
        self.tts = Text2Speech(train_config=folder / 'config.yaml', model_file=None,
                              device='cpu', always_fix_seed=True, seed=777)
        state = torch.load(folder / 'model.pth', map_location='cpu', weights_only=True)
        self.tts.model.load_state_dict(state, strict=True)
        self.tts.model.eval()
        with torch.inference_mode():
            self.tts('こんにちは。')

    def synthesize(self, text, params):
        import numpy as np
        import soundfile as sf
        self.tts.seed = params['seed']
        self.tts.decode_conf.update(alpha=1.0 / params['speed'], noise_scale=params['noise_scale'],
                                    noise_scale_dur=params['noise_scale_dur'])
        with self.torch.inference_mode():
            start = time.perf_counter()
            wav = self.tts(text)['wav'].detach().cpu().numpy()
            elapsed = time.perf_counter() - start
        if wav.ndim != 1 or not wav.size or not np.isfinite(wav).all():
            raise ValueError('模型未生成有效音频；请尝试其他文本或快照。')
        peak = float(np.max(np.abs(wav)))
        output = io.BytesIO()
        sf.write(output, wav, self.tts.fs, format='WAV', subtype='PCM_16')
        return output.getvalue(), {'sample_rate': self.tts.fs, 'duration_seconds': len(wav) / self.tts.fs,
                                   'elapsed_seconds': elapsed, 'peak': peak,
                                   'clipping_fraction': float(np.mean(np.abs(wav) >= 1))}


class Evaluator:
    def __init__(self, registry, threads=2, backend_factory=None):
        if not 1 <= threads <= 8:
            raise ValueError('CPU threads must be between 1 and 8')
        self.registry, self.threads = registry, threads
        self.factory = backend_factory or EspnetBackend
        self._lock = threading.Lock()
        self._backend, self._version = None, None
        self.activity = {'state': 'idle', 'version': None}

    def health(self):
        return {'app': 'jp-tts-checkpoint-eval', 'revision': os.environ.get('CHECKPOINT_EVAL_RELEASE', 'development'),
                'status': 'ok', 'device': 'cpu', 'threads': self.threads,
                'max_text_chars': MAX_TEXT, 'loaded_version': self._version, 'activity': self.activity}

    def synthesize(self, payload):
        version, text, params = validate(payload)
        meta = self.registry.get(version)
        if not self._lock.acquire(blocking=False):
            raise BusyError('服务正在合成；请等待当前任务完成后重试。')
        started = time.perf_counter()
        load_seconds = 0.0
        try:
            self.activity = {'state': 'loading' if self._version != version else 'synthesizing', 'version': version}
            if self._version != version:
                self._backend, self._version = None, None
                gc.collect()
                load_start = time.perf_counter()
                self.registry.verify(version)
                backend = self.factory(self.registry.path(version), self.threads)
                self._backend, self._version = backend, version
                load_seconds = time.perf_counter() - load_start
            self.activity = {'state': 'synthesizing', 'version': version}
            audio, metrics = self._backend.synthesize(text, params)
            duration = metrics.get('duration_seconds', 0)
            if not duration or duration <= 0 or not math.isfinite(duration) or not audio.startswith(b'RIFF'):
                raise ValueError('Invalid synthesized WAV')
            run = uuid.uuid4().hex
            result = {**metrics, 'id': run, 'created_at': now(), 'version': version, 'label': meta['label'],
                      'steps': meta['steps'], 'model_sha256': meta['files']['model.pth'],
                      'config_sha256': meta['files']['config.yaml'], 'text': text, 'params': params,
                      'device': 'cpu', 'threads': self.threads, 'load_and_warmup_seconds': load_seconds,
                      'rtf': round(metrics['elapsed_seconds'] / duration, 6),
                      'request_seconds': time.perf_counter() - started,
                      'audio_url': f'/api/runs/{run}/audio', 'metadata_url': f'/api/runs/{run}'}
            folder = Path(tempfile.mkdtemp(prefix='.run-', dir=self.registry.root / 'runs'))
            try:
                (folder / 'audio.wav').write_bytes(audio)
                write_json(folder / 'result.json', result)
                folder.rename(self.registry.root / 'runs' / run)
            finally:
                if folder.exists(): shutil.rmtree(folder)
            return result
        except Exception:
            logging.exception('Synthesis failed for version %s', version)
            raise
        finally:
            self.activity = {'state': 'idle', 'version': None}
            self._lock.release()

    def run_path(self, run):
        if not re.fullmatch(r'[a-f0-9]{32}', run):
            raise FileNotFoundError('Unknown audio result')
        path = self.registry.root / 'runs' / run
        if not (path / 'result.json').is_file():
            raise FileNotFoundError('Unknown audio result')
        return path

    def history(self):
        published = (p for p in (self.registry.root / 'runs').glob('*/result.json')
                     if re.fullmatch(r'[a-f0-9]{32}', p.parent.name))
        files = sorted(published, key=lambda p: p.stat().st_mtime, reverse=True)
        return [json.loads(p.read_text()) for p in files[:30]]
