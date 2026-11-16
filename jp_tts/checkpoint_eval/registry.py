"""Immutable model copies, independent of ESPnet training locks and retention."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Registry:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.versions = self.root / 'versions'
        self.versions.mkdir(parents=True, exist_ok=True)
        (self.root / 'runs').mkdir(exist_ok=True)

    def path(self, version):
        if not isinstance(version, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', version):
            raise ValueError('Invalid version ID; use lowercase letters, digits, _ or -')
        return self.versions / version

    def get(self, version):
        folder = self.path(version)
        if not (folder / 'manifest.json').is_file():
            raise FileNotFoundError(f'Unknown model version: {version}')
        return json.loads((folder / 'manifest.json').read_text())

    def list(self):
        result = []
        for folder in self.versions.iterdir():
            if not folder.name.startswith('.') and (folder / 'manifest.json').is_file():
                result.append(self.get(folder.name))
        return sorted(result, key=lambda m: (m.get('steps', 0), m['id']), reverse=True)

    def verify(self, version):
        meta = self.get(version)
        folder = self.path(version)
        for name, expected in meta['files'].items():
            if Path(name).name != name or digest(folder / name) != expected:
                raise ValueError(f'Model integrity check failed: {version}/{name}')
        return meta

    @contextmanager
    def import_lock(self):
        with (self.root / '.import.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def publish(self, version, source, metadata):
        destination = self.path(version)
        source = Path(source)
        with self.import_lock():
            if destination.exists():
                raise FileExistsError(f'Version already exists and cannot be replaced: {version}')
            staging = Path(tempfile.mkdtemp(prefix='.import-', dir=self.versions))
            try:
                for required in ('model.pth', 'config.yaml'):
                    if not (source / required).is_file():
                        raise ValueError(f'Missing model package file: {required}')
                hashes = {}
                for path in source.iterdir():
                    if path.is_file() and path.name != 'manifest.json':
                        shutil.copyfile(path, staging / path.name)
                        hashes[path.name] = digest(staging / path.name)
                meta = {**metadata, 'id': version, 'created_at': now(), 'files': hashes}
                write_json(staging / 'manifest.json', meta)
                os.rename(staging, destination)
                return meta
            finally:
                if staging.exists():
                    shutil.rmtree(staging)


def import_snapshot(registry, experiment, model, version, label=None):
    """Copy a completed model-only file, embed its tokens, then validate on CPU."""
    import torch
    import yaml
    torch.set_num_threads(2)
    exp = Path(experiment).resolve(strict=True)
    original = Path(model).resolve(strict=True)
    if original.name.startswith('checkpoint'):
        raise ValueError('Use Nepoch.pth or milestone weights, not checkpoint.pth')
    match = re.fullmatch(r'(\d+)epoch\.pth', original.name)
    if not match:
        raise ValueError('Snapshot filename must be Nepoch.pth for explicit epoch provenance')
    epoch = int(match[1])
    config = yaml.safe_load((exp / 'config.yaml').read_text())
    tokens = config['token_list']
    if isinstance(tokens, str):
        token_path = Path(tokens)
        if not token_path.is_absolute():
            token_path = exp / token_path
        tokens = token_path.read_text().splitlines()
    if not isinstance(tokens, list) or not tokens or config.get('tts') != 'vits':
        raise ValueError('Expected VITS config and nonempty matching token list')
    frozen = json.loads((exp / 'experiment.json').read_text())
    if config.get('g2p') != frozen['contract']['g2p']:
        raise ValueError('Frontend differs from the frozen experiment')
    with tempfile.TemporaryDirectory(prefix='.package-', dir=registry.root) as temp:
        folder = Path(temp)
        before = original.stat()
        shutil.copyfile(original, folder / 'model.pth')
        after = original.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Snapshot changed during copy; retry a completed explicit epoch')
        state = torch.load(folder / 'model.pth', map_location='cpu', weights_only=True)
        if not isinstance(state, dict) or not state or not all(isinstance(t, torch.Tensor) for t in state.values()):
            raise ValueError('Expected model-only tensor state dictionary')
        if not all(torch.isfinite(t).all().item() for t in state.values() if t.is_floating_point()):
            raise ValueError('Snapshot contains nonfinite tensors')
        config.update(token_list=tokens, init_param=[], resume=False)
        (folder / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        (folder / 'tokens.txt').write_text('\n'.join(tokens) + '\n')
        for name in ('experiment.json', 'environment.json'):
            if (exp / name).is_file():
                shutil.copyfile(exp / name, folder / name)
        return registry.publish(version, folder, {
            'label': label or f'{epoch}k · epoch {epoch}', 'epoch': epoch,
            'steps': epoch * config['num_iters_per_epoch'], 'source_model': str(original),
            'source_sha256': digest(folder / 'model.pth'), 'experiment': exp.name,
            'sample_rate': config.get('tts_conf', {}).get('sampling_rate', 22050),
            'g2p': config.get('g2p'), 'token_count': len(tokens),
            'espnet_commit': frozen['contract']['espnet_commit'],
            'source_mtime': datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
        })
