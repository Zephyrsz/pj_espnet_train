"""Read-only Thor audit; return small recipe/config files as a compressed archive.

Run with Thor's project Python. Never transfers weights, audio, credentials, or caches.
"""
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile

ROOT = Path('/app/jp_tts_tr')
NAME = 'jsut_basic5000_vits_prosody_v1'
EXP = ROOT / 'exp' / NAME
DATA = ROOT / 'data/jsut_basic5000_v1'
RELEASE = ROOT / 'scripts/jsut_basic5000-d17a44171cbecf14'
blobs = {}
files = []


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def add(path, target, category):
    if not path.is_file() or path.name.startswith('._'):
        return
    if path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError(f'Refusing unexpectedly large metadata file: {path}')
    payload = path.read_bytes()
    blobs[target] = payload
    files.append({'remote': str(path), 'local': target, 'category': category,
                  'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})


def generated(target, value):
    blobs[target] = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def command(args, cwd=None, timeout=30):
    run = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr}


def clean_url(value):
    value = re.sub(r'(https?://)[^/@\s]+:[^/@\s]+@', r'\1<redacted>@', value)
    return re.sub(r'([?&](?:token|password|access_token)=)[^&\s]+', r'\1<redacted>', value, flags=re.I)


def main():
    for path in RELEASE.rglob('*'):
        relative = path.relative_to(RELEASE)
        if any(p in ('reports', '__pycache__', '.pytest_cache', '.git') for p in relative.parts):
            continue
        if path.suffix in ('.py', '.sh', '.md', '.yaml', '.json', '.txt'):
            add(path, 'remote/recipe/' + str(relative), 'project_recipe')
    for path in (ROOT / 'scripts').iterdir():
        if path.suffix in ('.py', '.sh'):
            add(path, 'remote/environment_scripts/' + path.name, 'environment_setup')
    for name in ('train.yaml', 'config.yaml', 'experiment.json', 'environment.json',
                 'checkpoint-report.json', 'progress.jsonl'):
        add(EXP / name, 'remote/experiment/' + name, 'experiment_config')
    for path in (EXP / 'stats').rglob('*'):
        if path.is_file():
            add(path, 'remote/experiment/stats/' + str(path.relative_to(EXP / 'stats')), 'dataset_statistics')
    for path in DATA.rglob('*'):
        if path.is_file() and 'wav_22050' not in path.parts:
            add(path, 'remote/data_metadata/' + str(path.relative_to(DATA)), 'training_data_metadata')
    for name in ('espnet.commit', 'constraints.txt', 'requirements.freeze.txt', 'verification.json',
                 'torch-environment.txt', 'cusparselt-tag-repair.json', 'cusparselt-WHEEL.original',
                 'cusparselt_WHEEL.original', 'pip-check.txt'):
        add(ROOT / 'artifacts' / name, 'remote/bootstrap_artifacts/' + name, 'environment_evidence')
    for path in (ROOT / 'artifacts/licenses').glob('*'):
        add(path, 'remote/licenses/' + path.name, 'data_license')
    for name in ('stats.log', 'train-to-epoch-590.log', 'train-to-epoch-600.log'):
        add(EXP / 'logs' / name, 'remote/logs/' + name, 'training_log')
    add(ROOT / 'logs' / f'{NAME}.status.json', 'remote/status.json', 'training_status')
    for relative in ('egs2/jsut/tts1/conf/tuning/train_vits.yaml', 'pyproject.toml',
                     'setup.py', 'setup.cfg', 'LICENSE', 'espnet2/train/trainer.py',
                     'espnet2/train/gan_trainer.py', 'espnet2/gan_tts/vits/monotonic_align/setup.py'):
        add(ROOT / 'espnet' / relative, 'remote/upstream/' + relative, 'upstream_reference')

    import torch
    import yaml
    checkpoint = EXP / 'checkpoint.pth'
    before = checkpoint.stat()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    epoch = int(state['reporter']['epoch'])
    optimizer_steps = []
    for optimizer in state['optimizers']:
        steps = [float(v['step']) for v in optimizer['state'].values() if 'step' in v]
        optimizer_steps.append({'min': min(steps), 'max': max(steps), 'states': len(steps),
                                'learning_rates': [g['lr'] for g in optimizer['param_groups']]})
    model = state['model']
    epoch_file = EXP / f'{epoch}epoch.pth'
    epoch_model = torch.load(epoch_file, map_location='cpu', weights_only=True)
    keys_equal = set(model) == set(epoch_model)
    tensors_equal = keys_equal and all(torch.equal(t, epoch_model[k]) for k, t in model.items())
    prefixes = {}
    for key, tensor in model.items():
        prefix = '.'.join(key.split('.')[:2])
        value = prefixes.setdefault(prefix, {'tensors': 0, 'elements': 0})
        value['tensors'] += 1
        value['elements'] += tensor.numel()
    report = {'epoch': epoch, 'completed_train_batches': epoch * 1000,
              'checkpoint_keys': list(state), 'optimizer_steps': optimizer_steps,
              'scheduler_states': state.get('schedulers'),
              'model_tensor_groups': prefixes, 'all_model_tensors_finite': all(
                  torch.isfinite(t).all().item() for t in model.values() if t.is_floating_point()),
              'epoch_weights_equal_checkpoint_model': tensors_equal,
              'checkpoint_unchanged_while_reading': (before.st_size, before.st_mtime_ns) ==
                  (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns)}
    generated('evidence/checkpoint-validation.json', report)
    del state, model, epoch_model

    artifacts = []
    candidates = list(EXP.glob('*.pth')) + list((EXP / 'backup').glob('*.pth')) + list((EXP / 'milestones').glob('*.pth'))
    registry = ROOT / 'services/checkpoint_eval/data/versions'
    for path in registry.glob('*/manifest.json'):
        add(path, 'remote/evaluator_manifests/' + path.parent.name + '.json', 'listening_metadata')
        candidates += [p for p in path.parent.iterdir() if p.is_file()]
    for path in sorted(candidates):
        if path.is_symlink() and not path.exists():
            artifacts.append({'path': str(path), 'bytes': path.lstat().st_size,
                              'sha256': None, 'symlink_target': str(path.resolve()),
                              'broken_symlink': True, 'copied_to_local': False})
            continue
        record = {'path': str(path), 'bytes': path.stat().st_size,
                  'mtime_utc': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                  'sha256': sha(path) if not path.is_symlink() else None,
                  'symlink_target': str(path.resolve()) if path.is_symlink() else None,
                  'copied_to_local': False}
        artifacts.append(record)
    raw = Path('/app/pj_jp_voice/jsut_ver1.1.zip')
    artifacts.append({'path': str(raw), 'bytes': raw.stat().st_size, 'sha256': sha(raw), 'copied_to_local': False})
    generated('evidence/large-artifacts.json', artifacts)

    distributions = []
    for dist in metadata.distributions():
        item = {'name': dist.metadata['Name'], 'version': dist.version}
        direct = dist.read_text('direct_url.json')
        if direct:
            item['direct_url'] = json.loads(clean_url(direct))
        distributions.append(item)
    generated('evidence/python-packages.json', sorted(distributions, key=lambda v: v['name'].lower()))
    freeze = command([sys.executable, '-m', 'pip', 'freeze', '--all'])
    blobs['dependencies/requirements-thor-observed.txt'] = clean_url(freeze['stdout']).encode()
    generated('evidence/pip-check.json', command([sys.executable, '-m', 'pip', 'check'], timeout=90))
    generated('evidence/git.json', {
        'commit': command(['git', 'rev-parse', 'HEAD'], cwd=ROOT / 'espnet'),
        'tracked_changes': command(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT / 'espnet')})
    patch = command(['git', 'diff', 'HEAD', '--no-ext-diff'], cwd=ROOT / 'espnet')
    blobs['remote/upstream/local-changes.patch'] = patch['stdout'].encode()
    import pyopenjtalk
    dictionary_path = Path(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
    dictionary_files = [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                        for p in dictionary_path.glob('*') if p.is_file()]
    generated('evidence/runtime.json', {
        'captured_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
        'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(),
        'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        'nvidia_smi': command(['nvidia-smi']), 'os_release': Path('/etc/os-release').read_text(),
        'ldconfig': command(['ldconfig', '-p']),
        'disk': command(['df', '-h', str(ROOT)]),
        'raw_data_path': str(raw), 'recipe_release': str(RELEASE),
        'open_jtalk_dictionary': {'path': str(dictionary_path), 'files': dictionary_files},
        'data_audio_bytes': sum(p.stat().st_size for p in (DATA / 'wav_22050').glob('*.wav')),
        'cache_resources': [{'path': str(p), 'bytes': p.stat().st_size}
                            for p in (ROOT / 'cache/nltk_data').rglob('*.zip')],
        'monotonic_align_extensions': [{'path': str(p), 'sha256': sha(p)}
            for p in (ROOT / 'espnet/espnet2/gan_tts/vits/monotonic_align').rglob('*.so')],
    })
    with (ROOT / 'locks' / f'{NAME}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_held = False
        except BlockingIOError:
            lock_held = True
    active = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / 'cmdline').read_bytes().split(b'\0')
            if b'espnet2.bin.gan_tts_train' in cmd or any(
                x.endswith(b'/pipeline.py') for x in cmd) and b'train' in cmd:
                active.append({'pid': proc.name, 'argv': [x.decode(errors='replace') for x in cmd if x]})
        except OSError:
            pass
    generated('evidence/stopped-verification.json', {
        'checked_at': datetime.now(timezone.utc).isoformat(), 'experiment_lock_held': lock_held,
        'active_training_processes': active, 'checkpoint_epoch': epoch,
        'current_status': json.loads((ROOT / 'logs' / f'{NAME}.status.json').read_text())})
    generated('evidence/remote-file-manifest.json', files)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        for name, content in sorted(blobs.items()):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    print(json.dumps({'archive_base64': base64.b64encode(archive.getvalue()).decode(),
                      'archive_sha256': hashlib.sha256(archive.getvalue()).hexdigest(),
                      'file_count': len(blobs), 'compressed_bytes': archive.tell()}))


if __name__ == '__main__':
    main()
