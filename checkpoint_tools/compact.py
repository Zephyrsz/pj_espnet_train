"""Create an immutable local inference-only FP32 version; never contact Thor."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from .inference_weights import ESPNET_COMMIT, FORMAT, REMOVED_PREFIXES, inference_state
from .registry import Registry, now, write_json
from .sources import identifier



def export(registry, source_id, destination_id, label):
    import torch
    if registry.path(destination_id).exists():
        raise FileExistsError(f'Version already exists: {destination_id}')
    source_meta = registry.verify(source_id)
    source = registry.path(source_id)
    commits = [source_meta['espnet_commit']] if source_meta.get('espnet_commit') else []
    # Read only sidecars already covered by the verified manifest.
    for name in ('environment.json', 'experiment.json'):
        if name in source_meta['files']:
            sidecar = json.loads((source/name).read_text())
            commit = (sidecar.get('espnet_commit') if name == 'environment.json'
                      else sidecar.get('contract', {}).get('espnet_commit'))
            if commit: commits.append(commit)
    if (not commits or any(commit != ESPNET_COMMIT for commit in commits) or
            source_meta.get('weights_format','espnet-full-state-dict')!='espnet-full-state-dict'):
        raise ValueError('Export requires the original full snapshot from the pinned ESPnet commit')
    state = torch.load(source/'model.pth', map_location='cpu', weights_only=True)
    compact = inference_state(state)
    with tempfile.TemporaryDirectory(prefix='.inference-export-', dir=registry.root) as temp:
        package = Path(temp)
        torch.save(compact, package/'model.pth')
        for name in ('config.yaml', 'tokens.txt', 'experiment.json', 'environment.json'):
            if (source/name).is_file():
                shutil.copyfile(source/name, package/name)
        source_bytes = (source/'model.pth').stat().st_size
        compact_bytes = (package/'model.pth').stat().st_size
        stats = {'created_at': now(), 'weights_format': FORMAT, 'dtype': 'float32',
                 'source_version': source_id, 'source_model_sha256': source_meta['files']['model.pth'],
                 'source_bytes': source_bytes, 'inference_bytes': compact_bytes,
                 'reduction_fraction': 1-compact_bytes/source_bytes,
                 'source_tensor_count': len(state), 'inference_tensor_count': len(compact),
                 'source_tensor_elements': sum(t.numel() for t in state.values()),
                 'inference_tensor_elements': sum(t.numel() for t in compact.values()),
                 'removed_prefixes': list(REMOVED_PREFIXES), 'training_supported': False,
                 'teacher_forcing_supported': False, 'quantized': False}
        write_json(package/'export.json', stats)
        provenance = {key: value for key, value in source_meta.items()
                      if key not in ('files', 'id', 'label', 'created_at')}
        provenance.update(weights_format=FORMAT, parent_version=source_id,
                          espnet_commit=ESPNET_COMMIT,
                          parent_model_sha256=source_meta['files']['model.pth'],
                          model_bytes=compact_bytes, tensor_elements=stats['inference_tensor_elements'])
        write_json(package/'provenance.json', provenance)
        manifest = registry.import_package(package, destination_id, label)
    return {'manifest': manifest, 'statistics': stats}


class _SiblingRegistry(Registry):
    """Reuse immutable publication with packages directly in the parent directory."""
    def __init__(self, parent):
        self.root = self.versions = Path(parent)


def export_sibling(path, destination_id=None, label=None):
    """Export one complete model package beside its source, never overwrite it."""
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError('请输入单个 checkpoint 模型包目录。')
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_dir() or not (source/'manifest.json').is_file():
        raise ValueError('请选择含 model.pth、config.yaml、tokens.txt、manifest.json 的单个模型包目录。')
    identifier(source.name)
    destination_id = identifier(destination_id or source.name[:53]+'-infer-fp32')
    label = label or source.name+' · 精简推理 FP32'
    if not isinstance(label, str) or not label.strip() or len(label) > 120:
        raise ValueError('模型名称须为 1–120 个字符。')
    registry = _SiblingRegistry(source.parent)
    result = export(registry, source.name, destination_id, label.strip())
    return {**result, 'source':str(source), 'destination':str(registry.path(destination_id))}


