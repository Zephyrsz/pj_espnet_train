"""FP32 text-only inference weights for the pinned ESPnet single-speaker VITS.

The format preserves ESPnet state_dict names. No strict=False loading or
zero-filled training weights: the module tree is pruned before strict loading.
Training and teacher-forced synthesis are intentionally unsupported afterwards.
"""
from collections import OrderedDict
import json
from pathlib import Path

FORMAT = 'espnet-vits-text-inference-fp32-v1'
ESPNET_COMMIT = 'b5b372ab9e065caf8b4f5ee14436b59ca3f28766'
REMOVED_PREFIXES = (
    'tts.discriminator.',
    'tts.mel_loss.',
    'tts.generator.posterior_encoder.',
    'tts.generator.duration_predictor.post_',
    # inverse path in duration_predictor.py explicitly skips flows.1.
    'tts.generator.duration_predictor.flows.1.',
)
KEPT_PREFIXES = (
    'tts.generator.text_encoder.',
    'tts.generator.decoder.',
    'tts.generator.flow.',
    'tts.generator.duration_predictor.pre.',
    'tts.generator.duration_predictor.dds.',
    'tts.generator.duration_predictor.proj.',
    'tts.generator.duration_predictor.flows.',
)


def inference_state(state):
    """Select unchanged inference tensors; reject unknown architecture keys."""
    import torch
    result = OrderedDict()
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f'Expected tensor-only state_dict: {name}')
        if name.startswith(REMOVED_PREFIXES):
            continue
        if not name.startswith(KEPT_PREFIXES):
            raise ValueError(f'Unsupported VITS state key: {name}')
        if tensor.dtype != torch.float32:
            raise ValueError(f'Expected FP32 inference weight: {name}')
        result[name] = tensor.detach().cpu().clone()
    if not result:
        raise ValueError('Empty inference state_dict')
    return result


def prune_training_modules(model):
    """Remove modules unused by the pinned VITS text-to-waveform path."""
    from torch import nn
    tts = model.tts
    generator = tts.generator
    duration = generator.duration_predictor
    if len(duration.flows) != 9:
        raise ValueError('Unsupported duration flow layout; expected four flows')
    del generator.posterior_encoder
    for name in ('post_pre', 'post_dds', 'post_proj', 'post_flows', 'log_flow'):
        delattr(duration, name)
    # Preserve indices: ESPnet's reverse pass removes index 1 before execution.
    duration.flows[1] = nn.Identity()
    for name in ('discriminator', 'generator_adv_loss', 'discriminator_adv_loss',
                 'feat_match_loss', 'mel_loss', 'kl_loss'):
        if hasattr(tts, name):
            delattr(tts, name)


def load_weights(model, folder):
    """Load either an original snapshot or this explicit inference format."""
    import torch
    folder = Path(folder)
    metadata = json.loads((folder/'manifest.json').read_text())
    weights_format = metadata.get('weights_format', 'espnet-full-state-dict')
    if weights_format == FORMAT:
        if metadata.get('espnet_commit', ESPNET_COMMIT) != ESPNET_COMMIT:
            raise ValueError('Unsupported ESPnet commit for inference weights')
        prune_training_modules(model)
    elif weights_format != 'espnet-full-state-dict':
        raise ValueError(f'Unsupported weights format: {weights_format}')
    state = torch.load(folder/'model.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)

