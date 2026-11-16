"""Independent jingshanghe VITS configuration and frozen resume contract."""
from copy import deepcopy
import json
from pathlib import Path

from prepare_data import write_json

ESPnet_COMMIT = 'b5b372ab9e065caf8b4f5ee14436b59ca3f28766'


def load_model_state(path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Expected model-only inference weights, not a recovery checkpoint/container')
    if not all(torch.isfinite(v).all().item() for v in state.values() if v.is_floating_point()):
        raise ValueError('Nonfinite inference model weights')
    return state


def make_config(upstream, token_path, *, batch_bins=1500000):
    if upstream.get('init_param'):
        raise ValueError('init_param is forbidden: this is training from scratch')
    config = deepcopy(upstream)
    if config.get('tts') != 'vits' or config['tts_conf'].get('sampling_rate') != 22050:
        raise ValueError('Expected upstream 22.05 kHz VITS training recipe')
    if batch_bins < 1:
        raise ValueError('batch_bins must be positive')
    config.update(token_list=str(token_path), token_type='phn', cleaner='jaconv',
                  g2p='pyopenjtalk_prosody', use_preprocessor=True,
                  feats_extract='linear_spectrogram',
                  feats_extract_conf=dict(n_fft=1024, hop_length=256, win_length=None),
                  normalize=None, pitch_extract=None, pitch_normalize=None,
                  energy_extract=None, energy_normalize=None,
                  init_param=[], ignore_init_mismatch=False,
                  batch_type='numel', batch_bins=batch_bins,
                  valid_batch_type='numel', valid_batch_bins=max(1,batch_bins//2),
                  num_iters_per_epoch=500, max_epoch=1200,
                  num_workers=4, keep_nbest_models=6, num_att_plot=0,
                  use_amp=False, train_dtype='float32', accum_grad=1,
                  log_interval=50, use_tensorboard=True, use_wandb=False,
                  use_matplotlib=False, seed=777,
                  best_model_criterion=[['train','total_count','max']])
    # Halve epoch length without doubling learning-rate decay per update.
    config['scheduler_conf'] = {'gamma': 0.999875 ** 0.5}
    config['scheduler2_conf'] = {'gamma': 0.999875 ** 0.5}
    return config


def freeze_experiment(exp, config, contract):
    exp = Path(exp)
    target = exp/'experiment.json'
    value = dict(config=config, contract=contract)
    if target.exists():
        if json.loads(target.read_text()) != value:
            raise ValueError('Experiment contract changed; use a new --name rather than reuse weights')
    else:
        if exp.exists() and any(exp.iterdir()):
            raise ValueError(f'Refusing unowned experiment directory: {exp}')
        exp.mkdir(parents=True, exist_ok=True)
        write_json(target, value)
