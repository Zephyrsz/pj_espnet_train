"""Freeze base model contract and the bounded ESPnet CLI training config."""
import hashlib
import json
from pathlib import Path

import yaml
from espnet2.text.cleaner import TextCleaner
from espnet2.text.phoneme_tokenizer import PhonemeTokenizer

ROOT = Path('/app/jp_tts_tr')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    paths = json.loads((ROOT / 'artifacts/base-model-paths.json').read_text())
    base = yaml.safe_load(Path(paths['train_config']).read_text())
    assert base['tts'] == 'vits'
    assert base['g2p'] == 'pyopenjtalk_accent_with_pause'
    assert base['cleaner'] == 'jaconv' and base['token_type'] == 'phn'
    assert base['tts_conf']['sampling_rate'] == 22050
    assert base['tts_conf']['mel_loss_params']['fs'] == 22050
    assert base['feats_extract'] == 'linear_spectrogram'
    assert base['feats_extract_conf']['n_fft'] == 1024
    assert base['feats_extract_conf']['hop_length'] == 256
    assert base.get('normalize') is None
    tokens = base['token_list']
    assert isinstance(tokens, list) and len(tokens) == len(set(tokens))
    recipe = ROOT / 'recipes/jsut_smoke'
    recipe.mkdir(parents=True, exist_ok=True)
    token_path = recipe / 'tokens.txt'
    token_path.write_text('\n'.join(tokens) + '\n')
    tokenizer = PhonemeTokenizer(g2p_type=base['g2p'])
    cleaner = TextCleaner(base['cleaner'])
    unknown = set()
    for line in (ROOT / 'data/jsut_smoke/manifest.jsonl').read_text().splitlines():
        row = json.loads(line)
        unknown.update(set(tokenizer.text2tokens(cleaner(row['text']))) - set(tokens))
    assert not unknown, f'Out-of-vocabulary phones: {unknown}'
    config = yaml.safe_load((ROOT / 'espnet/egs2/jvs/tts1/conf/tuning/finetune_vits.yaml').read_text())
    # Use the exact pretrained architecture, including its original defaults.
    for key in ('tts', 'tts_conf', 'feats_extract', 'feats_extract_conf'):
        config[key] = base[key]
    config.update(token_list=str(token_path), token_type='phn', cleaner='jaconv',
                  g2p=base['g2p'], use_preprocessor=True, normalize=None,
                  pitch_extract=None, pitch_normalize=None,
                  energy_extract=None, energy_normalize=None,
                  batch_type='unsorted', valid_batch_type='unsorted',
                  batch_size=2, valid_batch_size=2, batch_bins=0,
                  max_epoch=1, num_iters_per_epoch=10, num_workers=2,
                  keep_nbest_models=1, num_att_plot=0, log_interval=1,
                  use_amp=False, use_tensorboard=True, use_wandb=False,
                  use_matplotlib=False, seed=777,
                  init_param=[paths['model_file'] + ':tts:tts'],
                  ignore_init_mismatch=False)
    (recipe / 'train.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    for phase in ('train', 'valid'):
        folder = ROOT / 'exp/jsut_smoke_stats' / phase
        if (folder / 'text_shape').exists():
            (folder / 'text_shape.phn').write_text(''.join(
                line + f',{len(tokens)}\n'
                for line in (folder / 'text_shape').read_text().splitlines()))
    report = dict(model_tag='kan-bayashi/jsut_vits_accent_with_pause',
                  **{k:dict(path=v,sha256=digest(Path(v)),bytes=Path(v).stat().st_size)
                     for k,v in paths.items()},
                  token_list=dict(path=str(token_path),sha256=digest(token_path),count=len(tokens)),
                  contract=dict(fs=22050,n_fft=1024,hop_length=256,normalize=None,
                                g2p=base['g2p'],cleaner=base['cleaner']),
                  unknown_dataset_tokens=sorted(unknown),
                  architecture='exact pretrained tts_conf; no shrinking',
                  license_status='research smoke test; release license review still required')
    (ROOT / 'artifacts/base-model-manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
