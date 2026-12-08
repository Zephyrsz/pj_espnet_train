# cn0202: isolated Chinese ESPnet VITS recipe

> Training started after same-speaker confirmation on 2026-11-15. Active experiment: `cn0202_vits_phone_confirmed_v1`, physical GPU5; current launch-stage target800 epochs/400,000 updates, extendable upper bound1200 epochs/600,000 updates. See [running status](reports/RUNNING-2026-11-15.md).

Read [PLAN.md](PLAN.md) for decisions, audit findings and the schedule. This is the maintained entry point for the new server; the parent Chinese scripts are historical and are not used.

## Locations

- Raw corpus (read-only): `/app/tts_tr/data/cn0202`
- Environment, source, outputs: `/app/tts_tr/tr/cn0202`
- Uploaded immutable recipe: `releases/<content-hash>/`; `recipe` points to the latest deployed release.
- Prepared audio and Kaldi-style manifests: `data/cn0202_v1/{wav_22050,train,dev,eval}`
- Experiment: `exp/cn0202_vits_phone_v1/`
- Model weights: `Nepoch.pth`; latest complete recovery: `checkpoint.pth` (includes BOTH optimizers/schedulers).
- Portable listening packages: `exp/<name>/snapshots/cn0202-<updates>/model.pth`, `config.yaml`, `tokens.txt`, `frontend.py`, `manifest.json`.
- Complete recovery archives: `exp/<name>/recovery/epoch-<N>/checkpoint.pth`; previous recovery: `backup/checkpoint.previous.pth`.
- Rejected source rows: `data/cn0202_v1/rejected.json`; originals remain unchanged.

## Local deployment

```sh
python3 cn_tts/cn0202/deploy.py                 # build only
python3 cn_tts/cn0202/deploy.py --deploy        # use pj_gpuserver2/remote.py and its connect.cfg
```

Run `bootstrap.sh` on the remote server first. It creates a Python3.12 venv, pinned ESPnet and CUDA PyTorch; it does not touch existing service environments. It downloads open-source dependencies, not pretrained speaker weights. Deployment never starts training automatically. Runtime dependency freeze is saved under `reports/requirements.freeze.txt`.

## Remote preparation

```sh
cd /app/tts_tr/tr/cn0202/recipe
bash run.sh check
bash run.sh audit
bash run.sh prepare
bash run.sh stats
```

`audit` hashes all source WAVs, text and merge provenance. `prepare` verifies that source fingerprint and writes normalized text, its phones, converted WAVs, checksums, split manifests and Chinese tokens. Malformed pairs fail; reviewed exclusions are explicit and capped at1%. Dataset files are reused only after checksum verification. Exp configuration, source code, dataset identity and runtime versions are frozen together. Changing data/frontend/batching requires a new experiment name (and a new data directory for data changes).

**Before full training:** confirm both merged source datasets contain the same speaker. For the first preparation of the real experiment, pass `--speaker-confirmed` only after that confirmation:

```sh
# Use a NEW name if an unconfirmed experiment already exists.
bash run.sh prepare --name cn0202_vits_phone_confirmed_v1 --speaker-confirmed
bash run.sh train --name cn0202_vits_phone_confirmed_v1 --until-epoch 1
CUDA_VISIBLE_DEVICES=5 bash launch.sh --name cn0202_vits_phone_confirmed_v1 --until-epoch 800
bash run.sh status --name cn0202_vits_phone_confirmed_v1
```

The active experiment uses physical GPU5 via `CUDA_VISIBLE_DEVICES=5`. For a future extension to600,000 updates, after the active run stops, resume with `CUDA_VISIBLE_DEVICES=5 bash launch.sh --name cn0202_vits_phone_confirmed_v1 --until-epoch 1200`. This extension is not currently scheduled. GPU0 is the generic default shared device in run.sh; override `CUDA_VISIBLE_DEVICES=1` only after checking free memory. CPU thread limits default2. Existing services remain active. First checkpoint is500 GAN updates. The supervisor resumes full checkpoints automatically and validates G/D update counters before publishing snapshots. A stopped job resumes with the same `train` command and matching experiment. A model-only snapshot is suitable for synthesis or deliberate new fine-tuning; it does not restore optimizer state. Files are PyTorch `.pth`, not ONNX. ONNX/mobile export and CPU optimization are a later, separate task; benchmark inference before promising deployment speed.

## Testing

```sh
CN_TTS_ROOT=/app/tts_tr/tr/cn0202
"$CN_TTS_ROOT/.venv/bin/python" -m unittest discover -s "$CN_TTS_ROOT/recipe/tests" -v
```

`verify_gan.py` additionally performs a two-update native GAN run on synthetic sine-wave audio, resumes to four updates, verifies full checkpoint counters, packages a portable snapshot and checks finite waveform synthesis. These diagnostic artifacts stay under `reports/gan-smoke/` and are not a trained voice model.

Tests use real synthetic WAVs to verify stereo conversion, resampling, raw-data isolation, duplicate leakage and integrity checks, plus frozen config/snapshot/recovery behavior. Native statistics, CUDA/backward checks and a real training pilot are separate integration checks.

## Chinese frontend (version 2, `g2pw_phrases_v1`)

Recipe version 1 let ESPnet call `pypinyin_g2p_phone` on Chinese text. pypinyin reads characters outside its phrase dictionary with one fixed reading, so labels such as 行长 (`xing2 zhang3`) or 头发很长 (`zhang3`) disagreed with the recordings. Version 2 fixes every reading during `prepare` and hands ESPnet phones (`token_type: phn`, `g2p: null`):

1. `normalize_text`, unchanged;
2. the longest pypinyin dictionary phrase at each position;
3. g2pW, which reads the whole sentence, for other characters, accepted only when pypinyin also lists that reading for the character (the public g2pW model follows Taiwanese readings for some characters);
4. the pypinyin single-character reading otherwise.

The phone inventory is still initials plus tone-bearing finals. On 25 everyday sentences (186 polyphonic characters) written for this change, version 1 read 89.8% correctly and version 2 98.9%; on 520 sentences of the CPP test set version 2 reads 90.4%, the misses being mostly rare characters that keep a Taiwanese reading. `data/<name>/frontend-report.json` records how many readings came from each source.

Phones are written to `train|dev|eval/text` and to `phones` in `manifest.jsonl`; `text` in the manifest stays the normalized characters. A dataset prepared by version 1 is refused: pass a new `--data-name` (for example `cn0202_v2`) and a new `--name`. The supervisor still trains from random initialization only.

`bootstrap.sh` installs `g2pw==0.1.2`, downloads its model (about 600 MB, checksum verified) to `cache/g2pw/G2PWModel` and caches the `bert-base-chinese` tokenizer. Set `HF_ENDPOINT` to a mirror if huggingface.co is unreachable, or place the model yourself and set `G2PW_MODEL_DIR`. `run.sh` sets `HF_HUB_OFFLINE=1`.

## Inference contract

```python
from frontend import phoneme_text  # bundled in every snapshot
from espnet2.bin.tts_inference import Text2Speech
synth = Text2Speech(train_config='config.yaml', model_file='model.pth', device='cpu')
result = synth(phoneme_text('今天是2026年11月15日。'))
```

This applies to snapshots whose manifest says `g2p: g2pw_phrases_v1`. Snapshots of earlier experiments (`g2p: pypinyin_g2p_phone`, such as `cn0202_vits_phone_confirmed_v1`) still take `normalize_text(text)`; use the `frontend.py` bundled with each snapshot.

Install the observed runtime requirements (at least `cn2an==0.5.23`, `g2pw==0.1.2` with its model, and pinned ESPnet pypinyin). Clients must produce phones the same way. Unsupported English words fail explicitly. Tone sandhi is not modeled beyond what the phrase dictionary records. Validate numbers, dates, neutral tones and 一/不/third tones by listening; synthetic sample generation is not a human naturalness assessment.

Data licensing and speaker/source metadata travel with the source corpus; the recipe does not assume the `csmsc_fish_remote_full` audio is the original public CSMSC speaker solely from its transcripts.
