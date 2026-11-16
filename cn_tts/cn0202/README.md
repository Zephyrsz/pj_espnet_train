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

`audit` hashes all source WAVs, text and merge provenance. `prepare` verifies that source fingerprint and writes normalized text, converted WAVs, checksums, split manifests and Chinese tokens. Malformed pairs fail; reviewed exclusions are explicit and capped at1%. Dataset files are reused only after checksum verification. Exp configuration, source code, dataset identity and runtime versions are frozen together. Changing data/frontend/batching requires a new experiment name (and a new data directory for data changes).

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

## Inference contract

```python
from frontend import normalize_text  # bundled in every snapshot
from espnet2.bin.tts_inference import Text2Speech
synth = Text2Speech(train_config='config.yaml', model_file='model.pth', device='cpu')
result = synth(normalize_text('今天是2026年11月15日。'))
```

Install the observed runtime requirements (at least `cn2an==0.5.23` and pinned ESPnet pypinyin). Training text is normalized before ESPnet; clients must apply the same normalizer. Unsupported English words fail explicitly. Pypinyin preserves lexical tones but has polyphone/sandhi limitations. Validate numbers, dates, neutral tones and 一/不/third tones by listening; synthetic sample generation is not a human naturalness assessment.

Data licensing and speaker/source metadata travel with the source corpus; the recipe does not assume the `csmsc_fish_remote_full` audio is the original public CSMSC speaker solely from its transcripts.
