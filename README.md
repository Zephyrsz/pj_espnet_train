# ESPnet Japanese and Chinese TTS training

Source-only training and audition workspace. Model weights, snapshots, audio,
transcripts, prepared datasets, virtual environments and generated reports are
intentionally excluded from Git. No model or dataset is required to clone this
repository; actual training requires separately provisioned data and a CUDA host.

## Current remote recipes

Verified read-only on **2026-11-16**. Both experiments reached **epoch 800 /
400,000 training batches**, with both generator and discriminator optimizers at
400,000 updates. Their frozen upper limit is epoch 1200 / 600,000 updates.
No training was started, stopped or modified during this archive operation.

| Server | Source recipe | Remote root / deployed release | Experiment / input data |
| --- | --- | --- | --- |
| Thor (aarch64) | [`jp_tts/jingshanghe`](jp_tts/jingshanghe/README.md) | `/app/jp_tts_tr`, `scripts/jingshanghe-64f93c48e3d057a8` | `jingshanghe_vits_prosody_v1`; `/app/pj_jp_voice/jingshanghe` |
| pj_gpuserver2 (x86_64, physical GPU 5) | [`cn_tts/cn0202`](cn_tts/cn0202/README.md) | `/app/tts_tr/tr/cn0202`, `releases/83aed40c9be3db76` | `cn0202_vits_phone_confirmed_v1`; `/app/tts_tr/data/cn0202` |

Thor uses 6,673 Japanese utterances (~10.04 hours). Chinese uses 10,295 accepted
utterances (~10.96 hours), from two sources confirmed to contain the same speaker;
three unsupported transcripts are excluded by preprocessing. Both are single
speaker VITS training from random initialization, using 22.05 kHz audio.

The complete deployed recipes, their comparison with local sources, effective
configurations, dependency inventories, token inventories and dataset **aggregate
summaries/hashes** are in [`training_records/2026-11-16`](training_records/2026-11-16/README.md).
Training `.py` and `.sh` files match each deployed release. Local PLAN/README
files include later documentation changes; their original deployed versions are
retained in these records. Per-utterance transcripts and manifests are excluded.

## Dependency and ownership boundaries

| Category | Included in Git | Provision separately |
| --- | --- | --- |
| Open-source dependencies | ESPnet commit pin, installation scripts, observed `pip freeze`, CUDA constraints, relevant upstream license/patch evidence | ESPnet checkout, Python packages, CUDA/driver, compiled monotonic alignment, Open JTalk/NLTK resources |
| Project recipes | Preprocessing, frontend, split validation, model/optimizer config, supervisor/resume logic, snapshot handling, deployment scripts, tests, plans | Server credentials and connection configuration |
| Training data | Aggregate counts/durations, hashes, seed, token inventory and format documentation | Original recordings/transcripts, generated 22.05 kHz audio, per-utterance lists, statistics |
| Training outputs | Small frozen/effective configs, experiment contract and verified completion report | Native full-state `checkpoint.pth`, model-only weights, recovery snapshots, listening audio, TensorBoard/logs |
| Audition tools | `tts_web/`, `jp_tts/checkpoint_eval/`, `checkpoint_tools/` source and requirements | Model bundles, audio history, local dictionary binaries and CPU environment |

ESPnet is pinned to `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`.
Both hosts use Python 3.12 and PyTorch/torchaudio 2.11.0+cu130, but **their wheels
are architecture specific**. See [`jp_tts/environment`](jp_tts/environment/README.md)
and [`cn_tts/cn0202/DEPENDENCIES.md`](cn_tts/cn0202/DEPENDENCIES.md).
Observed freeze files are inventories, not portable one-command lockfiles:
editable ESPnet entries refer to server-local paths. Install ESPnet at the pinned
commit and apply compatible constraints; do not copy an installed venv across hosts.

## Migration and training

1. Provision Linux, a compatible NVIDIA driver/CUDA runtime, Python and storage.
   Place the separately transferred source data at the intended input path.
2. Bootstrap the platform-specific environment. Thor uses
   `jp_tts/environment/bootstrap_thor.sh`, `activate.sh`, validation scripts and
   the ARM64 vendor wheel repair helper; follow its README for upload/layout.
   The Chinese recipe uses `cn_tts/cn0202/bootstrap.sh`.
3. Transfer the recipe source (or build its content-addressed release with
   `deploy.py`), then follow its README/PLAN: `check`, `prepare`, `stats`, pilot,
   validate checkpoint/optimizer counts, and only then launch the full stage.
   Chinese must explicitly use `--name cn0202_vits_phone_confirmed_v1` and
   `--speaker-confirmed` for this confirmed source combination. Its original
   unconfirmed default experiment name is not the deployed experiment.
4. For Chinese training, preserve `CUDA_VISIBLE_DEVICES=5`; the selected physical
   GPU appears as logical `cuda:0` inside the process. Japanese uses its own host
   environment. An initial stage uses `--until-epoch 800`; a deliberate extension
   can use `--until-epoch 1200` with the existing matching experiment state.
5. To **resume** an existing experiment, separately transfer its full
   `checkpoint.pth` (model, both optimizers, schedulers, reporter), matching
   configuration/contract/tokens, prepared data and statistics. Preserve expected
   paths or adapt the recipe explicitly; path/hash contracts reject silent changes.
   Model-only snapshots do not provide exact optimizer-state recovery. This Git
   repository alone supports reconstructing a fresh run, not resuming weights.

Dataset identity and hyperparameters are frozen after preparation. A different
corpus, source hash or model configuration requires a new experiment/data identity
and an explicit recipe review. Do not copy captured `config.yaml` over a new run:
its paths and `max_epoch` can describe the last training chunk. `train.yaml`,
experiment contracts and the supervisor's stage target define the full budget.

## Repository layout and exclusions

- `jp_tts/jingshanghe/`: current Japanese recipe; `jp_tts/jsut_basic5000/`: earlier pilot.
- `cn_tts/cn0202/`: current Chinese recipe; `cn_tts/docs/`: frontend/training references.
- `training_records/`: small exact records of the deployed configurations/dependencies.
- `tts_web/`, `checkpoint_tools/`: CPU audition, model import/export and version tools.
- `jp_tts/migration/`: earlier JSUT migration source, dependency and license evidence.

The root repository stores `cn_tts/` as ordinary source files, not a submodule.
An existing nested local `cn_tts/.git` is preserved on the original workstation
and is not uploaded. Its older history is not imported into the root repository.
Historical generated `reports/` are excluded; documentation may refer to those
local-only artifacts. Current reproducibility records are kept in `training_records/`.
`.gitignore` also excludes credentials, checkpoints, archives, binary resources,
caches, per-record manifests and audio. These files are left intact on disk.
