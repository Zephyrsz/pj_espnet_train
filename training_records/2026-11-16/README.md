# Deployed training records — 2026-11-16

Read-only collection from the configured Thor and pj_gpuserver2 connectors. No
weights, audio, per-utterance manifests/transcripts or credentials are included.
`capture.json` records the server architecture, experiment/release path and SHA256
comparison of deployed recipe files with the local sources at capture time.

Each server directory includes:

- `deployed_recipe/`: exact small recipe source from the release used for training.
- `experiment/train.yaml`: frozen full training configuration (upper bound 1200).
- `experiment/config.yaml`: trainer's effective configuration for its last chunk.
- `experiment/experiment.json`: frozen dataset/environment/model contract.
- `experiment/environment.json`: observed runtime and CUDA details.
- `experiment/checkpoint-report.json`: epoch 800, 400,000 batches and both optimizers.
- `dataset_summary/`: token inventory and aggregate dataset counts, durations and
  content hashes. Referenced dataset files are not part of this repository.
- `dependencies/`: freshly observed `pip freeze --all`, `pip check` result and
  ESPnet commit, plus available original bootstrap constraints/inventories.
- `status.json`: both supervisors finished their requested stage successfully.
- `environment_scripts/` on Thor: deployed platform bootstrap/activation/repair.

Both hosts report `No broken requirements found.`. Training source files match
the corresponding local recipe; local `PLAN.md` and `README.md` have evolved.
The deployed copies are retained to make that difference explicit.

Missing optional files listed in `capture.json` are alternative platform paths:
Thor's older bootstrap inventories live under `artifacts/` rather than `reports/`;
the Chinese host has its bootstrap in the recipe, not Thor's `scripts/` directory.
Fresh freeze/check/ESPnet commit were captured directly for both hosts.

These records are historical evidence, not mutable runtime state. Native PyTorch
checkpoint files remain exclusively outside Git. See the root README and each
recipe's PLAN/README for bootstrap, fresh training, and full-state recovery.
