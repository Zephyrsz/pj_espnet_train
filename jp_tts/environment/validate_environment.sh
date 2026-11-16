#!/usr/bin/env bash
set -euo pipefail
cd /app/jp_tts_tr
source ./activate.sh
trap 'rc=$?; echo "$rc" > logs/validation.exit; exit "$rc"' EXIT
python scripts/repair_vendor_wheel_tag.py
python -m pip check | tee artifacts/pip-check.txt
python scripts/verify_environment.py | tee artifacts/verification.json
python -m espnet2.bin.gan_tts_train --help > artifacts/gan_tts_train-help.txt
python scripts/vits_cuda_smoke.py | tee artifacts/vits-cuda-smoke.json
python -m pip freeze --all > artifacts/requirements.freeze.txt
python -m pip inspect > artifacts/pip-inspect.json
python -m torch.utils.collect_env > artifacts/torch-environment.txt
echo 'All environment validation checks passed.'
