#!/usr/bin/env bash
# Isolated x86_64 CUDA environment. Does not modify existing service venvs.
set -euo pipefail
ROOT=${CN_TTS_ROOT:-/app/tts_tr/tr/cn0202}
COMMIT=b5b372ab9e065caf8b4f5ee14436b59ca3f28766
mkdir -p "$ROOT"/{logs,reports,cache}
cd "$ROOT"
trap 'rc=$?; echo "$rc" > logs/bootstrap.exit' EXIT
test "$(uname -m)" = x86_64
if [[ ! -d espnet/.git ]]; then
    git init espnet
    git -C espnet remote add origin https://github.com/espnet/espnet.git
    git -C espnet fetch --depth 1 origin "$COMMIT"
    git -C espnet checkout --detach FETCH_HEAD
fi
test "$(git -C espnet rev-parse HEAD)" = "$COMMIT"
if [[ ! -d .venv ]]; then python3 -m venv .venv; fi
source .venv/bin/activate
export PIP_CACHE_DIR="$ROOT/cache/pip"
export HF_HOME="$ROOT/cache/huggingface" NLTK_DATA="$ROOT/cache/nltk_data"
export OMP_NUM_THREADS=2 MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
python -m pip install --upgrade 'pip==25.2' 'setuptools>=77.0.3,<82' wheel Cython
python -m pip install 'torch==2.11.0+cu130' 'torchaudio==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130
printf 'torch==2.11.0+cu130\ntorchaudio==2.11.0+cu130\n' > reports/constraints.txt
python -m pip install -c reports/constraints.txt -e './espnet[train,tts]' 'cn2an==0.5.23' psutil
python -m nltk.downloader -d "$NLTK_DATA" averaged_perceptron_tagger_eng cmudict
(cd espnet/espnet2/gan_tts/vits/monotonic_align && python setup.py build_ext --inplace)
python -m pip check > reports/pip-check.txt
python -m pip freeze --all > reports/requirements.freeze.txt
git -C espnet rev-parse HEAD > reports/espnet.commit
printf 'Environment installation complete\n'
