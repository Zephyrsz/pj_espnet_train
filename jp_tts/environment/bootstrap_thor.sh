#!/usr/bin/env bash
# Run on Thor as ubuntu. Never install Python packages into the system Python.
set -euo pipefail
ROOT=/app/jp_tts_tr
ESPnet_COMMIT=b5b372ab9e065caf8b4f5ee14436b59ca3f28766
mkdir -p "$ROOT"/{scripts,logs,artifacts,data,models,cache,exp}
cd "$ROOT"
trap 'rc=$?; echo "$rc" > logs/bootstrap.exit; exit "$rc"' EXIT
date -Is
uname -a
test "$(uname -m)" = aarch64
if [[ ! -d espnet/.git ]]; then
    git clone --depth 1 https://github.com/espnet/espnet.git espnet
fi
if [[ "$(git -C espnet rev-parse HEAD)" != "$ESPnet_COMMIT" ]]; then
    git -C espnet fetch --depth 1 origin "$ESPnet_COMMIT"
    git -C espnet checkout --detach "$ESPnet_COMMIT"
fi
git -C espnet rev-parse HEAD > artifacts/espnet.commit
if [[ ! -d .venv ]]; then python3 -m venv .venv; fi
source .venv/bin/activate
export PIP_CACHE_DIR="$ROOT/cache/pip"
export HF_HOME="$ROOT/cache/huggingface"
export NLTK_DATA="$ROOT/cache/nltk_data"
export OMP_NUM_THREADS=2
export MAX_JOBS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
python -m pip install --upgrade 'pip==25.2' 'setuptools>=77.0.3,<82' wheel Cython
python -m pip install 'torch==2.11.0+cu130' 'torchaudio==2.11.0+cu130' \
    --index-url https://download.pytorch.org/whl/cu130
# Constraints prevent extras from replacing the verified CUDA build.
printf 'torch==2.11.0+cu130\ntorchaudio==2.11.0+cu130\n' > artifacts/constraints.txt
python -m pip install -c artifacts/constraints.txt -e './espnet[train,tts]' pyopenjtalk psutil
# The English tokenizer is imported by ESPnet even for Japanese-only runs.
# Seed its resources in this project's cache to avoid startup network requests.
mkdir -p "$NLTK_DATA"
chmod go-w "$ROOT" "$ROOT/cache" "$NLTK_DATA"
python -m nltk.downloader -d "$NLTK_DATA" averaged_perceptron_tagger_eng cmudict
(
    cd espnet/espnet2/gan_tts/vits/monotonic_align
    python setup.py build_ext --inplace
)
# Integrate the isolated environment with standard ESPnet egs2 path.sh.
cat > espnet/tools/activate_python.sh <<'SH'
source /app/jp_tts_tr/.venv/bin/activate
export HF_HOME=/app/jp_tts_tr/cache/huggingface
export NLTK_DATA=/app/jp_tts_tr/cache/nltk_data
SH
cp scripts/activate.sh ./activate.sh
bash scripts/validate_environment.sh
date -Is
echo 'Environment bootstrap and verification complete.'
