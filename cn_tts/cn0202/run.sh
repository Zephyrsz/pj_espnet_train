#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CN_TTS_ROOT=${CN_TTS_ROOT:-/app/tts_tr/tr/cn0202}
export CN_TTS_ROOT
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
if [[ ! -x "$CN_TTS_ROOT/.venv/bin/python" ]]; then
    echo "Missing $CN_TTS_ROOT/.venv/bin/python; run bootstrap.sh first." >&2
    exit 1
fi
export HF_HOME="$CN_TTS_ROOT/cache/huggingface"
# bootstrap.sh cached the frontend tokenizer; never wait on the network during a run.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export NLTK_DATA="$CN_TTS_ROOT/cache/nltk_data"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONUNBUFFERED=1
exec "$CN_TTS_ROOT/.venv/bin/python" "$script_dir/pipeline.py" "$@"
