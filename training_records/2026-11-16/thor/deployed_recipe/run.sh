#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
JP_TTS_ROOT=${JP_TTS_ROOT:-/app/jp_tts_tr}
export JP_TTS_ROOT
if [[ ! -x "$JP_TTS_ROOT/.venv/bin/python" ]]; then
    echo "Missing $JP_TTS_ROOT/.venv/bin/python; rebuild the documented Thor environment first." >&2
    exit 1
fi
export HF_HOME="$JP_TTS_ROOT/cache/huggingface"
export NLTK_DATA="$JP_TTS_ROOT/cache/nltk_data"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONUNBUFFERED=1
exec "$JP_TTS_ROOT/.venv/bin/python" "$script_dir/pipeline.py" "$@"
