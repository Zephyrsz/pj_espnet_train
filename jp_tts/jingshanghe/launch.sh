#!/usr/bin/env bash
# Background only the requested train action; preparation remains explicit.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
train_root=${JP_TTS_ROOT:-/app/jp_tts_tr}
mkdir -p "$train_root/logs"
stamp=$(date +%Y%m%d-%H%M%S)
log="$train_root/logs/jingshanghe-launch-$stamp-$$.log"
nohup bash "$script_dir/run.sh" train "$@" >"$log" 2>&1 < /dev/null &
train_pid=$!
printf '%s\n' "$train_pid" > "$train_root/logs/jingshanghe-last-launch.pid"
echo "Supervisor PID: $train_pid"
echo "Log: $log"
echo "Use run.sh status with the same --name; a PID alone does not prove training started."
