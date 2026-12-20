#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RUNTIME_DIR="$ROOT/.runtime"
PID_FILE="$RUNTIME_DIR/server.pid"
LOG_FILE="$RUNTIME_DIR/server.log"
PYTHON_BIN=${TTS_WEB_PYTHON:-$ROOT/tts_web/.venv/bin/python}
HOST=${TTS_WEB_HOST:-127.0.0.1}
PORT=${TTS_WEB_PORT:-18765}
THREADS=${TTS_WEB_THREADS:-2}

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN=$(command -v python3 || true)
fi

if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo "找不到 Python。请安装 python3，或设置 TTS_WEB_PYTHON。" >&2
    exit 1
fi

mkdir -p "$RUNTIME_DIR"

pid_is_service() {
    pid=$1
    case "$(ps -p "$pid" -o command= 2>/dev/null || true)" in
        *tts_web/cli.py*serve*) return 0 ;;
        *) return 1 ;;
    esac
}

read_pid() {
    if [ -s "$PID_FILE" ]; then
        pid=$(sed -n '1p' "$PID_FILE")
        case "$pid" in
            ''|*[!0-9]*) return 1 ;;
            *) printf '%s\n' "$pid"; return 0 ;;
        esac
    fi
    return 1
}

running_pid() {
    pid=$(read_pid 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && pid_is_service "$pid"; then
        printf '%s\n' "$pid"
        return 0
    fi
    return 1
}

start_service() {
    if pid=$(running_pid); then
        echo "Snapshot Web UI 已在运行 (PID $pid): http://$HOST:$PORT/"
        return 0
    fi

    rm -f "$PID_FILE"
    pid=$("$PYTHON_BIN" - "$ROOT" "$LOG_FILE" "$HOST" "$PORT" "$THREADS" <<'PY'
import subprocess
import sys

root, log_path, host, port, threads = sys.argv[1:]
with open(log_path, "ab") as log:
    process = subprocess.Popen(
        [sys.executable, "tts_web/cli.py", "--data-root", "tts_web/data",
         "serve", "--host", host, "--port", port, "--threads", threads],
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print(process.pid)
PY
    )
    printf '%s\n' "$pid" >"$PID_FILE"

    sleep 1
    if ! kill -0 "$pid" 2>/dev/null || ! pid_is_service "$pid"; then
        echo "Snapshot Web UI 启动失败，请查看 $LOG_FILE" >&2
        rm -f "$PID_FILE"
        exit 1
    fi
    echo "Snapshot Web UI 已启动 (PID $pid): http://$HOST:$PORT/"
}

stop_service() {
    pid=$(running_pid 2>/dev/null || true)
    if [ -z "$pid" ]; then
        rm -f "$PID_FILE"
        echo "Snapshot Web UI 当前未运行。"
        return 0
    fi

    kill "$pid"
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 20 ]; do
        sleep 0.25
        i=$((i + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "Snapshot Web UI 停止超时 (PID $pid)。" >&2
        exit 1
    fi
    rm -f "$PID_FILE"
    echo "Snapshot Web UI 已停止。"
}

status_service() {
    if pid=$(running_pid); then
        echo "Snapshot Web UI 正在运行 (PID $pid): http://$HOST:$PORT/"
        return 0
    fi
    echo "Snapshot Web UI 未运行。"
    return 1
}

usage() {
    echo "用法: $0 {start|stop|restart|status}"
}

case "${1:-}" in
    start) start_service ;;
    stop) stop_service ;;
    restart) stop_service; start_service ;;
    status) status_service ;;
    *) usage >&2; exit 2 ;;
esac
