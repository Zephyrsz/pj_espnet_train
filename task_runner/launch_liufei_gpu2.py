#!/usr/bin/env python3
"""Deploy and operate the checked Liufei corpus on GPU 5 of pj_gpuserver2."""

import argparse
from pathlib import Path
import shlex
import sys

from deploy_gpu2 import GPU, deploy

ROOT = "/app/tts_task/zh"
BINARY = "tts-runner-zh"
NAME = "liufei_asr_checked_0_vits_g2pw_v1"
DATA = "liufei_asr_checked_0_g2pw_v1"
SOURCE = "/app/tts_tr/data/liufei_asr_checked_0"
SOURCE_HASH = "07444040c6d364164a7c70f342b34eed2a6323f7040abbd8f376d5ecaf707ca3"
PREFLIGHT = f"""set -eu
test "$(hostname -s)" = iZgw8b60d5mvp4chauyi20Z
test "$(uname -sm)" = 'Linux x86_64'
cd {ROOT}
test "$(pwd -P)" = {ROOT}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "check", "start", "status"))
    parser.add_argument("--until-epoch", type=int, default=1200)
    parser.add_argument("--connector", type=Path, default=Path.home() / "pj/pj_agent/pj_gpusever2")
    args = parser.parse_args()
    if not 1 <= args.until_epoch <= 1200:
        parser.error("--until-epoch must be in 1..1200")
    sys.path.insert(0, str(args.connector.expanduser().resolve()))
    from remote import copy_to_remote, run

    if args.action == "deploy":
        deploy(run, copy_to_remote, root=ROOT, name=NAME, language="zh",
               binary_name=BINARY, preflight=PREFLIGHT)
        return 0

    runner = f"{ROOT}/{BINARY}"
    script = PREFLIGHT
    if args.action in ("check", "start"):
        script += f'test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = {GPU}\n'
        script += f"test -r {SOURCE}/transcript_utf8.txt\n"
    if args.action == "check":
        return run(script + f"{runner} zh check --name {NAME}", timeout=100).returncode

    log = f"{ROOT}/logs/{NAME}.launcher.log"
    if args.action == "start":
        launch = shlex.join([
            runner, "zh", "launch", "--source", SOURCE, "--source-sha256", SOURCE_HASH,
            "--expected-count", "8411", "--name", NAME, "--data-name", DATA,
            "--speaker-confirmed", "--batch-bins", "1200000",
            "--until-epoch", str(args.until_epoch),
        ])
        command = f"umask 077; exec {launch} >> {log} 2>&1"
        script += "mkdir -p logs\n"
        script += shlex.join(["tmux", "new-session", "-d", "-s", NAME, "-c", ROOT, command]) + "\n"
        script += f"echo 'Submitted {NAME} to tmux. Log: {log}'\n"
        return run(script, timeout=30).returncode

    script += f"""if tmux has-session -t '={NAME}' 2>/dev/null; then
    echo 'Active tmux session: {NAME}'
fi
{runner} zh status --name {NAME}
"""
    script += f"if test -f {log}; then tail -n 4 {log}; fi\n"
    script += f"""latest=$(ls -t exp/{NAME}/logs/*.log 2>/dev/null | head -n 1)
if test -n "$latest"; then tail -n 2 "$latest"; fi
"""
    return run(script, timeout=30).returncode


if __name__ == "__main__":
    raise SystemExit(main())
