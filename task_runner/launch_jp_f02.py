#!/usr/bin/env python3
"""Deploy or operate jp-f02 on the x86_64 GPU server from the development machine."""

import argparse
from pathlib import Path
import shlex
import sys

from deploy_gpu2 import GPU, deploy

ROOT = "/app/tts_task"
NAME = "jp_f02_vits_prosody_v1"
PREFLIGHT = """set -eu
test "$(hostname -s)" = iZgw8b60d5mvp4chauyi20Z
test "$(uname -sm)" = 'Linux x86_64'
cd /app/tts_task
test -r /app/tts_tr/data/jp-f02/transcript_utf8.txt
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "start", "status"))
    parser.add_argument("--until-epoch", type=int, default=1200)
    parser.add_argument("--connector", type=Path, default=Path.home() / "pj/pj_agent/pj_gpusever2")
    args = parser.parse_args()
    if not 1 <= args.until_epoch <= 1200:
        parser.error("--until-epoch must be in 1..1200")
    sys.path.insert(0, str(args.connector.expanduser().resolve()))
    from remote import copy_to_remote, run

    if args.action == "deploy":
        deploy(run, copy_to_remote, root=ROOT, name=NAME, language="jp",
               binary_name="tts-runner", preflight=PREFLIGHT)
        return 0
    runner = f"{ROOT}/tts-runner"
    status = f"{runner} jp status --name {NAME}"
    script = PREFLIGHT
    if args.action == "start":
        log = f"logs/{NAME}.launcher.log"
        launch = shlex.join([runner, "jp", "launch", "--until-epoch", str(args.until_epoch)])
        command = f"umask 077; exec {launch} >> {log} 2>&1"
        script += (
            f'test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = {GPU}\n'
            "mkdir -p logs\n"
            + shlex.join(["tmux", "new-session", "-d", "-s", NAME, command]) + "\n"
        )
    return run(script + status, timeout=22).returncode


if __name__ == "__main__":
    raise SystemExit(main())
