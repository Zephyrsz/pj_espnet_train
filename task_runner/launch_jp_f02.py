#!/usr/bin/env python3
"""Deploy or operate jp-f02 on the x86_64 GPU server from the development machine."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parent
ROOT = "/app/tts_task"
NAME = "jp_f02_vits_prosody_v1"
TARGET = "x86_64-unknown-linux-musl"
GPU = "GPU-301ba0b7-1618-15dd-b663-d8c439a84f12"
PREFLIGHT = """set -eu
test "$(hostname -s)" = iZgw8b60d5mvp4chauyi20Z
test "$(uname -sm)" = 'Linux x86_64'
cd /app/tts_task
test -r /app/tts_tr/data/jp-f02/transcript_utf8.txt
"""


def deploy(run, copy_to_remote):
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=yes"
    with tempfile.TemporaryDirectory(prefix="jp-f02-wheel-") as directory:
        subprocess.run(["uv", "build", "--wheel", "--out-dir", directory], cwd=PROJECT, check=True)
        wheel, = Path(directory).glob("tts_task-*.whl")
        env["TTS_TASK_WHEEL"] = str(wheel)
        subprocess.run(
            ["cargo", "build", "--offline", "--locked", "--release", "--target", TARGET,
             "--target-dir", str(PROJECT / "target")],
            cwd=PROJECT, env=env, check=True,
        )
        executable = PROJECT / "target" / TARGET / "release/tts-runner"
        binary = executable.read_bytes()
        if not binary.startswith(b"\x7fELF\x02\x01") or int.from_bytes(binary[18:20], "little") != 62:
            raise ValueError("Expected a Linux x86_64 ELF")
        digest = hashlib.sha256(binary).hexdigest()
        staging = run(PREFLIGHT + "test -x .venv/bin/python\nmktemp -d /app/tts_task/.release.XXXXXXXX",
                      check=True, capture=True, timeout=20).stdout.strip()
        if not re.fullmatch(r"/app/tts_task/\.release\.[A-Za-z0-9]{8}", staging):
            raise ValueError(f"Unexpected remote staging path {staging!r}")
        stage = shlex.quote(staging)
        candidate = f"{stage}/tts-runner"
        try:
            copy_to_remote(executable, f"{staging}/tts-runner", check=True, timeout=45)
            wheel_path = f"{stage}/{shlex.quote(wheel.name)}"
            run(
                PREFLIGHT
                + f"""exec 9>.deploy.lock
flock -x 9
mkdir -p locks
exec 8>>locks/{NAME}.lock
flock -n 8
printf '%s  %s\\n' {digest} {candidate} | sha256sum -c -
chmod 700 {candidate}
{candidate} --print-task-wheel > {wheel_path}
.venv/bin/python -P -m pip install --no-index --no-deps --force-reinstall {wheel_path}
.venv/bin/python -P -m tts_task.jp --help >/dev/null
{candidate} jp plan --until-epoch 2
mv -fT -- {candidate} ./tts-runner
printf '%s  %s\\n' {digest} ./tts-runner | sha256sum -c -
""", check=True, timeout=40,
            )
        finally:
            run(PREFLIGHT + f"rm -f -- {candidate} {stage}/{shlex.quote(wheel.name)}\nrmdir -- {stage}",
                timeout=15)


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
        deploy(run, copy_to_remote)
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
