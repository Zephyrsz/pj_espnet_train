#!/usr/bin/env python3
"""Build locally and publish the single Linux aarch64 executable to Thor."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from time import sleep


TARGET = "aarch64-unknown-linux-musl"
DESTINATION = "/app/jp_tts_tr/task_runner"
PROJECT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--connector", type=Path, default=Path.home() / "pj/pj_agent/thor_server",
    )
    parser.add_argument(
        "--setup-wheel", action="store_true",
        help="Build the task wheel locally, embed it in the executable, and install it on Thor",
    )
    args = parser.parse_args()
    connector = args.connector.expanduser().resolve()
    if not (connector / "remote.py").is_file():
        parser.error(f"Missing Thor connector: {connector / 'remote.py'}")
    sys.path.insert(0, str(connector))
    from remote import copy_to_remote, run

    env = dict(os.environ)
    env.pop("TTS_TASK_WHEEL", None)
    env["RUSTFLAGS"] = "-C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=yes"
    target_dir = PROJECT / "target"
    wheel_name = None
    with tempfile.TemporaryDirectory(prefix="tts-task-wheel-") as wheel_dir:
        if args.setup_wheel:
            subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", wheel_dir], cwd=PROJECT, check=True,
            )
            wheel, = Path(wheel_dir).glob("tts_task-*-py3-none-any.whl")
            wheel_name = wheel.name
            env["TTS_TASK_WHEEL"] = str(wheel)
        subprocess.run(
            ["cargo", "build", "--offline", "--locked", "--release", "--target", TARGET,
             "--target-dir", str(target_dir)],
            cwd=PROJECT, env=env, check=True,
        )
    executable = target_dir / TARGET / "release/tts-runner"
    binary = executable.read_bytes()
    if not binary.startswith(b"\x7fELF\x02\x01") or int.from_bytes(binary[18:20], "little") != 183:
        raise SystemExit("Cargo output is not a Linux aarch64 ELF")
    digest = hashlib.sha256(binary).hexdigest()

    result = run(
        f'test "$(hostname -s)" = thor && test "$(uname -sm)" = "Linux aarch64"'
        f' && test -x {DESTINATION}/runtime/bin/python3.12'
        f' && mktemp {DESTINATION}/.tts-runner.XXXXXXXX',
        check=True, capture=True, timeout=20,
    )
    staged = result.stdout.strip()
    if not re.fullmatch(re.escape(DESTINATION) + r"/\.tts-runner\.[A-Za-z0-9]{8}", staged):
        raise SystemExit(f"Unexpected staging path: {staged!r}")
    quoted = shlex.quote(staged)
    try:
        for attempt in range(3):
            try:
                upload = copy_to_remote(executable, staged, capture=True, timeout=40)
                if upload.returncode:
                    raise RuntimeError(
                        f"Thor upload failed ({upload.returncode}): {upload.stderr or upload.stdout}"
                    )
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                sleep(2)
        setup = ""
        if wheel_name:
            runtime = f"{DESTINATION}/runtime"
            site = f"{runtime}/lib/python3.12/dist-packages"
            setup = (
                'wheel_dir=$(mktemp -d)\n'
                'trap \'rm -rf -- "$wheel_dir"\' EXIT\n'
                f'wheel="$wheel_dir"/{shlex.quote(wheel_name)}\n'
                f'{quoted} --print-task-wheel > "$wheel"\n'
                f'env -i PATH=/usr/bin:/bin PYTHONHOME={runtime} LD_LIBRARY_PATH={runtime}/lib '
                f'PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 '
                f'{runtime}/bin/python3.12 -P -m pip install --no-index --no-deps '
                f'--upgrade --target {site} "$wheel"\n'
            )
        installed = run(
            f"set -eu\n"
            f"exec 9>{DESTINATION}/.deploy.lock\n"
            f"flock -x 9\n"
            f"printf '%s  %s\\n' {digest} {quoted} | sha256sum -c -\n"
            f"chmod 700 {quoted}\n"
            f"cd /tmp\n"
            f"env -i PATH=/usr/bin:/bin {quoted} --version\n"
            f"{setup}"
            f"env -i PATH=/usr/bin:/bin {quoted} status\n"
            f"env -i PATH=/usr/bin:/bin {quoted} zh --help > /dev/null\n"
            f"mv -fT -- {quoted} {DESTINATION}/tts-runner\n"
            f"printf '%s  %s\\n' {digest} {DESTINATION}/tts-runner | sha256sum -c -",
            capture=True, timeout=30,
        )
        if installed.returncode:
            raise RuntimeError(f"Thor verification failed: {installed.stderr or installed.stdout}")
        print(installed.stdout, end="")
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt):
        run(f"if test -f {quoted}; then unlink {quoted}; fi", timeout=10)
        raise
    print(f"Deployed {executable.name} to {DESTINATION}/tts-runner ({digest})")


if __name__ == "__main__":
    main()
