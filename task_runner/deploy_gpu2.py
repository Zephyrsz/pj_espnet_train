"""Build an x86_64 runner locally and install its embedded wheel on pj_gpuserver2."""

import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parent
TARGET = "x86_64-unknown-linux-musl"
GPU = "GPU-301ba0b7-1618-15dd-b663-d8c439a84f12"


def deploy(run, copy_to_remote, *, root, name, language, binary_name, preflight):
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=yes"
    with tempfile.TemporaryDirectory(prefix="tts-wheel-") as directory:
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
        staging = run(preflight + f"test -x .venv/bin/python\nmktemp -d {root}/.release.XXXXXXXX",
                      check=True, capture=True, timeout=20).stdout.strip()
        if not re.fullmatch(re.escape(root) + r"/\.release\.[A-Za-z0-9]{8}", staging):
            raise ValueError(f"Unexpected remote staging path {staging!r}")
        stage = shlex.quote(staging)
        candidate = f"{stage}/tts-runner"
        try:
            copy_to_remote(executable, f"{staging}/tts-runner", check=True, timeout=45)
            wheel_path = f"{stage}/{shlex.quote(wheel.name)}"
            run(
                preflight
                + f"""exec 9>.deploy.lock
flock -x 9
mkdir -p locks
exec 8>>locks/{name}.lock
flock -n 8
printf '%s  %s\\n' {digest} {candidate} | sha256sum -c -
chmod 700 {candidate}
{candidate} --print-task-wheel > {wheel_path}
.venv/bin/python -P -m pip install --no-index --no-deps --force-reinstall {wheel_path}
.venv/bin/python -P -m tts_task.{language} --help >/dev/null
{candidate} {language} plan --until-epoch 2
mv -fT -- {candidate} ./{binary_name}
printf '%s  %s\\n' {digest} ./{binary_name} | sha256sum -c -
""", check=True, timeout=40,
            )
        finally:
            run(preflight + f"rm -f -- {candidate} {stage}/{shlex.quote(wheel.name)}\nrmdir -- {stage}",
                timeout=15)
