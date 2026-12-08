#!/usr/bin/env python3
"""Start or check the Liufei job on Thor from the development machine."""

import argparse
from pathlib import Path
import shlex
import sys


ROOT = "/app/jp_tts_tr/task_runner"
TASK = "liufei_vits_phone_v2"
DATA = "liufei_v2"
SOURCE = "/app/jp_tts_tr/ds/liufei"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status"))
    parser.add_argument("--until-epoch", type=int, default=1200)
    parser.add_argument("--source-sha256", help="Require a previously audited corpus digest")
    parser.add_argument("--connector", type=Path, default=Path.home() / "pj/pj_agent/thor_server")
    args = parser.parse_args()
    if not 1 <= args.until_epoch <= 1200:
        parser.error("--until-epoch must be in 1..1200")
    sys.path.insert(0, str(args.connector.expanduser().resolve()))
    from remote import run

    runner = f"{ROOT}/tts-runner"
    command = [runner, "zh", "status", "--name", TASK]
    script = 'set -eu\ntest "$(hostname -s)" = thor\n'
    if args.action == "start":
        launch = [runner, "zh", "launch", "--source", SOURCE, "--expected-count", "13958",
                  "--name", TASK, "--data-name", DATA, "--speaker-confirmed",
                  "--until-epoch", str(args.until_epoch)]
        if args.source_sha256:
            launch.extend(["--source-sha256", args.source_sha256])
        plan = [runner, "zh", "plan", "--until-epoch", str(args.until_epoch)]
        script += f"{shlex.join(plan)} > /dev/null\ntest -r {SOURCE}/transcript_utf8.txt\n"
        log = f"{ROOT}/logs/{TASK}.launcher.log"
        session_command = f"umask 077; exec {shlex.join(launch)} >> {shlex.quote(log)} 2>&1"
        script += shlex.join(["tmux", "new-session", "-d", "-s", TASK, session_command]) + "\n"
        script += f"printf '%s\\n' {shlex.quote(log)}\n"
    script += shlex.join(command)
    return run(script, timeout=25).returncode


if __name__ == "__main__":
    raise SystemExit(main())
