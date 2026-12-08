#!/usr/bin/env python3
"""Run the task in the foreground with the caller's process ID."""

import os
from pathlib import Path
import sys


def main():
    binary = Path(__file__).resolve().with_name("tts-runner")
    try:
        os.execv(binary, [str(binary), *sys.argv[1:]])
    except OSError as error:
        raise SystemExit(f"Cannot start {binary}: {error}") from error


if __name__ == "__main__":
    main()
