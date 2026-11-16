"""Compatibility entry: explicit transfer plan, host and destination are required.

New commands live in python -m checkpoint_tools. No experiment-specific defaults.
"""
import argparse
import json
from pathlib import Path

import _shared  # Make the sibling checkpoint_tools package importable.
from checkpoint_tools.registry import digest
from checkpoint_tools.transfer import download_plan

sha256 = digest


def verify_package(package, manifest):
    """Legacy helper retained for callers; verifies every declared file hash."""
    for name, expected in manifest['files'].items():
        if (Path(name).name != name or '\\' in name or
                digest(Path(package)/name) != expected):
            raise ValueError(f"Downloaded file failed SHA-256 check: {manifest['id']}/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--ssh-host', required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    result = download_plan(json.loads(args.plan.read_text()), args.destination, ssh_host=args.ssh_host)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
