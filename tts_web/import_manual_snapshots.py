"""Compatibility entry: freeze/import one explicitly selected local snapshot.

For zero-copy comparison use cli.py mount instead. No fixed versions or host.
"""
import argparse
import json
from pathlib import Path

import _shared
from checkpoint_tools.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parent/'data')
    parser.add_argument('--id')
    parser.add_argument('--label')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--tokens', type=Path)
    parser.add_argument('--espnet-commit')
    args = parser.parse_args()
    result = prepare(args.source, args.version, args.data_root, args.id, args.label,
                     args.config, args.tokens, args.espnet_commit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
