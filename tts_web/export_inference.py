"""Legacy 573k export entrypoint; use checkpoint_tools compact for arbitrary runs."""
import argparse
import json
from pathlib import Path
import _shared
from checkpoint_tools.compact import export
from checkpoint_tools.registry import Registry
ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--source', default='jsut-573k')
    parser.add_argument('--id', default='jsut-573k-infer-fp32')
    parser.add_argument('--label', default='573k · 精简推理 FP32')
    args = parser.parse_args()
    print(json.dumps(export(Registry(args.data_root), args.source, args.id, args.label),
                     ensure_ascii=False, indent=2))
