"""Run and manage the local CPU Japanese TTS listening app."""
import argparse
import json
import logging
from pathlib import Path

from registry import Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    commands = parser.add_subparsers(dest="action", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=18765)
    serve.add_argument("--threads", type=int, default=2)
    serve.add_argument("--source", type=Path, help="Mount a training/snapshot directory")
    serve.add_argument("--experiment-id")
    serve.add_argument("--label")
    serve.add_argument("--config", type=Path)
    serve.add_argument("--tokens", type=Path)
    commands.add_parser("list")
    commands.add_parser("experiments")
    mount = commands.add_parser("mount")
    mount.add_argument("--path", type=Path, required=True)
    mount.add_argument("--id")
    mount.add_argument("--label")
    mount.add_argument("--config", type=Path)
    mount.add_argument("--tokens", type=Path)
    add = commands.add_parser("import")
    add.add_argument("--package", type=Path, required=True)
    add.add_argument("--id", required=True)
    add.add_argument("--label", required=True)
    args = parser.parse_args()
    registry = Registry(args.data_root)
    if args.action == "list":
        print(json.dumps(registry.list(), ensure_ascii=False, indent=2))
        return
    if args.action == "import":
        print(json.dumps(registry.import_package(args.package, args.id, args.label), ensure_ascii=False, indent=2))
        return
    from checkpoint_tools.catalog import Catalog
    catalog = Catalog(args.data_root)
    if args.action in ('mount', 'experiments'):
        result = (catalog.register(args.path,args.id,args.label,args.config,args.tokens)
                  if args.action == 'mount' else catalog.list())
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if args.host != "127.0.0.1" or not 1 <= args.port <= 65535 or not 1 <= args.threads <= 8:
        parser.error("Host must be 127.0.0.1, port 1–65535, and threads 1–8")
    from engine import Evaluator
    from server import create_server
    if args.source:
        catalog.register(args.source,args.experiment_id,args.label,args.config,args.tokens)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    httpd = create_server((args.host, args.port), Evaluator(registry, args.threads, catalog=catalog))
    print(f"Japanese TTS listening at http://127.0.0.1:{httpd.server_port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
