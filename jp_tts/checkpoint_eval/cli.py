#!/usr/bin/env python3
"""Import/list immutable versions or serve them on explicit local IPv4 addresses."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import logging
import os
from pathlib import Path
import threading

from registry import Registry, import_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/app/jp_tts_tr/services/checkpoint_eval/data'))
    sub = parser.add_subparsers(dest='action', required=True)
    add = sub.add_parser('import')
    add.add_argument('--experiment', type=Path, required=True)
    add.add_argument('--model', type=Path, required=True)
    add.add_argument('--id', required=True)
    add.add_argument('--label')
    sub.add_parser('list')
    serve = sub.add_parser('serve')
    serve.add_argument('--port', type=int, default=18765)
    serve.add_argument('--threads', type=int, default=2)
    serve.add_argument('--listen-address', action='append',
                       help='Explicit local IPv4 address; repeat for multiple interfaces (default 127.0.0.1)')
    serve.add_argument('--public-origin', default=os.environ.get('CHECKPOINT_EVAL_PUBLIC_ORIGIN'),
                       help='Exact HTTPS origin allowed through Tailscale Funnel')
    args = parser.parse_args()
    registry = Registry(args.data_root)
    if args.action == 'list':
        print(json.dumps(registry.list(), ensure_ascii=False, indent=2))
    elif args.action == 'import':
        print(json.dumps(import_snapshot(registry, args.experiment, args.model, args.id, args.label), ensure_ascii=False, indent=2))
    else:
        from engine import Evaluator
        from server import create_server, normalize_listen_addresses
        addresses = normalize_listen_addresses(args.listen_address or ['127.0.0.1'])
        os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
        os.environ.setdefault('MKL_NUM_THREADS', str(args.threads))
        os.environ.setdefault('OPENBLAS_NUM_THREADS', str(args.threads))
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
        with (registry.root / '.server.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('A server already owns this service data directory')
            evaluator = Evaluator(registry, args.threads)
            with ExitStack() as stack:
                servers = []
                for address in addresses:
                    server = create_server((address, args.port), evaluator,
                                           public_origin=args.public_origin, lan_addresses=addresses)
                    stack.callback(server.server_close)
                    servers.append(server)
                (registry.root / 'server.pid').write_text(str(os.getpid()) + '\n')
                workers = []
                for server in servers[1:]:
                    worker = threading.Thread(target=server.serve_forever, daemon=True)
                    worker.start()
                    workers.append((server, worker))
                for server in servers:
                    print(f'Checkpoint listening service: http://{server.server_address[0]}:{server.server_port}', flush=True)
                try:
                    servers[0].serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    for server, worker in workers:
                        server.shutdown()
                        worker.join(2)


if __name__ == '__main__':
    main()
