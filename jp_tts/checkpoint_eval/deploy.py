#!/usr/bin/env python3
"""Deploy the isolated Thor service or open a loopback SSH tunnel using remote.py."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

SOURCE = Path(__file__).resolve().parent


def process_is_live(stat_text):
    return bool(stat_text and stat_text.rsplit(')', 1)[-1].strip().split()[0] not in ('Z', 'X'))


def lan_listen_addresses(interfaces):
    from server import normalize_listen_addresses
    addresses = ['127.0.0.1']
    for interface in interfaces:
        if 'UP' not in interface.get('flags', []):
            continue
        for info in interface.get('addr_info', []):
            if info.get('family') != 'inet':
                continue
            try:
                address = normalize_listen_addresses([info['local']])[0]
            except ValueError:
                continue
            if address not in addresses:
                addresses.append(address)
    return addresses


@contextmanager
def connector(project):
    """Use the existing connector/config, including its optional askpass entry."""
    project = project.resolve(strict=True)
    spec = importlib.util.spec_from_file_location('thor_remote', project / 'remote.py')
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    with tempfile.TemporaryDirectory(prefix='checkpoint-eval-auth-') as temp:
        helper = Path(temp) / 'askpass'
        helper.write_text('#!/usr/bin/env python3\nfrom pathlib import Path\nimport sys\n'
                          'if len(sys.argv)>1 and "password" in sys.argv[1].lower():\n'
                          f' for line in Path({str(project / "connect.cfg")!r}).read_text().splitlines():\n'
                          '  if line.strip().lower().startswith("password:"):\n'
                          '   print(line.split(":",1)[1].strip()); break\n')
        helper.chmod(0o700)
        values = {'SSH_ASKPASS': str(helper), 'SSH_ASKPASS_REQUIRE': 'force', 'DISPLAY': os.environ.get('DISPLAY', ':0')}
        old = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield remote
        finally:
            for key, value in old.items():
                if value is None: os.environ.pop(key, None)
                else: os.environ[key] = value


def bundle(output):
    files = sorted(p for p in SOURCE.rglob('*') if p.is_file()
                   and not any(part in ('.runtime', '__pycache__', '.pytest_cache', 'reports', '.impeccable')
                               for part in p.relative_to(SOURCE).parts))
    manifest = {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    revision = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    archive = output / f'checkpoint-eval-{revision}.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in files: tar.add(path, arcname=str(path.relative_to(SOURCE)), recursive=False)
    return archive, revision


def remote_python(remote, source, timeout=180):
    command = "/app/jp_tts_tr/.venv/bin/python - <<'CHECKPOINT_EVAL_REMOTE'\n" + source + '\nCHECKPOINT_EVAL_REMOTE'
    result = remote.run(command, capture=True, timeout=timeout)
    print(result.stdout, end='')
    if result.stderr: print(result.stderr, file=sys.stderr, end='')
    if result.returncode:
        raise RuntimeError(f'Remote service operation failed with exit {result.returncode}; see diagnostics above')


def deploy(remote, args):
    root = args.remote_root.rstrip('/')
    if not root.startswith('/app/jp_tts_tr/services/') or '..' in Path(root).parts:
        raise ValueError('Keep service deployment below /app/jp_tts_tr/services/')
    with tempfile.TemporaryDirectory(prefix='checkpoint-eval-bundle-') as temp:
        archive, revision = bundle(Path(temp))
        releases, release = root + '/releases', root + '/releases/' + revision
        remote.run('mkdir -p ' + shlex.quote(releases), check=True, timeout=30)
        upload = releases + '/' + archive.name
        remote.copy_to_remote(archive, upload, check=True, timeout=120)
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        remote.run('set -eu\n' +
                   f'test "$(sha256sum {shlex.quote(upload)} | cut -d " " -f 1)" = {shlex.quote(sha)}\n' +
                   f'mkdir -p {shlex.quote(release)}\n' +
                   f'tar -xzf {shlex.quote(upload)} -C {shlex.quote(release)}', check=True, timeout=30)
        settings = {'root': root, 'release': release, 'revision': revision, 'port': args.port,
                    'threads': args.threads, 'import_defaults': args.import_defaults, 'restart': args.restart,
                    'public_origin': args.public_origin, 'lan': args.lan}
        remote_python(remote, 'settings = ' + repr(settings) + '''
import json, os, signal, subprocess, sys, time, urllib.request, socket
from pathlib import Path
root=Path(settings['root']); release=Path(settings['release']); data=root/'data'
sys.path.insert(0,str(release))
from deploy import process_is_live, lan_listen_addresses
from registry import Registry, import_snapshot
from server import normalize_public_origin, normalize_listen_addresses
listen_file=root/'listen-addresses.json'
saved_addresses=json.loads(listen_file.read_text()) if listen_file.exists() else ['127.0.0.1']
addresses=(lan_listen_addresses(json.loads(subprocess.check_output(['ip','-j','-4','address','show'],text=True)))
           if settings['lan'] else normalize_listen_addresses(saved_addresses))
if addresses != saved_addresses and not settings['restart']:
    raise RuntimeError('Changing listen addresses requires --restart')
origin_file=root/'public-origin.txt'
saved_origin=origin_file.read_text().strip() if origin_file.exists() else None
public_origin=normalize_public_origin(settings['public_origin'] if settings['public_origin'] is not None else saved_origin)
if public_origin != saved_origin and not settings['restart']:
    raise RuntimeError('Changing the public origin requires --restart')
registry=Registry(data)
if settings['import_defaults']:
    exp=Path('/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1')
    targets=[(exp/'milestones/100epoch.pth','jsut-100k','100k · 早期基准'),
             (exp/'milestones/200epoch.pth','jsut-200k','200k · 里程碑')]
    latest=(exp/'latest.pth').resolve(strict=True)
    epoch=int(latest.name.split('epoch')[0])
    targets.append((latest,f'jsut-{epoch}k',f'{epoch}k · 本次固定快照'))
    for model,version,label in targets:
        if (registry.path(version)/'manifest.json').exists():
            registry.verify(version)
            print('Verified existing version:',version,flush=True)
        else:
            meta=import_snapshot(registry,exp,model,version,label)
            print('Imported version:',meta['id'],meta['steps'],meta['files']['model.pth'],flush=True)
url=f"http://127.0.0.1:{settings['port']}/api/health"
try:
    with urllib.request.urlopen(url,timeout=3) as response: current=json.load(response)
except Exception: current=None
if current:
    if current.get('app')!='jp-tts-checkpoint-eval': raise RuntimeError('Port belongs to another service')
    if current.get('revision')!=settings['revision'] or settings['restart']:
        if not settings['restart']: raise RuntimeError('Another release is running; use --restart for this service only')
        pid=int((data/'server.pid').read_text())
        command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\\0')
        parts=[x.decode() for x in command if x]
        if not any(p.startswith(str(root/'releases')+'/') and p.endswith('/cli.py') for p in parts) or str(data) not in parts:
            raise RuntimeError('PID does not match this service; refusing to stop it')
        if current['activity']['state']!='idle': raise RuntimeError('Service is busy; finish inference before restart')
        os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            stat=Path(f'/proc/{pid}/stat')
            if not process_is_live(stat.read_text() if stat.exists() else None): break
            time.sleep(.2)
        else: raise RuntimeError('Old service did not stop; no force-kill attempted')
        current=None
    else: print('Already running:',url)
if not current:
    for address in addresses:
        probe=socket.socket()
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: probe.bind((address,settings['port']))
        finally: probe.close()
    (root/'logs').mkdir(exist_ok=True)
    log=root/'logs'/f"server-{settings['revision']}.log"
    env=dict(os.environ,OMP_NUM_THREADS=str(settings['threads']),MKL_NUM_THREADS=str(settings['threads']),
             OPENBLAS_NUM_THREADS=str(settings['threads']),PYTHONUNBUFFERED='1',
             CHECKPOINT_EVAL_RELEASE=settings['revision'])
    env.pop('CHECKPOINT_EVAL_PUBLIC_ORIGIN',None)
    if public_origin: env['CHECKPOINT_EVAL_PUBLIC_ORIGIN']=public_origin
    listen_args=[part for address in addresses for part in ['--listen-address',address]]
    with log.open('ab') as stream:
        child=subprocess.Popen([sys.executable,str(release/'cli.py'),'--data-root',str(data),'serve',
                                '--port',str(settings['port']),'--threads',str(settings['threads']),*listen_args],
                               stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                               start_new_session=True,cwd=release,env=env)
    for _ in range(20):
        if child.poll() is not None: raise RuntimeError(f'Service exited; see {log}')
        try:
            with urllib.request.urlopen(url,timeout=2) as response: current=json.load(response)
            if current.get('app')=='jp-tts-checkpoint-eval': break
        except Exception: time.sleep(.5)
    else: raise RuntimeError(f'Service did not become healthy; see {log}')
    print('Started service PID:',child.pid,'log:',log)
(root/'current-release.txt').write_text(str(release)+'\\n')
if public_origin: origin_file.write_text(public_origin+'\\n')
listen_file.write_text(json.dumps(addresses)+'\\n')
print(json.dumps(current,ensure_ascii=False))
print('Remote URL:',url)
for address in addresses: print(f"Listening page: http://{address}:{settings['port']}/")
''', timeout=240)


def tunnel(remote, args):
    url = f'http://127.0.0.1:{args.local_port}/api/health'
    try:
        with urllib.request.urlopen(url, timeout=2) as response: existing = json.load(response)
    except Exception: existing = None
    if existing and existing.get('app') == 'jp-tts-checkpoint-eval':
        print(f'Tunnel already usable: http://127.0.0.1:{args.local_port}/')
        return
    command = remote.load_ssh_command()
    runtime = SOURCE / '.runtime'; runtime.mkdir(exist_ok=True)
    log = runtime / 'tunnel.log'
    options = ['-N', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30',
               '-o', 'ServerAliveCountMax=3', '-L', f'127.0.0.1:{args.local_port}:127.0.0.1:{args.port}']
    with log.open('ab') as stream:
        child = subprocess.Popen([*command[:-1], *options, command[-1]], stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=stream, start_new_session=True)
    for _ in range(30):
        if child.poll() is not None:
            raise RuntimeError(f'SSH tunnel exited; inspect {log}')
        try:
            with urllib.request.urlopen(url, timeout=2) as response: health = json.load(response)
            if health.get('app') == 'jp-tts-checkpoint-eval':
                (runtime / 'tunnel.json').write_text(json.dumps({'pid': child.pid, 'local_port': args.local_port}))
                print(f'Listening page: http://127.0.0.1:{args.local_port}/ (SSH PID {child.pid})')
                return
        except Exception: pass
        time.sleep(.5)
    raise RuntimeError(f'Tunnel not ready; inspect {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['deploy', 'tunnel'])
    parser.add_argument('--thor-project', type=Path, default=Path('/Users/rgwei/pj/pj_agent/thor_server'))
    parser.add_argument('--remote-root', default='/app/jp_tts_tr/services/checkpoint_eval')
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--local-port', type=int, default=18765)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--lan', action='store_true', help='Discover and listen on assigned local/private IPv4 addresses')
    parser.add_argument('--public-origin', help='Exact Funnel HTTPS origin, preserved across deployments')
    parser.add_argument('--import-defaults', action='store_true')
    parser.add_argument('--restart', action='store_true', help='Restart only a verified idle checkpoint-eval service')
    args = parser.parse_args()
    with connector(args.thor_project) as remote:
        if args.action == 'deploy': deploy(remote, args)
        else: tunnel(remote, args)


if __name__ == '__main__':
    main()
