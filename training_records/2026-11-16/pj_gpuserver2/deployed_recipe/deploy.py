#!/usr/bin/env python3
"""Content-hashed recipe deployment through the configured server connector."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import tarfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server-project',type=Path,default=Path('/Users/rgwei/pj/pj_agent/pj_gpuserver2'))
    p.add_argument('--remote-root',default='/app/tts_tr/tr/cn0202')
    p.add_argument('--deploy',action='store_true')
    a=p.parse_args();source=Path(__file__).resolve().parent
    root=a.remote_root
    if not root.startswith('/') or root=='/':p.error('Use an absolute project root')
    excluded={'reports','dist','__pycache__','.test_deps','.git'}
    files=sorted(x for x in source.rglob('*') if x.is_file() and not set(x.relative_to(source).parts)&excluded and x.name!='.gitignore')
    manifest={str(x.relative_to(source)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    revision=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    out=source/'dist';out.mkdir(exist_ok=True)
    archive=out/f'cn0202-{revision}.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for x in files:tar.add(x,arcname=str(x.relative_to(source)),recursive=False)
    release=f'{root}/releases/{revision}'
    value=dict(revision=revision,release=release,files=manifest,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
    if not a.deploy:
        print(json.dumps(value,indent=2));return
    spec=importlib.util.spec_from_file_location('cn_server_remote',a.server_project/'remote.py')
    remote=importlib.util.module_from_spec(spec);sys.modules[spec.name]=remote;spec.loader.exec_module(remote)
    remote.run(f'mkdir -p {shlex.quote(root+"/releases")}',check=True,timeout=30)
    remote_archive=f'{root}/releases/{archive.name}'
    remote.copy_to_remote(archive,remote_archive,check=True,timeout=60)
    q=shlex.quote
    remote.run_script(f'''set -euo pipefail
    test "$(sha256sum {q(remote_archive)} | cut -d ' ' -f 1)" = {q(value['archive_sha256'])}
    if [[ ! -d {q(release)} ]]; then
        stage=$(mktemp -d {q(root+'/releases/.stage.XXXXXX')})
        trap 'rm -rf -- "$stage"' EXIT
        tar -xzf {q(remote_archive)} -C "$stage"
        mv -T -- "$stage" {q(release)}
        trap - EXIT
    fi
    ln -sfn {q(release)} {q(root+'/recipe')}
    ''',check=True,timeout=30)
    (source/'reports/deployment.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(revision=revision,release=release,deployed=True),indent=2))

if __name__=='__main__':main()
