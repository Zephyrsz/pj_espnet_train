#!/usr/bin/env python3
"""Build a self-contained bundle; optionally upload it, never start training."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thor-project',type=Path,default=Path('/Users/rgwei/pj/pj_agent/thor_server'))
    parser.add_argument('--remote-root',default='/app/jp_tts_tr')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'dist')
    parser.add_argument('--deploy',action='store_true',help='Upload scripts only; does not prepare data or train')
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    project = args.thor_project.resolve()
    if not (project/'remote.py').is_file():
        parser.error('--thor-project must contain remote.py')
    files = sorted(p for p in source.rglob('*') if p.is_file()
                   and not any(part in ('__pycache__','.pytest_cache','dist','reports') for part in p.relative_to(source).parts))
    manifest = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    revision = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    archive = output/f'jingshanghe-{revision}.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in files:
            tar.add(path,arcname=str(path.relative_to(source)),recursive=False)
    (output/'manifest.json').write_text(json.dumps(dict(revision=revision,files=manifest),indent=2)+'\n')
    (output/'README.md').write_text((source/'README.md').read_text(),encoding='utf-8')
    (output/'PLAN.md').write_text((source/'PLAN.md').read_text(),encoding='utf-8')
    root = args.remote_root.rstrip('/')
    if not root.startswith('/') or root == '':
        parser.error('--remote-root must be an absolute remote directory')
    release = f'{root}/scripts/jingshanghe-{revision}'
    instructions = '\n'.join([
        f'# Bundle: {archive}',
        f'# Remote scripts: {release}',
        f'export JP_TTS_ROOT={shlex.quote(root)}',
        f'cd {shlex.quote(release)}',
        'bash run.sh check',
        'bash run.sh prepare',
        'bash run.sh stats',
        'bash run.sh train --until-epoch 1',
        'bash launch.sh --until-epoch 800',
    ])+'\n'
    (output/'REMOTE_COMMANDS.txt').write_text(instructions)
    print(instructions)
    if not args.deploy:
        print('Bundle built locally. Add --deploy to upload scripts; no training is started.')
        return
    helper_path = source.parent/'checkpoint_eval/deploy.py'
    spec = importlib.util.spec_from_file_location('checkpoint_deploy_connector',helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    with helper.connector(project) as remote:
        remote.run(f'mkdir -p {shlex.quote(root+"/scripts")}',check=True,timeout=30)
        remote_archive = root+'/scripts/'+archive.name
        remote.copy_to_remote(archive,remote_archive,check=True,timeout=120)
        # A new, immutable release keeps an already running process on its original code.
        archive_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        script = f'''set -euo pipefail
    test "$(sha256sum {shlex.quote(remote_archive)} | cut -d ' ' -f 1)" = {shlex.quote(archive_digest)}
    if [[ ! -d {shlex.quote(release)} ]]; then
        staging=$(mktemp -d {shlex.quote(root+'/scripts/.jingshanghe-stage.XXXXXX')})
        trap 'rm -rf -- "$staging"' EXIT
        tar -xzf {shlex.quote(remote_archive)} -C "$staging"
        mv -T -- "$staging" {shlex.quote(release)}
        trap - EXIT
    fi
    printf '%s\\n' {shlex.quote('Scripts uploaded. Training has NOT been started.')}
    '''
        remote.run_script(script,check=True,timeout=60)
        (output/'deployment.json').write_text(json.dumps(dict(remote_root=root,release=release,revision=revision,archive=str(archive),archive_sha256=archive_digest,files=manifest),indent=2)+'\n')


if __name__ == '__main__':
    main()
