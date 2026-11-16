"""Explicit SHA-256 file plans; no hardcoded host, experiment or snapshot set."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import tempfile

from .registry import digest, now
from .sources import SnapshotSource


def create_plan(path,versions=None):
    source=SnapshotSource(path)
    if source.kind!='packages':
        raise ValueError('Prepare raw epochs as packages first, then generate a download plan')
    available={m['id']:m for m in source.list()}
    selected=versions or list(available)
    files=[]
    for version in selected:
        if version not in available:raise FileNotFoundError(f'Unknown version: {version}')
        meta=available[version];folder=Path(meta['source_path'])
        for name in [*meta['files'],'manifest.json']:
            file=folder/name
            files.append({'remote':str(file),'local':f'{version}/{name}',
                          'sha256':digest(file),'bytes':file.stat().st_size})
    return {'schema_version':1,'created_at':now(),'source':str(source.root),'files':files}


def download_plan(plan,destination,ssh_host=None,fetch=None):
    destination=Path(destination).expanduser().absolute()
    if destination.exists():raise FileExistsError('Download destination must be a new directory')
    if not isinstance(plan,dict) or plan.get('schema_version')!=1 or not isinstance(plan.get('files'),list) or not plan['files']:
        raise ValueError('Expected schema_version=1 and a nonempty files list')
    seen=set()
    for item in plan['files']:
        name=item.get('local');remote=item.get('remote');sha=item.get('sha256')
        if (not isinstance(name,str) or not name or '\\' in name or PurePosixPath(name).is_absolute()
                or any(p in ('..','.') for p in name.split('/')) or name in seen
                or not isinstance(remote,str) or not remote.startswith('/') or '\x00' in remote
                or not isinstance(sha,str) or not re.fullmatch(r'[a-f0-9]{64}',sha)):
            raise ValueError('Invalid file path or SHA-256 in download plan')
        if 'bytes' in item and (type(item['bytes']) is not int or item['bytes']<0):
            raise ValueError('Invalid byte count in download plan')
        seen.add(name)
    if any(a!=b and b.startswith(a+'/') for a in seen for b in seen):
        raise ValueError('Download plan contains conflicting file paths')
    if fetch is None:
        if not isinstance(ssh_host,str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@:-]*',ssh_host):
            raise ValueError('Supply an SSH config alias or user@host')
        def fetch(remote,path):
            with path.open('wb') as stream:
                subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','--',ssh_host,
                                'cat -- '+shlex.quote(remote)],stdout=stream,check=True,timeout=3600)
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.download-',dir=destination.parent))
    try:
        for item in plan['files']:
            output=stage/item['local'];output.parent.mkdir(parents=True,exist_ok=True)
            fetch(item['remote'],output)
            if digest(output)!=item['sha256']:
                raise ValueError(f"SHA-256 mismatch: {item['local']}")
            if 'bytes' in item and output.stat().st_size!=item['bytes']:
                raise ValueError(f"Byte count mismatch: {item['local']}")
        # os.rename publishes a complete new directory, never partially downloaded files.
        if destination.exists():raise FileExistsError(str(destination))
        os.rename(stage,destination)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return {'destination':str(destination),'files':len(plan['files'])}
