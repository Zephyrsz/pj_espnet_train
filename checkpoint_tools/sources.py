"""Read-only discovery of packaged snapshots or an ESPnet epoch directory."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from .registry import Registry, cached_digest, verify_manifest, write_json

EPOCH = re.compile(r'([0-9]+)epoch\.pth\Z')


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',value):
        raise ValueError('Invalid ID; use lowercase letters, digits, _ or - (max 64)')
    return value


class SnapshotSource:
    def __init__(self, path, config=None, tokens=None):
        self.root=Path(path).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('Snapshot source must be a directory')
        self.config=Path(config).expanduser().resolve(strict=True) if config else None
        self.tokens=Path(tokens).expanduser().resolve(strict=True) if tokens else None
        self.packages=None
        raw_override=self.config is not None and any(
            EPOCH.fullmatch(p.name) for parent in (self.root,self.root/'milestones')
            if parent.is_dir() for p in parent.glob('*epoch.pth'))
        for candidate in (() if raw_override else (self.root/'data/versions',self.root/'versions',self.root)):
            if candidate.is_dir() and ((candidate/'manifest.json').is_file() or
                    any((p/'manifest.json').is_file() for p in candidate.iterdir() if p.is_dir())):
                self.packages=candidate
                break
        self.kind='packages' if self.packages else 'espnet-epochs'

    def _package_folders(self):
        if (self.packages/'manifest.json').is_file():
            return [self.packages]
        return [p for p in self.packages.iterdir() if p.is_dir() and not p.name.startswith('.')
                and (p/'manifest.json').is_file()]

    def _config(self):
        import yaml
        config=self.config or next((self.root/n for n in ('config.yaml','train.yaml')
                                   if (self.root/n).is_file()),None)
        if config is None:
            raise ValueError('Missing config.yaml/train.yaml; specify config from this training run')
        settings=yaml.safe_load(config.read_text())
        if not isinstance(settings,dict) or not isinstance(settings.get('tts'),str):
            raise ValueError('Invalid ESPnet config: tts and token_list are required')
        token_list=settings.get('token_list')
        token_path=self.tokens
        if token_path is None and not isinstance(token_list,list):
            candidate=Path(token_list) if isinstance(token_list,str) else Path('tokens.txt')
            if not candidate.is_absolute():candidate=config.parent/candidate
            if candidate.is_file():token_path=candidate
            elif (self.root/'tokens.txt').is_file():token_path=self.root/'tokens.txt'
        if token_path is not None:
            token_list=token_path.read_text().splitlines()
        if not isinstance(token_list,list) or not token_list or not all(isinstance(t,str) for t in token_list):
            raise ValueError('Missing token_list/tokens.txt; specify tokens from this training run')
        settings['token_list']=token_list
        config_bytes=yaml.safe_dump(settings,allow_unicode=True,sort_keys=False).encode()
        token_bytes=('\n'.join(token_list)+'\n').encode()
        return config,settings,config_bytes,token_bytes

    def list(self):
        rows=[]
        if self.packages:
            for folder in self._package_folders():
                meta=json.loads((folder/'manifest.json').read_text())
                identifier(meta.get('id'))
                if meta['id']!=folder.name:
                    raise ValueError(f'Package ID does not match folder: {folder.name}')
                verify_manifest(folder,meta,cached=True)
                rows.append({'label':meta['id'],'steps':0,**meta,'source_layout':'package','source_path':str(folder),
                             'model_bytes':(folder/'model.pth').stat().st_size})
        else:
            epochs = []
            for parent in (self.root, self.root/'milestones'):
                if not parent.is_dir():
                    continue
                for weight in parent.glob('*epoch.pth'):
                    match = EPOCH.fullmatch(weight.name)
                    if match and not weight.is_symlink() and weight.is_file():
                        epochs.append((int(match[1]), weight))
            if not epochs:
                return rows

            config,settings,config_bytes,token_bytes=self._config()
            seen={}
            for epoch, weight in epochs:
                before=weight.stat();sha=cached_digest(weight);after=weight.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    raise ValueError(f'Snapshot changed while reading: {weight}')
                if epoch in seen:
                    if seen[epoch]!=sha:raise ValueError(f'Conflicting snapshots for epoch {epoch}')
                    continue
                seen[epoch]=sha
                iters=settings.get('num_iters_per_epoch')
                steps=epoch*iters if type(iters) is int and iters>0 else 0
                rows.append({'id':f'epoch-{epoch}','label':f'epoch {epoch}',
                             'epoch':epoch,'steps':steps,'steps_derived':bool(steps),
                             'token_count':len(settings['token_list']),
                             'weights_format':'espnet-full-state-dict','tts':settings['tts'],
                             'source_layout':'espnet-epoch','source_path':str(weight),
                             'source_config':str(config),'model_bytes':after.st_size,
                             'files':{'model.pth':sha,
                                      'config.yaml':hashlib.sha256(config_bytes).hexdigest(),
                                      'tokens.txt':hashlib.sha256(token_bytes).hexdigest()}})
        return sorted(rows,key=lambda m:(int(m.get('steps') or 0),int(m.get('epoch') or 0),m['id']),reverse=True)

    def get(self,version):
        identifier(version)
        return next((m for m in self.list() if m['id']==version),None) or self._unknown(version)

    @staticmethod
    def _unknown(version):
        raise FileNotFoundError(f'Unknown snapshot: {version}')

    def materialize(self,version,cache_root):
        meta=self.get(version)
        if self.packages:
            verify_manifest(Path(meta['source_path']),meta)
            return Path(meta['source_path'])
        config,settings,config_bytes,token_bytes=self._config()
        fingerprint=hashlib.sha256(json.dumps(meta['files'],sort_keys=True).encode()).hexdigest()[:20]
        cache=Registry(cache_root);cache_id=f'{version}-{fingerprint}'
        if cache.path(cache_id).exists():
            cache.verify(cache_id)
            return cache.path(cache_id)
        with tempfile.TemporaryDirectory(prefix='.freeze-',dir=cache.root) as temp:
            package=Path(temp)
            shutil.copyfile(meta['source_path'],package/'model.pth')
            (package/'config.yaml').write_bytes(config_bytes)
            (package/'tokens.txt').write_bytes(token_bytes)
            # Validate source hash and resolved metadata after copying, before publishing.
            verify_manifest(package,meta)
            write_json(package/'provenance.json',{
                **{key:value for key,value in meta.items() if key!='files'},
                'source_sha256':meta['files']['model.pth']})
            cache.import_package(package,cache_id,meta['label'])
        return cache.path(cache_id)
