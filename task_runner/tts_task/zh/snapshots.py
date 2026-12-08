"""Publish immutable portable listening models and optional complete recovery states."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import tempfile

from .frontend import G2P, G2PW_VERSION
from .prepare_data import sha256,write_json

SNAPSHOT_EPOCHS = (1,2,10,20,50,100,200,300,400,600,800,1000,1200)
RECOVERY_EPOCHS = (1,100,200,400,800,1200)


def inspect_checkpoint(path,iters):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=True)
    epoch=int(state['reporter']['epoch'])
    if len(state.get('optimizers',[]))!=2 or len(state.get('schedulers',[]))!=2:
        raise ValueError('Expected G/D optimizer and scheduler state')
    if any(int(s.get('last_epoch',-1))!=epoch for s in state['schedulers']):
        raise ValueError('Scheduler epoch does not match recovery checkpoint')
    steps=[]
    for optimizer in state['optimizers']:
        values=[float(s['step']) for s in optimizer['state'].values() if 'step' in s]
        if not values or min(values)!=epoch*iters or max(values)!=epoch*iters:
            raise ValueError(f'Incomplete optimizer updates at epoch {epoch}')
        steps.append(dict(min=min(values),max=max(values)))
    if not all(torch.isfinite(v).all().item() for v in state['model'].values() if torch.is_tensor(v) and v.is_floating_point()):
        raise ValueError('Nonfinite checkpoint tensors')
    return dict(epoch=epoch,train_batches=epoch*iters,optimizers=steps,checked_at=datetime.now(timezone.utc).isoformat())


def _verify_snapshot(out):
    meta=json.loads((out/'manifest.json').read_text())
    for name,digest in meta['files'].items():
        if Path(name).name!=name or not (out/name).is_file() or sha256(out/name)!=digest:
            raise ValueError(f'Snapshot integrity mismatch: {out/name}')
    recovery=meta.get('recovery_checkpoint')
    if recovery and (not Path(recovery['path']).is_file() or sha256(recovery['path'])!=recovery['sha256']):
        raise ValueError('Recovery snapshot integrity mismatch')
    return meta


def publish_snapshot(exp,data,*,epoch,iters,save_recovery=False):
    import torch
    import yaml
    exp,data=Path(exp),Path(data)
    version=f'liufei-{epoch*iters:06d}'
    out=exp/'snapshots'/version
    if out.exists():
        meta=_verify_snapshot(out)
        if meta['epoch']!=epoch or meta['steps']!=epoch*iters or (save_recovery and not meta.get('recovery_checkpoint')):
            raise ValueError('Existing snapshot does not match requested identity')
        return out
    checkpoint=exp/'checkpoint.pth';model=exp/f'{epoch}epoch.pth'
    report=inspect_checkpoint(checkpoint,iters)
    if report['epoch']!=epoch:
        raise ValueError('Checkpoint epoch does not match snapshot epoch')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    weights=torch.load(model,map_location='cpu',weights_only=True)
    if set(weights)!=set(state['model']) or not all(torch.equal(v,state['model'][k]) for k,v in weights.items()):
        raise ValueError('Model weights do not match checkpoint model')
    del weights,state
    recovery=None
    if save_recovery:
        destination=exp/'recovery'/f'epoch-{epoch:06d}'
        digest=sha256(checkpoint)
        if destination.exists():
            if not (destination/'checkpoint.pth').is_file() or sha256(destination/'checkpoint.pth')!=digest:
                raise ValueError('Existing recovery snapshot does not match checkpoint')
        else:
            destination.parent.mkdir(parents=True,exist_ok=True)
            staging=Path(tempfile.mkdtemp(prefix='.recovery-',dir=destination.parent))
            try:
                shutil.copyfile(checkpoint,staging/'checkpoint.pth')
                if sha256(staging/'checkpoint.pth')!=digest:
                    raise ValueError('Recovery copy integrity failure')
                write_json(staging/'manifest.json',dict(**report,sha256=digest,source=str(checkpoint)))
                staging.rename(destination)
            finally:
                if staging.exists():shutil.rmtree(staging)
        recovery=dict(path=str(destination/'checkpoint.pth'),sha256=digest)
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.snapshot-',dir=out.parent))
    try:
        shutil.copyfile(model,staging/'model.pth')
        tokens=(data/'tokens.txt').read_text().splitlines()
        config=yaml.safe_load((exp/'config.yaml').read_text())
        config.update(token_list=tokens,resume=False,init_param=[])
        (staging/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
        for file in (data/'tokens.txt',exp/'experiment.json',exp/'environment.json',Path(__file__).parent/'frontend.py'):
            shutil.copyfile(file,staging/file.name)
        files={p.name:sha256(p) for p in staging.iterdir() if p.is_file()}
        if files['model.pth']!=sha256(model):
            raise ValueError('Model snapshot copy integrity failure')
        write_json(staging/'manifest.json',dict(id=version,label=f'liufei · {epoch*iters:,} updates',
                   epoch=epoch,steps=epoch*iters,experiment=exp.name,source_model=str(model),
                   source_sha256=files['model.pth'],files=files,token_count=len(tokens),
                   sample_rate=22050,g2p=G2P,normalization=f'Pass bundled frontend.phoneme_text(text) to Text2Speech; requires cn2an==0.5.23, g2pw=={G2PW_VERSION} and its model (G2PW_MODEL_DIR)',
                   created_at=datetime.now(timezone.utc).isoformat(),recovery_checkpoint=recovery))
        staging.rename(out)
    finally:
        if staging.exists():shutil.rmtree(staging)
    _verify_snapshot(out)
    return out
