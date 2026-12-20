#!/usr/bin/env python3
"""Isolated liufei VITS training from scratch with immutable snapshots."""
import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import fcntl
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from .pipeline_lib import ESPnet_COMMIT, freeze_experiment, load_model_state, make_config
from .prepare_data import SOURCE_SHA256, SOURCE_COUNT, inventory_source, prepare, sha256, verify_dataset, write_json
from . import frontend
from .frontend import G2P, phonemes
from .snapshots import SNAPSHOT_EPOCHS, RECOVERY_EPOCHS, inspect_checkpoint, publish_snapshot

SOURCE = Path(__file__).resolve().parent
MODEL_CONFIG = SOURCE / 'vits.yaml'


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(root, *, cuda=False, min_free_gb=0):
    import torch
    import torchaudio
    import yaml
    import soundfile
    import espnet2
    from espnet2.tasks.gan_tts import GANTTSTask  # checks compiled/runtime dependencies
    package = Path(espnet2.__file__).resolve().parent
    site = root / 'runtime/lib/python3.12/dist-packages'
    if Path(sys.prefix).resolve() == (root / '.venv').resolve():
        site = root / '.venv/lib/python3.12/site-packages'
    if package != (site / 'espnet2').resolve():
        raise ValueError('Python imported ESPnet from outside the task runtime')
    metadata = json.loads((package / '_task_runner/install.json').read_text())
    commit = metadata['commit']
    if commit != ESPnet_COMMIT or metadata['version'] != version('espnet'):
        raise ValueError('Installed ESPnet version does not match the recipe')
    free_gb = shutil.disk_usage(root).free/1e9
    if free_gb < min_free_gb:
        raise ValueError(f'Only {free_gb:.1f} GB free; need at least {min_free_gb} GB')
    if cuda and not torch.cuda.is_available():
        raise ValueError('CUDA GPU unavailable; refusing to train on CPU')
    # Force dictionary/frontend initialization before a long job is submitted.
    # This loads the g2pW model and reads a sentence whose dictionary reading is wrong.
    assert phonemes('银行行长。')[:6] == ['in2','h','ang2','h','ang2','zh'], 'Chinese frontend is not reading from context'
    result = dict(checked_at=now(), espnet_commit=commit, python=sys.version.split()[0],
                  torch=torch.__version__, torchaudio=torchaudio.__version__,
                  cuda_build=torch.version.cuda, free_gb=round(free_gb,2),
                  packages={name:version(name) for name in
                            ('numpy','scipy','soundfile','PyYAML','pypinyin','cn2an','g2pw','onnxruntime','transformers','tensorboard')})
    if torch.cuda.is_available():
        result.update(gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                      gpu_total_gb=torch.cuda.get_device_properties(0).total_memory/1e9)
    return result


def audit(args, root):
    source = args.source.resolve(strict=True)
    records, digest = inventory_source(source, args.expected_count)
    if args.source_sha256 and digest != args.source_sha256:
        raise ValueError('Source identity changed since the corpus audit')
    value = dict(source=str(source), source_utterances=len(records), source_manifest_sha256=digest)
    path = root / 'reports' / f'{args.data_name}.source-audit.json'
    path.parent.mkdir(exist_ok=True)
    write_json(path, value)
    print(json.dumps(value, indent=2), flush=True)
    return digest


def prepare_experiment(args, root, exp, data, *, expected_digest=None):
    import yaml
    env = environment(root, min_free_gb=args.min_free_gb)
    if expected_digest is None:
        audit_path = root / 'reports' / f'{args.data_name}.source-audit.json'
        audit_record = json.loads(audit_path.read_text())
        if audit_record['source'] != str(args.source.resolve()) or audit_record['source_utterances'] != args.expected_count:
            raise ValueError('Run audit for the requested source path and count before prepare')
        expected_digest = args.source_sha256 or audit_record['source_manifest_sha256']
    report = prepare(args.source, data, expected_count=args.expected_count, expected_source_sha256=expected_digest)
    rows = [json.loads(s) for s in (data/'manifest.jsonl').read_text().splitlines()]
    symbols = Counter()
    frontend_errors = []
    for row in rows:
        try:
            phones = row['phones'].split(' ')
            if not phones or not any(p not in {'^','$','?','_','#','[',']'} for p in phones):
                raise ValueError('No pronounceable phonemes')
            if any(any('\u3400'<=c<='\u9fff' for c in token) for token in phones):
                raise ValueError('Unconverted Hanzi from pinyin frontend')
            symbols.update(phones)
        except Exception as error:
            frontend_errors.append(dict(utt_id=row['utt_id'], error=str(error)))
    write_json(data/'frontend-report.json', dict(errors=frontend_errors, symbol_counts=dict(symbols), checked_utterances=len(rows),
                                               g2p=G2P, reading_sources=dict(frontend.STATS)))
    if frontend_errors:
        raise ValueError(f'Frontend failed on {len(frontend_errors)} records; see frontend-report.json')
    # Inventory only: all corpus text is used to discover frontend symbols.
    # No dev/eval audio or feature statistics enter training.
    tokens = ['<blank>','<unk>']+sorted(set(symbols)-{'<blank>','<unk>','<sos/eos>'})+['<sos/eos>']
    token_path = data/'tokens.txt'
    text = '\n'.join(tokens)+'\n'
    if token_path.exists() and token_path.read_text() != text:
        raise ValueError('Frontend token inventory changed; use a new dataset/experiment')
    if not token_path.exists():
        token_path.write_text(text, encoding='utf-8')
    config = make_config(yaml.safe_load(MODEL_CONFIG.read_text()), token_path,
                         batch_bins=args.batch_bins if args.batch_bins is not None else 1500000)
    contract = dict(dataset_sha256=sha256(data/'dataset.json'),
                    manifest_sha256=sha256(data/'manifest.jsonl'), token_sha256=sha256(token_path),
                    espnet_commit=ESPnet_COMMIT, upstream_sha256=sha256(MODEL_CONFIG),
                    source_sha256={p.name:sha256(p) for p in sorted(SOURCE.glob('*.py')) if p.name != 'deploy.py'},
                    runtime={k:env[k] for k in ('python','torch','torchaudio','cuda_build','packages')},
                    corpus='liufei', source_manifest_sha256=report['source_manifest_sha256'], initialization='random', g2p=G2P, speaker_confirmed=args.speaker_confirmed)
    freeze_experiment(exp, config, contract)
    conf_path = exp/'train.yaml'
    if conf_path.exists() and yaml.safe_load(conf_path.read_text()) != config:
        raise ValueError('Frozen train.yaml was modified')
    conf_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    write_json(exp/'environment.json', env)
    print(json.dumps(dict(dataset=report, tokens=len(tokens), experiment=str(exp)),ensure_ascii=False,indent=2))


def load_experiment(root, exp, data):
    import yaml
    frozen = json.loads((exp/'experiment.json').read_text())
    config = yaml.safe_load((exp/'train.yaml').read_text())
    contract = dict(frozen['contract'])
    contract.update(dataset_sha256=sha256(data/'dataset.json'),
                    manifest_sha256=sha256(data/'manifest.jsonl'), token_sha256=sha256(data/'tokens.txt'),
                    upstream_sha256=sha256(MODEL_CONFIG),
                    source_sha256={p.name:sha256(p) for p in sorted(SOURCE.glob('*.py')) if p.name != 'deploy.py'})
    freeze_experiment(exp, config, contract)
    verify_dataset(data)
    if config.get('init_param'):
        raise ValueError('Pretrained initialization is forbidden')
    return config


def run_native(command, log, status):
    print(f'Running: {shlex.join(command)}\nLog: {log}', flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        stream.write(f'\n# {now()} {shlex.join(command)}\n')
        stream.flush()
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            write_json(status, dict(state='running', supervisor_pid=os.getpid(), child_pid=process.pid,
                                    started_at=now(), log=str(log), command=command))
            code = process.wait()
        except BaseException:
            # Release the experiment lock only after the trainer and its workers
            # have exited, including failures to write status (e.g. disk full).
            handlers = {s:signal.signal(s,signal.SIG_IGN) for s in (signal.SIGINT,signal.SIGTERM)}
            try:
                for sig, timeout in [(signal.SIGINT,20),(signal.SIGTERM,10),(signal.SIGKILL,5)]:
                    try:
                        os.killpg(process.pid,sig)
                    except ProcessLookupError:
                        break
                    try:
                        process.wait(timeout=timeout)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if process.poll() is None:
                    process.kill()
                    process.wait()
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig,handler)
            raise
    if code:
        raise RuntimeError(f'ESPnet exited {code}; inspect {log}')


def native_args(exp, data):
    return [sys.executable,'-m','espnet2.bin.gan_tts_train','--config',str(exp/'train.yaml'),
            '--train_data_path_and_name_and_type',f'{data}/train/text,text,text',
            '--train_data_path_and_name_and_type',f'{data}/train/wav.scp,speech,sound',
            '--valid_data_path_and_name_and_type',f'{data}/dev/text,text,text',
            '--valid_data_path_and_name_and_type',f'{data}/dev/wav.scp,speech,sound']


def collect_stats(exp, data, status):
    stats = exp/'stats'
    marker = stats/'complete.json'
    if marker.exists():
        for name, digest in json.loads(marker.read_text()).items():
            if sha256(stats/name) != digest:
                raise ValueError(f'Statistics checksum mismatch: {name}')
        print('Statistics already verified', flush=True)
        return
    run_native(native_args(exp,data)+['--collect_stats','true','--ngpu','0',
               '--output_dir',str(stats),'--train_shape_file',str(data/'train/wav.scp'),
               '--valid_shape_file',str(data/'dev/wav.scp')], exp/'logs/stats.log', status)
    count = len((data/'tokens.txt').read_text().splitlines())
    files = []
    for phase in ('train','valid'):
        path = stats/phase/'text_shape.phn'
        path.write_text(''.join(line+f',{count}\n' for line in
                               (stats/phase/'text_shape').read_text().splitlines()))
        files.extend([f'{phase}/text_shape.phn',f'{phase}/speech_shape'])
    write_json(marker,{name:sha256(stats/name) for name in files})


def atomic_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+'.tmp')
    shutil.copy2(source,temporary)
    temporary.replace(destination)


def sample(exp, data, *, model, split='dev', count=10, device='cpu', threads=4):
    import numpy as np
    import soundfile as sf
    import torch
    from espnet2.bin.tts_inference import Text2Speech
    model = Path(model).resolve(strict=True)
    rows = [json.loads(s) for s in (data/'manifest.jsonl').read_text().splitlines()
            if json.loads(s)['split'] == split][:count]
    torch.set_num_threads(threads)
    state = load_model_state(model)
    tts = Text2Speech(train_config=exp/'config.yaml', model_file=None,
                     device=device, always_fix_seed=True, seed=777)
    tts.model.load_state_dict(state,strict=True)
    del state
    model_label = model.parent.name if model.name == 'model.pth' else model.stem
    folder = exp/'samples'/f'{model_label}-{split}'
    folder.mkdir(parents=True,exist_ok=True)
    results = []
    with torch.inference_mode():
        tts('n i3 h ao3 。', decode_conf={'max_len': 2500})
        for row in rows:
            if device == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            wav = tts(row['phones'], decode_conf={'max_len': 2500})['wav'].detach().cpu().numpy()
            seconds = time.perf_counter()-start
            if not len(wav) or not np.isfinite(wav).all():
                raise ValueError(f'Invalid synthesized waveform: {row["utt_id"]}')
            path = folder/(row['utt_id']+'.wav')
            sf.write(path,wav,tts.fs,subtype='PCM_16')
            results.append(dict(utt_id=row['utt_id'], text=row['text'], wav=str(path),
                                duration_seconds=len(wav)/tts.fs, elapsed_seconds=seconds,
                                rtf=seconds/(len(wav)/tts.fs), peak=float(np.max(np.abs(wav)))))
    report = dict(model=str(model),model_sha256=sha256(model), split=split,device=device,
                  threads=threads,includes_frontend=False,excludes_load_and_warmup=True,
                  listening_review_completed=False,max_mel_frames=2500,results=results)
    write_json(folder/'report.json',report)
    print(f'Synthesized {len(results)} {split} sentences: {folder}',flush=True)
    del tts
    if device == 'cuda':
        torch.cuda.empty_cache()


def train(args, root, exp, data, config, status):
    if not json.loads((exp/'experiment.json').read_text())['contract'].get('speaker_confirmed'):
        raise ValueError('Speaker identity unconfirmed; prepare a NEW experiment with --speaker-confirmed after reviewing provenance')
    env = environment(root,cuda=True,min_free_gb=args.min_free_gb)
    contract = json.loads((exp/'experiment.json').read_text())['contract']['runtime']
    if any(env[k] != v for k,v in contract.items()):
        raise ValueError('Runtime version changed; restore frozen environment')
    collect_stats(exp,data,status)
    checkpoint = exp/'checkpoint.pth'
    current = inspect_checkpoint(checkpoint,config['num_iters_per_epoch'])['epoch'] if checkpoint.exists() else 0
    if not checkpoint.exists() and any(exp.glob('*epoch.pth')):
        raise ValueError('Saved epoch weights exist without checkpoint; restore the recovery backup')
    plan = epoch_plan(args, config['max_epoch'])
    target = plan[-1]
    if current in SNAPSHOT_EPOCHS:
        publish_snapshot(exp, data, epoch=current, iters=config['num_iters_per_epoch'], save_recovery=current in RECOVERY_EPOCHS)
    if current >= target:
        print(f'Already at epoch {current}; requested {target}',flush=True)
        return
    for end in plan:
        if end <= current:
            continue
        free_gb = shutil.disk_usage(root).free / 1e9
        if free_gb < args.min_free_gb:
            raise ValueError(f'Only {free_gb:.1f} GB free; checkpoint preserved, refusing next chunk')
        if checkpoint.exists():
            atomic_copy(checkpoint,exp/'backup/checkpoint.previous.pth')
        started = time.perf_counter()
        command = native_args(exp,data)+['--ngpu','1','--output_dir',str(exp),'--resume','true',
                   '--max_epoch',str(end),'--train_shape_file',str(exp/'stats/train/text_shape.phn'),
                   '--train_shape_file',str(exp/'stats/train/speech_shape'),
                   '--valid_shape_file',str(exp/'stats/valid/text_shape.phn'),
                   '--valid_shape_file',str(exp/'stats/valid/speech_shape')]
        run_native(command,exp/f'logs/train-to-epoch-{end}.log',status)
        report = inspect_checkpoint(checkpoint,config['num_iters_per_epoch'])
        if report['epoch'] != end:
            raise ValueError(f'Trainer stopped at unexpected epoch: {report}')
        report.update(chunk_wall_seconds=time.perf_counter()-started,
                      chunk_batches=(end-current)*config['num_iters_per_epoch'])
        report['wall_seconds_per_batch_including_validation'] = report['chunk_wall_seconds']/report['chunk_batches']
        write_json(exp/'checkpoint-report.json',report)
        with (exp/'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(report)+'\n')
        current = end
        if current in SNAPSHOT_EPOCHS:
            published = publish_snapshot(exp, data, epoch=current, iters=config['num_iters_per_epoch'], save_recovery=current in RECOVERY_EPOCHS)
            print(f'Published immutable snapshot: {published}', flush=True)
            # Sample errors are logged and do not discard successful training.
            try:
                sample(exp,data,model=published/'model.pth',count=5,
                       device='cuda',threads=args.threads)
            except Exception as error:
                print(f'Dev sampling failed at epoch {current}: {error}',file=sys.stderr,flush=True)
            finally:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def package(root, exp, data, model):
    model = Path(model).resolve(strict=True)
    match = re.fullmatch(r'(\d+)epoch', model.stem)
    if not match:
        raise ValueError('Package requires an original Nepoch.pth from this experiment')
    epoch = int(match.group(1))
    if model.parent != exp.resolve():
        raise ValueError('Model belongs to another experiment')
    out = publish_snapshot(exp, data, epoch=epoch, iters=500, save_recovery=epoch in RECOVERY_EPOCHS)
    print(f'Snapshot: {out}', flush=True)


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This experiment is already running; use status') from None
        yield


def is_locked(path):
    if not path.exists():
        return False
    with path.open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def epoch_plan(args, maximum):
    value = os.environ.get('TTS_TASK_EPOCH_PLAN')
    if not value:
        raise ValueError('Start the Mandarin task with tts-runner zh run or zh launch')
    plan = [int(epoch) for epoch in value.split(',')]
    target = args.until_epoch if args.until_epoch is not None else maximum
    if (plan[-1] != target or target > maximum
            or any(not 1 <= end - start <= args.chunk_epochs for start, end in zip([0] + plan, plan))
            or any(epoch < target and epoch not in plan for epoch in SNAPSHOT_EPOCHS)):
        raise ValueError('Invalid Rust epoch plan')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','prepare','stats','train','status','sample','package','audit','launch'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--name',default='liufei_vits_phone_v2')
    parser.add_argument('--source',type=Path,default=Path('/app/jp_tts_tr/ds/liufei'))
    parser.add_argument('--source-sha256',default=SOURCE_SHA256)
    parser.add_argument('--speaker-confirmed',action='store_true',help='Use the chosen corpus as one speaker')
    parser.add_argument('--expected-count',type=int,default=SOURCE_COUNT)
    parser.add_argument('--data-name',default='liufei_v2')
    parser.add_argument('--batch-bins',type=int,help='Preparation only; immutable once frozen')
    parser.add_argument('--until-epoch',type=int,help='Stage target; frozen upper limit is 1200 epochs / 600k updates')
    parser.add_argument('--chunk-epochs',type=int,default=10)
    parser.add_argument('--min-free-gb',type=float,default=20)
    parser.add_argument('--model',type=Path,help='Explicit model for sample/package; defaults to latest.pth')
    parser.add_argument('--split',choices=['dev','eval'],default='dev')
    parser.add_argument('--count',type=int,default=10)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.name):
        parser.error('--name must be a simple experiment name')
    if not args.name.startswith('liufei_') or not re.fullmatch(r'liufei_[A-Za-z0-9_-]+',args.data_name):
        parser.error('Use isolated liufei_ experiment and data names')
    if args.expected_count < 3:
        parser.error('--expected-count must be at least three')
    if args.count < 1 or args.threads < 1:
        parser.error('--count and --threads must be positive')
    if args.until_epoch is not None and args.until_epoch < 1:
        parser.error('--until-epoch must be positive')
    if args.batch_bins is not None and args.batch_bins < 1:
        parser.error('--batch-bins must be positive')
    if args.chunk_epochs < 1 or args.min_free_gb < 0:
        parser.error('--chunk-epochs must be positive and --min-free-gb nonnegative')
    root = args.root.resolve()
    exp, data = root/'exp'/args.name,root/'data'/args.data_name
    status = root/'logs'/f'{args.name}.status.json'
    if args.action == 'status':
        print(json.dumps(dict(lock_held=is_locked(root/'locks'/f'{args.name}.lock'))))
        for path in (status,exp/'checkpoint-report.json'):
            print(f'{path}:\n{path.read_text() if path.exists() else "Not created"}')
        return
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    with lock(root/'locks'/f'{args.name}.lock'):
        status.parent.mkdir(parents=True,exist_ok=True)
        try:
            if args.action == 'audit':
                with lock(root/'locks'/f'{args.data_name}-data.lock'):
                    audit(args, root)
            elif args.action == 'launch':
                epoch_plan(args, 1200)
                environment(root, cuda=True, min_free_gb=args.min_free_gb)
                if not (exp/'train.yaml').is_file():
                    if not args.speaker_confirmed:
                        raise ValueError('Pass --speaker-confirmed to prepare this single-speaker task')
                    with lock(root/'locks'/f'{args.data_name}-data.lock'):
                        digest = audit(args, root)
                        prepare_experiment(args, root, exp, data, expected_digest=digest)
                config = load_experiment(root, exp, data)
                if args.batch_bins is not None and args.batch_bins != config['batch_bins']:
                    raise ValueError('Changing batch_bins requires a new experiment')
                dataset = json.loads((data/'dataset.json').read_text())
                if args.source_sha256 and args.source_sha256 != dataset['source_manifest_sha256']:
                    raise ValueError('Requested source hash does not match the prepared dataset')
                train(args, root, exp, data, config, status)
            elif args.action == 'check':
                print(json.dumps(environment(root,cuda=True,min_free_gb=args.min_free_gb),indent=2))
            elif args.action == 'prepare':
                # Dataset is shared by experiment names; serialize publication too.
                with lock(root/'locks'/f'{args.data_name}-data.lock'):
                    prepare_experiment(args,root,exp,data)
            else:
                config = load_experiment(root,exp,data)
                if args.batch_bins and args.batch_bins != config['batch_bins']:
                    raise ValueError('Changing batch_bins requires a new experiment')
                if args.action == 'stats': collect_stats(exp,data,status)
                elif args.action == 'train': train(args,root,exp,data,config,status)
                elif args.action == 'sample':
                    sample(exp,data,model=args.model or exp/'latest.pth',split=args.split,
                           count=args.count,device=args.device,threads=args.threads)
                elif args.action == 'package': package(root,exp,data,args.model or exp/'latest.pth')
            write_json(status,dict(state='finished',action=args.action,finished_at=now()))
        except BaseException as error:
            write_json(status,dict(state='interrupted' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'failed',
                                  action=args.action,finished_at=now(),error=str(error)))
            raise


if __name__ == '__main__':
    main()
