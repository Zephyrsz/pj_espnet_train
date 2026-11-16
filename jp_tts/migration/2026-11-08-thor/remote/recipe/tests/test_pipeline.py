"""Catch dataset leakage, incomplete corpus use and unsafe experiment reuse."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile

import pytest

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))


def module(name):
    path = SOURCE / (name + '.py')
    assert path.exists(), f'Missing implementation: {path.name}'
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def fixture_zip(path, count=40):
    import numpy as np
    import soundfile as sf
    with zipfile.ZipFile(path, 'w') as z:
        lines = []
        for i in range(count):
            uid = f'BASIC5000_{i+1:04d}'
            lines.append(f'{uid}:これは試験{i}です。')
            t = np.arange(24000) / 48000
            audio = 0.2 * np.sin(2 * np.pi * (200+i) * t)
            stream = io.BytesIO()
            sf.write(stream, audio, 48000, format='WAV', subtype='PCM_16')
            z.writestr(f'jsut_ver1.1/basic5000/wav/{uid}.wav', stream.getvalue())
        z.writestr('jsut_ver1.1/basic5000/transcript_utf8.txt', '\n'.join(lines))
        z.writestr('jsut_ver1.1/travel1000/transcript_utf8.txt', 'TRAVEL1000_0001:混入しない。')
        z.writestr('jsut_ver1.1/travel1000/wav/TRAVEL1000_0001.wav', b'invalid audio')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_basic_records_are_prepared_and_other_subsets_are_never_read(tmp_path):
    data = module('prepare_data')
    import soundfile as sf
    archive = tmp_path / 'source.zip'
    digest = fixture_zip(archive)
    report = data.prepare(archive, tmp_path / 'data', expected_count=40, expected_sha=digest)
    rows = [json.loads(s) for s in (tmp_path / 'data/manifest.jsonl').read_text().splitlines()]
    assert report['source_utterances'] == 40
    assert len(rows) == 40
    assert {r['split'] for r in rows} == {'train', 'dev', 'eval'}
    assert all(r['utt_id'].startswith('BASIC5000_') for r in rows)
    for row in rows:
        info = sf.info(row['wav'])
        assert (info.samplerate, info.channels, info.subtype) == (22050, 1, 'PCM_16')
        assert abs(info.duration - 0.5) < 1/22050
    assert sum(x['utterances'] for x in report['splits'].values()) == 40
    # Idempotent preparation also detects changes to the published WAV copies.
    assert data.prepare(archive, tmp_path/'data', expected_count=40, expected_sha=digest) == report
    Path(rows[0]['wav']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        data.prepare(archive, tmp_path/'data', expected_count=40, expected_sha=digest)


def test_duplicate_text_and_duplicate_audio_cannot_leak_between_splits():
    data = module('prepare_data')
    rows = [dict(utt_id=f'u{i}', text=f'文章{i}', original_sha256=f'h{i}') for i in range(40)]
    rows[0]['text'] = ' ＡＢＣ　です。 '
    rows[1]['text'] = 'ABC です。'
    rows[2]['original_sha256'] = rows[1]['original_sha256']
    result = data.assign_splits(rows, seed=777)
    assert result['u0'] == result['u1'] == result['u2']
    assert result == data.assign_splits(list(reversed(rows)), seed=777)
    assert set(result.values()) == {'train', 'dev', 'eval'}


def test_incomplete_corpus_is_rejected_before_publishing_dataset(tmp_path):
    data = module('prepare_data')
    archive = tmp_path/'source.zip'
    digest = fixture_zip(archive, 2)
    with pytest.raises(ValueError, match='5000'):
        data.prepare(archive, tmp_path/'data', expected_sha=digest)
    assert not (tmp_path/'data/dataset.json').exists()


def test_training_config_starts_from_random_weights_and_refuses_finetune_input():
    lib = module('pipeline_lib')
    upstream = {'tts':'vits', 'tts_conf': {'sampling_rate':22050}, 'optim_conf':{'lr':0.0002}}
    config = lib.make_config(upstream, '/data/tokens.txt', batch_bins=1500000)
    assert config.get('init_param') == []
    assert config['num_iters_per_epoch'] * config['max_epoch'] == 1000000
    assert config['g2p'] == 'pyopenjtalk_prosody'
    with pytest.raises(ValueError, match='init_param'):
        lib.make_config({**upstream, 'init_param':['foreign.pth']}, '/data/tokens.txt')


def test_resume_contract_rejects_changed_data_or_hyperparameters(tmp_path):
    lib = module('pipeline_lib')
    config = {'tts':'vits','init_param':[], 'batch_bins':1500000}
    contract = {'archive_sha256':'a', 'token_sha256':'b'}
    lib.freeze_experiment(tmp_path, config, contract)
    lib.freeze_experiment(tmp_path, config, contract)
    with pytest.raises(ValueError, match='contract'):
        lib.freeze_experiment(tmp_path, config, {**contract, 'token_sha256':'changed'})
    with pytest.raises(ValueError, match='contract'):
        lib.freeze_experiment(tmp_path, {**config,'batch_bins':1}, contract)


def test_unowned_training_output_is_not_silently_adopted(tmp_path):
    lib = module('pipeline_lib')
    (tmp_path/'checkpoint.pth').write_bytes(b'another experiment')
    with pytest.raises(ValueError, match='unowned'):
        lib.freeze_experiment(tmp_path, {'init_param':[]}, {'archive_sha256':'a'})


def test_native_chunks_resume_preserve_recovery_backup_and_milestones(tmp_path, monkeypatch):
    """Use an external CLI simulator only for the expensive GPU trainer boundary."""
    import argparse
    import torch
    pipe = module('pipeline')
    # An executable module sees real CLI arguments, persists state, and rejects
    # accidental optimizer reset. The orchestration and filesystem effects are real.
    fake = tmp_path/'cli/espnet2/bin'
    fake.mkdir(parents=True)
    (fake.parent/'__init__.py').touch()
    (fake/'__init__.py').touch()
    (fake/'gan_tts_train.py').write_text('''
import argparse
from pathlib import Path
import torch
p=argparse.ArgumentParser()
p.add_argument('--output_dir',type=Path,required=True)
p.add_argument('--max_epoch',type=int)
p.add_argument('--collect_stats',default='false')
p.add_argument('--resume',default='false')
p.add_argument('--ngpu',required=True)
args,other=p.parse_known_args()
out=args.output_dir
out.mkdir(parents=True,exist_ok=True)
if args.collect_stats == 'true':
 for phase in ['train','valid']:
  (out/phase).mkdir(exist_ok=True)
  (out/phase/'text_shape').write_text('u1 10\\n')
  (out/phase/'speech_shape').write_text('u1 22050\\n')
else:
 assert args.resume == 'true' and args.ngpu == '1'
 checkpoint=out/'checkpoint.pth'
 if checkpoint.exists():
  old=torch.load(checkpoint,weights_only=True)
  assert args.max_epoch > old['reporter']['epoch']
 state={'reporter':{'epoch':args.max_epoch},'model':{'weight':torch.tensor([0.1])},
        'optimizers':[{'state':{0:{'step':torch.tensor(args.max_epoch*1000)}}}]*2}
 torch.save(state,checkpoint)
 torch.save(state['model'],out/f'{args.max_epoch}epoch.pth')
 (out/'config.yaml').write_text('tts: vits\\n')
''')
    monkeypatch.setenv('PYTHONPATH',str(tmp_path/'cli'))
    exp, data = tmp_path/'exp', tmp_path/'data'
    exp.mkdir()
    data.mkdir()
    (data/'tokens.txt').write_text('<blank>\n<unk>\na\n<sos/eos>\n')
    runtime={'torch':'test-version'}
    (exp/'experiment.json').write_text(json.dumps({'contract':{'runtime':runtime}}))
    monkeypatch.setattr(pipe,'environment',lambda *a,**k:runtime)
    monkeypatch.setattr(pipe,'sample',lambda *a,**k:None)
    args=argparse.Namespace(min_free_gb=0,until_epoch=1,chunk_epochs=10,threads=1)
    config={'num_iters_per_epoch':1000,'max_epoch':1000}
    status=tmp_path/'status.json'
    pipe.train(args,tmp_path,exp,data,config,status)
    first=json.loads((exp/'checkpoint-report.json').read_text())
    assert first['epoch']==1 and first['train_batches']==1000
    args.until_epoch=12
    pipe.train(args,tmp_path,exp,data,config,status)
    final=json.loads((exp/'checkpoint-report.json').read_text())
    assert final['epoch']==12 and final['train_batches']==12000
    previous=torch.load(exp/'backup/checkpoint.previous.pth',weights_only=True)
    assert previous['reporter']['epoch']==10
    assert (exp/'milestones/1epoch.pth').is_file()
    assert (exp/'milestones/10epoch.pth').is_file()
    assert len((exp/'progress.jsonl').read_text().splitlines())==3


def test_nonfinite_or_missing_optimizer_state_cannot_be_used_for_resume(tmp_path):
    import torch
    pipe=module('pipeline')
    path=tmp_path/'checkpoint.pth'
    state={'reporter':{'epoch':1},'model':{'weight':torch.tensor([float('nan')])},
           'optimizers':[{'state':{0:{'step':torch.tensor(1000)}}}]*2}
    torch.save(state,path)
    with pytest.raises(ValueError,match='Nonfinite'):
        pipe.inspect_checkpoint(path,1000)
    state['model']['weight']=torch.tensor([0.1])
    state['optimizers'][0]['state'][0]['step']=torch.tensor(1)
    torch.save(state,path)
    with pytest.raises(ValueError,match='optimizer'):
        pipe.inspect_checkpoint(path,1000)


def test_recovery_checkpoint_cannot_be_published_as_inference_weights(tmp_path):
    import torch
    lib=module('pipeline_lib')
    path=tmp_path/'checkpoint.pth'
    torch.save({'model':{'weight':torch.tensor([1.0])},'reporter':{'epoch':1}},path)
    with pytest.raises(ValueError,match='model-only'):
        lib.load_model_state(path)


def test_failed_status_write_does_not_leave_native_trainer_alive(tmp_path,monkeypatch):
    import subprocess
    pipe=module('pipeline')
    children=[]
    original=pipe.subprocess.Popen
    def spawn(*a,**k):
        child=original(*a,**k)
        children.append(child)
        return child
    def disk_full(*a,**k):
        raise OSError('simulated disk full')
    monkeypatch.setattr(pipe.subprocess,'Popen',spawn)
    monkeypatch.setattr(pipe,'write_json',disk_full)
    try:
        with pytest.raises(OSError,match='disk full'):
            pipe.run_native([sys.executable,'-c','import time; time.sleep(30)'],
                            tmp_path/'log',tmp_path/'status')
        assert children[0].poll() is not None
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)


def test_zero_epoch_budget_is_rejected_before_environment_is_touched(tmp_path):
    import subprocess
    result=subprocess.run([sys.executable,str(SOURCE/'pipeline.py'),'train',
                           '--until-epoch','0','--root',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode==2
    assert 'positive' in result.stderr
    assert not (tmp_path/'locks').exists()


def test_local_bundle_never_connects_and_preserves_custom_remote_root(tmp_path):
    import subprocess
    import tarfile
    project=tmp_path/'thor_server'
    project.mkdir()
    (project/'remote.py').write_text('raise RuntimeError("must not connect during local build")\n')
    result=subprocess.run([sys.executable,str(SOURCE/'deploy.py'),'--thor-project',str(project),
                           '--remote-root','/app/basic5000_training'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    output=project/'jsut_basic5000_bundle'
    commands=(output/'REMOTE_COMMANDS.txt').read_text()
    assert 'export JP_TTS_ROOT=/app/basic5000_training' in commands
    manifest=json.loads((output/'manifest.json').read_text())
    archive=output/f'jsut-basic5000-{manifest["revision"]}.tar.gz'
    with tarfile.open(archive) as tar:
        assert {'run.sh','launch.sh','pipeline.py','prepare_data.py','pipeline_lib.py','README.md','PLAN.md'} <= set(tar.getnames())
        assert all('__pycache__' not in name for name in tar.getnames())
        for name,digest in manifest['files'].items():
            assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest
