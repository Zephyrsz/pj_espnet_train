"""Regression tests for source isolation, leakage, and usable immutable snapshots."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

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


def fixture(folder, count=40):
    import numpy as np
    import soundfile as sf
    (folder/'wav').mkdir(parents=True)
    lines, identity = [], []
    for i in range(count):
        uid = f'jingshanghe_{i+1:06d}'
        fs = 44100 if i % 2 else 48000
        text = f'試験{i}です。'
        wave = .2 * np.sin(2*np.pi*(220+i)*np.arange(int(.6*fs))/fs)
        path = folder/'wav'/f'{uid}.wav'
        sf.write(path, wave, fs, subtype='PCM_16')
        lines.append(f'{uid}:{text}')
        identity.append(dict(utt_id=uid, text=text, original_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder/'transcript_utf8.txt').write_text('\n'.join(lines)+'\n')
    return hashlib.sha256(json.dumps(identity,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()

    def test_convert_all_pairs_and_reject_modified_source_and_derived_audio(self):
        data = module('prepare_data')
        import soundfile as sf
        source, out = self.root/'raw', self.root/'derived'
        digest = fixture(source)
        before = (source/'wav/jingshanghe_000001.wav').read_bytes()
        report = data.prepare(source,out,expected_count=40,expected_source_sha256=digest)
        self.assertEqual(report['source_utterances'],40)
        self.assertEqual(sum(v['utterances'] for v in report['splits'].values()),40)
        rows = [json.loads(s) for s in (out/'manifest.jsonl').read_text().splitlines()]
        self.assertEqual({r['split'] for r in rows},{'train','dev','eval'})
        for row in rows:
            info=sf.info(row['wav'])
            self.assertEqual((info.samplerate,info.channels,info.subtype),(22050,1,'PCM_16'))
            self.assertAlmostEqual(info.duration,.6,places=4)
        self.assertEqual((source/'wav/jingshanghe_000001.wav').read_bytes(),before)
        self.assertEqual(data.prepare(source,out,expected_count=40,expected_source_sha256=digest),report)
        text=source/'transcript_utf8.txt'
        original=text.read_text();text.write_text(original.replace('試験0','変更'))
        with self.assertRaisesRegex(ValueError,'Source identity'):
            data.prepare(source,out,expected_count=40,expected_source_sha256=digest)
        text.write_text(original)
        Path(rows[0]['wav']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'checksum'):
            data.verify_dataset(out)

    def test_missing_or_extra_audio_rejected_before_dataset_publication(self):
        data=module('prepare_data');source=self.root/'raw';digest=fixture(source)
        (source/'wav/jingshanghe_000001.wav').unlink()
        with self.assertRaisesRegex(ValueError,'IDs'):
            data.prepare(source,self.root/'out',expected_count=40,expected_source_sha256=digest)
        self.assertFalse((self.root/'out/dataset.json').exists())

    def test_source_directory_cannot_be_used_as_output(self):
        data=module('prepare_data');source=self.root/'raw';digest=fixture(source)
        with self.assertRaisesRegex(ValueError,'separate'):
            data.prepare(source,source/'derived',expected_count=40,expected_source_sha256=digest)
        self.assertFalse((source/'derived').exists())

    def test_existing_unowned_output_is_not_adopted(self):
        data=module('prepare_data');source=self.root/'raw';digest=fixture(source)
        out=self.root/'out';out.mkdir();(out/'foreign.txt').write_text('preserve')
        with self.assertRaisesRegex(ValueError,'unowned'):
            data.prepare(source,out,expected_count=40,expected_source_sha256=digest)
        self.assertEqual((out/'foreign.txt').read_text(),'preserve')

    def test_transitive_text_and_audio_duplicates_cannot_cross_splits(self):
        data=module('prepare_data')
        rows=[dict(utt_id=f'u{i:03d}',text=f'文{i}',original_sha256=f'h{i}',wav_sha256=f'w{i}') for i in range(60)]
        rows[0]['text']=' ＡＢＣ　です。 ';rows[1]['text']='ABC です。'
        rows[2]['original_sha256']=rows[1]['original_sha256']
        rows[3]['wav_sha256']=rows[2]['wav_sha256']
        result=data.assign_splits(rows)
        self.assertEqual(len({result[f'u{i:03d}'] for i in range(4)}),1)
        self.assertEqual(result,data.assign_splits(list(reversed(rows))))
        self.assertEqual(set(result.values()),{'train','dev','eval'})


class ConfigTests(unittest.TestCase):
    def test_new_epoch_frequency_preserves_decay_per_training_update(self):
        lib=module('pipeline_lib')
        upstream={'tts':'vits','tts_conf':{'sampling_rate':22050},'scheduler_conf':{'gamma':.999875},'scheduler2_conf':{'gamma':.999875}}
        config=lib.make_config(upstream,'/new/tokens.txt')
        self.assertEqual(config['num_iters_per_epoch'],500)
        self.assertEqual(config['max_epoch'],1200)
        self.assertAlmostEqual(config['scheduler_conf']['gamma']**2,.999875,places=12)
        self.assertEqual(config['scheduler_conf'],config['scheduler2_conf'])
        self.assertEqual(config['init_param'],[])
        self.assertEqual(config['keep_nbest_models'],6)
        with self.assertRaisesRegex(ValueError,'init_param'):
            lib.make_config({**upstream,'init_param':['foreign.pth']},'/new/tokens.txt')

    def test_contract_refuses_changed_configuration(self):
        lib=module('pipeline_lib')
        with tempfile.TemporaryDirectory() as folder:
            lib.freeze_experiment(folder,{'max_epoch':1200},{'source':'a'})
            with self.assertRaisesRegex(ValueError,'contract'):
                lib.freeze_experiment(folder,{'max_epoch':1000},{'source':'a'})


class SnapshotTests(unittest.TestCase):
    def fixture(self,root):
        import torch,yaml
        exp=root/'exp';data=root/'data';exp.mkdir();data.mkdir()
        (data/'tokens.txt').write_text('<blank>\n<unk>\na\n<sos/eos>\n')
        (exp/'config.yaml').write_text(yaml.safe_dump({'token_list':'/remote/tokens.txt','tts':'vits','resume':True,'init_param':[]}))
        (exp/'experiment.json').write_text(json.dumps({'contract':{'initialization':'random'}}))
        (exp/'environment.json').write_text('{}')
        model={'tts.generator.weight':torch.tensor([.25]),'tts.discriminator.weight':torch.tensor([.5])}
        state={'model':model,'reporter':{'epoch':1},'optimizers':[{'state':{0:{'step':torch.tensor(500)}}} for _ in range(2)],'schedulers':[{'last_epoch':1},{'last_epoch':1}],'scaler':None}
        torch.save(model,exp/'1epoch.pth');torch.save(state,exp/'checkpoint.pth')
        return exp,data,state

    def test_snapshot_is_portable_immutable_and_keeps_separate_full_recovery(self):
        snap=module('snapshots')
        import torch,yaml
        with tempfile.TemporaryDirectory() as folder:
            exp,data,state=self.fixture(Path(folder))
            out=snap.publish_snapshot(exp,data,epoch=1,iters=500,save_recovery=True)
            meta=json.loads((out/'manifest.json').read_text())
            self.assertEqual((meta['epoch'],meta['steps']),(1,500))
            self.assertEqual(yaml.safe_load((out/'config.yaml').read_text())['token_list'],['<blank>','<unk>','a','<sos/eos>'])
            self.assertFalse(yaml.safe_load((out/'config.yaml').read_text())['resume'])
            self.assertFalse((out/'checkpoint.pth').exists())
            recovery=Path(meta['recovery_checkpoint']['path'])
            self.assertEqual(torch.load(recovery,weights_only=True)['reporter']['epoch'],1)
            old=recovery.read_bytes();(exp/'checkpoint.pth').write_bytes(b'future checkpoint')
            self.assertEqual(recovery.read_bytes(),old)
            for name,digest in meta['files'].items():self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),digest)
            self.assertEqual(snap.publish_snapshot(exp,data,epoch=1,iters=500,save_recovery=True),out)
            (out/'model.pth').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'integrity'):
                snap.publish_snapshot(exp,data,epoch=1,iters=500,save_recovery=True)

    def test_snapshot_rejects_weights_from_wrong_epoch(self):
        snap=module('snapshots');import torch
        with tempfile.TemporaryDirectory() as folder:
            exp,data,state=self.fixture(Path(folder))
            torch.save({'tts.generator.weight':torch.tensor([7.])},exp/'1epoch.pth')
            with self.assertRaisesRegex(ValueError,'match'):
                snap.publish_snapshot(exp,data,epoch=1,iters=500,save_recovery=True)
            self.assertFalse((exp/'snapshots/jingshanghe-000500').exists())

    def test_incomplete_optimizer_or_nonfinite_checkpoint_is_rejected(self):
        snap=module('snapshots');import torch
        with tempfile.TemporaryDirectory() as folder:
            exp,data,state=self.fixture(Path(folder))
            state['optimizers'][0]['state'][0]['step']=torch.tensor(499)
            torch.save(state,exp/'checkpoint.pth')
            with self.assertRaisesRegex(ValueError,'optimizer'):
                snap.inspect_checkpoint(exp/'checkpoint.pth',500)


class OrchestrationTests(unittest.TestCase):
    def test_native_resume_keeps_optimizer_steps_and_automatically_publishes_snapshots(self):
        import argparse,os,torch
        from unittest.mock import patch
        pipe=module('pipeline')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);exp=root/'exp';data=root/'data';exp.mkdir();data.mkdir()
            cli=root/'cli/espnet2/bin';cli.mkdir(parents=True)
            (cli.parent/'__init__.py').touch();(cli/'__init__.py').touch()
            (cli/'gan_tts_train.py').write_text('''
import argparse,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output_dir',type=Path);p.add_argument('--max_epoch',type=int)
p.add_argument('--collect_stats',default='false');p.add_argument('--resume',default='false');p.add_argument('--ngpu')
a,_=p.parse_known_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
if a.collect_stats=='true':
 for split in ['train','valid']:
  (out/split).mkdir(exist_ok=True);(out/split/'text_shape').write_text('u1 10\\n');(out/split/'speech_shape').write_text('u1 22050\\n')
else:
 assert a.resume=='true' and a.ngpu=='1'
 path=out/'checkpoint.pth'
 if path.exists():assert torch.load(path,weights_only=True)['reporter']['epoch']<a.max_epoch
 state={'reporter':{'epoch':a.max_epoch},'model':{'weight':torch.tensor([float(a.max_epoch)])},
 'optimizers':[{'state':{0:{'step':torch.tensor(a.max_epoch*500)}}} for _ in range(2)],
 'schedulers':[{'last_epoch':a.max_epoch} for _ in range(2)],'scaler':None}
 torch.save(state,path);torch.save(state['model'],out/f'{a.max_epoch}epoch.pth')
 (out/'config.yaml').write_text('tts: vits\\nresume: true\\n')
''')
            runtime={'torch':'test'}
            (exp/'experiment.json').write_text(json.dumps({'contract':{'runtime':runtime}}))
            (exp/'environment.json').write_text('{}')
            (data/'tokens.txt').write_text('<blank>\n<unk>\na\n<sos/eos>\n')
            args=argparse.Namespace(min_free_gb=0,until_epoch=1,chunk_epochs=10,threads=1)
            config={'num_iters_per_epoch':500,'max_epoch':1200}
            with patch.dict(os.environ,{'PYTHONPATH':str(root/'cli')}), patch.object(pipe,'environment',return_value=runtime), patch.object(pipe,'sample'):
                pipe.train(args,root,exp,data,config,root/'status.json')
                args.until_epoch=12
                pipe.train(args,root,exp,data,config,root/'status.json')
            state=torch.load(exp/'checkpoint.pth',weights_only=True)
            self.assertEqual(state['reporter']['epoch'],12)
            self.assertEqual(state['optimizers'][0]['state'][0]['step'].item(),6000)
            self.assertEqual(torch.load(exp/'backup/checkpoint.previous.pth',weights_only=True)['reporter']['epoch'],10)
            for steps in [500,1000,5000]:
                self.assertTrue((exp/'snapshots'/f'jingshanghe-{steps:06d}'/'manifest.json').is_file())
            self.assertEqual(torch.load(exp/'recovery/epoch-000001/checkpoint.pth',weights_only=True)['reporter']['epoch'],1)

    def test_new_recipe_cannot_target_old_jsut_experiment(self):
        import subprocess
        pipe=module('pipeline')
        with tempfile.TemporaryDirectory() as folder:
            run=subprocess.run([sys.executable,str(SOURCE/'pipeline.py'),'train','--name','jsut_basic5000_vits_prosody_v1','--root',folder],capture_output=True,text=True)
            self.assertEqual(run.returncode,2)
            self.assertFalse((Path(folder)/'locks').exists())

    def test_bundle_is_self_contained_and_excludes_audit_reports(self):
        import subprocess,tarfile
        deploy=SOURCE/'deploy.py'
        self.assertTrue(deploy.is_file(),'Missing deployment implementation')
        with tempfile.TemporaryDirectory() as folder:
            project=Path(folder)/'connector';project.mkdir()
            (project/'remote.py').write_text('raise RuntimeError("must not connect")\n')
            output=Path(folder)/'bundle'
            run=subprocess.run([sys.executable,str(deploy),'--thor-project',str(project),'--output',str(output)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            manifest=json.loads((output/'manifest.json').read_text())
            with tarfile.open(output/f'jingshanghe-{manifest["revision"]}.tar.gz') as tar:
                names=tar.getnames()
                self.assertTrue({'pipeline.py','snapshots.py','prepare_data.py','pipeline_lib.py','run.sh','launch.sh','PLAN.md','README.md'}<=set(names))
                self.assertFalse(any(n.startswith(('reports/','dist/','__pycache__/')) for n in names))
                for name,digest in manifest['files'].items():
                    self.assertEqual(hashlib.sha256(tar.extractfile(name).read()).hexdigest(),digest)


if __name__=='__main__':unittest.main()
