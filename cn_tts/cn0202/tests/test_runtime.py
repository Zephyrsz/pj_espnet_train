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
        # Training text is phones already; ESPnet must not convert it again.
        self.assertEqual((config['token_type'],config['g2p'],config['cleaner']),('phn',None,None))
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
            self.assertEqual(meta['g2p'],'g2pw_phrases_v1')
            self.assertIn('phoneme_text',meta['normalization'])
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
            self.assertFalse((exp/'snapshots/cn0202-000500').exists())

    def test_incomplete_optimizer_or_nonfinite_checkpoint_is_rejected(self):
        snap=module('snapshots');import torch
        with tempfile.TemporaryDirectory() as folder:
            exp,data,state=self.fixture(Path(folder))
            state['optimizers'][0]['state'][0]['step']=torch.tensor(499)
            torch.save(state,exp/'checkpoint.pth')
            with self.assertRaisesRegex(ValueError,'optimizer'):
                snap.inspect_checkpoint(exp/'checkpoint.pth',500)
            state['optimizers'][0]['state'][0]['step']=torch.tensor(500)
            state['schedulers'][0]['last_epoch']=0
            torch.save(state,exp/'checkpoint.pth')
            with self.assertRaisesRegex(ValueError,'Scheduler'):
                snap.inspect_checkpoint(exp/'checkpoint.pth',500)



if __name__=='__main__':unittest.main()
