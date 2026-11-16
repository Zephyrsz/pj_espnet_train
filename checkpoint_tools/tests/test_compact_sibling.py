import json
from pathlib import Path
import tempfile
import unittest

from checkpoint_tools.inference_weights import ESPNET_COMMIT, FORMAT
from checkpoint_tools.registry import Registry, digest, write_json


class CompactSiblingTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        package = self.root/'input'
        package.mkdir()
        torch.save({'tts.generator.text_encoder.emb.weight': torch.ones(2, 3),
                    'tts.discriminator.weight': torch.ones(9)}, package/'model.pth')
        (package/'config.yaml').write_text('tts: vits\ntoken_list: [a, b]\n')
        (package/'tokens.txt').write_text('a\nb\n')
        write_json(package/'provenance.json', {'espnet_commit': ESPNET_COMMIT, 'epoch': 100})
        self.registry = Registry(self.root/'data')
        self.registry.import_package(package, 'run-100', 'Epoch 100')
        self.source = self.registry.path('run-100')

    def test_export_creates_complete_sibling_and_keeps_source_unchanged(self):
        from checkpoint_tools.compact import export_sibling
        before = {p.name: digest(p) for p in self.source.iterdir()}
        result = export_sibling(self.source)
        destination = self.source.with_name('run-100-infer-fp32')
        self.assertEqual(Path(result['destination']), destination)
        manifest = self.registry.verify(destination.name)
        self.assertEqual(manifest['weights_format'], FORMAT)
        self.assertEqual(manifest['parent_model_sha256'], before['model.pth'])
        self.assertEqual(manifest['files']['config.yaml'], before['config.yaml'])
        self.assertEqual(before, {p.name: digest(p) for p in self.source.iterdir()})
        self.assertTrue((destination/'export.json').is_file())
        self.assertFalse((destination/'versions').exists())
        with self.assertRaises(FileExistsError): export_sibling(self.source)
        with self.assertRaises(ValueError): export_sibling(destination)

    def test_bad_source_or_unsafe_output_never_creates_a_package(self):
        from checkpoint_tools.compact import export_sibling
        with self.assertRaises(ValueError): export_sibling(self.source, '../outside')
        with self.assertRaises(ValueError): export_sibling(self.registry.versions)
        (self.source/'model.pth').write_bytes(b'corrupt')
        with self.assertRaises(ValueError): export_sibling(self.source)
        self.assertFalse(self.source.with_name('run-100-infer-fp32').exists())

    def test_export_turns_nine_snapshots_into_ten_in_same_mounted_directory(self):
        from checkpoint_tools.catalog import Catalog
        from checkpoint_tools.compact import export_sibling
        for index in range(8):
            self.registry.import_package(self.source,f'other-{index}',f'Other {index}')
        catalog=Catalog(self.root/'web')
        catalog.register(self.registry.versions,'training')
        self.assertEqual(len(catalog.models('training')),9)
        result=export_sibling(self.source)
        self.assertEqual(len(catalog.models('training')),10)
        self.assertEqual(Path(result['destination']).parent,self.source.parent)
        self.assertTrue(self.source.is_dir())

    def test_commit_can_come_from_hash_verified_environment_but_conflicts_fail(self):
        from checkpoint_tools.compact import export_sibling
        meta=json.loads((self.source/'manifest.json').read_text())
        meta.pop('espnet_commit')
        write_json(self.source/'environment.json',{'espnet_commit':ESPNET_COMMIT})
        meta['files']['environment.json']=digest(self.source/'environment.json')
        write_json(self.source/'manifest.json',meta)
        result=export_sibling(self.source)
        self.assertEqual(result['manifest']['espnet_commit'],ESPNET_COMMIT)
        write_json(self.source/'environment.json',{'espnet_commit':'different'})
        meta['files']['environment.json']=digest(self.source/'environment.json')
        meta['espnet_commit']=ESPNET_COMMIT
        write_json(self.source/'manifest.json',meta)
        with self.assertRaises(ValueError):export_sibling(self.source,'conflicting')


if __name__ == '__main__': unittest.main()
