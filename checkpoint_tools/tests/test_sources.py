import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from checkpoint_tools.catalog import Catalog
from checkpoint_tools.registry import Registry
from checkpoint_tools.sources import SnapshotSource


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def package(self, name, value=b'weights'):
        registry = Registry(self.root/name)
        package = self.root/(name+'-package')
        package.mkdir()
        (package/'model.pth').write_bytes(value)
        (package/'config.yaml').write_text('tts: vits\ntoken_list: [a, b]\n')
        (package/'tokens.txt').write_text('a\nb\n')
        registry.import_package(package, 'same-id', name)
        return registry

    def test_packages_mount_read_only_from_registry_or_versions_directory(self):
        registry = self.package('one')
        before = {str(p.relative_to(registry.root)) for p in registry.root.rglob('*')}
        for path in (registry.root, registry.versions):
            source = SnapshotSource(path)
            self.assertEqual(source.list()[0]['id'], 'same-id')
            self.assertEqual(source.materialize('same-id', self.root/'cache'), registry.path('same-id'))
        after = {str(p.relative_to(registry.root)) for p in registry.root.rglob('*')}
        self.assertEqual(before, after)

    def test_catalog_namespaces_identical_version_ids_and_survives_restart(self):
        a, b = self.package('one'), self.package('two', b'other')
        catalog = Catalog(self.root/'app')
        catalog.register(a.root, 'one', 'Experiment One')
        catalog.register(b.root, 'two', 'Experiment Two')
        self.assertNotEqual(catalog.models('one')[0]['files']['model.pth'],
                            catalog.models('two')[0]['files']['model.pth'])
        meta, folder = Catalog(self.root/'app').resolve('two', 'same-id')
        self.assertEqual(meta['experiment_id'], 'two')
        self.assertEqual(folder, b.path('same-id'))

    def test_empty_local_library_does_not_require_config_to_mount_model_packages(self):
        packaged = self.package('training')
        local = Registry(self.root/'app')
        catalog = Catalog(local.root)
        mounted = catalog.register(packaged.versions)

        catalog = Catalog(local.root)
        empty, training = catalog.list()
        self.assertEqual((empty['id'], empty['status'], empty['snapshot_count']), ('local', 'empty', 0))
        self.assertEqual(catalog.models('local'), [])
        self.assertEqual((training['id'], training['status'], training['snapshot_count']),
                         (mounted['id'], 'ready', 1))
        self.assertEqual(catalog.models(mounted['id'])[0]['id'], 'same-id')

    def test_raw_epochs_freeze_only_selected_snapshot_and_resolve_inline_tokens(self):
        train = self.root/'training'; (train/'milestones').mkdir(parents=True)
        (train/'config.yaml').write_text('tts: vits\nnum_iters_per_epoch: 1000\ntoken_list: [a, b]\n')
        (train/'10epoch.pth').write_bytes(b'epoch10')
        (train/'milestones/20epoch.pth').write_bytes(b'epoch20')
        (train/'checkpoint.pth').write_bytes(b'recovery')
        (train/'latest.pth').symlink_to(train/'10epoch.pth')
        source = SnapshotSource(train)
        self.assertEqual([m['id'] for m in source.list()], ['epoch-20', 'epoch-10'])
        self.assertEqual(source.list()[0]['steps'], 20000)
        before = set(train.rglob('*'))
        folder = source.materialize('epoch-20', self.root/'cache')
        self.assertEqual((folder/'model.pth').read_bytes(), b'epoch20')
        self.assertEqual((folder/'tokens.txt').read_text(), 'a\nb\n')
        self.assertEqual(set(train.rglob('*')), before)
        self.assertEqual(len(list((self.root/'cache/versions').iterdir())), 1)

    def test_changed_raw_weight_creates_new_cache_instead_of_reusing_old_model(self):
        train = self.root/'training'; train.mkdir()
        (train/'train.yaml').write_text('tts: vits\ntoken_list: [a]\n')
        weight=train/'1epoch.pth';weight.write_bytes(b'first')
        source=SnapshotSource(train)
        a=source.materialize('epoch-1',self.root/'cache')
        weight.write_bytes(b'second')
        b=source.materialize('epoch-1',self.root/'cache')
        self.assertNotEqual(a,b)
        self.assertEqual((a/'model.pth').read_bytes(),b'first')

    def test_missing_config_is_explicit_and_override_can_bind_same_run_metadata(self):
        train=self.root/'bare';train.mkdir();(train/'500epoch.pth').write_bytes(b'500')
        with self.assertRaisesRegex(ValueError,'config'):
            SnapshotSource(train).list()
        config=self.root/'resolved.yaml';config.write_text('tts: vits\ntoken_list: [a]\n')
        self.assertEqual(SnapshotSource(train,config=config).list()[0]['epoch'],500)

    def test_explicit_raw_config_can_select_epochs_next_to_a_versions_directory(self):
        registry=self.package('mixed')
        (registry.root/'500epoch.pth').write_bytes(b'epoch500')
        config=self.root/'frozen.yaml';config.write_text('tts: vits\ntoken_list: [a]\n')
        source=SnapshotSource(registry.root,config=config)
        self.assertEqual(source.kind,'espnet-epochs')
        self.assertEqual(source.list()[0]['id'],'epoch-500')

    def test_catalog_keeps_raw_and_package_views_of_same_path_distinct(self):
        registry=self.package('mixed')
        (registry.root/'500epoch.pth').write_bytes(b'epoch500')
        config=self.root/'frozen.yaml';config.write_text('tts: vits\ntoken_list: [a]\n')
        catalog=Catalog(self.root/'app')
        raw=catalog.register(registry.root,config=config)
        packaged=catalog.register(registry.root)
        self.assertNotEqual(raw['id'],packaged['id'])
        self.assertEqual(catalog.models(raw['id'])[0]['id'],'epoch-500')
        self.assertEqual(catalog.models(packaged['id'])[0]['id'],'same-id')

    def test_corrupt_package_cannot_be_registered(self):
        registry=self.package('one')
        (registry.path('same-id')/'model.pth').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'integrity'):
            Catalog(self.root/'app').register(registry.versions,'broken')

    def test_refresh_sees_new_snapshots_without_reregistering(self):
        registry=self.package('one')
        catalog=Catalog(self.root/'app');catalog.register(registry.versions,'one')
        package=self.root/'one-package'
        registry.import_package(package,'new-id','New')
        self.assertEqual(len(catalog.models('one')),2)
        registry.path('new-id').rename(registry.versions/'hidden')
        self.assertEqual(next(e for e in catalog.list() if e['id']=='one')['status'],'unavailable')


if __name__=='__main__':unittest.main()
