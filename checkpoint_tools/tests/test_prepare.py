import json
from pathlib import Path
import tempfile
import unittest

from checkpoint_tools.prepare import prepare
from checkpoint_tools.registry import Registry, digest
from checkpoint_tools.sources import SnapshotSource


class PrepareTests(unittest.TestCase):
    def test_raw_epoch_round_trip_preserves_weight_and_freezes_external_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'run'
            source.mkdir()
            (source/'9epoch.pth').write_bytes(b'full state dict fixture')
            (source/'tokens.txt').write_text('a\nb\n')
            (source/'config.yaml').write_text('tts: vits\ntoken_list: tokens.txt\nnum_iters_per_epoch: 1000\n')
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            meta = prepare(source, 'epoch-9', root/'packages', 'run-9', espnet_commit='explicit-commit')
            folder = Registry(root/'packages').path('run-9')
            self.assertEqual(meta['epoch'], 9)
            self.assertEqual(meta['steps'], 9000)
            self.assertEqual(meta['espnet_commit'], 'explicit-commit')
            self.assertEqual(meta['files']['model.pth'], digest(source/'9epoch.pth'))
            self.assertIn('token_list:\n- a\n- b', (folder/'config.yaml').read_text())
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
            imported = prepare(folder, 'run-9', root/'second', 'copy-9')
            self.assertEqual(imported['files']['model.pth'], meta['files']['model.pth'])
            self.assertEqual(SnapshotSource(root/'second').list()[0]['id'], 'copy-9')
            with self.assertRaises(FileExistsError):
                prepare(source, 'epoch-9', root/'packages', 'run-9')


if __name__ == '__main__':
    unittest.main()
