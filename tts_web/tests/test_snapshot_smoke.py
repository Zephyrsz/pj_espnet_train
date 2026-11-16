import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registry import Registry
import smoke_snapshots


class SnapshotSmokeTests(unittest.TestCase):
    def test_failed_snapshot_is_recorded_instead_of_silently_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / 'package'
            package.mkdir()
            for name in ('model.pth', 'config.yaml', 'tokens.txt'):
                (package / name).write_text('fixture')
            registry = Registry(root / 'data')
            registry.import_package(package, 'jsut-100k', '100k')
            with patch.object(smoke_snapshots.Evaluator, 'synthesize', side_effect=ValueError('bad weights')):
                self.assertFalse(smoke_snapshots.run(registry.root, root / 'report.json'))
            report = json.loads((root / 'report.json').read_text())
            self.assertEqual(len(report['versions']), 1)
            self.assertEqual(report['versions'][0]['version'], 'jsut-100k')
            self.assertIn('bad weights', report['versions'][0]['error'])
