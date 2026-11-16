import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_snapshots import verify_package


class SnapshotSyncTests(unittest.TestCase):
    def test_refuses_a_package_whose_file_hash_differs_from_remote_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp)
            (package / "model.pth").write_bytes(b"wrong snapshot")
            manifest = {"id": "jsut-580k", "files": {"model.pth": hashlib.sha256(b"expected").hexdigest()}}
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_package(package, manifest)

    def test_accepts_a_package_matching_remote_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp)
            payload = b"expected snapshot"
            (package / "model.pth").write_bytes(payload)
            verify_package(package, {"id": "jsut-580k", "files": {
                "model.pth": hashlib.sha256(payload).hexdigest()}})


if __name__ == "__main__":
    unittest.main()
