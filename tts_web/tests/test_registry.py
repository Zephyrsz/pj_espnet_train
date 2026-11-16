import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        from registry import Registry
        self.registry = Registry(self.root / "store")

    def package(self, name, steps):
        path = self.root / name
        path.mkdir()
        (path / "model.pth").write_bytes((name + " weights").encode())
        (path / "config.yaml").write_text("token_list: [a, b]\n")
        (path / "tokens.txt").write_text("a\nb\n")
        (path / "provenance.json").write_text(json.dumps({"steps": steps}))
        return path

    def test_validates_ids_and_prevents_path_escape(self):
        for value in ("../escape", "/absolute", "UPPER", "", "x" * 65):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.registry.get(value)

    def test_imports_immutable_packages_and_lists_by_steps_descending(self):
        for version, steps in (("jsut-100k", 100000), ("jsut-580k", 580000), ("jsut-337k", 337000)):
            self.registry.import_package(self.package(version, steps), version, version)
        self.assertEqual([m["id"] for m in self.registry.list()], ["jsut-580k", "jsut-337k", "jsut-100k"])

    def test_verification_rejects_changed_file(self):
        self.registry.import_package(self.package("model", 100000), "jsut-100k", "100k")
        (self.registry.path("jsut-100k") / "model.pth").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.registry.verify("jsut-100k")

    def test_duplicate_ids_cannot_be_replaced(self):
        package = self.package("model", 100000)
        self.registry.import_package(package, "jsut-100k", "first")
        with self.assertRaises(FileExistsError):
            self.registry.import_package(package, "jsut-100k", "second")
        self.assertEqual(self.registry.get("jsut-100k")["label"], "first")

    def test_manifest_contains_hash_for_every_package_file(self):
        package = self.package("model", 100000)
        meta = self.registry.import_package(package, "jsut-100k", "100k")
        for name in ("model.pth", "config.yaml", "tokens.txt", "provenance.json"):
            self.assertEqual(meta["files"][name], hashlib.sha256((package / name).read_bytes()).hexdigest())

    def test_import_rejects_corrupt_download_before_publishing(self):
        package = self.package("downloaded", 100000)
        manifest = {"id": "jsut-100k", "steps": 100000, "files": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("model.pth", "config.yaml", "tokens.txt")}}
        (package / "manifest.json").write_text(json.dumps(manifest))
        (package / "model.pth").write_bytes(b"truncated download")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.registry.import_package(package, "jsut-100k", "100k")
        self.assertFalse(self.registry.path("jsut-100k").exists())

    def test_import_rejects_unsafe_manifest_filename(self):
        package = self.package("downloaded", 100000)
        (package / "manifest.json").write_text(json.dumps({"files": {"../outside": "a" * 64}}))
        with self.assertRaises(ValueError):
            self.registry.import_package(package, "jsut-100k", "100k")
        self.assertFalse(self.registry.path("jsut-100k").exists())
