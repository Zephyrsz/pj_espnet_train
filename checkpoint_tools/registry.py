"""Immutable local snapshot packages with SHA-256 verification."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from functools import lru_cache


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=2048)
def _cached_digest(path,size,mtime,ctime,inode):
    value=digest(path)
    after=Path(path).stat()
    if (after.st_size,after.st_mtime_ns,after.st_ctime_ns,after.st_ino)!=(size,mtime,ctime,inode):
        raise ValueError(f'File changed during integrity check: {path}')
    return value


def cached_digest(path):
    path=Path(path);stat=path.stat()
    return _cached_digest(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def verify_manifest(folder, meta, cached=False):
    """Validate a published package without creating any files in its source."""
    files = meta.get('files')
    if not isinstance(files, dict) or not {'model.pth','config.yaml','tokens.txt'}.issubset(files):
        raise ValueError('Incomplete model package manifest')
    for name, expected in files.items():
        if (not isinstance(name,str) or Path(name).name != name or '\\' in name
                or not isinstance(expected,str) or not re.fullmatch(r'[a-f0-9]{64}',expected)
                or (folder/name).is_symlink() or not (folder/name).is_file()
                or (cached_digest(folder/name) if cached else digest(folder/name)) != expected):
            raise ValueError(f'Model integrity check failed: {folder.name}/{name}')
    return meta


class Registry:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.versions = self.root / "versions"
        self.versions.mkdir(parents=True, exist_ok=True)
        (self.root / "runs").mkdir(exist_ok=True)

    def path(self, version):
        if not isinstance(version, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", version):
            raise ValueError("Invalid version ID; use lowercase letters, digits, _ or -")
        return self.versions / version

    def get(self, version):
        folder = self.path(version)
        manifest = folder / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Unknown model version: {version}")
        meta = json.loads(manifest.read_text())
        if meta.get("id") != version or not isinstance(meta.get("files"), dict):
            raise ValueError(f"Invalid model manifest: {version}")
        return meta

    def list(self):
        result = []
        for folder in self.versions.iterdir():
            if folder.is_dir() and not folder.name.startswith(".") and (folder / "manifest.json").is_file():
                result.append(self.verify(folder.name))
        return sorted(result, key=lambda m: (int(m.get("steps", 0)), m["id"]), reverse=True)

    def verify(self, version):
        meta = self.get(version)
        return verify_manifest(self.path(version), meta)

    @contextmanager
    def _import_lock(self):
        with (self.root / ".import.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def import_package(self, package, version, label):
        destination = self.path(version)
        source = Path(package).resolve(strict=True)
        if not source.is_dir():
            raise ValueError("Package must be a directory")
        required = ("model.pth", "config.yaml", "tokens.txt")
        if any(not (source / name).is_file() for name in required):
            raise ValueError("Package must contain model.pth, config.yaml, and tokens.txt")
        details = {}
        manifest = source / "manifest.json"
        expected_files = None
        if manifest.is_file():
            details = json.loads(manifest.read_text())
            expected_files = details.get("files")
            if not isinstance(expected_files, dict) or not set(required).issubset(expected_files):
                raise ValueError("Incomplete model package manifest")
            for name, expected in expected_files.items():
                if (not isinstance(name, str) or Path(name).name != name
                        or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected)
                        or not (source / name).is_file()):
                    raise ValueError("Invalid model package manifest")
        provenance = source / "provenance.json"
        if provenance.is_file():
            details.update(json.loads(provenance.read_text()))
        with self._import_lock():
            if destination.exists():
                raise FileExistsError(f"Version already exists and cannot be replaced: {version}")
            staging = Path(tempfile.mkdtemp(prefix=".import-", dir=self.versions))
            try:
                files = {}
                for item in source.iterdir():
                    if item.is_file() and item.name != "manifest.json":
                        shutil.copyfile(item, staging / item.name)
                        files[item.name] = digest(staging / item.name)
                if expected_files is not None and any(files.get(name) != sha for name, sha in expected_files.items()):
                    raise ValueError(f"Model integrity check failed: {version}")
                metadata = {**details, "id": version, "label": label, "created_at": datetime.now(timezone.utc).isoformat(),
                            "files": files}
                if "steps" not in metadata:
                    match = re.search(r"(\d+)k", version)
                    metadata["steps"] = int(match.group(1)) * 1000 if match else 0
                write_json(staging / "manifest.json", metadata)
                os.rename(staging, destination)
                return self.verify(version)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
