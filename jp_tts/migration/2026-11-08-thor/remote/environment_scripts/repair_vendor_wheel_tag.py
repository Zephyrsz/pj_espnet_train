"""Normalize NVIDIA's incorrect sbsa wheel metadata after verifying ELF arch.

The 0.8.0 aarch64 wheel has Tag: py3-none-manylinux2014_sbsa internally.
Only packaging metadata is changed. The shared library remains byte-identical.
"""
import base64
import csv
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import struct


def main():
    dist = md.distribution('nvidia-cusparselt-cu13')
    assert dist.version == '0.8.0' and platform.machine() == 'aarch64'
    files = list(dist.files)
    wheel_rel = next(f for f in files if str(f).endswith('.dist-info/WHEEL'))
    record_rel = next(f for f in files if str(f).endswith('.dist-info/RECORD'))
    library_rel = next(f for f in files if str(f).endswith('/libcusparseLt.so.0'))
    library = dist.locate_file(library_rel)
    with library.open('rb') as f:
        header = f.read(20)
    assert header[:6] == b'\x7fELF\x02\x01', 'Expected 64-bit little endian ELF'
    assert struct.unpack('<H', header[18:20])[0] == 183, 'Expected AArch64 ELF'
    wheel_path = dist.locate_file(wheel_rel)
    original = wheel_path.read_text()
    old = 'Tag: py3-none-manylinux2014_sbsa'
    new = 'Tag: py3-none-manylinux2014_aarch64'
    if old not in original:
        assert new in original, 'Unexpected vendor WHEEL metadata'
        print('Vendor platform tag already valid.')
        return
    artifact_dir = Path('/app/jp_tts_tr/artifacts')
    artifact_dir.mkdir(exist_ok=True)
    (artifact_dir / 'cusparselt-WHEEL.original').write_text(original)
    before = hashlib.file_digest(library.open('rb'), 'sha256').hexdigest()
    patched = original.replace(old, new).encode()
    wheel_path.write_bytes(patched)
    record_path = dist.locate_file(record_rel)
    with record_path.open(newline='') as f:
        rows = list(csv.reader(f))
    digest = base64.urlsafe_b64encode(hashlib.sha256(patched).digest()).rstrip(b'=').decode()
    for row in rows:
        if row[0] == str(wheel_rel):
            row[1:] = ['sha256=' + digest, str(len(patched))]
    with record_path.open('w', newline='') as f:
        csv.writer(f).writerows(rows)
    after = hashlib.file_digest(library.open('rb'), 'sha256').hexdigest()
    assert before == after
    report = dict(package=dist.metadata['Name'], version=dist.version,
                  old_tag=old, corrected_tag=new, elf_machine='AArch64 (183)',
                  shared_library_sha256=after, binary_unchanged=True,
                  modified_files=[str(wheel_rel), str(record_rel)])
    (artifact_dir / 'cusparselt-tag-repair.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
