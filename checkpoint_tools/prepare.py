"""Freeze one raw completed epoch as an immutable, fully described model package."""
import json
from pathlib import Path
import tempfile

from .registry import Registry, write_json
from .sources import SnapshotSource


def prepare(path,version,output_root,destination_id=None,label=None,config=None,tokens=None,espnet_commit=None):
    source=SnapshotSource(path,config=config,tokens=tokens)
    meta=source.get(version)
    registry=Registry(output_root)
    destination_id=destination_id or version
    if registry.path(destination_id).exists():raise FileExistsError(f'Version already exists: {destination_id}')
    if source.kind=='packages':
        return registry.import_package(Path(meta['source_path']),destination_id,label or meta['label'])
    with tempfile.TemporaryDirectory(prefix='.prepare-',dir=registry.root) as temp:
        materialized=source.materialize(version,Path(temp)/'freeze')
        provenance=json.loads((materialized/'provenance.json').read_text())
        if espnet_commit:provenance['espnet_commit']=espnet_commit
        write_json(materialized/'provenance.json',provenance)
        # Rebuild only the temporary manifest after adding explicit user provenance.
        (materialized/'manifest.json').unlink()
        return registry.import_package(materialized,destination_id,label or meta['label'])
