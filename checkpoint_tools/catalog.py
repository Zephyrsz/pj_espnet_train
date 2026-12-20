"""Persistent named experiment mounts; source snapshots remain read-only."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .sources import SnapshotSource, identifier


class Catalog:
    DEFAULT='local'

    def __init__(self,data_root):
        self.root=Path(data_root).expanduser().resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.file=self.root/'experiments.json'

    def _records(self):
        registered=json.loads(self.file.read_text())['experiments'] if self.file.is_file() else []
        return [{'id':self.DEFAULT,'label':'本地模型库','path':str(self.root/'versions')},*registered]

    def _record(self,experiment):
        identifier(experiment)
        for record in self._records():
            if record['id']==experiment:return record
        raise FileNotFoundError(f'Unknown experiment: {experiment}')

    @staticmethod
    def _source(record):
        return SnapshotSource(record['path'],config=record.get('config'),tokens=record.get('tokens'))

    def list(self):
        result=[]
        for record in self._records():
            row={**record,'status':'empty','snapshot_count':0}
            try:
                source=self._source(record)
                count=len(source.list())
                row.update(layout=source.kind,snapshot_count=count,status='ready' if count else 'empty')
            except (ValueError,OSError,KeyError,TypeError) as error:
                row.update(status='unavailable',error=str(error))
            result.append(row)
        return result

    def register(self,path,experiment_id=None,label=None,config=None,tokens=None):
        if not isinstance(path,(str,Path)) or not str(path).strip():raise ValueError('请输入本地训练目录路径。')
        source=SnapshotSource(path,config=config,tokens=tokens)
        if not source.list():raise ValueError('No completed snapshots found in this directory')
        identity={'path':str(source.root)}
        if source.config:identity['config']=str(source.config)
        if source.tokens:identity['tokens']=str(source.tokens)
        automatic=experiment_id is None
        experiment_id=experiment_id or 'run-'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        identifier(experiment_id)
        if experiment_id==self.DEFAULT:raise ValueError('The local experiment ID is reserved')
        label=label or source.root.name
        if not isinstance(label,str) or not label.strip() or len(label)>120:raise ValueError('Label must be 1–120 characters')
        record={**identity,'id':experiment_id,'label':label.strip()}
        with (self.root/'.catalog.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            records=self._records()[1:]
            for current in records:
                same_source=all(current.get(k)==identity.get(k) for k in ('path','config','tokens'))
                if (automatic and same_source) or current['id']==experiment_id:
                    if not same_source:
                        raise ValueError('Experiment ID already points to another directory')
                    return current
            records.append(record)
            with tempfile.NamedTemporaryFile(mode='w',prefix='.catalog-',dir=self.root,delete=False) as out:
                temp=Path(out.name)
                json.dump({'schema_version':1,'experiments':records},out,ensure_ascii=False,indent=2)
            os.replace(temp,self.file)
        return record

    def models(self,experiment=None):
        record=self._record(experiment or self.DEFAULT)
        return [{**meta,'experiment_id':record['id'],'experiment_label':record['label']}
                for meta in self._source(record).list()]

    def resolve(self,experiment,version):
        record=self._record(experiment or self.DEFAULT)
        source=self._source(record)
        meta=source.get(version)
        folder=source.materialize(version,self.root/'source_cache'/record['id'])
        return {**meta,'experiment_id':record['id'],'experiment_label':record['label']},folder
