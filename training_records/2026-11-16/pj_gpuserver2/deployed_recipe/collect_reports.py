#!/usr/bin/env python3
"""Fetch small deployment evidence; never download audio or model weights."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--server-project',type=Path,default=Path('/Users/rgwei/pj/pj_agent/pj_gpuserver2'))
    p.add_argument('--remote-root',default='/app/tts_tr/tr/cn0202');p.add_argument('--name',default='cn0202_vits_phone_v1')
    a=p.parse_args()
    if not a.name.replace('_','').replace('-','').isalnum():p.error('Invalid experiment name')
    names=['reports/'+n for n in ['source-audit.json','environment-check.json','cuda-smoke.json','tests.log','requirements.freeze.txt','pip-check.txt','espnet.commit','constraints.txt','integration-summary.json']]
    names+=['data/cn0202_v1/'+n for n in ['dataset.json','frontend-report.json','tokens.txt','rejected.json']]
    names+=[f'exp/{a.name}/'+n for n in ['train.yaml','config.yaml','experiment.json','environment.json','stats/complete.json','checkpoint-report.json']]
    script='from pathlib import Path; import json; root=Path('+repr(a.remote_root)+'); names='+repr(names)+'; print(json.dumps({n:(root/n).read_text() for n in names if (root/n).is_file()}))'
    spec=importlib.util.spec_from_file_location('cn_evidence_remote',a.server_project/'remote.py')
    remote=importlib.util.module_from_spec(spec);sys.modules[spec.name]=remote;spec.loader.exec_module(remote)
    r=remote.run('python3 -c '+shlex.quote(script),capture=True,check=True,timeout=30)
    rows=json.loads(r.stdout);out=Path(__file__).resolve().parent/'reports/remote'
    for name,content in rows.items():
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(content)
    print(f'Saved {len(rows)} small evidence files to {out}; no audio or weights downloaded.')

if __name__=='__main__':main()
