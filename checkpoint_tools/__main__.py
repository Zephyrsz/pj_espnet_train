"""python -m checkpoint_tools --help"""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description='ESPnet checkpoint scan / prepare / verify / compact / download')
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ('scan','verify','download-plan','prepare'):
        cmd=commands.add_parser(name)
        cmd.add_argument('--path',type=Path,required=True)
        if name in ('scan','prepare'):
            cmd.add_argument('--config',type=Path)
            cmd.add_argument('--tokens',type=Path)
        if name=='download-plan':
            cmd.add_argument('--versions',nargs='+')
            cmd.add_argument('--output',type=Path,required=True)
        if name=='prepare':
            cmd.add_argument('--version',required=True)
            cmd.add_argument('--output-root',type=Path,required=True)
            cmd.add_argument('--id');cmd.add_argument('--label');cmd.add_argument('--espnet-commit')
    compact=commands.add_parser('compact')
    compact.add_argument('--data-root',type=Path,required=True)
    compact.add_argument('--source',required=True);compact.add_argument('--id',required=True)
    compact.add_argument('--label',required=True)
    download=commands.add_parser('download')
    download.add_argument('--plan',type=Path,required=True)
    download.add_argument('--ssh-host',required=True)
    download.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    if args.command in ('scan','verify'):
        from .sources import SnapshotSource
        result=SnapshotSource(args.path,config=getattr(args,'config',None),tokens=getattr(args,'tokens',None)).list()
        if args.command=='verify':
            from .registry import verify_manifest
            for meta in result:
                if meta['source_layout']=='package':
                    verify_manifest(Path(meta['source_path']),meta)
    elif args.command=='prepare':
        from .prepare import prepare
        result=prepare(args.path,args.version,args.output_root,args.id,args.label,args.config,args.tokens,args.espnet_commit)
    elif args.command=='compact':
        from .registry import Registry
        from .compact import export
        result=export(Registry(args.data_root),args.source,args.id,args.label)
    elif args.command=='download-plan':
        from .transfer import create_plan
        from .registry import write_json
        result=create_plan(args.path,args.versions)
        write_json(args.output,result)
    else:
        from .transfer import download_plan
        result=download_plan(json.loads(args.plan.read_text()),args.destination,ssh_host=args.ssh_host)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
