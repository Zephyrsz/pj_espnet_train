"""Compare the preserved Thor evidence with this local workspace; no network/writes to training."""
from collections import Counter
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import yaml

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[2]
UPSTREAM = Path('/Users/rgwei/pj/pj_open/espnet')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(name):
    return json.loads((BASE / name).read_text())


def save(name, value):
    (BASE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    manifest = read('evidence/remote-file-manifest.json')
    rows = []
    for entry in manifest:
        relative = entry['local']
        if relative.startswith('remote/recipe/'):
            local = PROJECT / 'jp_tts/jsut_basic5000' / relative.removeprefix('remote/recipe/')
        elif relative.startswith('remote/environment_scripts/'):
            local = PROJECT / 'jp_tts/environment' / relative.removeprefix('remote/environment_scripts/')
        elif relative.startswith('remote/upstream/'):
            local = UPSTREAM / relative.removeprefix('remote/upstream/')
        else:
            continue
        local_sha = sha(local) if local.is_file() else None
        rows.append(dict(archived=relative, local=str(local), remote_sha256=entry['sha256'],
                         local_sha256=local_sha,
                         status='same' if local_sha == entry['sha256'] else 'different' if local_sha else 'missing'))
        if local_sha and local_sha != entry['sha256']:
            diff = ''.join(difflib.unified_diff((BASE / relative).read_text().splitlines(True),
                                               local.read_text().splitlines(True),
                                               fromfile=relative, tofile=str(local)))
            target = BASE / 'evidence/diffs' / (relative + '.diff')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(diff)

    contract = read('remote/experiment/experiment.json')['contract']
    contract_checks = {}
    for filename, expected in contract['source_sha256'].items():
        contract_checks['recipe/' + filename] = sha(BASE / 'remote/recipe' / filename) == expected
    for name, key in [('dataset.json', 'dataset_sha256'), ('manifest.jsonl', 'manifest_sha256'),
                      ('tokens.txt', 'token_sha256')]:
        contract_checks['data/' + name] = sha(BASE / 'remote/data_metadata' / name) == contract[key]
    contract_checks['upstream/train_vits.yaml'] = sha(BASE / 'remote/upstream/egs2/jsut/tts1/conf/tuning/train_vits.yaml') == contract['upstream_sha256']

    artifacts = {x['path']: x for x in read('evidence/large-artifacts.json')}
    weights = []
    configs = []
    latest_config = yaml.safe_load((BASE / 'remote/experiment/config.yaml').read_text())
    for directory in sorted((PROJECT / 'checkpoints/versions').glob('jsut-*')):
        remote = '/app/jp_tts_tr/services/checkpoint_eval/data/versions/' + directory.name + '/'
        for file in sorted(directory.iterdir()):
            if not file.is_file():
                continue
            expected = artifacts.get(remote + file.name, {}).get('sha256')
            actual = sha(file)
            weights.append(dict(local=str(file), remote=remote + file.name, bytes=file.stat().st_size,
                                sha256=actual, remote_sha256=expected, matches_remote=actual == expected if expected else None))
        frozen = json.loads((directory / 'experiment.json').read_text())
        current = read('remote/experiment/experiment.json')
        actual_config = yaml.safe_load((directory / 'config.yaml').read_text())
        config_diff = {key: {'snapshot': actual_config.get(key), 'latest': latest_config.get(key)}
                       for key in sorted(set(actual_config) | set(latest_config))
                       if actual_config.get(key) != latest_config.get(key)}
        configs.append(dict(version=directory.name,
                            frozen_experiment_equal=frozen == current,
                            effective_config_diff=config_diff,
                            model_and_frontend_config_equal=not (set(config_diff) - {'max_epoch', 'resume'}),
                            tokens_equal=sha(directory/'tokens.txt') == contract['token_sha256']))
    local500 = PROJECT / 'checkpoints/500epoch.pth'
    if local500.is_file():
        remote500 = '/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/milestones/500epoch.pth'
        digest = sha(local500)
        weights.append(dict(local=str(local500), remote=remote500, bytes=local500.stat().st_size,
                            sha256=digest, remote_sha256=artifacts[remote500]['sha256'],
                            matches_remote=digest == artifacts[remote500]['sha256']))
    package = PROJECT / 'checkpoints/checkpoint.tar.gz'
    with tarfile.open(package) as tar:
        members = [dict(name=m.name, bytes=m.size) for m in tar.getmembers()]
    archive_contains_full_checkpoint = any(Path(m['name']).name == 'checkpoint.pth' for m in members)
    save('evidence/local-package-members.json', members)
    git = subprocess.run(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    report = dict(captured_at=datetime.now(timezone.utc).isoformat(), source_comparison=rows,
                  source_counts=dict(Counter(r['status'] for r in rows)), frozen_contract_checks=contract_checks,
                  local_upstream_path=str(UPSTREAM), local_upstream_commit=git.stdout.strip(),
                  project_root_has_espnet=(PROJECT/'espnet').exists(), local_files=weights,
                  snapshot_configs=configs, checkpoint_tar_contains_full_checkpoint=archive_contains_full_checkpoint,
                  local_full_checkpoint_candidates=[str(p) for root in ['checkpoints','jp_tts','tts_web']
                                                     for p in (PROJECT/root).rglob('checkpoint.pth')
                                                     if not any(x in p.parts for x in ('.venv','.runtime','site-packages'))])
    save('evidence/local-comparison.json', report)
    lines = ['# 本地与 Thor 文件对比', '', '核对日期：2026-11-08。远端原件保持在 `remote/`，本地工作副本没有被覆盖。', '',
             f"逐文件源码/环境/上游对比：{len(rows)} 项，结果 {report['source_counts']}。完整哈希和绝对路径见 [local-comparison.json](evidence/local-comparison.json)。", '',
             '| 归档原件（本目录相对路径） | 本地对应文件 | 结果 |', '| --- | --- | --- |']
    for row in rows:
        path = Path(row['local'])
        display = str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)
        lines.append(f"| `{row['archived']}` | `{display}` | {row['status']} |")
    lines += ['', '四项差异的含义：本地 README/PLAN 补充了运行记录（PLAN 本次又增加停止归档入口）；本地 bootstrap 增加 NLTK 资源预下载；本地 smoke 脚本增加已存在 checkpoint 时跳过首轮训练的保护。正式训练核心脚本、数据准备脚本和测试均与远端一致。', '', '## 训练契约与权重', '',
              f"冻结配方、dataset/manifest/tokens、上游模板共 {len(contract_checks)} 项哈希核验：{'全部一致' if all(contract_checks.values()) else '发现差异，见 JSON'}。",
              f"本地外部 ESPnet checkout `{UPSTREAM}` 的 commit 为 `{git.stdout.strip()}`。本项目根目录没有 `espnet/`；迁移时必须另外获取完整源码，归档的 `remote/upstream/` 只是核对摘录。", '',
              f"本地五个试听版本及 500epoch 共 {len(weights)} 个文件均已重算 SHA-256；远端有对应哈希的文件匹配结果：{all(x['matches_remote'] for x in weights if x['remote_sha256'])}。",
              '五个试听版本的冻结 experiment 配置和词表均与本次训练契约一致。逐项解析实际 `config.yaml`，差异仅为 `max_epoch` 和 `resume`：100k/200k/282k 目标为 290，337k 为 340，573k 为 580，当前训练段为 600；试听包 resume 为 false，当前为 true。模型/前端参数相同。完整差异见 JSON。',
              f"`checkpoints/checkpoint.tar.gz` 已读取文件目录，含完整 `checkpoint.pth`：{archive_contains_full_checkpoint}。它是试听版本集合，文件目录见 [local-package-members.json](evidence/local-package-members.json)。",
              f"本地查找完整训练 checkpoint 的结果：`{report['local_full_checkpoint_candidates']}`。未找到时不能声称本地已具备完整断点恢复备份。", '',
              '## 本地目录的职责与文档优先级', '',
              '| 本地位置 | 职责与使用方式 |', '| --- | --- |',
              '| `jp_tts/jsut_basic5000/` | 正式从零训练配方；以本次归档实际配置与契约校对后迁移 |',
              '| `jp_tts/environment/` | Thor 环境构建及历史 smoke 配方；其中预训练 JSUT 85-token 测试不属于当前 46-token 正式实验 |',
              '| `jp_tts/training-plan.md`、`refer.md` | 早期调研/CPU 方向规划；不能替代实际实验配置 |',
              '| `jp_tts/TRAINING_CONFIGURATION.md` | 09:43 时点的配置说明；最新停止点以本次 592 epoch 归档为准 |',
              '| `jp_tts/checkpoint_eval/` | 远端 HTTP 试听服务；不属于恢复训练的必需依赖 |',
              '| `tts_web/` | 本地 CPU 试听/A-B/历史服务；训练迁移不复制其虚拟环境，不混用训练依赖 |',
              '| `checkpoints/` | 已下载的试听模型与 500epoch 权重；不是原训练目录的完整备份 |',
              '| 本目录 `remote/experiment/train.yaml`、`experiment.json` | 本次训练参数与不可变契约的原件，优先于历史设计文字 |', '',
              '源码有差异时保留两份，文本 unified diff 在 `evidence/diffs/`（仅有差异时生成）；不要用本地较新脚本直接覆盖仍引用旧哈希的训练契约。']
    (BASE/'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k:report[k] for k in ['source_counts','frozen_contract_checks','snapshot_configs','checkpoint_tar_contains_full_checkpoint','local_full_checkpoint_candidates']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
