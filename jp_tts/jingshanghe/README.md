# jingshanghe 日语单说话人训练

最新执行报告见 [RUNNING.md](RUNNING.md)。

这是独立于旧 JSUT 实验的新配方。方案、数据量、预算及保存策略见 [PLAN.md](PLAN.md)。原始数据 `/app/pj_jp_voice/jingshanghe` 只读；不加载外部预训练权重。

## 文件职责

| 文件 | 作用 |
| --- | --- |
| `prepare_data.py` | 严格配对原始 WAV/text、源身份检查、重采样、重复分组、train/dev/eval 清单与哈希 |
| `pipeline_lib.py` | 固定模型与优化参数，冻结实验契约 |
| `pipeline.py` | 检查、准备、stats、分段训练/恢复、锁、dev 样本 |
| `snapshots.py` | 试听快照和完整恢复状态的验证、原子保存与不可变校验 |
| `run.sh` / `launch.sh` | Thor 已有独立环境中的前台/后台入口 |
| `deploy.py` | 构建按内容哈希命名的发布包，可选上传；不会自动训练 |
| `tests/test_recipe.py` | 源数据隔离、泄漏防护、契约、恢复、快照和发布包测试 |
| `reports/2026-11-11/` | 本地审计与执行记录；不打包进训练发布版本 |

## 构建/部署

在本地项目根目录运行：

```bash
python3 jp_tts/jingshanghe/deploy.py
# 上传配方需要已有 thor_server 连接配置；不包含账号/密码到发布包。
python3 jp_tts/jingshanghe/deploy.py --deploy
```

输出 `dist/deployment.json` / `REMOTE_COMMANDS.txt` 给出实际不可变发布路径。远端部署后使用那个目录的 `run.sh`；切勿使用旧 JSUT 目录里的脚本。

## Thor 执行顺序

以下在新发布目录执行，训练根目录默认 `/app/jp_tts_tr`：

```bash
bash run.sh check
bash run.sh prepare
bash run.sh stats
bash run.sh train --until-epoch 1
# 核验 500 次 G/D 更新、快照和恢复状态后，后台续训到 400k：
bash launch.sh --until-epoch 800
bash run.sh status
```

第一轮 checkpoint 通过后恢复，不重新随机初始化。`--resume true` 在没有 checkpoint 的全新目录仍为随机开始，已有 checkpoint 则恢复 optimizer/scheduler/reporter。数据与配置冻结后拒绝原地修改；修改参数需要新 `--name jingshanghe_...`，更换语料需新 `--data-name jingshanghe_...` 并适配源数据身份/格式。

## 产物路径

根目录 `/app/jp_tts_tr/exp/jingshanghe_vits_prosody_v1/` 下：

- `checkpoint.pth`：最近完整 epoch 的恢复状态；`backup/checkpoint.previous.pth`：上一分段的备份。
- `Nepoch.pth`：滚动保留最近 6 个 epoch 的模型权重。
- `snapshots/jingshanghe-000500/`：500 次更新的首个试听包；后续按固定更新数命名，内含 model/config/tokens/manifest。
- `recovery/epoch-000001/checkpoint.pth`：500 次更新的完整恢复快照。恢复快照另外保存在 50k、100k、200k、400k、600k。
- `samples/jingshanghe-000500-dev/`：对应快照的 5 条 dev 合成结果及 RTF 报告。
- `train.yaml`、`config.yaml`、`experiment.json`：冻结参数、启动有效参数与严格恢复契约。
- `logs/`、`progress.jsonl`、TensorBoard：指标及运行证据。

独立数据在 `/app/jp_tts_tr/data/jingshanghe_v1/`；状态在 `/app/jp_tts_tr/logs/jingshanghe_vits_prosody_v1.status.json`。`run.sh status` 的外层 checkpoint 报告按分段更新，可能落后于原生每轮写入的 checkpoint。

## 查看/试听/恢复

```bash
bash run.sh status
bash run.sh sample --model /app/jp_tts_tr/exp/jingshanghe_vits_prosody_v1/snapshots/jingshanghe-000500/model.pth --device cpu --count 5
```

运行中的训练持有实验锁。独立试听可直接在现有试听服务中导入 `snapshots/版本/`；本次不自动改动已有 `tts_web` 的版本或页面。读取未写入 manifest 的 `.snapshot-*` 临时目录是不完整快照。

若最新训练状态损坏，先停止对应新实验 supervisor，再把所需 `recovery/epoch-.../checkpoint.pth` 恢复到实验工作目录（建议先做新的实验工作副本）；保持匹配的 config、tokens、stats、数据和源码。model-only 快照不等价于完整恢复状态。已发布快照不覆盖；回退到更早节点再生成分叉快照时应使用新的实验目录，避免与旧快照身份冲突。

模型训练与保存均为 PyTorch `.pth`；ONNX、iPhone CPU/Core ML/ANE 的裁剪、导出和实机性能验收未包含在本训练任务内。

## 本地测试

```bash
tts_web/.venv/bin/python -m unittest discover -s jp_tts/jingshanghe/tests -v
bash -n jp_tts/jingshanghe/run.sh jp_tts/jingshanghe/launch.sh
```

测试使用合成的短 WAV 和边界处的独立 trainer CLI 模拟器；实际 CUDA/GAN 更新必须由 Thor pilot 另行验证。
