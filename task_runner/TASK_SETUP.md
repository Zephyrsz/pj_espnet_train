# Thor 训练任务操作说明

在 Thor 的 Bash 终端执行下面的命令。训练入口位于 `/app/jp_tts_tr/task_runner/tts-runner`。更换原始语料或创建另一个日语 VITS 实验，可以直接传启动参数。将原始语料放在 Thor 上，`--source` 填写 Thor 能读取的路径。

## 更换数据目录时怎么选

| 你的情况 | 操作 |
| --- | --- |
| 继续已有实验，只移动了原始 WAV 目录 | 沿用原来的 `--name` 和 `--data-name`，直接执行 `run`。续训读取已预处理的 `data/<data-name>`。 |
| 从新路径重新准备语料，或增删音频、修改转录 | 用新路径设置 `--source`，取新的 `--data-name` 和 `--name`，重新执行 `prepare`。 |
| 用已准备好的同一份数据，从零训练另一个模型 | 用新的 `--name`，沿用 `--data-name`。执行 `prepare` 时沿用该数据集登记的源路径、条数和摘要。 |

`data/<data-name>/dataset.json` 记录了 `source`、`source_utterances` 和 `source_manifest_sha256`。如果换了原始语料路径，即使内容相同，也要用新的数据集名称执行 `prepare`。已有实验的 `wav.scp` 和模型配置保存了绝对路径，续训时要保持部署目录、预处理目录和实验目录的位置。

## 1. 准备语料

下面以 `/app/tts_corpora/voice_v2` 为例。`transcript_utf8.txt` 使用 UTF-8，每行写一个 `ID:日语文本`。

```text
voice_v2/
├── transcript_utf8.txt
└── wav/
    ├── jingshanghe_000001.wav
    ├── jingshanghe_000002.wav
    └── jingshanghe_000003.wav
```

```text
jingshanghe_000001:おはようございます。
jingshanghe_000002:今日はいい天気ですね。
jingshanghe_000003:また明日お会いしましょう。
```

- ID 必须符合 `jingshanghe_` 加数字，与 `wav/` 里同名的 `.wav` 文件一一对应。WAV 文件及其链接目标必须位于语料目录内。
- 音频使用单声道，时长为 0.5 至 30 秒。静音或削波严重的文件会使预处理报错。配方会统一重采样到 22.05 kHz。
- 至少要有三组独立的文本和音频。相同文本或音频会被分到同一组。上面三条仅用于展示格式，实际训练请准备完整语料。

## 2. 计算语料摘要并创建实验

修改下面的 `source_dir`、`data_name` 和 `exp_name`。后两个名称以 `jingshanghe_` 开头，后缀使用字母、数字、下划线或连字符。示例为新语料和新实验分别取名，方便以后用同一批数据开多个实验。

```bash
root=/app/jp_tts_tr/task_runner
runner="$root/tts-runner"
source_dir=/app/tts_corpora/voice_v2
data_name=jingshanghe_voice_v2
exp_name=jingshanghe_voice_v2_vits_01

cd "$root"
df -h .
"$runner" check --name "$exp_name"
```

`check` 检查 CUDA、ESPnet、日语前端和可用磁盘空间。默认磁盘门槛为 20 GB，训练中的检查点、备份和快照也会持续占用磁盘。

下面用已安装的配方计算条数和摘要。摘要覆盖转录中的 ID、文本和 WAV 内容。请在命令成功打印条数与摘要后执行 `prepare`。

```bash
read -r expected_count source_sha256 < <(
  env -u PYTHONPATH PYTHONHOME="$root/runtime" \
    LD_LIBRARY_PATH="$root/runtime/lib" PYTHONNOUSERSITE=1 \
    "$root/runtime/bin/python3.12" -P - "$source_dir" <<'PY'
from pathlib import Path
import sys
from tts_task.__main__ import load_pipeline

load_pipeline()
from prepare_data import inventory_source

source = Path(sys.argv[1])
lines = (source / "transcript_utf8.txt").read_text(encoding="utf-8-sig").splitlines()
count = sum(bool(line.strip()) for line in lines)
rows, digest = inventory_source(source, count)
print(len(rows), digest)
PY
)
printf '%s %s\n' "$expected_count" "$source_sha256"
```

```bash
"$runner" prepare \
  --source "$source_dir" \
  --expected-count "$expected_count" \
  --source-sha256 "$source_sha256" \
  --data-name "$data_name" \
  --name "$exp_name" \
  --batch-bins 1500000
```

`--batch-bins` 是按样本元素数量计的批次预算，示例使用配方默认值。要比较不同预算，可复用已准备的数据，用另一个 `--name` 重新执行 `prepare`。配置写入 `exp/<name>/train.yaml`，同时在 `exp/<name>/experiment.json` 冻结。直接编辑生成的 YAML 会触发配置校验。

## 3. 启动、查看和续训

第一次先跑到第 1 个 epoch。当前配方每个 epoch 为 500 次更新，首次 `run` 会自动收集统计量。

```bash
"$runner" run --name "$exp_name" --data-name "$data_name" --until-epoch 1
```

用同一组名称再次执行 `run` 就会读取该实验的 `checkpoint.pth`。例如，Thor 已安装 `tmux` 时，可以在后台续训到第 10 个 epoch。

```bash
tmux new-session -d -s "$exp_name" \
  "$runner" run --name "$exp_name" --data-name "$data_name" --until-epoch 10
tmux attach -t "$exp_name"
```

在 tmux 中按 `Ctrl+B`，再按 `d` 可退出查看并让任务继续运行。要停止任务，进入会话后按 `Ctrl+C`。下次启动时会从最近写完的检查点恢复。

`--until-epoch` 填累计目标，例如从第 1 个 epoch 继续到第 10 个 epoch。省略该参数时，当前配方会以冻结的 1,200 个 epoch 为目标。可用 `--chunk-epochs` 调整每次启动 ESPnet 时计划跑几个 epoch，默认 10。

```bash
"$runner" status --name "$exp_name"
ls -lh "$root/exp/$exp_name/logs/"
```

`status` 显示任务锁、状态和最近的检查点报告。详细日志写在 `exp/<name>/logs/` 下，统计阶段看 `stats.log`，训练阶段看 `train-to-epoch-*.log`。阶段快照和试听文件分别在 `exp/<name>/snapshots/` 和 `exp/<name>/samples/`。

## 修改模型结构或训练策略

现有入口使用 22.05 kHz 的日语 VITS 配方，并随机初始化权重。命令行支持设置数据集、批次预算和运行目标。要修改学习率、网络结构或每个 epoch 的更新次数，从本地配方的 `make_config()` 入手。换架构、采样率或从预训练权重初始化，还需要调整配方中相应的数据处理、模型和校验逻辑。见 [pipeline_lib.py](recipe/pipeline_lib.py)。

配方修改后，从本地仓库根目录执行 `python3 task_runner/deploy_thor.py --setup-wheel`，用新实验名称执行 `prepare`。发布仍只上传 Linux aarch64 可执行文件，配方 wheel 由 Thor 从该文件提取安装。实验记录里锁定了配方源码的摘要。如果还需要续训旧实验，请保留与它匹配的原配方和运行环境。
