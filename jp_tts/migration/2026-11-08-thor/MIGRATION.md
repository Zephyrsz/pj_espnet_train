# 将 Thor 的 JSUT VITS 训练迁到另一台服务器

本说明对应 `jsut_basic5000_vits_prosody_v1`。远端只做停止训练、读取配置与校验；本文件没有在新服务器实际演练。`remote/` 保存从 Thor 取回的原件，迁移时不要把它当作已经适配新环境的配置。

## 先选迁移方式

| 目标 | 使用哪些权重与状态 | 数据与配置要求 |
| --- | --- | --- |
| 继续原实验 | `checkpoint.pth`，含 G/D 权重、两个 optimizer、scheduler、reporter | 保留同一数据、词表、前端、结构、训练配置；匹配冻结的依赖版本与代码 |
| 从某个 epoch 开新分支或微调 | 明确的 `Nepoch.pth` / milestone / 试听包 `model.pth` | 新建实验并实施权重初始化；optimizer/scheduler 重新开始，不能宣称是原进度恢复 |
| 用新数据从零训练 | 不需要旧模型权重 | 新的数据目录、数据契约、统计、词表与实验配置 |
| 只做试听或 CPU 部署 | 固定权重 + 匹配配置和词表 | 不需要 optimizer；参考项目 `tts_web/` |

完整恢复训练状态也不代表跨 GPU、驱动和数据加载环境逐位复现；当前 checkpoint 没有承诺覆盖所有随机数与数据加载器状态。

## 搬哪些文件

源服务器根目录 `/app/jp_tts_tr`。建议目标服务器先使用相同绝对路径，以减少不可变契约中的路径差异。

1. `scripts/jsut_basic5000-d17a44171cbecf14/`：本次实际运行的配方。已归档在本目录 `remote/recipe/`。
2. `exp/jsut_basic5000_vits_prosody_v1/`：至少 `train.yaml`、`config.yaml`、`experiment.json`、`environment.json`、`stats/`、`checkpoint.pth`、与恢复点对应的 epoch 权重；建议同时保存 `backup/`、`milestones/`、日志与 progress。小文件已取回，权重大文件位置/大小/哈希见 `evidence/large-artifacts.json`，未包含在配方归档中。
3. `data/jsut_basic5000_v1/`：整个已转换的数据目录，包括 `wav_22050/`、`manifest.jsonl`、`dataset.json`、`preparation.json`、`tokens.txt`、train/dev/eval 的 `text/wav.scp/utt2spk/spk2utt`。本地只归档清单和文本，没有复制训练 WAV。
4. `/app/pj_jp_voice/jsut_ver1.1.zip`：原始数据归档，便于从零准备和核对来源；继续已有完整数据训练时脚本不需要重新解压它。原包 SHA-256 见依赖清单。
5. `cache/nltk_data/` 和 OpenJTalk 词典：用于无网启动。路径和文件证据见 `evidence/runtime.json`。若在新环境重新下载，须验证词典版本及前端输出。
6. ESPnet 从官方源码按 commit 重建；Python `.venv`、CUDA 库、Cython `.so` 应在目标平台安装/编译，不直接复制 Thor 二进制。

用 `evidence/large-artifacts.json` 的 SHA-256 校验权重与原始 zip。数据 WAV 的逐条哈希在 `remote/data_metadata/manifest.jsonl`。不要复制正在写入的 checkpoint；本次已停止，恢复点处于静止状态。源服务器暂不删除任何数据。

## 新服务器的环境

训练要求 Linux + 可用 NVIDIA CUDA GPU。Thor 是 ARM64；另一台服务器可能是 x86_64，wheel、驱动和 CUDA 的选择必须按目标平台重新验证。

`dependencies/requirements-thor-observed.txt` 是完整实测冻结记录，包含 NVIDIA 平台包和 editable 路径，不能当成所有服务器通用的一条 pip 安装命令。核心依赖见 `DEPENDENCIES.md`；精确版本与源码定位见 `dependencies/dependencies.json`。

在目标服务器上的示例顺序（安装命令需按 GPU/平台选择）：

```bash
# 只在目标服务器上执行；不会自动启动训练。
mkdir -p /app/jp_tts_tr
cd /app/jp_tts_tr
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/espnet/espnet.git espnet
git -C espnet checkout --detach b5b372ab9e065caf8b4f5ee14436b59ca3f28766

# 从 PyTorch 官方源安装目标平台兼容且相互匹配的 torch / torchaudio。
# 相同 Thor 环境原来使用 2.11.0+cu130，见 remote/environment_scripts/bootstrap_thor.sh。
# 安装成功后用 constraints 固定实际版本，避免安装 ESPnet 时被替换。
python -m pip install -c /path/to/target-platform-constraints.txt \
  -e './espnet[train,tts]' pyopenjtalk psutil
cd espnet/espnet2/gan_tts/vits/monotonic_align
python setup.py build_ext --inplace
```

安装系统编译工具、Python headers、Git 和音频库；核对 CUDA 卷积、矩阵乘、STFT 与反向传播、torchaudio 重采样、Cython monotonic alignment、日语前端。可参考归档的 `remote/environment_scripts/verify_environment.py` / `validate_environment.sh`。旧环境验证脚本还含 smoke 测试，应先读清其输出目录，不能在保留实验上误跑准备/训练。

Thor 的 `nvidia-cusparselt` wheel 曾做过 ARM64 标签修正，脚本和原始记录已归档。这是特定 vendor wheel 的处理，不应在 x86_64 或其他版本上照搬。OpenJTalk/NLTK 资源独立于 pip 依赖，离线迁移要一并准备。

## 同数据、同配置恢复

1. 恢复上述目录，确保旧 `wav.scp`、manifest、`token_list` 指向存在的绝对路径。推荐保持原 root。
2. 核对权重、配方、数据清单和音频哈希；备份新的迁移副本。
3. 固定同一 ESPnet commit，安装训练支持的依赖版本并重建 Cython 扩展。
4. 在新服务器执行 `run.sh check`，确认没有导入另一个 ESPnet checkout。
5. 查看 `experiment.json.contract.runtime`：脚本严格比较 Python/torch/torchaudio/CUDA build 及若干 Python 包版本。同 commit 但不同环境也可能被拒绝，这是预期保护。
6. 如果无法保持旧 runtime，先在新目录建立有记录的迁移分支；明确保存旧契约、变更项和验证结果，再生成迁移契约。不能只关掉 mismatch 检查，不能把修改后的副本称为未经变更的原实验。
7. 确认新目录里的 `checkpoint.pth` 对应所需 epoch，G/D optimizer step 正确且权重有限。不要用 `500epoch.pth` 覆盖 `checkpoint.pth`。
8. 确认无其他训练进程持有同一实验锁，再提交一小段续训，核对 G/D step、loss 和 dev WAV；验证通过后才扩展预算。

当路径和环境契约保持兼容时，目标服务器的命令是：

```bash
export JP_TTS_ROOT=/app/jp_tts_tr
cd "$JP_TTS_ROOT/scripts/jsut_basic5000-d17a44171cbecf14"
bash run.sh status
bash run.sh check
# 592 是本次核验到的完成点；先跑到 593 做迁移验收。
bash run.sh train --until-epoch 593
# 人工检查通过后再提交后续训练；本次操作未执行以下命令。
bash run.sh train --until-epoch 1000
```

迁移到不同根目录并非全局替换一个字符串就能完成：`train.yaml.token_list`、`config.yaml` 的输入/输出/shape 路径、数据 `wav.scp`、manifest 的 `wav`、统计和 frozen contract 都要联动重新生成，相关哈希也要更新并保留来源。数据和代码的冻结哈希是有意设计的，原始归档应保持不变。

## 修改数据或训练参数

| 修改目标 | 实际入口与限制 |
| --- | --- |
| 根目录 | `JP_TTS_ROOT` 或 `--root`。脚本、数据/配置里的绝对路径仍需一致 |
| 实验名 | `--name`；新配置用新名字，不能复用原实验目录 |
| 同一 JSUT 原包的新实验，调整 batch 大小 | `prepare --name 新名字 --batch-bins 数值`。只在准备时设定，不能续训中原地修改冻结值 |
| 训练到多少 epoch | `train --until-epoch N`，不能超过冻结 `max_epoch`（当前 1000） |
| 每段运行多少 epoch | `--chunk-epochs`，默认 10；epoch 内仍是 1000 batch |
| 学习率、网络结构、loss、随机种子、采样率、G2P | 改新配方副本的 `pipeline_lib.py` / 上游配置或数据逻辑，再创建新实验；当前并没有覆盖所有参数的 CLI |
| 更换数据 | `prepare_data.py` 当前写死 JSUT basic5000 zip 结构、5000 条、单说话人、22.05kHz。`--archive` 只是原包入口，不是通用数据加载器 |
| 多实验更换语料 | 现有 `--name` 不改变固定共享数据目录 `data/jsut_basic5000_v1`；须使用新的 root，或先实现可配置数据目录 |
| 新说话人微调 | 当前 `init_param=[]` 且明确禁止预训练初始化；须实现独立微调配方，保持匹配词表/结构，重建 optimizer/scheduler |
| 多说话人 | 需设计 speaker conditioning、真实说话人映射及数据均衡，不能把多人统一标成 JSUT |

更换语料建议先实现数据 adapter，生成 WAV、文本、speaker mapping、manifest、独立 train/dev/eval 与逐文件校验；随后重新生成 token list 和统计，再用新实验做 1 epoch 流程验证。前端或词表改变时不能直接严格加载旧权重。

## 迁移验收

检查安装依赖与本机编译扩展、语料完整性与 split、配置/词表一致、恢复 epoch 与两个 optimizer step、少量真实 G/D 更新、停止后的 checkpoint 可读、固定 dev 句的音频及 CPU RTF。迁移后的完整训练和 iPhone/ONNX/Core ML 导出均未在本次执行。
