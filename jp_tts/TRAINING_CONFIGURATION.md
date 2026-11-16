# JSUT 日语 TTS 远程训练配置

> 2026-11-08 12:57:59 +08 更新：已按用户要求停止 Thor 训练，已核验完整恢复 checkpoint 为 592 epoch / 592,000 batches。以下保留 09:43 检查时点的配置与运行描述；最新状态、实际配方归档、依赖分类和迁移指南见 [Thor 停止与迁移归档](migration/2026-11-08-thor/README.md)。

本文记录 Thor 上 ESPnet JSUT basic5000 VITS 实验的训练配置、数据准备、运行环境和检查点策略。训练进程、配置文件与日志均在远端读取；本地脚本和 experiment contract 用于交叉核对。本文只描述训练配置和检查到的状态，不评价音质，也不表示该模型已达到部署验收标准。

## 检查范围与时间

- 检查时间：2026-11-08 09:43（Thor 系统时间，Asia/Shanghai）。
- 服务器：Thor，Linux ARM64，`aarch64`，内核 `6.8.12-1021-tegra`。
- 实验目录：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1`。
- 数据目录：`/app/jp_tts_tr/data/jsut_basic5000_v1`。
- ESPnet 源码提交：`b5b372ab9e065caf8b4f5ee14436b59ca3f28766`。
- 配置来源：实验冻结配置 `train.yaml`、ESPnet 本次启动生成的 `config.yaml`、`experiment.json`、训练日志和远端运行进程命令行。

## 实验概要

| 项目 | 当前配置 |
|---|---|
| 任务 | 日语单说话人文本转语音（TTS） |
| 模型 | ESPnet VITS，端到端声学模型及内置波形生成器 |
| 训练方式 | 从随机权重开始；不是从预训练模型微调 |
| 语料 | JSUT `basic5000` 子集，单一原始说话人 |
| 文本前端 | `jaconv` 清洗 + `pyopenjtalk_prosody` 音素/韵律前端 |
| 输出音频 | 22,050 Hz，单声道 |
| 训练设备 | Thor 上 1 张 NVIDIA Thor GPU，CUDA 训练；不是 CPU 训练 |
| 精度 | FP32，未启用 AMP |
| 随机种子 | 777 |

此实验验证的是 JSUT 原说话人的固定音色。它不是针对目标人物录音的音色克隆或适配结果。

## 数据集与划分

数据来自只读归档 `/app/pj_jp_voice/jsut_ver1.1.zip`。归档 SHA-256 为 `081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf`，准备流程检查了 ZIP CRC。数据清单与文件校验和保存在数据目录的 `dataset.json` 和 `manifest.jsonl`。

| 划分 | 句数 | 时长 | 用途 |
|---|---:|---:|---|
| train | 4,499 | 21,982.6 秒（约 6.11 小时） | 梯度训练 |
| dev | 250 | 1,183.7 秒（约 0.33 小时） | 训练期间验证、里程碑抽样试听 |
| eval | 251 | 1,233.6 秒（约 0.34 小时） | 留作最终选模后评估，不进入训练与调参 |
| 合计 | 5,000 | 24,400.0 秒（约 6.78 小时） | 仅 JSUT basic5000 |

切分种子为 777，未排除有效句子，音频最短 1.44 秒、最长约 16.37 秒。该语料子集约 6.11 小时训练音频，不应描述为完整 JSUT 数据集训练。

音频以 22,050 Hz 处理。文本 token 清单共 46 个符号，使用音素 token 类型 `phn`。G2P 为 `pyopenjtalk_prosody`，OpenJTalk 词典由已安装的 `pyopenjtalk` 提供。

## VITS 模型结构

训练采用 ESPnet 上游 JSUT VITS 调优配置 `egs2/jsut/tts1/conf/tuning/train_vits.yaml`，冻结后记录于实验 `train.yaml`。主要结构参数如下：

| 组件 | 参数 |
|---|---|
| 生成器 | `vits_generator`；隐藏通道 192；单说话人（未启用 speaker embedding） |
| 文本编码器 | 6 个 block，2 个 attention head，FFN 扩展倍数 4；卷积位置前馈核 3；相对位置编码与相对 self-attention；Swish；Macaron 风格；dropout 0.1 |
| 后验编码器 | kernel 5，16 层，1 个 stack，base dilation 1；dropout 0 |
| Flow | 4 个 flow；kernel 5、4 层；仅使用 flow 均值；dropout 0 |
| 随机时长预测器 | kernel 3，dropout 0.5，4 个 flow，DDS 卷积层数 3 |
| 波形解码器 | 512 通道，kernel 7；上采样倍率 `[8, 8, 2, 2]`、对应核 `[16, 16, 4, 4]`；残差块核 `[3, 7, 11]`，每块 dilation `[1, 3, 5]` |
| 解码器权重归一化 | 启用 |
| 判别器 | HiFi-GAN multi-scale/multi-period；1 个尺度，period `[2, 3, 5, 7, 11]`；scale 分支初始通道 128，period 分支初始通道 32；启用 weight norm，不启用 spectral norm |

VITS 使用生成器/判别器对抗训练，并联合优化频谱、特征匹配、时长和 KL 损失。配置权重为：`lambda_adv=1`、`lambda_mel=45`、`lambda_feat_match=2`、`lambda_dur=1`、`lambda_kl=1`。Mel loss 使用 80 个 mel bins、FFT 1024、hop 256、Hann 窗、`fmin=0`、默认 `fmax`。

特征配置为 `linear_spectrogram`，FFT 1024、hop 256。没有额外特征归一化、pitch 或 energy 提取/归一化。

## 优化与批次

VITS 对生成器和判别器分别使用一个 AdamW 优化器：

| 参数 | 生成器与判别器 |
|---|---|
| 初始学习率 | `0.0002` |
| betas | `(0.8, 0.99)` |
| epsilon | `1e-9` |
| weight decay | `0` |
| scheduler | ExponentialLR，gamma `0.999875` |

日志中的学习率按 epoch 衰减；例如 580 epoch 附近约为 `1.86e-4`。训练配置还包括：

- `num_iters_per_epoch=1000`，每个 epoch 有 1,000 个训练 batch。
- `batch_type=numel`，动态按 `batch_bins=1,500,000` 组成 batch，因此不是固定 utterance batch size。
- 验证使用 `valid_batch_type=numel` 和 `valid_batch_bins=750,000`。
- `accum_grad=1`，无梯度累积；`grad_clip=-1`，不裁剪梯度；`grad_noise=false`。
- 样本长度和 batch 均降序排序；`num_workers=4`。
- FP32；`use_amp=false`；`generator_first=false`。
- 每 50 个 batch 写一次训练日志；TensorBoard 开启，W&B 与 matplotlib 关闭。

## 训练预算与实际启动

冻结配置 `train.yaml` 中的长期上限为 `max_epoch=1000`，即理论上最多 1,000,000 个 batch。但实际通过恢复训练的分段命令运行，当前 ESPnet 命令行显式覆盖为 `--max_epoch 580`。因此本次运行目标是完成到 580 epoch，而不是已经按 1,000 epoch 完成。

检查到的命令关键参数：

```text
python -m espnet2.bin.gan_tts_train
  --config /app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/train.yaml
  --train_data_path_and_name_and_type .../train/text,text,text
  --train_data_path_and_name_and_type .../train/wav.scp,speech,sound
  --valid_data_path_and_name_and_type .../dev/text,text,text
  --valid_data_path_and_name_and_type .../dev/wav.scp,speech,sound
  --ngpu 1 --resume true --max_epoch 580
```

训练由项目的 `run.sh train` / `launch.sh` 流程管理；命令使用 `--resume true` 从 `checkpoint.pth` 恢复。训练脚本在阶段边界验证优化器状态和模型 tensor 有限性，并记录每 10 epoch 的阶段报告。运行配置在分段命令生成的 ESPnet `config.yaml` 中还包含输出目录、NCCL 后端和本次 `ngpu=1` 等运行参数；它与冻结的模型/训练超参数 `train.yaml` 用途不同。

## 快照与恢复策略

- ESPnet 恢复文件：`checkpoint.pth`，包含训练状态及优化器状态，供续训使用，不用于试听导入。
- epoch 模型文件：`Nepoch.pth`，仅含该 epoch 模型权重；训练会保留最近 10 个 epoch 文件。
- 里程碑：1、10、50、100、200、500、1,000 epoch；相应副本存入 `milestones/`，并对 dev 中 5 句做 CUDA 合成抽样。
- 分段训练前保留一个上阶段恢复点副本，避免当前阶段异常导致无法回退。
- 试听服务导入完成的 epoch 权重为独立不可变副本；试听服务使用 CPU，不占用训练 GPU。

请勿把 `latest.pth` 符号链接本身理解为不可变快照：它会随训练推进更新。固定试听版本应使用明确的 `Nepoch.pth` 文件，并在复制后核对哈希。

## Thor 软件与硬件环境

实验冻结环境记录：

| 组件 | 版本/信息 |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| torchaudio | 2.11.0+cu130 |
| CUDA 构建版本 | 13.0 |
| GPU | NVIDIA Thor，SM capability 11.0，约 131.86 GB 显存 |
| ESPnet | `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| soundfile / PyYAML | 0.14.0 / 6.0.3 |
| pyopenjtalk / jaconv | 0.4.1 / 0.5.0 |
| TensorBoard | 2.21.0 |

训练前环境检查要求 CUDA 可用、实验使用的 ESPnet checkout 和提交匹配，并检查对齐依赖与日语前端可初始化。模型的训练配置是 FP32；当前 GPU 利用率观测在约 97%，不等同于模型质量指标。

## 检查时的运行状态

2026-11-08 09:43 左右，远端训练进程仍在运行：

- 当前分段目标：580 epoch。
- 训练日志最后一条进度：580 epoch 的 851–900 / 1,000 batch。
- 最后一个完整保存的 `latest.pth` 指向 `579epoch.pth`，文件约 372.5 MB。
- 因为 580 epoch 尚未结束，该 epoch 的完整固定权重当时尚不可用；应在其完成并保存后再导入试听服务。
- 训练服务没有被本次配置读取操作修改。

日志中生成器和判别器的 batch loss 是过程观测值。它们不能替代 dev/eval 上的文本准确率、听感评审或主观 MOS；eval 划分应留到最终选模时使用。

## 本地与远端文件索引

- 本地训练脚本：`jp_tts/jsut_basic5000/`。
- 训练配置设计说明：`jp_tts/jsut_basic5000/README.md` 与 `PLAN.md`。
- 远端冻结配置：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/train.yaml`。
- 远端本次 ESPnet 运行配置：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/config.yaml`。
- 实验契约与环境记录：`experiment.json`、`environment.json`。
- 训练日志：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/logs/train-to-epoch-580.log`。
- 数据划分摘要：`/app/jp_tts_tr/data/jsut_basic5000_v1/dataset.json`。

