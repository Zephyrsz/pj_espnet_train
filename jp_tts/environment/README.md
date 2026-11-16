# Thor 日语 TTS 训练环境

日期：2026-10-28。远端根目录：`/app/jp_tts_tr`。

本目录保存远端环境的重建、校验和 JSUT 流程验证脚本。连接仍使用
`/Users/rgwei/pj/pj_agent/thor_server/remote.py` 和该目录的 `connect.cfg`；
训练目录和本目录均不保存 SSH 密码。

## 已验证环境

| 项目 | 实际配置 |
|---|---|
| 系统 | Ubuntu 24.04.4 LTS，AArch64 |
| 训练 GPU | NVIDIA Thor，compute capability 11.0 |
| Python | 3.12.3，独立 `.venv` |
| PyTorch / torchaudio | 2.11.0+cu130 / 2.11.0+cu130 |
| CUDA runtime / cuDNN | 13.0 / 9.19.0 |
| ESPnet | commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` |
| ESPnet 包内版本号 | `202611`；以 commit 为代码定位依据 |
| 日语前端 | pyopenjtalk 0.4.1、jaconv 0.5.0 |
| VITS 对齐 | 已编译 AArch64 Cython 扩展 |

已执行：`pip check`、CUDA 卷积/矩阵乘法/STFT 与反向传播、
torchaudio 重采样、日语重音音素化、GAN-TTS CLI、完整 JVS VITS 配置的
合成数据 G/D 参数更新及真实 JSUT 数据训练。安装没有更改系统 Python。

### NVIDIA wheel 元数据修正

安装的 `nvidia-cusparselt-cu13==0.8.0` 来自官方 CUDA wheel 依赖。
其下载文件名标为 AArch64，但内部 `WHEEL` 使用 `manylinux2014_sbsa`，
因此 `pip check` 报平台不支持。脚本先验证共享库 ELF machine 为
AArch64 (183)，再将标签修正为 `manylinux2014_aarch64` 并更新 RECORD。
共享库二进制没有修改，原始 WHEEL、SHA-256 和修正记录均保存在 `artifacts/`。
`repair_vendor_wheel_tag.py` 遇到其他版本或架构会停止，不会盲目改写。

## 使用与复验

在 Thor 上运行：

```bash
cd /app/jp_tts_tr
source ./activate.sh
python -m pip check
bash scripts/validate_environment.sh
```

从空目录重建时，把本目录的 `.sh` / `.py` 文件复制到远端 `scripts/`，然后运行：

```bash
cd /app/jp_tts_tr
bash scripts/bootstrap_thor.sh
```

重建需要联网下载依赖和日语词典。安装会固定 ESPnet commit 和 CUDA 版
PyTorch/torchaudio；最终完整依赖版本见 `artifacts/requirements.freeze.txt`，
完整安装元数据见 `artifacts/pip-inspect.json`。源码以 editable 方式安装，
生成的 Cython `.c` / `.so` 文件属于构建产物。

## JSUT 真实训练流程验证

用户已授权先使用 JSUT 验证流程，未使用个人目标音色数据。

- 原始压缩包：`/app/pj_jp_voice/jsut_ver1.1.zip`，保留只读使用。
- 已检查全包 CRC；SHA-256：
  `081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf`。
- 从 basic5000 按固定 hash 顺序抽取 80 条、1–8 秒单声道录音。
- train/dev/eval = 64/8/8 条，时长分别约 283/35/37 秒。
- 训练副本为 22.05 kHz PCM16；逐条记录文本、原始/转换音频校验值。
- 基座为 `kan-bayashi/jsut_vits_accent_with_pause`；完整继承其 `tts_conf`，
  85 个 token 及顺序不变，80 条数据的前端输出无 OOV。
- FFT=1024、hop=256、linear spectrogram、无特征归一化。
- 使用 ESPnet 原生 `gan_tts_train` 完成统计、初始化、训练、验证和保存。
- 第一轮 10 个 batch，退出进程后从 `checkpoint.pth` 恢复第二轮 10 个 batch。
- 已检查 epoch=1/2、两个优化器各自的 step=10/20，以及模型张量有限性。
- 已用基座与第二轮权重，各在 CPU 上对 3 条 eval 文本生成 WAV。

复现命令（在 Thor）：

```bash
cd /app/jp_tts_tr
source ./activate.sh
python scripts/download_base_model.py
python scripts/prepare_jsut_smoke.py
bash scripts/run_jsut_smoke.sh
```

已有 checkpoint 时脚本会从现有训练状态继续到 epoch 2；不会默默重置权重。
需要从零重新验证时，应另行保留/更名现有 `exp/jsut_vits_smoke` 后再执行。
配置位于 `recipes/jsut_smoke/train.yaml`；本次 batch_size=2、FP32、
每轮 10 个 batch。它是环境与流程验证配置，不能直接用于正式全量训练。

### CPU 观察与解释

本次仅在 Thor ARM64 CPU 上做了 4 线程、预热后每个模型 3 条的初步测量，
包含文本前端和神经网络合成，不包含冷启动与模型加载。基座平均 RTF
约 **1.013**，第二轮权重约 **1.012**；测量时服务器已有 LLM 服务仍在运行。
这些数字不能代表 iPhone，也不是完整的 CPU 性能验收；相对原计划
RTF≤0.5 的初始目标，目前这个未经专门优化的运行方式尚未达标。

这里只检查了波形有效性，没有完成母语者听审。JSUT 基座本身使用过 JSUT，
所以此次 eval 只是与本次 64 条训练子集分离，不能据此声称对预训练数据
独立或已经验证了泛化能力。20 个 batch 也不足以判断目标音色适配效果。

## 结果和日志

```text
/app/jp_tts_tr/
  .venv/                       # 独立训练环境
  activate.sh                  # 激活并设置项目缓存
  espnet/                      # 固定 commit 的源码
  scripts/                     # 本目录中脚本的远端副本
  models/                      # 基座原包、配置和权重
  data/jsut_smoke/              # manifest、数据列表和 22.05k WAV
  recipes/jsut_smoke/           # train.yaml、tokens.txt
  exp/jsut_smoke_stats/         # ESPnet 原生统计输出
  exp/jsut_vits_smoke/          # checkpoint、2epoch.pth、TensorBoard
  artifacts/                   # 依赖冻结、校验报告、模型清单
    jsut-smoke-audio/           # 基座/训练后各 3 条合成音频
  logs/                        # 环境、数据、训练、恢复和合成日志
```

主要成功标记：`logs/bootstrap.exit`、`logs/validation.exit` 和
`logs/jsut-smoke.exit` 均应为 `0`。首次安装因 wheel 标签停止的日志保留为
`bootstrap.initial.log` / `bootstrap.initial.exit`，便于追溯修复过程。

本地证据副本位于 [reports/2026-10-28](./reports/2026-10-28/)，包含环境清单、
数据与 checkpoint 报告、训练日志和 6 条合成 WAV。该目录不包含训练原始语料
或大模型权重；大文件仍保留在 Thor。

JSUT README 的原始条款已存于 `artifacts/licenses/`；本轮用途为个人研究
和流程验证，模型/语料的发布授权审核仍是正式产品发布前的独立步骤。

下一阶段先做固定 CPU 的充分基准与音频听审，再决定 VITS CPU 优化或
FastSpeech2 + 轻量声码器候选。目标说话人数据到位后，再执行 30 小时
语料审计和正式音色微调。Core ML/ANE 仍留到后期。
