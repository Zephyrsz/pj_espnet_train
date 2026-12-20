# Liufei 中文 VITS 训练计划

## pj_gpuserver2 上的 ASR 校对版

中文任务在 `/app/tts_task/zh` 下使用 `tts-runner-zh`、独立的 `.venv` 和 `cache`。日语入口为上级目录的 `tts-runner`。中文任务和 tmux 会话同名，均为 `liufei_asr_checked_0_vits_g2pw_v1`。用 GPU UUID 绑定物理卡 5（NVIDIA L20），进程内显示为 CUDA 0。

源目录 `/app/tts_tr/data/liufei_asr_checked_0` 有 8,411 对 44.1 kHz 单声道录音和文本，合计约 9.91 小时。启动脚本固定了条数和清单 SHA-256，首次准备时校验。重采样至 22.05 kHz 后，以第 2 版中文前端生成带调音素。按单说话人从随机权重开始训练，使用 FP32、双 AdamW 和 0.0002 初始学习率。考虑到同卡有推理服务，训练与验证的动态批次预算分别设为 1,200,000 和 600,000。每轮 500 个 GAN 批次，共 1,200 轮。前两轮分别检查，此后每段最多 10 轮，快照和试听按下表所列的里程碑生成。用验证集试听比较中后期快照，保留评估集用于最终评测。

实际预处理保留 8,408 条，共 35,646.31 秒，约 9.902 小时。训练集 7,562 条，验证集 418 条，评估集 428 条。按重复文本与音频分组后划分，种子为 777。`liufei_004591`、`liufei_012467`、`liufei_013928` 因包含拉丁词或网址被排除，具体文本和原因见 `rejected.json`。前端检查覆盖全部 8,408 条，报告中的 `errors` 为空。

从本地仓库根目录运行以下命令。首次在已配置好的服务器上发布或更新入口时使用 `deploy`。它将配方 wheel 嵌入本地交叉编译的 x86_64 Linux ELF，只上传这个文件，在服务器上解出 wheel 并安装到中文环境。Rust 生成训练计划并启动配方，ESPnet 和 PyTorch 执行训练。任务运行中可随时执行 `status`，中断后再次执行 `start` 会沿用已准备的数据和最新完整检查点。

```bash
python3 task_runner/launch_liufei_gpu2.py deploy
python3 task_runner/launch_liufei_gpu2.py check
python3 task_runner/launch_liufei_gpu2.py start
python3 task_runner/launch_liufei_gpu2.py status
```

首次部署已在主机上单独安装 Python 3.12、PyTorch 2.11.0+cu130 对应的依赖和 ESPnet 202611，ESPnet wheel 位于 `zh/cache/espnet-202611-cp312-cp312-linux_x86_64.whl`。中文环境使用 g2pw 0.1.2、onnxruntime 1.32.0、transformers 4.57.6、huggingface-hub 0.36.2 和 datasets 4.4.2。G2PW 模型与 BERT 词表已缓存，训练期间离线读取。

服务器 CPU 为 Intel Xeon Gold 6462C，系统为 Linux x86_64。本地编译目标为 `x86_64-unknown-linux-musl`，生成静态 PIE ELF。已部署的中文二进制 SHA-256 为 `0b71c1e9bf2a73ddd528116d55da7c47cdb1d7bd71db41fd4fd8a2ab041472c2`。2026-12-14 核对日语入口 SHA-256 为 `ca3fbbc0b8c5aa91f55c0570003aa22e5c9d8d301d2d6b3c8e6d57c40b06a4da`，与部署前记录一致。

任务于北京时间 2026-12-13 08:59 启动。2026-12-14 09:30 检查时已完成 628 轮，第 629 轮达到第 250 个批次，目标仍为 1,200 轮、600,000 个 GAN 批次。训练进程的 `CUDA_VISIBLE_DEVICES` 已核对为物理卡 5 的 UUID。09:28 的 GPU 采样中，训练子进程占用约 2.42 GiB，配方管理进程约 0.42 GiB，同卡推理服务约 3.78 GiB。最新训练日志损失值有限，生成器损失约 27.9、判别器损失约 2.13。该记录用于确认训练运行状态，语音效果仍须通过阶段试听评估。

启动日志位于 `zh/logs/liufei_asr_checked_0_vits_g2pw_v1.launcher.log`。首次标注期间，状态文件可能显示上次环境检查的结果，可结合 tmux 会话和任务锁判断进程是否活跃。数据报告位于 `zh/data/liufei_asr_checked_0_g2pw_v1/`。模型、训练日志、快照与试听位于 `zh/exp/liufei_asr_checked_0_vits_g2pw_v1/`。

## Thor 上的原始语料

当前配方的默认实验名为 `liufei_vits_phone_v2`，预处理数据名为 `liufei_v2`，使用第 2 版中文前端（见下文“中文前端第 2 版”）。第 1 版前端的实验 `liufei_vits_phone_v1` 和数据 `liufei_v1` 保持原样，下面两段是它的预处理结果，第 2 版使用独立数据目录，并在启动时重新准备语料。

第 1 版实验名为 `liufei_vits_phone_v1`，预处理数据名为 `liufei_v1`。Thor 上 `/app/jp_tts_tr/ds/liufei` 是语料根目录，内有 `transcript_utf8.txt` 和 `wav/`。首次核对得到 13,958 对转录和 WAV，源语料清单 SHA-256 为 `c295d0be8a3eb6989af1907dcb9bf2f27854185d10b9ee55c9678326376ba53a`。

预处理后保留 13,914 条、约 18.55 小时。训练集、验证集和评估集分别为 12,524、691 和 699 条。沿用旧配方的文本规则，共排除 44 条，43 条含未支持的拉丁字母，1 条含不支持的符号。排除原因记录在 `data/liufei_v1/rejected.json`，中文音素词表含 196 项。

配置以 `cn0202_vits_phone_confirmed_v1` 当时使用的 YAML 为基线。Liufei 按单说话人、普通话 VITS 从随机权重开始训练。保留 22.05 kHz、声母加带调韵母的拼音音素、`cn2an` 数字规范化、FP32、生成器和判别器各自的 AdamW 及 0.0002 初始学习率。第 1 版由 ESPnet 调用 `pypinyin_g2p_phone` 转音素，第 2 版在预处理时确定读音。训练和验证的批次预算分别是 1,500,000 和 750,000。

每个调度 epoch 固定 500 次 GAN 批次更新，1,200 个 epoch 共 600,000 次。Rust 生成单段最多 10 个 epoch 的计划，并保留以下里程碑。ESPnet 和 PyTorch CUDA 执行训练计算，配方校验数据与检查点并生成试听。

| 阶段 | 产物与检查 |
| --- | --- |
| 预处理 | 核对语料哈希，转为 22.05 kHz，记录排除原因，分组后按约 90/5/5 划分训练、验证与评估集 |
| 1、2、10、20、50 epoch | 验证早期检查点和续训，生成验证集试听 |
| 100、200、300、400 epoch | 每 50,000、100,000、150,000、200,000 步的对应快照和试听 |
| 600、800、1,000、1,200 epoch | 300,000 至 600,000 步的阶段快照，最终使用保留的评估集比较模型 |

在第 1、100、200、400、800、1,200 个 epoch 另存完整恢复状态。后续分段前须有至少 20 GB 可用空间。训练应以语音试听和保留评估集的结果判断效果。

在本地项目根目录执行以下命令。首次发布含中文配方的版本时加 `--setup-wheel`。该命令将配方 wheel 放入本地编译的 aarch64 ELF，只上传该 ELF。Thor 的 Python 环境另需 `pypinyin==0.44.0`、`cn2an==0.5.23` 和 `proces==0.1.7`，第 2 版前端还需要 `g2pw==0.1.2`、`onnxruntime`、`transformers` 及 g2pW 模型，安装方法见“中文前端第 2 版”。

```bash
python3 task_runner/deploy_thor.py --setup-wheel
python3 task_runner/launch_liufei.py start
python3 task_runner/launch_liufei.py status
```

`start` 默认以 1,200 个 epoch 为目标，经 `thor_server` 连接 Thor 并启用独立的 tmux 会话。首次启动会审计语料、准备数据、收集统计量，再进入训练。可以用 `--until-epoch 1` 先跑第一阶段。任务停止后用相同名称重新执行 `start`，配方会从现有检查点恢复。正在运行时用 `status` 查看。

也可在 Thor 上直接操作。

```bash
cd /app/jp_tts_tr/task_runner
./tts-runner zh plan --until-epoch 1200
./tts-runner zh status
tail -f logs/liufei_vits_phone_v2.launcher.log
```

训练日志、阶段报告、快照与试听在 `/app/jp_tts_tr/task_runner/exp/liufei_vits_phone_v2/`。要修改语料内容并重新做实验，请换用新的 `liufei_` 数据名和实验名，在 `tts-runner zh launch` 中传入 `--source` 和 `--expected-count`。可以另外传入 `--source-sha256` 固定已核对的语料版本。

## 中文前端第 2 版

第 1 版把汉字交给 ESPnet 的 `pypinyin_g2p_phone`。pypinyin 对词典里没有的词用单字默认读音，例如“行长”读成 `xing2 zhang3`、“头发很长”读成 `zhang3`，这些标注与录音不一致。第 2 版（`g2p: g2pw_phrases_v1`）在 `prepare` 阶段确定每个字的读音，把音素写入 `train|dev|eval/text`，ESPnet 配置为 `g2p: null`。读音按以下顺序取：

1. 当前位置最长的 pypinyin 词组；
2. 其余的字用 g2pW 按整句判断，且只在 pypinyin 也列出该读音时采用，因为公开的 g2pW 模型对部分字按台湾读音训练；
3. 否则用 pypinyin 的单字读音。

在为这次修改编写的 25 句日常句子（186 个多音字）上，第 1 版读对 89.8%，第 2 版读对 98.9%。`data/<数据名>/frontend-report.json` 记录各来源的读音数量，`manifest.jsonl` 同时保留规范化后的汉字 `text` 和音素 `phones`。

`tts-runner zh` 会为配方设置 `G2PW_MODEL_DIR=<任务目录>/cache/g2pw/G2PWModel` 和 `HF_HUB_OFFLINE=1`，已有的同名环境变量优先。首次使用前在 Thor 上安装依赖和模型。Thor 上已通过 `g2pw==0.1.2`、`onnxruntime==1.32.0` 和 `transformers==4.57.6` 的离线前端检查。

```bash
root=/app/jp_tts_tr/task_runner
python="$root/runtime/bin/python3.12"
run() { env -u PYTHONPATH PYTHONHOME="$root/runtime" LD_LIBRARY_PATH="$root/runtime/lib" PYTHONNOUSERSITE=1 HF_HOME="$root/cache/huggingface" "$@"; }

run "$python" -P -m pip install --target "$root/runtime/lib/python3.12/dist-packages" \
  g2pw==0.1.2 onnxruntime 'transformers<5'

mkdir -p "$root/cache/g2pw"
curl -fL --retry 3 -o "$root/cache/g2pw/G2PWModel-v2-onnx.zip" \
  "${HF_ENDPOINT:-https://huggingface.co}/YC-Chen/g2pW/resolve/main/G2PWModel-v2-onnx.zip"
echo "699f3c1fd7fb0e2c2d49ed2486826fd5bff233fee7759350a91c3b49aedc4ed2  $root/cache/g2pw/G2PWModel-v2-onnx.zip" | sha256sum -c -
run "$python" -P -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
  "$root/cache/g2pw/G2PWModel-v2-onnx.zip" "$root/cache/g2pw"
run "$python" -P -c "from huggingface_hub import hf_hub_download; hf_hub_download('bert-base-chinese', 'vocab.txt')"
"$root/tts-runner" zh check --name liufei_vits_phone_v2
```

`check` 会加载 g2pW 并确认“银行行长”读作 `yin2 hang2 hang2 zhang3`。Thor 无法访问 huggingface.co 时设置 `HF_ENDPOINT` 为镜像，或在别处下载后把模型目录和分词器缓存复制过去。

第 1 版准备的数据集会被第 2 版拒绝，实验合同也锁定了配方源码的摘要。安装新版配方后，`liufei_vits_phone_v1` 不能用它续训；需要续训旧实验时保留与之匹配的旧配方。第 2 版的词表从语料重新生成，条目数可能与第 1 版的 196 项不同。配方仍只支持从随机权重开始训练。

