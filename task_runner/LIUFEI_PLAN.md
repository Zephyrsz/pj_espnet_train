# Liufei 中文 VITS 训练计划

当前配方的默认实验名为 `liufei_vits_phone_v2`，预处理数据名为 `liufei_v2`，使用第 2 版中文前端（见下文“中文前端第 2 版”）。第 1 版前端的实验 `liufei_vits_phone_v1` 和数据 `liufei_v1` 保持原样，下面两段是它的预处理结果，第 2 版尚未在 Thor 上准备数据。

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

`tts-runner zh` 会为配方设置 `G2PW_MODEL_DIR=<任务目录>/cache/g2pw/G2PWModel` 和 `HF_HUB_OFFLINE=1`，已有的同名环境变量优先。首次使用前在 Thor 上安装依赖和模型。下面的命令尚未在 Thor 上执行过，`onnxruntime` 和 `transformers` 需要有适用于 Linux aarch64、CPython 3.12 的 wheel。

```bash
root=/app/jp_tts_tr/task_runner
python="$root/runtime/bin/python3.12"
run() { env -u PYTHONPATH PYTHONHOME="$root/runtime" LD_LIBRARY_PATH="$root/runtime/lib" PYTHONNOUSERSITE=1 HF_HOME="$root/cache/huggingface" "$@"; }

run "$python" -P -m pip install --target "$root/runtime/lib/python3.12/dist-packages" \
  g2pw==0.1.2 onnxruntime transformers

mkdir -p "$root/cache/g2pw"
curl -fL --retry 3 -o "$root/cache/g2pw/G2PWModel-v2-onnx.zip" \
  "${HF_ENDPOINT:-https://huggingface.co}/YC-Chen/g2pW/resolve/main/G2PWModel-v2-onnx.zip"
echo "699f3c1fd7fb0e2c2d49ed2486826fd5bff233fee7759350a91c3b49aedc4ed2  $root/cache/g2pw/G2PWModel-v2-onnx.zip" | sha256sum -c -
run "$python" -P -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
  "$root/cache/g2pw/G2PWModel-v2-onnx.zip" "$root/cache/g2pw"
run "$python" -P -c "from transformers import BertTokenizer; BertTokenizer.from_pretrained('bert-base-chinese')"
"$root/tts-runner" zh check --name liufei_vits_phone_v2
```

`check` 会加载 g2pW 并确认“银行行长”读作 `yin2 hang2 hang2 zhang3`。Thor 无法访问 huggingface.co 时设置 `HF_ENDPOINT` 为镜像，或在别处下载后把模型目录和分词器缓存复制过去。

第 1 版准备的数据集会被第 2 版拒绝，实验合同也锁定了配方源码的摘要。安装新版配方后，`liufei_vits_phone_v1` 不能用它续训；需要续训旧实验时保留与之匹配的旧配方。第 2 版的词表从语料重新生成，条目数可能与第 1 版的 196 项不同。配方仍只支持从随机权重开始训练。

