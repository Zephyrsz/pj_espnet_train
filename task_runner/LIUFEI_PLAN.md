# Liufei 中文 VITS 训练计划

实验名为 `liufei_vits_phone_v1`，预处理数据名为 `liufei_v1`。Thor 上 `/app/jp_tts_tr/ds/liufei` 是语料根目录，内有 `transcript_utf8.txt` 和 `wav/`。首次核对得到 13,958 对转录和 WAV，源语料清单 SHA-256 为 `c295d0be8a3eb6989af1907dcb9bf2f27854185d10b9ee55c9678326376ba53a`。

预处理后保留 13,914 条、约 18.55 小时。训练集、验证集和评估集分别为 12,524、691 和 699 条。沿用旧配方的文本规则，共排除 44 条，43 条含未支持的拉丁字母，1 条含不支持的符号。排除原因记录在 `data/liufei_v1/rejected.json`，中文音素词表含 196 项。

配置以 `cn0202_vits_phone_confirmed_v1` 当时使用的 YAML 为基线。Liufei 按单说话人、普通话 VITS 从随机权重开始训练。保留 22.05 kHz、拼音音素 `pypinyin_g2p_phone`、`cn2an` 数字规范化、FP32、生成器和判别器各自的 AdamW 及 0.0002 初始学习率。训练和验证的批次预算分别是 1,500,000 和 750,000。

每个调度 epoch 固定 500 次 GAN 批次更新，1,200 个 epoch 共 600,000 次。Rust 生成单段最多 10 个 epoch 的计划，并保留以下里程碑。ESPnet 和 PyTorch CUDA 执行训练计算，配方校验数据与检查点并生成试听。

| 阶段 | 产物与检查 |
| --- | --- |
| 预处理 | 核对语料哈希，转为 22.05 kHz，记录排除原因，分组后按约 90/5/5 划分训练、验证与评估集 |
| 1、2、10、20、50 epoch | 验证早期检查点和续训，生成验证集试听 |
| 100、200、300、400 epoch | 每 50,000、100,000、150,000、200,000 步的对应快照和试听 |
| 600、800、1,000、1,200 epoch | 300,000 至 600,000 步的阶段快照，最终使用保留的评估集比较模型 |

在第 1、100、200、400、800、1,200 个 epoch 另存完整恢复状态。后续分段前须有至少 20 GB 可用空间。训练应以语音试听和保留评估集的结果判断效果。

在本地项目根目录执行以下命令。首次发布含中文配方的版本时加 `--setup-wheel`。该命令将配方 wheel 放入本地编译的 aarch64 ELF，只上传该 ELF。Thor 的 Python 环境另需 `pypinyin==0.44.0`、`cn2an==0.5.23` 和 `proces==0.1.7`。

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
tail -f logs/liufei_vits_phone_v1.launcher.log
```

训练日志、阶段报告、快照与试听在 `/app/jp_tts_tr/task_runner/exp/liufei_vits_phone_v1/`。要修改语料内容并重新做实验，请换用新的 `liufei_` 数据名和实验名，在 `tts-runner zh launch` 中传入 `--source` 和 `--expected-count`。可以另外传入 `--source-sha256` 固定已核对的语料版本。
