# jp-f02 日语 VITS 训练计划

在 pj_gpuserver2 的 Linux x86_64 主机运行。任务根目录为 `/app/tts_task`，源语料为 `/app/tts_tr/data/jp-f02`，包含 9,924 对 UTF-8 转录和单声道 44.1 kHz WAV。配方按单说话人训练，输入目录只读。保留 30.48 秒的最长样本，因此上限为 31 秒。按旧配方重采样到 22.05 kHz，按重复文本及音频分组后划分训练、验证和评估集。

实测全部 9,924 条通过预处理和日语前端检查，共约 22.42 小时。训练、验证和评估集分别为 8,931、499、494 条，音素词表含 45 项。源语料清单 SHA-256 为 `6e7f21ad96cee2e462eedeabaf4aba4e3d72bfca81df671ace6927d69566610d`。

沿用 JSUT VITS、jaconv、`pyopenjtalk_prosody`、FP32、双 AdamW、初始学习率 0.0002 和 1,500,000/750,000 的训练/验证批次预算，从随机权重开始。GPU 5 以 UUID 固定，在训练进程中显示为 CUDA 0。每个调度 epoch 固定 500 次 GAN 批次更新，1,200 个 epoch 共 600,000 次。Rust 分段，每段默认最多 10 个 epoch，试听和恢复里程碑沿用原日语配方。每段开始前按 20 GB 的默认磁盘门槛检查。

从本地仓库根目录操作。连接器默认使用本机现有的 `pj_gpusever2/`。部署先本地交叉编译，仅上传 x86_64 ELF。配方 wheel 由 ELF 在服务器上提取安装。服务器本地的 `/app/tts_task/.venv` 提供 Open JTalk，复用已安装且固定版本的 ESPnet/PyTorch CUDA 依赖。

```bash
rustup target add x86_64-unknown-linux-musl
python3 task_runner/launch_jp_f02.py deploy
python3 task_runner/launch_jp_f02.py start
python3 task_runner/launch_jp_f02.py status
```

首次启动自动准备语料和统计量。任务在 tmux 会话 `jp_f02_vits_prosody_v1` 内运行。停止后用同一命令从检查点恢复。可指定 `start --until-epoch 1` 单独验证首阶段。状态和启动日志位于 `/app/tts_task/logs/`，训练日志、快照、试听和恢复文件位于 `/app/tts_task/exp/jp_f02_vits_prosody_v1/`。

历史配置见 [jingshanghe 计划](../jp_tts/jingshanghe/PLAN.md)。
