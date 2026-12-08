# Jingshanghe Linux aarch64 训练目录

Thor 上的部署路径为 `/app/jp_tts_tr/task_runner`。默认从可执行文件所在目录加载依赖，从任意工作目录启动均可。

更换语料目录、创建模型实验和启动续训的命令见 [Thor 训练任务操作说明](TASK_SETUP.md)。

中文 Liufei 的 1,200 epoch 训练配方和启动命令见 [Liufei 中文 VITS 训练计划](LIUFEI_PLAN.md)。中文配方的多音字读音由词组词典和 g2pW 在预处理时确定，依赖和模型的安装也在该文档中。

pj_gpuserver2 的 x86_64 日语任务见 [jp-f02 日语 VITS 训练计划](JP_F02_PLAN.md)。

| 路径 | 内容 |
| --- | --- |
| `tts-runner`、`start.py` | Rust 入口与可选的 Python 启动器 |
| `runtime/` | CPython 3.12.3、PyTorch 2.11.0+cu130、torchaudio、Open JTalk 及词典。Jingshanghe 配方 `tts_task`、ESPnet、VITS 对齐扩展及配置安装在 `runtime/lib/python3.12/dist-packages/` |
| `wheels/` | Thor 上生成的 `espnet-202611-cp312-cp312-linux_aarch64.whl` |
| `cache/nltk_data/` | 本地 NLTK 词典 |
| `input/jingshanghe/` | 原始音频与转录 |
| `data/`、`exp/`、`logs/`、`locks/` | 预处理数据、实验配置、检查点、日志和运行锁 |

入口可以直接调用。使用同一实验目录再次执行 `run` 可从检查点恢复。以下示例将第一阶段限制在一个 epoch。

```bash
cd /app/jp_tts_tr/task_runner
./tts-runner status
./tts-runner check
./tts-runner prepare
./tts-runner run --until-epoch 1
```

如需使用 Python 启动器，可以用 `runtime/bin/python3.12 start.py status`。原配方默认要求至少 20 GB 可用磁盘。Linux aarch64 系统、兼容的 glibc 和 NVIDIA 驱动由宿主机提供。训练仍由包内 ESPnet/PyTorch 执行。

准备数据前可以移动整个目录。已有实验会在 `train.yaml`、音频清单和快照中保存绝对路径。续训时应保留实验创建时的目录位置。本包以原始语料构建新实验，原实验的 60 万步训练状态继续存放在原实验目录。

在开发机运行以下命令发布 Rust 更新。发布脚本在本地交叉编译，通过 `thor_server/remote.py` 仅上传 `tts-runner`，校验 SHA-256 并运行状态检查后，在 Thor 上原子替换入口。Rust 使用 `python -P -m tts_task` 加载已安装的配方。

```bash
rustup target add aarch64-unknown-linux-musl
python3 task_runner/deploy_thor.py
```

首次安装或更新配方时，在开发机加 `--setup-wheel`。发布脚本用 `uv` 构建配方 wheel 并把它嵌入可执行文件。Thor 从这个可执行文件提取 wheel，再离线安装到已有的 Python 运行时。上传文件仍然只有 `tts-runner`。

```bash
python3 task_runner/deploy_thor.py --setup-wheel
```

ESPnet wheel 需要匹配 Thor 的 CPython 3.12 和 Linux aarch64。当前 wheel 基于提交 `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`，包含 VITS 对齐扩展及原配方配置。PyTorch 和 CUDA 继续由已部署的 Python 运行时及宿主机提供。
