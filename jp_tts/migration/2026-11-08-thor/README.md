# Thor 训练停止与迁移归档

归档日期：2026-11-08；实验：`jsut_basic5000_vits_prosody_v1`；来源根目录：`/app/jp_tts_tr`。此目录保存实际运行配方和核查证据，供后续迁移、续训或建立新的语料实验使用。

## 训练已停止，恢复点为 592 epoch

北京时间 **2026-11-08 12:57:59**，向已核验的训练 supervisor 发出 SIGINT，其训练子进程正常退出，实验锁已释放。随后远端复查没有发现训练进程，状态为 `interrupted`。没有重启训练，也没有停止其他 GPU 服务。停止证据见 [stop-training.json](evidence/stop-training.json)，最后复查见 [final-remote-verification.json](evidence/final-remote-verification.json)。

已完成并写入 checkpoint 的进度为 **592 epoch / 592,000 train batches，约占原 1,000 epoch 预算的 59.2%**。停止时第 593 epoch 已执行部分 batch；这部分没有形成完整 epoch checkpoint，恢复将从第 593 epoch 重新执行，而不是从中断 batch 精确接续。

远端已实际加载并核验 `checkpoint.pth`：包含 model、reporter、两个 optimizer、两个 scheduler 和 scaler；两个 optimizer 的 step 均为 592,000，学习率均为 `0.00018573347967733138`，所有模型张量有限，model 与 `592epoch.pth` 完全一致。详见 [checkpoint-validation.json](evidence/checkpoint-validation.json)。外层 `checkpoint-report.json` 停在 590 是因为它每 10 epoch 更新，不能用它覆盖直接读取到的 592 恢复点。

## 文档入口

| 文件 | 用途 |
| --- | --- |
| [DEPENDENCIES.md](DEPENDENCIES.md) | 区分开源依赖、语料、项目配方、训练产物与可选试听组件 |
| [dependencies.json](dependencies/dependencies.json) | 可供程序读取的分类依赖、版本、来源、路径、迁移边界 |
| [COMPARISON.md](COMPARISON.md) | 远端与本地的逐文件比较、已有模型哈希、历史文档优先级 |
| [MIGRATION.md](MIGRATION.md) | 新服务器部署、原实验恢复、修改数据/参数和微调的操作方案 |
| [requirements-thor-observed.txt](dependencies/requirements-thor-observed.txt) | 本次实测的完整 pip freeze，共 168 个已安装发行包的环境证据见 python-packages.json |
| [constraints-train-core.txt](dependencies/constraints-train-core.txt) | 核心 Python 包版本约束；不是跨平台完整安装文件 |

## 本次实际训练配方

这是 **JSUT basic5000 单说话人 VITS 从零训练**。初始化为 random，`init_param=[]`，没有外部预训练基座。起点是固定 ESPnet 源码提交及其 JSUT VITS 配置模板；早期环境 smoke 使用的预训练模型属于另一项流程验证。

| 项目 | 实际值 |
| --- | --- |
| ESPnet | `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`，远端 tracked source 无改动 |
| 训练入口 | `remote/recipe/pipeline.py` → `espnet2.bin.gan_tts_train` |
| 数据 | JSUT ver1.1 basic5000；train 4,499 / dev 250 / eval 251；合计约 6.78 小时 |
| 音频 | 22,050 Hz mono PCM16；训练部分约 6.11 小时 |
| 文本 | `jaconv` + `pyopenjtalk_prosody`，46 tokens |
| 网络 | VITS generator + HiFiGAN multi-scale/multi-period discriminator |
| 文本编码器 | hidden 192、6 blocks、2 attention heads |
| 波形生成器 | decoder channels 512，upsample `[8,8,2,2]` |
| 特征 | FFT 1024，hop 256；mel loss 80 bins |
| 损失系数 | adv 1，mel 45，feature match 2，duration 1，KL 1 |
| 优化器 | G/D 均 AdamW，初始 lr `2e-4`，betas `[0.8,0.99]`，eps `1e-9`，weight decay 0 |
| 学习率调度 | G/D 均 ExponentialLR，gamma `0.999875`，每 epoch 衰减 |
| 采样/预算 | `num_iters_per_epoch=1000`，上限 1000 epoch；这里 epoch 不是完整语料遍历次数 |
| batch | numel；train bins 1,500,000，valid 750,000，accum_grad 1 |
| 执行 | 单 NVIDIA Thor GPU；FP32、AMP false、workers 4、seed 777 |
| 保存 | 原生每完整 epoch 保存恢复状态与 epoch 权重；最近 10 epoch 权重；外层每 10 epoch 检查/分段，分段前备份恢复状态 |
| 固定 milestones | 1、10、50、100、200、500、1000；目前已到 500 |
| 选模 | `train.total_count max` 只是偏向更新的进度，不能证明音质最好；仍需 dev 听审 |

原始冻结配置：[train.yaml](remote/experiment/train.yaml)；本次启动有效配置：[config.yaml](remote/experiment/config.yaml)；源码、数据、词表及 runtime 契约：[experiment.json](remote/experiment/experiment.json)。`train.yaml.max_epoch=1000` 是预算，native `config.yaml.max_epoch=600` 是停止时这一个分段的目标，二者不矛盾。

## 本地保存范围

`thor-recipe-evidence.tar.gz` 内共 **94 个文件：84 个远端原件及 10 个采集生成的环境/审计记录**，压缩大小 1,256,953 bytes，SHA-256 为 `378fa7ba0f680cbd969b5c1518b82b34e4cd66a734975d9d18438b9f99f74d43`。原件映射和哈希见 [remote-file-manifest.json](evidence/remote-file-manifest.json)。另外从原始 zip 只读取了 `LICENCE.txt` 并保存，来源记录在最后远端复查 JSON 中。

| 本地目录 | 内容 |
| --- | --- |
| `remote/recipe/` | 实际部署版本的计划、说明、准备/训练/打包/部署脚本及测试 |
| `remote/environment_scripts/` | 远端 bootstrap、环境验证、vendor wheel 修正和历史 smoke 脚本 |
| `remote/experiment/` | 冻结及有效配置、契约、环境、统计、progress 与旧外层 checkpoint 报告 |
| `remote/data_metadata/` | 数据来源/划分、全部逐句文本、speaker 映射、音频路径及哈希清单、词表 |
| `remote/upstream/` | 用于核对的上游模板、trainer、构建文件、许可证；不等于完整 ESPnet 源码 |
| `remote/licenses/` | JSUT 原包 README 和文本许可 |
| `remote/logs/` | stats、到 590/600 的训练日志；最后 KeyboardInterrupt 是本次主动停止所致 |
| `dependencies/`、`evidence/` | 完整版本、平台、依赖检查、大小/哈希、源码对比、停止/恢复校验 |

本次未传输模型大文件、训练 WAV、原始 zip、词典或虚拟环境。**这份配方归档不是包含权重和音频的完整灾备。** 本地原先下载的五个试听版本和 500 epoch 权重已单独核验，不能替代含 optimizer 的恢复 checkpoint。

## 后续手动保存大文件

下列“建议本地位置”尚未由本次任务创建大文件；手动下载后按 [large-artifacts.json](evidence/large-artifacts.json) 校验 SHA-256。

远端实验前缀：`/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1/`。

| 远端位置 | bytes | 建议本地位置（相对项目根目录） | 用途 |
| --- | ---: | --- | --- |
| `checkpoint.pth`（上述前缀） | 1,117,822,371 | `training_backups/thor-2026-11-08/experiment/checkpoint.pth` | 继续原实验的核心完整状态 |
| `592epoch.pth`（上述前缀） | 372,547,997 | `training_backups/thor-2026-11-08/experiment/592epoch.pth` | 匹配的模型权重；试听或新实验初始化 |
| `backup/checkpoint.previous.pth`（上述前缀） | 1,117,820,387 | `training_backups/thor-2026-11-08/experiment/backup/checkpoint.previous.pth` | 上一段恢复备份；此备份内部 epoch 本次未加载核验 |
| `/app/jp_tts_tr/data/jsut_basic5000_v1/` | 其中 WAV 共 1,076,258,558 | `training_backups/thor-2026-11-08/data/jsut_basic5000_v1/` | 完整派生数据，迁移时连同已归档元数据 |
| `/app/pj_jp_voice/jsut_ver1.1.zip` | 2,688,749,844 | `training_backups/thor-2026-11-08/raw/jsut_ver1.1.zip` | 原始语料归档 |

恢复 checkpoint SHA-256：`05e35861bc6d653badb17150eb9092ff0fa883441ef8d839fcf3146fdef227de`。
592 epoch 权重 SHA-256：`583c406d4681c8574a3aa22736f164e04b6d0b91d23b4fe48d0b638fb7ca10aa`。
原始 ZIP SHA-256：`081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf`。

`milestones/` 是长期固定的模型权重，`Nepoch.pth` 是最近 epoch 权重，试听 registry 是固定版本包；完整恢复状态以 `checkpoint.pth` 为准。原始训练和保存使用 PyTorch `.pth`，没有定期 ONNX 文件。现有模型权重还含训练 discriminator；手机推理裁剪、ONNX/Core ML 导出与性能验证是后续独立工作。

远端 `train.total_count.ave_1best.pth` 存在指向已清理 `1epoch.pth` 的坏链接，已记录而未修改；不要把它当作必需恢复文件。固定的 `milestones/1epoch.pth` 仍在。其他旧 epoch 来源也可能被轮转删除，应以实际 inventory 或固定试听包为准。

本次完成的是停止、配方整理和一致性核验；新服务器续训、换数据训练和手机部署尚未执行。
