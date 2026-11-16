# 依赖与文件职责清单

核查日期：2026-11-08。机器可读版本为 [dependencies.json](dependencies/dependencies.json)，以 Thor 实际环境、实验配置和来源哈希为依据。

## 1. 开源项目与 Python 环境

| 依赖层 | 实际来源/版本 | 作用及迁移方式 |
| --- | --- | --- |
| ESPnet | 官方 GitHub；commit `b5b372ab9e065caf8b4f5ee14436b59ca3f28766` | 提供 VITS、HiFiGAN、数据处理及 GAN trainer；按 commit 获取完整源码，安装 `[train,tts]` extras |
| 模型计算 | torch/torchaudio `2.11.0+cu130`，CUDA build 13.0 | Thor 的训练构建；目标 GPU/CPU 必须选择对应平台的包，不能直接复制 aarch64 `.venv` |
| 数值与音频 | NumPy 2.5.4、SciPy 1.18.1、soundfile 0.14.0、librosa 1.0.0 | 音频读取、转换、重采样和特征处理 |
| 日语前端 | pyopenjtalk 0.4.1、jaconv 0.5.0 | 日语规范化、音素/韵律标记；必须和 46-token 词表保持一致 |
| 导入相关语言资源 | NLTK 3.10.4、cmudict、averaged_perceptron_tagger_eng | ESPnet 通用前端导入会涉及；不能因为只训练日语就省略实际需要的资源 |
| 配置/记录/采样资源管理 | PyYAML 6.0.3、TensorBoard 2.21.0、psutil 7.2.2 | 读写配置、训练指标、CPU 试听与环境检查 |
| 编译工具 | Python 3.12.3、Cython 3.3.0、setuptools 81.0.0、pip 25.2 | 编译 monotonic alignment 扩展；目标平台重新编译 |
| 系统层 | Ubuntu 24.04.4 ARM64、glibc 2.39；GPU driver 595.78 | 准备编译器、Python headers/venv、Git、音频共享库及兼容 NVIDIA 驱动 |

ESPnet 源码采用 Apache-2.0，原文见 [LICENSE](remote/upstream/LICENSE)。其余包各自许可证不自动随 ESPnet 统一；完整安装名/版本见 [python-packages.json](evidence/python-packages.json)。本次没有建立所有传递依赖许可证的法律审查报告。

完整 [pip freeze](dependencies/requirements-thor-observed.txt) 含 editable 本地路径及 CUDA/NVIDIA 包，是**环境证据**。最初 bootstrap freeze 也保留在 `remote/bootstrap_artifacts/`，重建本次状态优先使用新采集记录。`pip check` 实测通过，见 [pip-check.json](evidence/pip-check.json)。安装了 168 个发行包不表示本任务运行时会用到每个包，ESPnet extras 同时带来通用语音任务依赖。

[constraints-train-core.txt](dependencies/constraints-train-core.txt) 仅约束列出的核心包。安装仍须先选目标平台 torch/torchaudio，再安装固定 commit 的 ESPnet extras 和其传递依赖；它既不是完整安装清单，也不能替代实验 contract 的 runtime 检查。

Thor 的 cuSPARSELt wheel 曾将 vendor 标签从 sbsa 修正为 aarch64，二进制未改动；原始 wheel 标签与修正记录见 `remote/bootstrap_artifacts/`，工具见 `remote/environment_scripts/repair_vendor_wheel_tag.py`。这不属于模型配方，其他平台不应默认照搬。

## 2. pip 以外的资源

| 资源 | Thor 路径/记录 | 迁移要求 |
| --- | --- | --- |
| OpenJTalk 词典 | `.venv/lib/python3.12/site-packages/pyopenjtalk/open_jtalk_dic_utf_8-1.11` | 另行准备相同词典；逐文件哈希在 runtime.json；本次未下载词典 |
| NLTK 缓存 | `/app/jp_tts_tr/cache/nltk_data/` | 离线环境预置 cmudict 与英文 tagger；本地 bootstrap 比远端多了自动下载步骤 |
| monotonic_align | ESPnet 的 `espnet2/gan_tts/vits/monotonic_align/` | 从源码编译；Thor `cpython-312-aarch64-linux-gnu.so` 不能跨 ABI/架构复用 |
| pip/Hugging Face 缓存 | `/app/jp_tts_tr/cache/` 下相关目录 | 属于可重建缓存；正式从零训练不要求历史预训练模型缓存 |

全部实际路径、词典哈希及 `.so` 哈希见 [runtime.json](evidence/runtime.json)。这些资源已登记，未作为二进制备份传回本地。

## 3. 训练数据

原始文件为 `/app/pj_jp_voice/jsut_ver1.1.zip`，2,688,749,844 bytes，SHA-256 `081da547f63fd2868184d3a5b488ff325b7ea88464fec2168222b8aeacb20faf`。正式配方只使用 basic5000，未把其他八个子集用于训练。原包出处见 [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)。

| 数据文件/目录 | 职责 | 本次本地保存 |
| --- | --- | --- |
| 原始 ZIP | 来源及重新准备输入；CRC、SHA-256 核验 | 仅记录来源/大小/哈希 |
| `wav_22050/` | 22.05kHz mono PCM16 派生音频 | 仅路径/逐条哈希；音频合计 1,076,258,558 bytes |
| `dataset.json`、`preparation.json` | 原始校验、过滤、分组、划分和准备参数 | 已保存 |
| `manifest.jsonl` | 全部逐句记录及音频/文本身份 | 已保存 |
| train/dev/eval 的 `text`、`wav.scp` | 真实训练文本和绝对音频路径 | 已保存；迁移根路径变更时需要有记录地重建 |
| `utt2spk`、`spk2utt` | 单说话人映射 | 已保存 |
| `tokens.txt` | 当前 46 个音素/韵律 token 的顺序与 ID | 已保存，SHA `84479bff3e1cfffdcf73448b29ce2a151432be7f7630930228f5c01f5ec8007c` |
| `stats/` | 数据 shape、特征统计和统计配置 | 已保存，位于 `remote/experiment/stats/` |

数据元件保存在 [remote/data_metadata/](remote/data_metadata/)，具体 split 与时长见 [dataset.json](remote/data_metadata/dataset.json)。词表相同才能保持 embedding 的 ID 语义；历史预训练 smoke 的 85-token 词表不能替换本实验词表。

数据许可与代码许可分别保存。[原包英文 README](remote/licenses/jsut-README_en.txt) 说明音频的研究使用、再分发和商业联系条件；[LICENCE.txt](remote/licenses/LICENCE.txt) 列出 basic5000 文本的 CC-BY-SA 3.0 / CC-BY 2.0 / CC-BY-SA 4.0 来源。本次只登记原始条款，不把代码开源许可当作语料许可。

## 4. 项目训练配方、计划与配置

| 文件 | 责任 | 调整时的关系 |
| --- | --- | --- |
| `remote/recipe/PLAN.md`、`README.md` | 当时发布配方的设计与使用说明 | 是版本原件；后续运行记录见本地工作副本与本次归档 |
| `prepare_data.py` | JSUT basic5000 读取、音频转换、去重分组、split、前端/词表及数据契约 | 换语料需数据 adapter；不能仅换一个 ZIP 名 |
| `pipeline_lib.py` | 上游模板上的项目参数覆盖、随机初始化限制与契约冻结 | 调学习率/网络/batch 等应建立新实验；不原地覆盖旧契约 |
| `pipeline.py`、`run.sh`、`launch.sh` | 环境检查、准备、stats、分段训练/恢复、锁、样本、版本打包 | 继续原实验使用匹配版本；大规模改参数须新分支 |
| `deploy.py` | 把项目配方作为不可变发布包部署至 Thor | 属于运维辅助；连接凭据未收入本归档 |
| `tests/test_pipeline.py` | 数据/契约/流程保护测试 | 本次只归档；未重新启动 CUDA 测试或训练 |
| `remote/experiment/train.yaml` | 当前实验冻结训练参数 | 续训依赖，不直接编辑 |
| `remote/experiment/config.yaml` | ESPnet 实际启动解析的完整参数 | 含本段目标、输入路径、shape、resume 等执行信息 |
| `remote/experiment/experiment.json` | 参数和数据/词表/源码/runtime 哈希契约 | 决定是否允许同名实验继续 |
| `remote/experiment/environment.json` | 准备实验时记录的环境 | 与本次新 runtime 采集共同核对 |
| `remote/upstream/.../train_vits.yaml` | 固定 ESPnet commit 的基准模板 | 项目覆盖后才得到实际 train.yaml |

本地工作副本位于 `jp_tts/jsut_basic5000/`，归档原件位于本目录 `remote/recipe/`。对比结果见 [COMPARISON.md](COMPARISON.md)。**正式训练没有预训练模型权重依赖**；初始“基座”是架构/代码/配置模板，之后训练更新 G/D 参数及 optimizer/scheduler 状态。

## 5. 训练产物与试听服务

| 产物 | 包含什么 | 用途 |
| --- | --- | --- |
| `checkpoint.pth` | model + reporter + G/D optimizers + schedulers + scaler | 原实验断点续训；本次核验 epoch 592 |
| `Nepoch.pth` | 当轮完整 model state_dict | 试听、评估；新实验权重初始化需要另外实现微调入口 |
| `milestones/Nepoch.pth` | 固定 milestone 的权重副本 | 长期对比/可选初始化，不携带原 optimizer 恢复状态 |
| `versions/jsut-Nk/model.pth` | 某份 epoch 权重的固定命名副本 | 与 config/tokens/manifest 一起供 HTTP/本地试听 |
| `train.total_count.ave_10best.pth` | trainer 生成的权重平均文件 | 与完整 checkpoint 不同；本次未做其质量验收 |
| TensorBoard/progress/训练日志 | 指标与执行历史 | 排障与趋势分析；归档只选取必要日志，未复制全部事件文件 |
| milestone samples | 固定 dev 合成结果 | 中间效果检查；本次未复制远端样本音频 |

本次 `.pth` 模型 state 含 generator 42,012,466、discriminator 50,974,956 及 mel buffer 41,040 个元素。模型文件约 373MB 不等于纯手机推理模型尺寸；推理通常不需要 discriminator，生成器中也含训练阶段组件，部署裁剪需单独导出验证。没有 ONNX 原始训练或定期 ONNX snapshot。

远端 `jp_tts/checkpoint_eval/` 与本地 `tts_web/` 提供接口、版本及试听页面，是推理应用依赖；它们不是训练恢复前提。后续 CPU、iOS/Core ML/ANE 优化可以沿用权重来源和词表记录，但应保持独立部署依赖和性能报告。

## 下一步按目标选入口

继续原进度：手动保存完整 `checkpoint.pth`、匹配权重与数据，按 [MIGRATION.md](MIGRATION.md) 建立目标训练环境并先验收到 593 epoch。

修改数据/参数：以现有配方作模板，新建数据目录、数据契约与实验名，记录变更；旧 `--name` 不会自动切换共享数据目录，不能把换数据和原实验恢复混为一谈。

只做试听：现有本地五个固定版本或 500epoch 模型可继续使用；无需为了试听复制 optimizer 状态。当前任务没有改变试听服务或启动新训练。
