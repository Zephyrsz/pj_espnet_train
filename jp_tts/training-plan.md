# 日语单说话人 TTS 训练与 CPU 部署计划

更新时间：2026-11-01  
输入参考：[refer.md](./refer.md)  
ESPnet 源码：`/Users/rgwei/pj/pj_open/espnet`，当前提交 `b5b372ab9e065caf8b4f5ee14436b59ca3f28766`（2026-10-26）

## 目标与边界

**2026-11-01 分析范围：**按本项目既有目标，将“日语单语音”解释为日语单说话人文本转语音（TTS）。已核对本地 ESPnet 的 JSUT、JVS、Tsukuyomi、JSSS、JMD、J-KAC 和 JTubeSpeech 共 7 套相关 recipe，并对照当前 `TEMPLATE/tts1/tts.sh` 实现和在线 ESPnet model zoo 注册表。以下沿用约 30 小时目标录音的规划前提；当前项目目录未提供这批录音的 manifest，因此不把其数量、质量和授权视为已验证。远端状态依据 2026-10-28 本地归档，本次没有重新连接 Thor 或执行训练。

**2026-10-28 执行进展：**已在 Thor `/app/jp_tts_tr` 构建独立 GPU 训练环境；
已完成 JSUT 64/8/8 条子集的 20 个 batch 训练、优化器断点恢复以及 CPU 合成检查。
基座和训练后模型在 Thor CPU 的 4 线程初步平均 RTF 均约 1.01，当前运行方式
尚未达到本计划的初始速度门槛。此次为流程验证，不是正式目标音色训练或独立音质评测。
脚本、环境版本和复现说明见 [environment/README.md](./environment/README.md)。

- 用约 30 小时、带准确文本的日语录音，微调出一个固定说话人音色；首版不做多说话人切换或零样本克隆。
- 推理先以通用 CPU 为目标，完整测量日语文本前端到 WAV 输出的端到端速度、内存和模型体积。
- 训练与推理分开考虑：训练应使用 NVIDIA GPU 或远端 GPU；ESPnet 的 JVS VITS 配置是在单张 32 GB V100 上测试，文档给出的训练时间约一天。CPU 训练 30 小时语料不作为实施路线。
- Core ML / Apple Neural Engine 是后续独立的导出与设备验证阶段，不作为首版训练或验收前提。

## 推荐路线

先以 JSUT 日语 VITS checkpoint 做目标说话人微调，得到音质基线；在任何大规模训练前，先用该 checkpoint 在目标 CPU 上测一轮基线推理。若微调后的 VITS 达到质量和速度门槛，就直接采用；若 CPU 实时率不够，再走 ESPnet 已有的 Tacotron2 教师对齐 → FastSpeech2 微调 → 轻量声码器路线，作为速度候选。

这避免了两个风险：只押 VITS 会把 CPU 速度留到最后才发现不合格；一开始就训练 FastSpeech2 则要多维护教师、durations 和独立 vocoder，且尚未证明 VITS 无法满足目标。模型大小或层数也先不缩，因为修改结构会破坏直接加载预训练权重的兼容性。

| 路线 | 在本计划中的作用 | 主要代价/风险 |
|---|---|---|
| JSUT VITS 微调 | 音质基线与首选发布候选；一个模型从文本直接生成波形 | 神经声码器包含在模型内，CPU 性能要实测；当前 ESPnet 提供的是 PyTorch 推理路径 |
| JSUT FastSpeech2 微调 | VITS 未达 CPU 实时率时的速度候选 | 需要目标语音对齐时长、匹配的声码器；整体速度仍由 vocoder 决定 |
| 缩小 FastSpeech2 学生模型 | 前两者均不满足资源目标时再评估 | 不能直接完整加载原模型权重，需要部分初始化、蒸馏或从头训练 |

## 源码与配方结论

本地源码已确认 `egs2/jvs/tts1/README.md` 同时记录 JSUT→JVS 的 VITS 与 FastSpeech2 适配流程。VITS 配方固定使用与预训练模型一致的 22.05 kHz、`pyopenjtalk_accent_with_pause`、`jaconv`、预训练 token list，并通过 `--init_param ...:tts:tts` 加载声学模型权重。VITS 是端到端 text-to-waveform，不需要额外 vocoder。

ESPnet 的 JVS `run.sh` 默认值是 24 kHz，而公开 JSUT VITS checkpoint 与 JVS VITS 微调示例是 22.05 kHz。训练命令必须显式覆盖采样率、FFT、hop、特征提取和归一化参数；不能直接照抄默认值。首轮采用 JVS 文档中的 `kan-bayashi/jsut_vits_accent_with_pause`，下载后把 checkpoint、`config.yaml`、token list 和许可信息作为一个不可拆分的模型版本归档。JSUT 文档中的 `prosody` checkpoint 可以作为候选对照，但只有在配置、token 顺序和 G2P 完全配套时才纳入。

FastSpeech2 不是免对齐流程。JVS recipe 先微调 Tacotron2，再用 teacher-forcing 为 train/dev/eval 生成 durations，之后才微调 JSUT FastSpeech2；前端 token list 要与教师相同。FastSpeech2 输出声学特征，需要另外接匹配采样率和特征配置的神经声码器，不能用默认 Griffin-Lim 作为最终产品音质方案。

当前 ESPnet checkout 的 `espnet2/bin/tts_inference.py` 支持 `device="cpu"` / `--ngpu 0`，但源码中未找到 ESPnet2 TTS 的 ONNX/Core ML 导出器；Recipe 的打包阶段只是打包 PyTorch 模型。因此首版本地 CPU 部署可基于 ESPnet/PyTorch，后续手机部署要单独验证导出可行性，不能把“能训练”当作“可直接转 Core ML”。

现有 JSUT/JVS 公开 checkpoint 及部分 recipe 记录来自 2021 年，虽然当前 ESPnet 主分支仍包含这些流程，它们应被视为经过验证的起点，而不是 2026 年日语 TTS 的 SOTA 证明。首轮要重新核对可下载性、模型/语料许可和目标说话人的适配效果。

### 现有日语 recipe 的适用范围

| Recipe | 语料与训练方式 | 当前可复用的内容 | 本项目采用方式 |
|---|---|---|---|
| `egs2/jsut/tts1` | 单女声、约 10 小时朗读；原始音频 48 kHz | Tacotron2、Transformer、FastSpeech/FastSpeech2、VITS 配置；多个公开基座 | 提供日语基座及流程复现数据，是首选模型来源 |
| `egs2/jvs/tts1` | 整库为 100 说话人、约 30 小时、24 kHz；本 TTS recipe 每次适配一个人 | JSUT→新说话人的完整微调流程；默认 `jvs010`，100 条训练、15 条 dev、15 条 eval | 作为目标音色微调模板；JVS 原始语料仅在需要跨说话人复现时下载 |
| `egs2/tsukuyomi/tts1` | つくよみちゃん单说话人适配 | 与 JVS 相似的 AR、FastSpeech2、VITS 微调；另有 44.1 kHz VITS 示例权重 | 第二个适配参考；首版不采用其 44.1 kHz 分支 |
| `egs2/jsss/tts1` | 单女声、约 8 小时、24 kHz；短句、长篇、摘要、简化日语等 | 数据准备与 Tacotron2/FastSpeech2 等训练配置 | 只有明确需要这些表达风格时才单独实验，不默认混入目标音色训练 |
| `egs2/jmd/tts1` | 方言语音，每方言超过 2 小时；脚本默认 Kumamoto | 方言数据准备、Tacotron2 等配置；README 有熊本/大阪模型链接 | 标准日语首版不依赖；方言目标另开数据/前端验证 |
| `egs2/jkac/tts1` | 单女声、约 9 小时、42 部纸芝居/有声书作品，含角色与表演变化 | 长录音及结构化文本的数据处理、训练配置 | 仅作表现力研究候选，非首版依赖 |
| `egs2/jtubespeech/tts1` | 多说话人网络语音，默认 16 kHz、speaker embedding/x-vector | 下载约 20 GB 子集、CTC 质量过滤、多说话人训练 | 与当前单音色高质量录音路线不匹配，首版不依赖 |

语料规模来自语料发布说明，recipe 实际使用的子集以其 `local/data.sh` 为准。尤其不能把“JVS 全库 30 小时”理解为“一个人有 30 小时”。当前 JVS TTS 脚本只使用 `parallel100` 和 `nonpara30`，不使用 whisper/falsetto。JSSS、J-KAC 等虽然已有 recipe，但本次核对的 model zoo 注册表没有对应 TTS 条目；存在训练配置不等于已经获得可用预训练权重。JMD 的 README 直链和注册表也应分别核对。

规模与条款来源：[JSUT 原包 README](./environment/reports/2026-10-28/artifacts/licenses/jsut-README_en.txt)、[JVS 发布页](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus)、[JSSS 发布页](https://sites.google.com/site/shinnosuketakamichi/research-topics/jsss_corpus)、[JMD 发布页](https://sites.google.com/site/shinnosuketakamichi/research-topics/jmd_corpus)、[J-KAC 发布页](https://sites.google.com/site/shinnosuketakamichi/research-topics/j-kac_corpus)。后四个在线页面于 2026-11-01 核对；Tsukuyomi/JTubeSpeech 的上述用途依据本地 recipe，未在本轮完成其语料授权评估。

### 必需语料、可选语料与许可边界

| 依赖 | 是否需要下载原始语料 | 用途与边界 |
|---|---|---|
| 目标说话人的日语录音＋准确文本 | **正式目标音色训练必需**；沿用约 30 小时规划 | 唯一默认进入正式微调的声音数据；需同一说话人、逐句对应、可用于预期用途 |
| JSUT ver1.1 | 微调已有 checkpoint 本身不要求；复现 JSUT 基线或从零训练时需要 | 已有 Thor 压缩包和小子集验证记录，不必重复下载；其约 10 小时声音知识已包含在 JSUT 基座中 |
| JVS 的一个说话人 | 可选 | 在个人数据尚未就绪时验证跨说话人适配；不要把 100 人混成无说话人条件的单音色模型 |
| Tsukuyomi / JSSS / JMD / J-KAC / JTubeSpeech | 首版不需要 | 仅在目标明确变为角色声、风格、方言或多说话人时考虑 |
| ASR 模型、说话人相似度模型 | 可选评估工具 | 不参与 VITS 主训练；使用前固定日语支持、版本和评分方法，并检查其数据与 eval 的关系 |

JSUT 原始发布包 README 明确列出学术研究、非商业研究与个人使用，商业用途要求另行联系，且限制原始语料再分发。JVS 发布页也要求商业使用另行联系。JSSS 各子集文本许可不同，其中 simplification 文本明确不可商用；J-KAC 发布页为 research only。这些是选料的实际限制：ESPnet 源码许可、checkpoint 发布许可、训练语料许可和目标说话人授权须分别记录；本计划不据下载成功或 model zoo 收录就认定衍生权重可商用。若发布用途不能获得 JSUT 基座所需授权，应改选授权明确的基座，或以获授权的目标录音从零训练 VITS；30 小时只是候选数据规模，仍需单独验证收敛和质量。

若完整复现原 JSUT recipe，还依赖下载脚本取得的 [r9y9/jsut-lab](https://github.com/r9y9/jsut-lab) HTS labels，以及读取 labels 的 `nnmnkwii`，用于生成去首尾静音的 `segments`。目标说话人的自定义数据准备不必继承该 `.lab` 依赖；VITS 本身无需预先提供逐音素 duration，也无需 BERT、HuBERT、Whisper 或 LLM 基座。

### 基础模型清单

下列 tag 与采样率已在 2026-11-01 的 [ESPnet model zoo 注册表](https://github.com/espnet/espnet_model_zoo/blob/master/espnet_model_zoo/table.csv) 核对；登记存在不等于每个模型包均已下载验证。

| 优先级与用途 | 精确 model zoo tag | 采样率与额外依赖 |
|---|---|---|
| 主线：VITS 微调 | `kan-bayashi/jsut_vits_accent_with_pause` | 22,050 Hz；[Zenodo 5414980](https://zenodo.org/records/5414980)；已归档下载/加载验证；无需外部声码器和教师 |
| 对照：另一套韵律前端 VITS | `kan-bayashi/jsut_vits_prosody` | 22,050 Hz；[Zenodo 5521354](https://zenodo.org/records/5521354)；必须独立使用其 `pyopenjtalk_prosody` 和 token list；尚未在当前环境验证 |
| 条件备选：对齐教师 | `kan-bayashi/jsut_tacotron2_accent_with_pause` | 24,000 Hz；[Zenodo 4433194](https://zenodo.org/records/4433194)；适配后离线生成 durations |
| 条件备选：声学模型 | `kan-bayashi/jsut_fastspeech2_accent_with_pause` | 24,000 Hz；[Zenodo 4436450](https://zenodo.org/records/4436450)；需要教师 durations、pitch/energy 及外部 vocoder |

FastSpeech2 分支使用独立的 24 kHz 数据/统计目录，不能复用 VITS 的 22.05 kHz 声学配置。其 vocoder 先选 ParallelWaveGAN 工具链中的 HiFi-GAN 等实现，用目标录音训练，或在核实特征协议后用兼容权重微调。外部 vocoder 的基础权重不列为现成必需项：尚未锁定并验证具体 checkpoint。需要逐项匹配采样率、FFT、hop、窗长、mel 维度、频率上下限、对数定义及归一化；只匹配“24 kHz/80 mel”仍不足够。

已归档主线基座为 85 个 token，权重文件 372,564,559 bytes（约 355 MiB）；这是完整训练权重文件大小，不能当作裁剪后推理包体积。配置、权重、token list 的 SHA-256 见 [base-model-manifest.json](./environment/reports/2026-10-28/artifacts/base-model-manifest.json)。正式实验须由基座 `config.yaml` 继承完整 `tts_conf`，不能只凭上游微调 YAML 的部分显式参数认定网络完全一致；现有 smoke 配置生成脚本已采用这一做法，并设置 `ignore_init_mismatch=false`。

### 当前版本执行顺序与依赖环境

JVS/Tsukuyomi README 的部分命令沿用旧阶段编号。当前链接到的 `TEMPLATE/tts1/tts.sh` 实际顺序是：Stage 1 数据准备，2 音频整理，3 可选说话人条件，4 长度过滤，5 token list，6 统计，7 训练，8 推理，9 评估，10 打包，11 上传。正式方案按脚本实现执行：

1. 用独立 recipe 完成 Stage 1–5；固定 split，并把 Stage 5 生成的 token list 替换为基座原表。
2. 执行 Stage 6 收集统计、Stage 7 微调；每次启动均显式传入训练配置、基座兼容参数和本实验输出目录。
3. 只在需要合成时运行 `--stage 8 --stop_stage 8`，显式指定 checkpoint；正式训练阶段用 `--stop_stage 7` 限定范围。
4. FastSpeech2 教师的 teacher-forcing 时长提取也是 **Stage 8**，覆盖 train/dev 及需要离线评分的 eval；不能直接照搬旧文档的 `--stage 7`。eval 的音频/时长不得进入学生的训练或归一化统计。

主线运行依赖为 ESPnet、PyTorch/torchaudio、CUDA/cuDNN、NumPy、音频 I/O/重采样、`pyopenjtalk`/OpenJTalk 词典、`jaconv` 和 VITS monotonic alignment 扩展。完整复现版本以 [环境说明](./environment/README.md) 及其 `requirements.freeze.txt` 为准。已有记录为 Thor AArch64、Python 3.12.3、PyTorch/torchaudio 2.11.0+cu130、CUDA 13.0、pyopenjtalk 0.4.1、jaconv 0.5.0；不照抄 2021 年 README 的 Python/PyTorch 旧环境。FastSpeech2 分支再验证 `pyworld`、教师对齐及 ParallelWaveGAN 工具链；当前 VITS smoke 成功不等于这些分支已通过测试。

## 实施阶段

### 阶段 0：冻结代码、预训练模型和硬件基线

1. 固定 ESPnet commit、Python/PyTorch/CUDA 版本和依赖；不要直接改动 `egs2/jvs/tts1`，新建独立的 `egs2/jp_tts/tts1` 配方，方便复现和回滚。
2. 检查 VITS checkpoint 的 `config.yaml`、权重、token list、G2P、cleaner、采样率、FFT/hop、许可证和文件校验值。主候选为 `kan-bayashi/jsut_vits_accent_with_pause`。
3. 记录一台明确的 CPU 基准机（CPU 型号、核心数、内存、操作系统、PyTorch build），并测试原始 JSUT VITS 的端到端速度。若没有目标 x86 机器，先把这次测试机定义为临时基线，不把结果外推到所有 CPU。
4. 用 30–50 条覆盖常见文本的句子检查原模型的日语文本前端和音频输出，特别看汉字多读、数字/日期、英数字、标点、长句和专有名词。

**交付物：**基座模型清单、环境锁定文件、CPU 基线结果、可运行的最小推理脚本。  
**闸门：**确认模型可合法使用；token ID 与前端一致；无 checkpoint key/shape mismatch；原模型可在目标 CPU 上生成有效 WAV。

### 阶段 1：30 小时语料审计与 ESPnet 数据准备

1. 先确认 30 小时是否全部来自同一目标说话人，录音授权是否允许训练和本地分发。原始音频只读保存，不覆盖。
2. 建立逐条 manifest：utterance ID、音频路径、文本、时长、采样率、录音 session、校验值；检测缺失/重复文本、音频损坏、削波、过静音、异常响度和录音条件变化。
3. 按录音 session 或文本内容划分 train/dev/eval，避免同一原文切片跨集合泄漏。初始比例 90/5/5（约 27/1.5/1.5 小时）；eval 保留至少 200 条覆盖数字、汉字、外来语、疑问句、长短句和标点的句子。
4. 为 VITS 生成独立的 22.05 kHz 单声道训练副本，使用高质量重采样；保留原始音频用于人工和客观对照。首轮不做强降噪、激进静音裁切或音调增强，以免改变音色和韵律。
5. 复用基座的 `jaconv` + `pyopenjtalk_accent_with_pause` 前端；对读音不确定的专有名词建立人工读音修正规则。不要未经设计就追加 token：改变 token list 会造成 embedding 维度或 token 语义不匹配。
6. 生成 ESPnet Kaldi 风格数据目录（`wav.scp`、`text`、`utt2spk`、`spk2utt`），并在 `local/data.sh` 中注册这些数据集。按 VITS recipe 将最小时长设为 0.38 秒，实际 Stage 4 只保留严格大于下限、严格小于上限的 train/dev 片段；当前通用脚本上限默认为 20 秒。长句先按语义切分并复核文本对齐，或在显存验证后显式调整上限；输出过滤前后的条数和有效时长，不把丢弃长录音后的数据仍标成“30 小时”。eval 保留原始覆盖范围，长句推理策略单独测试。

**交付物：**冻结的 manifest、train/dev/eval 列表、数据质量报告、ESPnet `data/` 目录、可复现的重采样和文本规范化脚本。  
**闸门：**所有文本与音频一一对应；集合无重复/泄漏；随机听审通过；数据准备可重复运行且校验值一致。

### 阶段 2：VITS 小规模冒烟与全量微调

1. 用 1–3 小时的分层子集跑短程训练，检查预处理 token、loss、checkpoint 加载和合成音频；冒烟训练只用于找配置错误，不据此评判最终音质。
2. 冒烟通过后用完整 train 集微调。参数基线按 JVS recipe：`--g2p pyopenjtalk_accent_with_pause --cleaner jaconv --min_wav_duration 0.38 --fs 22050 --n_fft 1024 --n_shift 256 --win_length null --tts_task gan_tts --feats_extract linear_spectrogram --feats_normalize none --train_config conf/tuning/finetune_vits.yaml`。
3. 从基座的 `config.yaml` 生成并使用它的 token list，完整继承 `tts_conf`；确认前端、模型尺寸和权重一一对应。使用 `--init_param <base-checkpoint>:tts:tts`，显式设置 `ignore_init_mismatch=false`。不要在这轮改变模型层数、token 集、采样率或 mel 配置。正式目标音色实验重新由原始 JSUT 基座初始化，不把仅验证了 20 个 batch 的 smoke checkpoint 当新基座。
4. 用单卡 GPU 训练；JVS 配置给出的参考环境是 1×V100 32 GB、约一天，30 小时语料的实际用时先由 1,000-step profile 估算。保留多个阶段 checkpoint（建议每 5k step），在约 25k/50k step 做首轮质量比较；只有验证集和听感仍改善时才延长到 100k 左右。
5. 训练 loss 只用于发现发散或过拟合，checkpoint 由 dev 的发音、韵律、自然度、音色和固定 CPU 基准共同选择；模型与参数冻结后再进行最终 eval，避免反复用测试集选模型。保留原始基座与所有训练配置以便比较。

**交付物：**VITS 微调权重、配置/token list、训练曲线、多个 checkpoint 合成样本和训练日志。  
**闸门：**无发散或严重过拟合；held-out 句子可稳定合成；日语发音和目标音色达到质量门槛。

### 建议的最小实验矩阵与预算

以下是实验预算，不是已测得的收敛步数；每个 batch 正常包含一次 G 和一次 D 更新，以下 k-step 指训练 batch 数，须另外记录两个优化器实际 step。

| 实验 | 数据和预算 | 交付/决策 |
|---|---|---|
| E0 基座基准 | 不训练；固定文本集与 CPU 线程设置 | 基座听感、读音和速度；沿用历史结果前先重测目标硬件 |
| E1 目标音色小试 | 目标 train 中分层抽取 1–3 小时；先 profile 1k batch，再按 dev 改善决定是否扩展至约 5k | 核对适配、G/D 数值稳定性、断点恢复与新句合成；不能将通过运行检查等同于质量达标 |
| E2 正式 VITS | 全量 train；先预算 25k/50k batch 检查点，必要时延长至约 100k | dev 选模；冻结后做 eval 与听审 |
| E3 VITS prosody 对照 | 仅在读音/韵律问题值得投入时，使用独立前端和同一 split | 不将不同 token 协议的权重混用；只有优于 E2 才扩大预算 |
| E4 FastSpeech2＋vocoder | 仅在 E2 质量达标而 CPU 仍不达标时启动 | 教师、学生、声码器分别计预算，整体端到端对比后决定是否替换 |

VITS 初始优化器遵循 JVS 配方：G/D 均 AdamW、lr=`1e-4`、betas=`[0.8,0.99]`、ExponentialLR gamma=`0.999875`、FP32/`use_amp=false`、`accum_grad=1`；动态 batch 的上游 `batch_bins=5000000` 仅为参考，Thor 上从能稳定运行的较小 batch 起，按长句峰值内存调整。保持足够内存余量后再提高吞吐；若试验 AMP，需单独证明 G/D 稳定性。

上游 `num_iters_per_epoch=1000`、`max_epoch=100` 是约 100k batch 的预算上限，不表示 30 小时录音完整遍历 100 次。记录累计音频小时数、有效遍历次数、每 batch 音频秒数、训练/验证耗时与两个优化器更新次数，避免只比较“epoch”。建议每 1k batch 验证、每 5k 保留长期检查点；同时保留最新恢复状态和 dev 听审胜出的模型，不能只依赖 recipe 默认按 `train.total_count` 保存的最近模型。

训练墙钟时间先由 E1 的稳定 1k batch profile 估算：`预算 ≈ batch 数 × 实测秒/batch + 验证/保存耗时`。例如只有在实测为 1 秒/batch 时，50k batch 才约为 13.9 小时纯训练；若为 3 秒则约 41.7 小时，均未含验证。JVS “V100 约一天”来自小数据适配，不能外推为 Thor 上 30 小时录音的工期。

存储按原始音频、训练副本、特征/统计、模型和恢复点分别估算。30 小时 22.05 kHz mono PCM16 的纯波形约 4.76 GB（不含文件头）；GAN 优化器恢复点会显著大于单份模型权重。开跑前实际测量一个完整 checkpoint，按保留数量预留空间；若启用缓存，额外测量特征占用。数据准备与人工听审另计，不承诺固定总天数。

### 阶段 3：CPU 性能测量和路线选择

在同一台 CPU 基准机上测 JSUT 基座和 VITS 微调模型。固定线程数，分别报告 1/2/4/8 线程（超出物理核心数时不测）的冷启动、模型加载时间、预热后生成时间、RTF、峰值 RSS、模型文件体积和音频时长；样本覆盖 3、10、30 秒。RTF 定义为合成耗时 ÷ 输出语音时长，数值越小越快。报告须包含 G2P/文本前端耗时，不能只计神经网络。

首版目标先定为：常见 10 秒文本在 4 线程下平均 RTF ≤0.5，P95 ≤0.8；若基准机尚未确定，这两个数作为初始验收目标，硬件锁定后再确认。质量目标为盲听 MOS ≥4.0/5；候选间 A/B 的 CMOS 相对 dev 选出的参照候选不低于 -0.2 分。至少 8 名日语母语听者评测 100 条 eval 句，报告评分分布及不确定性；这些是拟定验收目标，尚无达标证据。ASR CER 用于发现读错趋势，不单独作为质量结论；固定关键用例中的专名、数字和明显读音错误必须人工归零，另外报告完整 eval 的读音错误率，不能把关键集零错误外推为任意文本零错误。

**路线闸门：**VITS 同时通过质量与 CPU 门槛就作为首版模型；质量合格但 RTF 不合格，进入阶段 4。记录模型大小与峰值内存，先测量再决定是否设硬上限。

### 阶段 4：仅在 CPU 门槛不达标时做 FastSpeech2 候选

1. 使用 JSUT `pyopenjtalk_accent_with_pause` Tacotron2 checkpoint，按 JVS 配方用目标说话人数据微调教师。为该教师及 FastSpeech2 独立准备 24 kHz 数据副本和统计，保持各自 checkpoint 的特征配置。
2. 用适配后的 Tacotron2 做 teacher-forcing 推理，为 train/dev/eval 生成 durations；抽查低置信、极短/极长和标点位置的时长与对齐图。teacher 是离线训练工具，不进入最终运行时。
3. 使用 token list 完全一致的 JSUT FastSpeech2 checkpoint 微调。保留 checkpoint 的维度和声学参数，先跑一个完整兼容的候选；FastSpeech2 的 pitch/energy 与 durations 按 ESPnet recipe 重新统计/准备。
4. 接入与输出特征配置匹配的 vocoder。ESPnet 的 `Text2Speech` 直接加载路径目前接受 ParallelWaveGAN 工具链的 `.pkl` checkpoint；先用该工具链可训练并输出兼容 checkpoint 的 HiFi-GAN、StyleMelGAN、ParallelWaveGAN 等配置作候选，按本语料自然度和 CPU RTF 比较。若选择其他格式，需单独实现并验证加载 wrapper。最终候选应在目标说话人数据上微调或训练；不得把与采样率/mel 配置不兼容的英语 vocoder 直接当最终方案。
5. 若完整 FastSpeech2 仍太慢，再设计缩小的学生模型（例如较少 encoder/decoder 层和较小隐藏维度），明确这已不是原 checkpoint 的直接 fine-tuning：选择部分权重初始化、真实 mel+duration 训练或蒸馏，并单独做模型质量回归。

**交付物：**教师 checkpoint、durations、FastSpeech2/vocoder 配置与权重、与 VITS 同条件的 CPU/质量对比表。  
**闸门：**FastSpeech2 只有在整体 CPU 更快且质量不低于发布容忍范围时替代 VITS。若没有优势，停止该分支，不继续压缩模型。

### 阶段 5：CPU 运行时整理与发布包

首版用 `espnet2.bin.tts_inference.Text2Speech` 在 CPU 执行（或 `tts_inference.py --ngpu 0`），调优 PyTorch 线程数、线程池和句长上限；模型加载后保持常驻，避免每次请求重载。固定模型随机种子和 VITS 的 `noise_scale`/`noise_scale_dur`，确保回归测试可重复。打包时同时包含权重、ESPnet config、token list、日语 G2P/cleaner 依赖、采样率、模型许可与版本清单。

**发布验收：**干净机器可离线安装；无隐式模型下载；同一输入可复现；端到端 RTF 和 RSS 达标；100 条回归集无关键读音回归；模型、语料与依赖许可可分发。

### 阶段 6：后续 iPhone / Core ML 探索

先冻结 CPU 胜出的网络、输入 token 协议、音频参数和黄金测试集，再单独做导出 Spike：评估动态长度、VITS 随机时长/flow 与卷积声码器对 ONNX/Core ML 的支持；若选 FastSpeech2，则把文本前端、text-to-mel 和 vocoder 拆成可独立验证的模块，并评估 PyOpenJTalk 在 iOS 上的本地实现。目标设备上分别测 Core ML CPU/GPU/ANE 的首包延迟、RTF、峰值内存、包体和持续运行温升。

在 export Spike 通过之前，不承诺首版模型可转 Core ML，也不在当前阶段为 ANE 改写网络结构。若 VITS 无法稳定导出，已验证的 FastSpeech2 + 独立 vocoder 边界会成为手机适配的优先候选。

## 推荐目录与产物

```text
jp_tts/
  refer.md                 # 现有技术背景和约束
  training-plan.md         # 本计划
  manifests/               # 版本化 split/质量审计结果，不放原始录音
  eval/                    # 固定文本集、盲听表和 CPU benchmark
  artifacts/               # 只存模型清单/校验值；大权重放受控存储

espnet/egs2/jp_tts/tts1/   # 后续实施时新建 recipe，不改写 JVS 上游 recipe
  local/data.sh
  run.sh
  conf/tuning/
```

## 源码参考

- [当前 TTS 主脚本](/Users/rgwei/pj/pj_open/espnet/egs2/TEMPLATE/tts1/tts.sh:630)：实际 Stage 6 统计、7 训练、8 推理，以实现为准。
- [JVS TTS 适配说明](/Users/rgwei/pj/pj_open/espnet/egs2/jvs/tts1/README.md:1)：JSUT checkpoint 兼容、VITS 参数、FastSpeech2 教师和时长提取步骤。
- [JVS VITS 微调配置](/Users/rgwei/pj/pj_open/espnet/egs2/jvs/tts1/conf/tuning/finetune_vits.yaml:1)：22.05 kHz 模型参数、训练器配置和参考 GPU 环境。
- [JVS FastSpeech2 微调配置](/Users/rgwei/pj/pj_open/espnet/egs2/jvs/tts1/conf/tuning/finetune_fastspeech2.yaml:1)：当前预训练配置规模；缩小前不能假设权重可直接复用。
- [JSUT TTS 说明](/Users/rgwei/pj/pj_open/espnet/egs2/jsut/tts1/README.md:1)：公开模型、采样率和训练记录。
- [ESPnet TTS recipe 通用说明](/Users/rgwei/pj/pj_open/espnet/egs2/TEMPLATE/tts1/README.md:147)：统计、训练、解码、vocoder、FastSpeech2 对齐和 VITS 特征要求。
- [ESPnet TTS CPU 推理实现](/Users/rgwei/pj/pj_open/espnet/espnet2/bin/tts_inference.py:35)：`Text2Speech` 的 CPU 路径、单句/批处理接口和 vocoder 调用。

## 当前待确认项

- 目标 CPU 基准机型号和线程数；在此之前 RTF 门槛为初始目标。
- 30 小时录音是否全为同一说话人、文本是否已逐句对齐、是否包含不同麦克风/房间条件。
- JSUT 模型权重及其训练数据许可是否覆盖预期用途；主线 VITS 已有成功下载记录，其他候选仅核对了注册信息，仍需实际下载/加载验证。
- 2026-10-28 已在 Thor 通过 GitHub 源码访问和 Zenodo JSUT VITS 基座下载，已记录配置、权重和 token list 的 SHA-256；JSUT README 已归档。正式发布前仍需完成语料及基座权重的授权审核。
- 最终面向的日语风格（标准东京口音、特定年龄/情绪风格）和可接受的模型体积上限。
