# 中文TTS知识库

> 覆盖从TTS架构、模型选型、数据格式、语料预处理到模型训练的完整知识体系

---

## 目录

1. [TTS系统整体架构](#1-tts系统整体架构)
2. [技术路线演进](#2-技术路线演进)
3. [模型格式与部署统一性](#3-模型格式与部署统一性)
4. [音色与语音克隆](#4-音色与语音克隆)
5. [核心概念解析](#5-核心概念解析)
6. [语料格式与预处理](#6-语料格式与预处理)
7. [数据集质量评估](#7-数据集质量评估)
8. [多GPU训练加速](#8-多gpu训练加速)
9. [本项目的具体实现](#9-本项目的具体实现)

---

## 1. TTS系统整体架构

### 1.1 三层架构

中文TTS系统分三个独立层次，各层职责明确：

```
用户输入: "你好世界"
    ↓
┌─────────────────────────────────────┐
│  第1层: G2P模块 (通用工具)           │
│  "你好世界" → "ni3 hao3 shi4 jie4"  │
│  作用: 汉字 → 拼音，处理多音字歧义   │
└────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  第2层: VITS模型 (音色模型)          │
│  拼音序列 → Mel谱图                  │
│  作用: 生成特定说话人的声学特征       │
└────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  第3层: Vocoder/HiFi-GAN (通用工具) │
│  Mel谱图 → 音频波形                  │
│  作用: 频谱转换为可播放音频           │
└────────────────────────────────────┘
    ↓
最终音频输出
```

### 1.2 各层的通用性

| 层次 | 模块 | 通用范围 | 是否需要重新训练 |
|-----|------|---------|---------------|
| G2P | pypinyin_g2p_phone | 中文通用 | 否 |
| VITS | 音色模型 | 说话人特定 | **是（核心任务）** |
| Vocoder | HiFi-GAN | 所有语言通用 | 否（用预训练的） |

### 1.3 训练 vs 推理的区别

**关键认知**：模型本身并不直接处理汉字

```
训练时:  拼音序列 → VITS学习 → Mel谱图映射
推理时:  汉字 → G2P → 拼音 → VITS → Mel → Vocoder → 音频

VITS模型只知道:
  ✓ 拼音/音素ID序列
  ✗ 不知道汉字
  ✗ 不知道汉字到拼音的规则
```

---

## 2. 技术路线演进

### 2.1 时间线

```
2017-2018  Tacotron2/Transformer  →  自回归, 需要Vocoder, 推理慢
2019-2020  FastSpeech系列         →  并行解码, 仍需Vocoder, 需duration标注
2021       VITS                   →  端到端单阶段, 直接文本→波形
2023+      Matcha-TTS/NaturalSpeech2 → Diffusion方向，音质更优但推理慢
```

### 2.2 各方案对比

| 方案 | 年份 | RTF(CPU) | MOS音质 | 阶段数 | 推荐 |
|-----|------|---------|---------|--------|------|
| Tacotron2 | 2018 | ~0.8 | 3.8 | 2 | ❌ 淘汰 |
| FastSpeech2 | 2020 | ~0.08 | 4.0 | 2 | ⚠️ 低延迟场景 |
| **VITS** | **2021** | **~0.25** | **4.2** | **1** | **✅ 推荐** |
| Matcha-TTS | 2023 | ~0.15 | 4.2 | 1 | ⚠️ 生态未成熟 |
| NaturalSpeech2 | 2023 | ~1.5 | 4.4 | 1 | ❌ CPU不可用 |

> RTF = Real-Time Factor，生成1秒音频所需时间，越小越好

### 2.3 Tacotron2直接pass的理由

- RTF ~0.8：生成10秒音频需要8秒
- 需要单独Vocoder（两阶段pipeline）
- 音质不如VITS
- 唯一保留场景：学术基准对比

---

## 3. 模型格式与部署统一性

### 3.1 ESPnet中文TTS模型全景

**ESPnet Model Zoo官方发布的中文预训练模型（7个）：**

| 模型 | 架构 | 采样率 | 阶段 |
|-----|------|--------|------|
| kan-bayashi/csmsc_tacotron2 | Tacotron2 | 24kHz | 2 |
| kan-bayashi/csmsc_transformer | Transformer | 24kHz | 2 |
| kan-bayashi/csmsc_fastspeech | FastSpeech | 24kHz | 2 |
| kan-bayashi/csmsc_fastspeech2 | FastSpeech2 | 24kHz | 2 |
| kan-bayashi/csmsc_conformer_fastspeech2 | Conformer FS2 | 24kHz | 2 |
| **kan-bayashi/csmsc_vits** | **VITS** | **22.05kHz** | **1** |
| kan-bayashi/csmsc_full_band_vits | Full-band VITS | 44.1kHz | 1 |

### 3.2 统一性

```
✓ 训练框架: 全部基于 ESPnet2
✓ 模型格式: 全部为 PyTorch .pth
✓ 推理接口: 统一 Text2Speech.from_pretrained()
✓ 文本前端: 全部使用 pypinyin_g2p_phone

差异: 仅采样率和Generator上采样因子不同
```

### 3.3 推荐选择

```
针对CPU部署的中日文双语服务:
✓ 中文: kan-bayashi/csmsc_vits (22.05kHz)
✓ 日语: kan-bayashi/jsut_vits (22.05kHz)

理由: 采样率一致，架构相同，推理接口统一
```

---

## 4. 音色与语音克隆

### 4.1 核心认知

```
VITS音色模型的本质：
  文本 → Mel谱图的映射
  
Mel谱图 = 音色的表示
  ✓ 频率分布（女性高频多，男性低频多）
  ✓ 时间变化特征（个人说话习惯）
  ✓ 能量分布（音质特征）

不同说话人的VITS → 生成不同Mel → 不同音色
```

### 4.2 单说话人VITS的局限

```
csmsc_vits 是单音色模型：
  ✗ 推理时无法改变音色
  ✗ 不支持语音克隆
  ✗ 无speaker embedding层

如需多音色:
  方案1: 使用多说话人VITS（推荐）
  方案2: 微调到新说话人（音质最优）
  方案3: Zero-shot TTS（如VALL-E）
```

### 4.3 多语言G2P

每种语言的G2P**必须**分别实现，无法共用：

| 语言 | G2P工具 | 音素数 | 声调 |
|-----|--------|--------|------|
| 中文 | pypinyin + jieba | ~30 | 5个 |
| 日语 | janome/fugashi | ~50 | 无 |
| 英语 | CMUdict + g2p | ~40 | 压力标记 |

---

## 5. 核心概念解析

### 5.1 Mel谱图

**人类听觉视角下的"声音热力图"**

- **X轴**: 时间（每10-50ms一帧）
- **Y轴**: 频率（Mel Scale，符合人类听觉）
- **颜色**: 能量强度（白=强，黑=弱）

```
原始波形: 48000个数字/秒
Mel谱图:  8000个数字/秒 (80频率维 × 100帧)

压缩比: 6倍 ✓

优势:
  ✓ 数据量少（易于训练）
  ✓ 符合人类听觉
  ✓ 高层特征（模型易学习）
```

### 5.2 VITS不训练Vocoder

```
训练阶段: VITS只学习 文本 → Mel 的映射
  Vocoder: 冻结参数，不参与训练

推理阶段: Mel → Vocoder → 音频

建议: 直接使用预训练HiFi-GAN，无需重新训练
  - 节省2-3天训练时间
  - 预训练效果已经很好
  - 业界标准做法
```

### 5.3 Kaldi格式四个文件的作用

| 文件 | 格式 | 作用 | 冗余性 |
|-----|------|------|--------|
| **wav.scp** | `utt_id /path/to.wav` | 音频索引 | 必需 |
| **text** | `utt_id 拼音序列` | 文本转录 | 必需 |
| **utt2spk** | `utt_id speaker_id` | 说话人映射 | 单说话人时形式上必需 |
| **spk2utt** | `speaker_id utt_id...` | 反向索引 | 单说话人时完全冗余 |

> 单说话人时 utt2spk 和 spk2utt 冗余，但仍建议保留以兼容ESPnet标准格式

---

## 6. 语料格式与预处理

### 6.1 CSMSC数据集结构

```
CSMSC（中文标准普通话语料）:
  Wave/              10,001个wav (48kHz, 16-bit, Mono)
  PhoneLabeling/     10,000个TextGrid (音素级对齐标注)
  ProsodyLabeling/   韵律标注

统计:
  总样本: 10,000条
  总时长: ~12小时
  说话人: 1个女性 (Baker)
  平均时长: 2.5-3.5秒/条
```

### 6.2 完整的预处理流程

```
原始汉字字幕 (transcript_utf8.txt)
    ↓
【步骤1: G2P转换】(调用G2P模块)
"今天天气很好" → "jin1 tian1 tian1 qi4 hen3 hao3"

问题: 此步骤之前存在bug，音调数字被删除
修复: convert_csmsc_to_espnet.py 第86行
  改前: re.sub(r'\d', '', p)  # 删除音调
  改后: p  # 保留音调

    ↓
【步骤2: 生成Kaldi文件】
  → data/train/text (拼音+音调)
  → data/train/wav.scp
  → data/train/utt2spk
  → data/train/spk2utt

    ↓
【步骤3: 验证】
  $ utils/validate_data_dir.sh data/train
```

### 6.3 PaddleSpeech的4阶段预处理

```
Stage 0: TextGrid → durations.txt (音素时长提取)
Stage 1: wav(48kHz) → Mel谱图 → dump/raw/*.npy (降采样+特征提取)
Stage 2: 计算统计 → feats_stats.npy (mean/std)
Stage 3: (Mel-mean)/std → dump/norm/ (特征归一化)
```

**ESPnet vs PaddleSpeech对比**：

| 方面 | ESPnet | PaddleSpeech |
|-----|--------|-------------|
| 特征提取 | 在线（训练时）| 离线预计算 |
| 存储格式 | Kaldi文件 | .npy + jsonl |
| 训练速度 | 中等 | 快（预计算）|
| 灵活性 | 高 | 低 |

---

## 7. 数据集质量评估

### 7.1 核心原则

**TTS数据集质量 = 音素覆盖全面性 + 音频质量 + 标注准确性**

覆盖各种发音场景是第一要务。

### 7.2 评估维度

#### 音素覆盖度（权重40%）

```
必须覆盖:
  声母: 21个 (b p m f d t n l g k h j q x zh ch sh r z c s)
  韵母: 39个 (a o e i u ü ai ei ui ao ou iu ie üe er an en...)
  声调: 5个 (1声 2声 3声 4声 轻声)

标准:
  每个音素出现 ≥50次
  常用音节覆盖率 ≥95%
  全部音节覆盖率 ≥80%
```

#### 音频质量（权重30%）

```
信噪比 SNR:
  优秀: ≥40dB
  良好: 30-40dB
  可接受: 20-30dB
  较差: <20dB (需重录)

其他:
  采样率: 22.05/24/48kHz，统一即可
  格式: WAV PCM 16-bit
```

#### 时长分布（权重15%）

```
理想分布:
  2-6秒: 60%
  6-10秒: 30%
  10-15秒: 10%
  >20秒: 避免
```

#### 文本多样性（权重15%）

```
词汇量 ≥5000个
句式: 陈述/疑问/感叹混合
领域: 新闻/对话/科技/生活
```

### 7.3 质量评估脚本

```bash
# 音素覆盖分析
python3 scripts/analyze_coverage.py data/train/text

# 音频质量检查  
python3 scripts/check_quality.py data/train/wav.scp
```

### 7.4 最低标准

```
✓ 所有基本音素 ≥30次出现
✓ SNR ≥20dB
✓ 至少5,000条样本
✓ 总时长 ≥5小时
```

---

## 8. 多GPU训练加速

### 8.1 推荐配置

| GPU数 | Batch | 学习率公式 | 预期加速 |
|------|-------|----------|---------|
| 1 (基准) | 5M | 2e-4 | 1.0x |
| 2 | 8M | 2e-4×√1.6≈2.5e-4 | ~1.9x |
| 4 | 16M | 2e-4×√3.2≈3.6e-4 | ~3.8x |

**核心公式**：`lr_new = lr_old × sqrt(batch_increase_factor)`

### 8.2 配置修改

修改 `conf/tuning/train_vits.yaml`：

```yaml
# 双GPU
batch_bins: 8000000
num_workers: 8
use_amp: true
optim_conf:
    lr: 2.5e-4
optim2_conf:
    lr: 2.5e-4   # 必须与Generator相同!
```

### 8.3 启动命令

```bash
# 双GPU
CUDA_VISIBLE_DEVICES=0,1 bash run.sh \
    --stage 1 --stop_stage 12 \
    --gpus "0,1" --ngpu 2 \
    --tts_task gan_tts \
    --train_config conf/tuning/train_vits.yaml
```

### 8.4 GAN参数已优化，无需调整

ESPnet的VITS参数经过3年社区验证：

```yaml
# 这些参数已是最优值
lr: 2.0e-4           # Generator和Discriminator相同
lambda_mel: 45.0     # Mel loss权重（最重要）
lambda_adv: 1.0
betas: [0.8, 0.99]   # 保守的Adam参数
```

**使用预训练模型推理时**：GAN参数完全无关，直接加载即可。

---

## 9. 本项目的具体实现

### 9.1 目录结构

```
cn_tts/
├── 00_QUICK_START.md           ← 5分钟快速了解
├── README.md                   ← 完整使用指南
├── IMPLEMENTATION_GUIDE.md     ← 详细实施+问题排查
├── START_HERE.md               ← 新手入口
├── run.sh                      ← ESPnet训练脚本
├── quick_start.sh              ← 一键启动
├── conf/tuning/train_vits.yaml ← 训练配置
├── scripts/
│   ├── 02_prepare_data.py          ← 通用语料预处理
│   ├── convert_csmsc_to_espnet.py  ← CSMSC转换 (已修复音调bug)
│   └── fix_spk2utt.py              ← 修复spk2utt
├── data/
│   ├── train/ (8000条)
│   ├── valid/ (1000条)
│   └── test/ (1000条)
└── docs/                       ← 23份知识文档
```

### 9.2 数据来源

```
CSMSC: /Users/rgwei/pj/pj_my/dataset_dl/csmsc/
  已处理为ESPnet格式到 data/

0202cn: /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/
  298条样本，可用 scripts/02_prepare_data.py 处理
```

### 9.3 数据质量现状（实测）

运行 `python3 scripts/analyze_coverage.py data/train/text` 得到：

```
声母覆盖率: 100.0%  (21/21)  ✓
韵母覆盖率:  14.3%   (5/35)  ⚠ 只有 a i e u o 五种
声调覆盖率: 100.0%           ✓
综合评级: C
```

**根本原因**：`convert_csmsc_to_espnet.py` 的 `phone_to_pinyin` 映射表把每个声母固定映射到一个默认音节（`h`→`ha`，`j`→`ji`），实际的韵母信息被丢弃了。这是一个设计层面的问题，与音调 bug 相互独立。

**解决路径（优先级从高到低）**：
1. 直接使用 CSMSC 附带的中文文本（`001-010.txt`）+ `pypinyin` 生成正确拼音序列（推荐）
2. 修改 `convert_csmsc_to_espnet.py`，从 TextGrid 文件正确解析完整音节（声母+韵母+声调）
3. 维持现状继续训练——音色学习仍可进行，但模型对韵母变化的建模能力受限

### 9.4 已修复的Bug

**音调数字丢失（已修复）**

```python
# convert_csmsc_to_espnet.py 第86行

# 修复前 (主动删除音调)
main_phones = [re.sub(r'\d', '', p) for p, _, _ in phones]

# 修复后 (保留音调)
main_phones = [p for p, _, _ in phones]
```

**spk2utt为空（已修复）**

```bash
# 通过fix_spk2utt.py生成
python3 scripts/fix_spk2utt.py data/train
```

### 9.5 训练步骤

```bash
# 1. 生成数据（CSMSC）
python3 scripts/convert_csmsc_to_espnet.py \
    --csmsc-root /Users/rgwei/pj/pj_my/dataset_dl/csmsc \
    --output-dir data

# 2. 验证数据
python3 scripts/fix_spk2utt.py data/train
python3 scripts/fix_spk2utt.py data/valid
python3 scripts/fix_spk2utt.py data/test

# 3. 启动训练
bash quick_start.sh --ngpu 1
```

---

## 附：常见问题速查

| 问题 | 答案 |
|-----|------|
| VITS是最新最优的吗？ | 不是最新，但2026年工业界仍是最优选 |
| GAN参数需要调整吗？ | 不需要，ESPnet已预优化 |
| Vocoder需要训练吗？ | 不需要，用预训练的HiFi-GAN |
| spk2utt文件为空怎么办？ | 运行 `fix_spk2utt.py` |
| 文本为什么用拼音而不是汉字？ | VITS本身不认识汉字，需要G2P转换 |
| 单说话人支持语音克隆吗？ | 不支持，需要多说话人VITS |
| 音调为什么消失了？ | 之前的bug，已修复（v36606d7） |

---

*整理时间: 2026-11-14*  
*涵盖内容: TTS架构 / VITS模型 / 数据格式 / 预处理 / 质量评估 / 多GPU训练*
