# cn_tts 文档导航索引

> 最后更新: 2026-11-14

---

## 快速入口

| 目标 | 文档 |
|-----|------|
| 5 分钟了解整个项目 | `../00_QUICK_START.md` |
| 完整知识体系（推荐） | `KNOWLEDGE_BASE.md` ⭐ |
| 数据集质量评估方法 | `DATASET_QUALITY_METRICS.md` |
| 实际运行脚本说明 | `../README.md` |
| 问题排查 + 实施步骤 | `../IMPLEMENTATION_GUIDE.md` |

---

## 文档分类

### 架构 & 概念

| 文件 | 内容 |
|-----|------|
| `KNOWLEDGE_BASE.md` | 整合知识库：三层架构、技术演进、G2P、Mel谱图、多GPU等 |
| `MEL_SPECTROGRAM_EXPLAINED.md` | Mel谱图通俗解释（声音热力图） |
| `TTS_EVOLUTION_TIMELINE.md` | Tacotron2→FastSpeech→VITS 技术路线时间线 |
| `VITS_VOCODER_TRAINING.md` | VITS训练是否需要训练 Vocoder |
| `TRAINING_VS_INFERENCE.md` | 训练 vs 推理时 G2P/VITS 的分工 |
| `YOUR_UNDERSTANDING_CORRECT.md` | G2P/VITS/Vocoder 三层架构通用性 |
| `MULTILINGUAL_G2P_MAINTENANCE.md` | 多语言 G2P 维护方式 |

### 数据格式 & 预处理

| 文件 | 内容 |
|-----|------|
| `CSMSC_DATA_FORMAT_GUIDE.md` | CSMSC 原始数据格式详解 |
| `CSMSC_ESPNET_COMPATIBILITY.md` | CSMSC 与 ESPnet 兼容性分析 |
| `TEXT_PREPROCESSING_PIPELINE.md` | 汉字→拼音→ESPnet text 完整流水线 |
| `GENERIC_CORPUS_CONVERSION_GUIDE.md` | 通用语料转 ESPnet 格式指南 |
| `PADDLESPEECH_VITS_DATA_PROCESSING.md` | PaddleSpeech 4阶段预处理流程 |
| `PADDLESPEECH_VS_ESPNET_COMPARISON.md` | 两个框架数据处理方式对比 |
| `FOUR_FILES_EXPLANATION.md` | wav.scp/text/utt2spk/spk2utt 四文件作用 |
| `SINGLE_SPEAKER_REDUNDANCY.md` | 单说话人时 spk 文件冗余性说明 |
| `WHY_PINYIN_NOT_CHINESE.md` | 为什么训练语料用拼音而不是汉字 |
| `WHY_NO_TONE_MARKS.md` | 音调丢失 bug 的分析与修复记录 |

### 模型 & 训练

| 文件 | 内容 |
|-----|------|
| `ESPNET_CHINESE_MODELS_UNIFIED_ANALYSIS.md` | ESPnet 官方 7 个中文 TTS 模型全景分析 |
| `VITS_VOICE_CLONING_ANALYSIS.md` | 单说话人 VITS 能否克隆音色 |
| `VITS_GAN_PARAMETERS_OPTIMIZATION.md` | GAN 参数调优指南 |
| `VITS_MULTI_GPU_TRAINING_ACCELERATION.md` | 多 GPU DDP+AMP 加速详解 |

### 质量评估

| 文件 | 内容 |
|-----|------|
| `DATASET_QUALITY_METRICS.md` | 数据集质量评估维度、工具代码、评分公式 |

### Bug & 修复记录

| 文件 | 内容 |
|-----|------|
| `SPK2UTT_EMPTY_ISSUE.md` | spk2utt 为空的原因及修复 |
| `WHY_NO_TONE_MARKS.md` | 音调数字被移除的 bug 记录 |

---

## 脚本说明

```
scripts/
├── convert_csmsc_to_espnet.py  将 CSMSC 原始数据转换为 ESPnet Kaldi 格式
│                               ⚠ 已知问题: 韵母多样性受限（韵母只有 a/i/e/u/o）
├── fix_spk2utt.py              修复空 spk2utt 文件（纯 Python 实现）
├── 02_prepare_data.py          通用语料预处理（适用 0202cn 等自有数据集）
├── analyze_coverage.py         音素覆盖度分析 — python3 scripts/analyze_coverage.py data/train/text
└── check_quality.py            音频质量检查   — python3 scripts/check_quality.py data/train/wav.scp
```

---

## 数据质量实测结果（CSMSC）

```
声母覆盖率: 100.0%  (21/21) ✓
韵母覆盖率:  14.3%   (5/35) ⚠ 转换脚本问题导致，非原始数据集问题
声调覆盖率: 100.0%          ✓
综合评级: C（待修复韵母问题后可达 A）
```

**下一步**: 修改 `convert_csmsc_to_espnet.py`，从 TextGrid 正确解析完整音节（声母+韵母+声调），或直接用 CSMSC 附带中文文本 + `pypinyin` 生成拼音序列。

---

*文档总数: 24 份 | 脚本: 5 个 | 最后整理: 2026-11-14*
