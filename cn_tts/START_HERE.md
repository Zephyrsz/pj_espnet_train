# 中文TTS训练系统 - 完整说明

## 🎯 你现在拥有的

完整的中文TTS模型训练系统，包括：

```
/Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/
├── 📖 快速指南 (3份)
│   ├── 00_QUICK_START.md         ← 从这里开始! (5分钟快速了解)
│   ├── README.md                 ← 完整使用指南
│   └── IMPLEMENTATION_GUIDE.md    ← 详细实施指南
│
├── 🚀 可执行脚本 (2个)
│   ├── quick_start.sh            ← 一键启动 (推荐!)
│   └── run.sh                    ← ESPnet官方训练脚本
│
├── 🔧 数据预处理脚本 (3个)
│   ├── scripts/01_prepare_audio.sh      ← 音频采样率转换
│   ├── scripts/02_prepare_data.sh       ← Kaldi格式生成 (bash版)
│   └── scripts/02_prepare_data.py       ← Kaldi格式生成 (python版)
│
├── ⚙️  训练配置
│   └── conf/tuning/train_vits.yaml      ← VITS训练参数
│
└── 📚 参考文档 (8份, 150+ KB)
    ├── VITS_MULTI_GPU_TRAINING_ACCELERATION.md    ← 多GPU加速
    ├── VITS_GAN_PARAMETERS_OPTIMIZATION.md        ← 参数调优
    ├── CSMSC_DATA_FORMAT_GUIDE.md                 ← 数据格式
    ├── GENERIC_CORPUS_CONVERSION_GUIDE.md         ← 语料库转换
    ├── VITS_VOICE_CLONING_ANALYSIS.md             ← 音色特性
    ├── ESPNET_CHINESE_MODELS_UNIFIED_ANALYSIS.md  ← 模型对比
    ├── TTS_EVOLUTION_TIMELINE.md                  ← 技术背景
    └── DOCUMENT_INDEX.md                          ← 文档索引
```

---

## ⚡ 快速开始 (3种方式)

### 方式1: 一键启动 (最简单) ⭐

```bash
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts

# 单GPU
bash quick_start.sh --ngpu 1

# 双GPU (推荐，2倍加速)
bash quick_start.sh --ngpu 2

# 四GPU (4倍加速)
bash quick_start.sh --ngpu 4
```

**优点**: 自动处理所有步骤

---

### 方式2: 分步执行

```bash
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts

# 1. 生成数据
python3 scripts/02_prepare_data.py

# 2. 验证数据
for set in train valid test; do
    utils/validate_data_dir.sh data/$set
done

# 3. 启动训练
bash run.sh --stage 1 --stop_stage 12 --ngpu 1
```

---

### 方式3: 手动控制 (最灵活)

```bash
# 编辑配置文件调整参数
vi conf/tuning/train_vits.yaml

# 生成数据
python3 scripts/02_prepare_data.py \
    --transcript /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/transcript_utf8.txt \
    --wav-dir /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/wav \
    --output data \
    --train-ratio 0.8 \
    --valid-ratio 0.1

# 启动训练
bash run.sh --stage 1 --stop_stage 12 --ngpu 1 --nj 4
```

---

## 📊 系统功能

### 1️⃣ 数据预处理

**输入**:
```
/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/
├── wav/ (298个音频)
└── transcript_utf8.txt (298行字幕)
```

**处理**:
```
scripts/02_prepare_data.py
  ↓
验证每条音频对应的文本
  ↓
随机打乱样本
  ↓
按8:1:1比例划分train/valid/test
  ↓
生成Kaldi格式文件
```

**输出**:
```
data/train/   (238条样本)
data/valid/   (30条样本)
data/test/    (30条样本)
```

### 2️⃣ 模型训练

**训练框架**: ESPnet VITS  
**配置**: conf/tuning/train_vits.yaml  
**输出**: exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/

**关键参数**:
- max_epoch: 500 (总轮数)
- batch_bins: 5000000 (每batch帧数)
- lr: 2.0e-4 (学习率)
- ngpu: 1/2/4 (GPU数量)

### 3️⃣ 性能优化

**单GPU → 双GPU加速**:
```yaml
batch_bins: 5000000 → 8000000   (+60%)
num_workers: 4 → 8              (+100%)
lr: 2.0e-4 → 2.5e-4             (√1.6x)
预期加速: 1.8-2.0x
```

**单GPU → 四GPU加速**:
```yaml
batch_bins: 5000000 → 16000000  (+220%)
num_workers: 4 → 16             (+300%)
lr: 2.0e-4 → 3.6e-4             (√3.2x)
预期加速: 3.5-4.0x
```

---

## 📖 文档导航

### 新手

1. 📖 **00_QUICK_START.md** (5分钟)
   - 快速了解系统结构
   - 基本使用步骤

2. 📖 **README.md** (15分钟)
   - 完整的使用指南
   - 训练参数说明
   - 常见问题解答

### 进阶用户

3. 📖 **IMPLEMENTATION_GUIDE.md** (30分钟)
   - 详细的实施步骤
   - 完整的排查指南
   - 检查清单

4. 📖 **VITS_MULTI_GPU_TRAINING_ACCELERATION.md**
   - 多GPU加速策略
   - 性能基准数据
   - 最佳实践

### 深度研究

5. 📖 **VITS_GAN_PARAMETERS_OPTIMIZATION.md**
   - GAN参数详解
   - 调参指南

6. 📖 **其他参考文档** (docs/目录)
   - 详细的数据格式说明
   - 语料库转换指南
   - 技术背景信息

---

## 🛠️ 关键命令速查

### 数据准备

```bash
# 生成Kaldi格式数据
python3 scripts/02_prepare_data.py

# 验证数据完整性
utils/validate_data_dir.sh data/train
utils/validate_data_dir.sh data/valid
utils/validate_data_dir.sh data/test

# 重新生成数据 (清除旧数据)
rm -rf data
python3 scripts/02_prepare_data.py
```

### 模型训练

```bash
# 单GPU训练
bash run.sh --stage 1 --stop_stage 12 --ngpu 1

# 双GPU训练 (推荐)
bash run.sh --stage 1 --stop_stage 12 --ngpu 2

# 四GPU训练 (最快)
bash run.sh --stage 1 --stop_stage 12 --ngpu 4

# 继续训练 (从checkpoint恢复)
bash run.sh --stage 11 --stop_stage 12 --ngpu 1
```

### 训练监控

```bash
# 查看实时日志
tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log

# 查看TensorBoard
tensorboard --logdir exp/
# 访问 http://localhost:6006

# 监控GPU
watch nvidia-smi

# 查看完整的训练曲线
grep "train_loss" exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log | tail -20
```

### 模型推理

```python
from espnet2.bin.tts_inference import Text2Speech

# 加载训练好的模型
model = Text2Speech.from_pretrained(
    model_file="exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/model.pth",
    vocoder_file="downloads/hifigan.v1/generator.pth"
)

# 推理
text = "今天天气真好。"
wav = model(text)["wav"]

# 保存音频
import soundfile as sf
sf.write("output.wav", wav, 22050)
```

---

## ⏱️ 预期时间和资源

### 单GPU (V100)
- 数据预处理: 1分钟
- 模型训练: 1-2天 (100k步)
- 总时间: ~24-48小时
- 显存需求: 12GB

### 双GPU (2x V100)
- 数据预处理: 1分钟
- 模型训练: 12-24小时 (1.8-2.0x加速)
- 总时间: ~13-25小时
- 显存需求: 12GB × 2

### 四GPU (4x A100)
- 数据预处理: 1分钟
- 模型训练: 6-12小时 (3.5-4.0x加速)
- 总时间: ~7-13小时
- 显存需求: 40GB × 4

---

## 🎯 完整工作流

```
Step 1: 准备数据 (1分钟)
    python3 scripts/02_prepare_data.py
    ↓
Step 2: 验证数据 (2分钟)
    utils/validate_data_dir.sh data/train
    ↓
Step 3: 调整参数 (可选，5分钟)
    vi conf/tuning/train_vits.yaml
    ↓
Step 4: 启动训练 (12小时-2天)
    bash quick_start.sh --ngpu 1/2/4
    ↓
Step 5: 监控训练 (实时)
    tail -f exp/.../train.log
    tensorboard --logdir exp/
    ↓
Step 6: 模型评估 (完成后)
    python model_inference.py
    ↓
✓ 完成!
```

---

## ❓ 常见问题

### Q1: 我应该选择哪种启动方式?

**答**: 对大多数人来说:
1. 第一次: 使用 `quick_start.sh --ngpu 1` 测试
2. 确认无误后: 使用 `--ngpu 2/4` 获得加速
3. 遇到问题: 查看 IMPLEMENTATION_GUIDE.md

### Q2: 训练多久能得到模型?

**答**: 取决于GPU数量
- 单GPU (V100): 1-2天
- 双GPU (V100): 12-24小时
- 四GPU (A100): 6-12小时

### Q3: 需要修改什么参数?

**答**: 默认配置已经优化
- 可选: 根据GPU调整 batch_bins 和 num_workers
- 如遇问题: 查看 IMPLEMENTATION_GUIDE.md 的问题排查章节

### Q4: 训练失败了怎么办?

**答**: 按这个顺序检查:
1. 查看日志: `tail -f exp/.../train.log`
2. 查看指南: IMPLEMENTATION_GUIDE.md 的排查章节
3. 重置数据: `rm -rf data && python3 scripts/02_prepare_data.py`
4. 重新训练: `bash quick_start.sh --ngpu 1`

### Q5: 如何使用训练好的模型?

**答**: 查看本文件的"模型推理"部分或:
- 查看文档: docs/GENERIC_CORPUS_CONVERSION_GUIDE.md

---

## 📋 完整检查清单

- [ ] 原始数据存在 (`/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/`)
- [ ] 脚本已下载 (`/Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/`)
- [ ] Python版本 ≥ 3.7
- [ ] PyTorch版本 ≥ 1.9
- [ ] CUDA版本 ≥ 10.2 (如使用GPU)
- [ ] ESPnet已安装
- [ ] 运行 `python3 scripts/02_prepare_data.py` 成功
- [ ] 数据验证通过
- [ ] 运行 `bash quick_start.sh --ngpu 1` 启动训练
- [ ] 监控训练进度
- [ ] 训练完成后验证模型

---

## 🚀 立即开始

```bash
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts

# 一行命令启动训练!
bash quick_start.sh --ngpu 1

# 或查看快速指南
cat 00_QUICK_START.md
```

---

## 📞 需要帮助?

1. **快速问题**: 查看 00_QUICK_START.md
2. **详细指南**: 查看 README.md
3. **完整指南**: 查看 IMPLEMENTATION_GUIDE.md
4. **特定主题**: 查看 docs/ 目录
5. **错误排查**: 查看 IMPLEMENTATION_GUIDE.md 的排查章节

---

*版本: 1.0*  
*创建时间: 2026-11-11*  
*所有文件位置: /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/*  
*原始数据: /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/*  
*参考文档: jp_tts/environment/*
