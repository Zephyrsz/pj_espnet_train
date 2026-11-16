> 新服务器 cn0202 的可执行配方、预处理代码与迁移说明请使用 [cn0202/README.md](cn0202/README.md)。该配方部署于 `/app/tts_tr/tr/cn0202`；本目录原有脚本保留作历史参考。

# 中文TTS模型训练完整指南

基于ESPnet VITS的中文语音合成模型训练

## 快速开始

```bash
# 1. 准备数据 (自动生成Kaldi格式文件)
python3 scripts/02_prepare_data.py

# 2. 验证数据
utils/validate_data_dir.sh data/train
utils/validate_data_dir.sh data/valid
utils/validate_data_dir.sh data/test

# 3. 启动训练 (根据GPU情况调整)
bash run.sh --stage 1 --stop_stage 12 --ngpu 1

# 4. 查看训练进度
tensorboard --logdir exp/
```

---

## 目录结构

```
cn_tts/
├── 00_QUICK_START.md            # 快速开始指南
├── README.md                    # 本文件
├── run.sh                       # 训练主脚本
├── scripts/
│   ├── 01_prepare_audio.sh      # 音频采样率转换
│   ├── 02_prepare_data.sh       # 生成Kaldi格式 (bash版)
│   └── 02_prepare_data.py       # 生成Kaldi格式 (python版)
├── conf/
│   └── tuning/
│       └── train_vits.yaml      # VITS训练配置
├── data/                        # 训练数据 (生成)
│   ├── train/
│   ├── valid/
│   └── test/
├── exp/                         # 训练输出 (生成)
│   └── tts_train_vits_raw_phn_pypinyin_g2p_phone/
└── docs/                        # 文档 (复制)
```

---

## 数据说明

### 输入数据
- **来源**: `/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/`
- **音频**: `wav/` 目录下298个wav文件
- **字幕**: `transcript_utf8.txt` (格式: audio_id:text)

### 输出数据
```
data/train/                 # 80% (238条样本)
├── wav.scp                # utterance_id → 音频路径
├── text                   # utterance_id → 中文文本
├── utt2spk                # utterance_id → 说话人ID
└── spk2utt                # 说话人ID → utterance列表

data/valid/                 # 10% (30条样本)
└── ... (同上)

data/test/                  # 10% (30条样本)
└── ... (同上)
```

---

## 预处理步骤详解

### 步骤1: 音频采样率检查/转换
```bash
bash scripts/01_prepare_audio.sh
```

**作用**: 
- 检查所有wav文件采样率
- 如果不是22.05kHz，自动转换
- 输出到 `audio_prepared/` 目录

**输出**: 统一采样率的wav文件

### 步骤2: 生成Kaldi格式文件
```bash
# Bash版本
bash scripts/02_prepare_data.sh

# 或 Python版本
python3 scripts/02_prepare_data.py
```

**作用**:
- 读取 `transcript_utf8.txt` 和 `wav/` 目录
- 生成Kaldi格式的四个文件 (wav.scp, text, utt2spk, spk2utt)
- 自动划分train/valid/test (80/10/10)
- 生成到 `data/` 目录

**输出**: `data/train`, `data/valid`, `data/test` 目录

### 步骤3: 数据验证
```bash
utils/validate_data_dir.sh data/train
utils/validate_data_dir.sh data/valid
utils/validate_data_dir.sh data/test
```

**检查内容**:
- 所有wav文件都存在
- wav.scp, text, utt2spk行数一致
- 没有重复的utterance_id

---

## 模型训练

### 启动训练
```bash
# 单GPU训练
bash run.sh --stage 1 --stop_stage 12 --ngpu 1

# 双GPU训练 (推荐，约2倍加速)
bash run.sh --stage 1 --stop_stage 12 --ngpu 2
```

### 训练参数调整

修改 `conf/tuning/train_vits.yaml`:

| 参数 | 默认值 | 说明 | 调整建议 |
|------|--------|------|---------|
| max_epoch | 500 | 最大迭代轮数 | 保持不变 |
| batch_bins | 5000000 | 每batch的帧数 | 显存充足可增加到8M |
| num_workers | 4 | 数据加载工作数 | 根据CPU核心数调整 |
| use_amp | false | 混合精度训练 | 可改为true加速 |
| lambda_adv | 1.0 | GAN loss权重 | 如loss不稳定可改为0.5 |

### 训练监控

```bash
# 实时查看tensorboard
tensorboard --logdir exp/

# 查看训练日志
tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log

# 查看GPU使用
watch nvidia-smi
```

### 训练输出

训练完成后输出结构：
```
exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/
├── train.log                    # 训练日志
├── model.pth                    # 最优模型
├── model.last.pth               # 最后的模型
├── optimizer.pth                # 优化器状态
├── checkpoint.pth               # 检查点
└── tensorboard/                 # TensorBoard日志
    ├── train/
    └── valid/
```

---

## 多GPU加速训练

### 双GPU配置 (推荐)

修改 `conf/tuning/train_vits.yaml`:
```yaml
batch_bins: 8000000             # 增加batch (从5M改为8M)
num_workers: 8                  # 增加workers (从4改为8)
use_amp: true                   # 启用混合精度 (可选)
optim_conf:
    lr: 2.5e-4                  # 调整学习率 (2e-4 * sqrt(1.6))
```

启动训练:
```bash
bash run.sh --stage 1 --stop_stage 12 --ngpu 2
```

**预期加速**: 1.8-2.0x (相比单GPU)

### 四GPU配置

修改 `conf/tuning/train_vits.yaml`:
```yaml
batch_bins: 16000000            # 增加batch到16M
num_workers: 16
use_amp: true
optim_conf:
    lr: 3.6e-4                  # 调整学习率 (2e-4 * sqrt(3.2))
```

启动训练:
```bash
bash run.sh --stage 1 --stop_stage 12 --ngpu 4
```

**预期加速**: 3.5-4.0x (相比单GPU)

---

## 常见问题

### Q1: 报错 "CUDA out of memory"
**解决方案**:
1. 减少 `batch_bins` (从5M改为3M)
2. 减少 `num_workers` (从4改为2)
3. 禁用 `use_amp` (从true改为false)

### Q2: Loss变为NaN
**解决方案**:
1. 降低学习率 (从2e-4改为1e-4)
2. 降低 `lambda_adv` (从1.0改为0.5)
3. 增加 `grad_clip` (从-1改为1.0)

### Q3: 训练很慢
**解决方案**:
1. 增加 `num_workers` (根据CPU核心数)
2. 启用 `use_amp: true`
3. 使用多GPU训练

### Q4: 如何继续训练？
```bash
bash run.sh --stage 11 --stop_stage 12 --ngpu 1
```
会自动加载最后的checkpoint继续训练

### Q5: 训练多长时间？
- 298个样本 (约30-40分钟音频)
- 单GPU (V100): 1-2天 (100k步)
- 双GPU: 12-24小时

---

## 模型推理

训练完成后的推理:
```python
from espnet2.bin.tts_inference import Text2Speech

# 加载模型
model = Text2Speech.from_pretrained(
    model_tag=None,  # 使用本地模型
    model_file="exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/model.pth",
    vocoder_file="downloads/hifigan.v1/generator.pth",
    device="cuda"
)

# 进行推理
text = "今天天气真好。"
wav = model(text)["wav"]

# 保存
import soundfile as sf
sf.write("output.wav", wav, 22050)
```

---

## 参考文档

查看 `docs/` 目录下的文档获取更多信息:
- VITS_MULTI_GPU_TRAINING_ACCELERATION.md - 多GPU加速
- VITS_VOICE_CLONING_ANALYSIS.md - 音色特性
- VITS_GAN_PARAMETERS_OPTIMIZATION.md - GAN参数调优
- GENERIC_CORPUS_CONVERSION_GUIDE.md - 语料库转换
- ... (共15份文档)

---

## 许可证和致谢

- 基于 [ESPnet](https://github.com/espnet/espnet)
- 模型架构: [VITS](https://arxiv.org/abs/2106.06103)
- Vocoder: [HiFi-GAN](https://arxiv.org/abs/2010.05646)
- 中文预训练模型: [kan-bayashi/csmsc_vits](https://zenodo.org/record/5499120)

---

*创建时间: 2026-11-11*  
*ESPnet版本: 202301+*  
*Python版本: 3.7+*  
*PyTorch版本: 1.9+*
