# 中文TTS模型训练 - 完整实施指南

## 📋 概览

本指南涵盖从原始语料库到训练完成的整个流程：

```
原始数据 (/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/)
    ↓
数据预处理 (scripts/02_prepare_data.py)
    ↓
Kaldi格式生成 (data/train/valid/test)
    ↓
模型训练 (run.sh)
    ↓
✓ 完成!
```

---

## 🚀 三种启动方式

### 方式1: 一键快速启动 (推荐)

```bash
# 单GPU
bash quick_start.sh --ngpu 1

# 双GPU (2倍加速)
bash quick_start.sh --ngpu 2

# 四GPU (3.5-4倍加速)
bash quick_start.sh --ngpu 4
```

**优势**: 自动处理所有步骤，包括参数调整

---

### 方式2: 分步手动执行

**步骤1: 生成Kaldi格式数据**
```bash
python3 scripts/02_prepare_data.py
```

**步骤2: 验证数据**
```bash
for set in train valid test; do
    utils/validate_data_dir.sh data/$set
done
```

**步骤3: 调整训练参数** (如需要)
```bash
# 编辑配置文件
vi conf/tuning/train_vits.yaml
```

**步骤4: 启动训练**
```bash
bash run.sh --stage 1 --stop_stage 12 --ngpu 1
```

---

### 方式3: 使用ESPnet官方方法

如果有ESPnet的标准recipe环境：

```bash
# 复制到ESPnet目录
cp -r /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts egs2/cn_tts

# 进入目录
cd egs2/cn_tts

# 运行
bash run.sh --stage 1 --stop_stage 12
```

---

## 📊 数据预处理详解

### 输入数据格式
```
/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/
├── wav/                        # 298个wav文件
│   ├── 000001.wav
│   ├── 000002.wav
│   └── ...
└── transcript_utf8.txt         # UTF-8编码的转录
    000001:你好，欢迎每天听本书。
    000002:今天为您解读的是王安忆的长篇小说。
    ...
```

### 预处理脚本功能

**Python脚本** (`scripts/02_prepare_data.py`):
```python
# 功能:
1. 读取 transcript_utf8.txt 和 wav/ 目录
2. 验证每个音频对应的文本存在
3. 随机打乱样本
4. 按比例划分:
   - train: 80% (238条)
   - valid: 10% (30条)
   - test: 10% (30条)
5. 生成Kaldi格式文件:
   - wav.scp: utterance_id → 音频绝对路径
   - text: utterance_id → 中文文本
   - utt2spk: utterance_id → 说话人ID
   - spk2utt: 说话人ID → 所有utterance ID列表
```

### 输出文件结构

```
data/train/
├── wav.scp (238行)
├── text (238行)
├── utt2spk (238行)
└── spk2utt (1行)

data/valid/
├── wav.scp (30行)
├── text (30行)
├── utt2spk (30行)
└── spk2utt (1行)

data/test/
├── wav.scp (30行)
├── text (30行)
├── utt2spk (30行)
└── spk2utt (1行)
```

---

## ⚙️ 训练配置

### 默认配置 (单GPU)

```yaml
# conf/tuning/train_vits.yaml
max_epoch: 500                  # 总训练轮数
batch_bins: 5000000             # 每batch的帧数
num_workers: 4                  # 数据加载工作数
use_amp: false                  # 混合精度 (False=FP32)
lambda_adv: 1.0                 # GAN loss权重
optim_conf:
    lr: 2.0e-4                  # 学习率
```

### 双GPU推荐配置

```yaml
max_epoch: 500
batch_bins: 8000000             # ↑ 增加60%
num_workers: 8                  # ↑ 增加2倍
use_amp: true                   # ✓ 启用 (可选，提速20%)
lambda_adv: 1.0
optim_conf:
    lr: 2.5e-4                  # ↑ sqrt(1.6) * 2e-4
```

### 四GPU推荐配置

```yaml
max_epoch: 500
batch_bins: 16000000            # ↑ 增加3.2倍
num_workers: 16                 # ↑ 增加4倍
use_amp: true                   # ✓ 启用
lambda_adv: 1.0
optim_conf:
    lr: 3.6e-4                  # ↑ sqrt(3.2) * 2e-4
```

---

## 📈 训练监控

### 实时监控

```bash
# 终端1: 查看训练日志
tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log

# 终端2: 查看TensorBoard
tensorboard --logdir exp/
# 访问 http://localhost:6006

# 终端3: 监控GPU
watch nvidia-smi
```

### 关键指标

**训练日志中的关键指标**:
- `generator_loss`: 生成器总损失 (应该下降)
- `discriminator_loss`: 判别器损失 (应该稳定)
- `mel_loss`: Mel频谱损失 (应该下降)
- `l1_loss`: L1损失 (应该下降)
- `duration_loss`: 时长预测损失 (应该下降)

**TensorBoard可视化**:
- Training loss curves (训练损失曲线)
- Validation loss curves (验证损失曲线)
- Learning rates (学习率曲线)
- Audio samples (音频样本)

---

## 🛠️ 常见问题排查

### 问题1: CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**原因**: Batch size太大或显存不足

**解决**:
```bash
# 在run.sh中降低参数
--batch_bins 3000000            # 从5M降到3M
--num_workers 2                 # 从4降到2
```

或编辑 `conf/tuning/train_vits.yaml`:
```yaml
batch_bins: 3000000
num_workers: 2
use_amp: false
```

### 问题2: Loss变为NaN

```
train loss: nan
```

**原因**: 学习率太高或GAN不稳定

**解决**:
```yaml
# 降低学习率
optim_conf:
    lr: 1.0e-4                  # 从2e-4降到1e-4

# 或降低GAN loss权重
lambda_adv: 0.5                 # 从1.0降到0.5
```

### 问题3: 显存占用不均衡

```
GPU 0: 95% | GPU 1: 30%
```

**原因**: Batch size太小，某个GPU闲置

**解决**: 增加batch_bins
```yaml
batch_bins: 10000000            # 增加到10M
```

### 问题4: 训练速度慢

**原因**: 数据加载成为瓶颈

**解决**:
```yaml
num_workers: 16                 # 增加workers
use_amp: true                   # 启用混合精度
```

### 问题5: 模型不收敛

**原因**: 学习率不合适或数据质量问题

**检查**:
1. 验证数据 `utils/validate_data_dir.sh data/train`
2. 查看样本文本是否正确 `head data/train/text`
3. 尝试调整学习率 `lr: 1e-4` 或 `lr: 5e-4`

---

## ✅ 完整检查清单

### 数据准备阶段

- [ ] 原始数据存在: `/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/`
- [ ] wav/ 目录包含298个wav文件
- [ ] transcript_utf8.txt 包含298行转录
- [ ] 文本编码为UTF-8

### 数据预处理

- [ ] 运行 `python3 scripts/02_prepare_data.py` 成功
- [ ] `data/train/` 包含238个样本
- [ ] `data/valid/` 包含30个样本
- [ ] `data/test/` 包含30个样本
- [ ] 所有 wav.scp, text, utt2spk, spk2utt 文件都存在

### 数据验证

- [ ] `utils/validate_data_dir.sh data/train` 通过
- [ ] `utils/validate_data_dir.sh data/valid` 通过
- [ ] `utils/validate_data_dir.sh data/test` 通过

### 训练前准备

- [ ] `conf/tuning/train_vits.yaml` 已根据GPU数量调整
- [ ] `run.sh` 是可执行的
- [ ] 有足够的磁盘空间 (~50GB用于训练)
- [ ] 有足够的GPU显存

### 训练启动

- [ ] 运行 `bash run.sh --stage 1 --stop_stage 12 --ngpu N` 启动训练
- [ ] TensorBoard 正常显示 (http://localhost:6006)
- [ ] 没有CUDA错误或内存错误
- [ ] GPU利用率 >80%

### 训练监控

- [ ] 定期检查损失曲线 (应该下降)
- [ ] 定期检查验证loss
- [ ] 没有出现NaN或Inf
- [ ] 平均每个epoch耗时在合理范围

---

## 📝 训练完成后

### 模型评估
```bash
# 模型位置
exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/model.pth

# 从test集进行推理评估
# (需要在Python环境中进行)
```

### 模型导出/部署
```python
from espnet2.bin.tts_inference import Text2Speech

model = Text2Speech.from_pretrained(
    model_file="exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/model.pth"
)

# 推理
wav = model("你好世界")["wav"]
```

---

## 📖 相关文档

查看 `docs/` 目录了解更多:

- **VITS_MULTI_GPU_TRAINING_ACCELERATION.md** - 多GPU加速详解
- **VITS_GAN_PARAMETERS_OPTIMIZATION.md** - GAN参数调优
- **CSMSC_DATA_FORMAT_GUIDE.md** - ESPnet数据格式详解
- **GENERIC_CORPUS_CONVERSION_GUIDE.md** - 通用语料库转换
- **TTS_EVOLUTION_TIMELINE.md** - TTS技术演进

---

## 🎯 预期结果

### 训练时间
- **单GPU (V100)**: 1-2天 (100k步)
- **双GPU (V100)**: 12-24小时 (1.8-2.0x加速)
- **四GPU (A100)**: 8-12小时 (3.5-4.0x加速)

### 音质
- 使用298个样本训练
- 预期音质: 良好 (对于高质量语料库)
- 建议: 更多数据(>500小时)会显著提升音质

### 计算成本
- 显存需求: 6-32GB (取决于batch size和GPU数量)
- 磁盘需求: ~50GB (模型、checkpoint、日志)
- 总计算时间: 1-48小时 (取决于GPU配置)

---

## ❓ 需要帮助?

1. **查看日志**: `tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log`
2. **查看配置**: `cat conf/tuning/train_vits.yaml`
3. **查看文档**: `ls docs/` 和 README.md
4. **重新预处理**: `rm -rf data && python3 scripts/02_prepare_data.py`

---

*文档版本: 1.0*  
*最后更新: 2026-11-11*  
*ESPnet版本: 202301+*
