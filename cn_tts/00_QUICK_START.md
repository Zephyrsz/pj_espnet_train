# 中文TTS模型训练 - 快速开始指南

## 数据集信息

```
数据来源: /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn
├─ wav/: 298个中文语音文件 (22.05kHz?)
└─ transcript_utf8.txt: 298条转录文本

数据统计:
- 总样本数: 298条
- 说话人: 1个 (单人)
- 语言: 简体中文
- 编码: UTF-8
```

---

## 快速开始 (5步)

### 1. 检查音频采样率
```bash
# 检查第一个音频的采样率
ffprobe wav/000001.wav | grep "Sample rate"

# 如果不是22050Hz，需要转换所有音频
bash scripts/01_prepare_audio.sh
```

### 2. 预处理语料库
```bash
bash scripts/02_prepare_data.sh
```
此脚本会：
- 生成Kaldi格式文件 (wav.scp, text, utt2spk)
- 划分train/valid/test数据集
- 验证数据完整性

### 3. 检查生成的数据
```bash
# 查看生成的文件
ls -lh data/train/
ls -lh data/valid/
ls -lh data/test/

# 验证数据
utils/validate_data_dir.sh data/train
utils/validate_data_dir.sh data/valid
utils/validate_data_dir.sh data/test
```

### 4. 配置和启动训练
```bash
# 使用csmsc_vits配方训练
bash run.sh \
    --stage 1 \
    --stop_stage 12 \
    --tts_task gan_tts \
    --train_config conf/tuning/train_vits.yaml
```

### 5. 查看训练进度
```bash
# 实时查看TensorBoard
tensorboard --logdir exp/
```

---

## 文件结构

```
cn_tts/
├─ data/                    # 训练数据 (预处理后)
│  ├─ train/
│  ├─ valid/
│  └─ test/
├─ scripts/
│  ├─ 01_prepare_audio.sh   # 音频采样率转换
│  ├─ 02_prepare_data.sh    # 生成Kaldi格式
│  ├─ 02_prepare_data.py    # Python版本
│  └─ stats.sh              # 统计脚本
├─ conf/
│  └─ tuning/
│     └─ train_vits.yaml    # VITS训练配置
├─ README.md                # 完整指南
├─ run.sh                   # ESPnet训练主脚本
└─ docs/                    # 文档 (复制过来的)
```

---

## 常用命令速查

```bash
# 重新预处理数据
rm -rf data/
bash scripts/02_prepare_data.sh

# 清除训练结果，重新训练
rm -rf exp/
bash run.sh --stage 1 --stop_stage 12 ...

# 只进行推理 (后期)
bash run.sh --stage 7 --stop_stage 7 ...

# 检查数据和训练日志
tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log
```

---

## 预期结果

训练时间预计：
- 298个样本 (约30-40分钟音频)
- 使用单GPU (V100): ~1-2天 (100k步)
- 使用双GPU (V100): ~12-24小时

训练完成后：
- 模型文件: `exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/`
- 最优检查点: `*.ave.pth`

---

## 下一步

1. ✅ 运行 `bash scripts/02_prepare_data.sh` 预处理数据
2. ✅ 根据GPU情况调整 `conf/tuning/train_vits.yaml`
3. ✅ 运行 `bash run.sh ...` 启动训练
4. ✅ 查看文档了解详细配置

---

*详细信息见 README.md*
