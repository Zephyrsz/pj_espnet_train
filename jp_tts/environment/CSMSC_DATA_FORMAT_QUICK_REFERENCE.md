# CSMSC数据格式 - 快速参考

## 30秒快速了解

**CSMSC是什么？**
- 中文标准普通话语料库
- 13,100条语音 (~10小时)
- 1个女性说话人
- 采样率22.05kHz

**数据结构是什么？**
```
数据目录/
├─ wav.scp      ← utterance_id → 音频文件路径
├─ text         ← utterance_id → 中文文本
├─ utt2spk      ← utterance_id → 说话人ID
└─ spk2utt      ← 说话人ID → 所有utterance
```

**文本如何处理？**
```
"你好世界"
  ↓ pypinyin
"ni3 hao3 shi4 jie4"
  ↓ g2p_phone (拼音→音素)
"n i3 h ao3 sh i4 j ie4"
  ↓ tokens.txt (音素→ID)
[150, 5, 92, 5, 425, 5, ...]
```

---

## 关键文件格式

### wav.scp
```
000001 /path/to/audio/000001.wav
000002 /path/to/audio/000002.wav
...
```

### text
```
000001 早上好，欢迎使用语音合成系统
000002 我喜欢学习自然语言处理
...
```

### utt2spk
```
000001 baker_female
000002 baker_female
...
```

### spk2utt (自动生成)
```
baker_female 000001 000002 ... 013100
```

### tokens.txt
```
<blank> 0
<unk> 1
a 2
a1 3
...
```

---

## 音频规格

| 参数 | 值 |
|-----|-----|
| 格式 | WAV |
| 编码 | PCM 16-bit |
| 采样率 | 22.05kHz |
| 声道 | 单声道 |
| 长度 | 1-8秒 (平均2.75秒) |
| 质量 | 清晰无噪音 |

---

## 数据统计

| 指标 | 值 |
|-----|-----|
| 总句子数 | 13,100条 |
| 总时长 | ~10小时 |
| 训练集 | 10,000条 (76.3%) |
| 验证集 | 1,100条 (8.4%) |
| 测试集 | 2,000条 (15.3%) |
| 总大小 | ~4.2-4.5 GB |
| 说话人 | 1个 (baker_female) |

---

## 三层结构

```
第一层: ESPnet Kaldi-style目录
├─ wav.scp (路径索引)
├─ text (文本)
├─ utt2spk (说话人映射)
└─ spk2utt (反向映射)
     ↓
第二层: 音频文件 (WAV)
├─ 22.05kHz采样率
├─ 16-bit PCM编码
└─ ~320KB/条 (平均)
     ↓
第三层: 文本→拼音→音素→Token
├─ 拼音系统: pypinyin
├─ 音素分解: g2p_phone
└─ 词表: tokens.txt (~200个音素)
```

---

## 拼音音素系统

**声母 (21个):**
b, p, m, f, d, t, n, l, g, k, h, j, q, x, zh, ch, sh, r, z, c, s

**韵母 (10+个):**
a, o, e, i, u, ü, ai, ei, ui, ao, ou, iu, ie, ue, er, ...

**声调 (5个):**
1 (高平), 2 (高升), 3 (低降), 4 (高降), 5 (轻声)

**Token例子:**
```
"你好" → "ni3 hao3" → "n i3 h ao3" → [ID序列]
```

---

## 文本特性

| 类型 | 比例 |
|-----|-----|
| 汉字 | 95.2% |
| 英文字母 | 2.1% |
| 数字 | 1.8% |
| 标点符号 | 0.9% |

---

## 常用操作

### 查看wav.scp
```bash
head -5 data/train/wav.scp
```

### 查看text
```bash
head -5 data/train/text
```

### 生成spk2utt (从utt2spk)
```bash
utils/utt2spk_to_spk2utt.pl data/train/utt2spk > data/train/spk2utt
```

### 检查数据完整性
```bash
utils/validate_data_dir.sh data/train
```

---

## 训练时的处理

```
Per Batch:
1. 从wav.scp读取音频路径
2. 加载音频文件 (librosa)
3. 从text读取中文文本
4. 文本→拼音→音素→Token (全自动)
5. 音频→Mel-spectrogram
6. 创建Batch
7. 转移到GPU
8. 前向传播
```

---

## 重要参数

| 参数 | 值 | 说明 |
|-----|-----|------|
| batch_bins | 5000000 | 每batch的帧数 |
| hop_length | 256 | FFT帧移 |
| n_mels | 80 | Mel频率bin数 |
| f_max | 7600 Hz | 最大频率 |
| f_min | 80 Hz | 最小频率 |

---

## 对应信息

- **官方网址:** https://www.data-baker.com/open_source.html
- **ESPnet Recipe:** egs2/csmsc/tts1/
- **语言:** 简体中文 (标准普通话)
- **质量:** 高质量、专业录音棚
- **License:** 开源数据集

---

*快速参考 - 详细信息见 CSMSC_DATA_FORMAT_GUIDE.md*
