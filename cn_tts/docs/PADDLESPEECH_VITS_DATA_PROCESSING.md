# PaddleSpeech VITS + CSMSC数据集处理流程分析

## 📊 整体架构

```
原始CSMSC数据集
├─ Wave/ (10001个音频文件，48kHz)
├─ PhoneLabeling/ (10000个TextGrid标注文件)
└─ ProsodyLabeling/ (韵律标注)
    ↓
PaddleSpeech预处理管线
├─ Stage 0: MFA对齐 → durations.txt
├─ Stage 1: 特征提取 → mel谱图
├─ Stage 2: 统计计算 → 归一化参数
├─ Stage 3: 归一化 → 最终训练数据
    ↓
VITS模型训练
    ↓
✓ 合成模型
```

---

## 🔍 CSMSC数据集详细分析

### 1. 原始数据结构

**Wave目录**:
```
/Users/rgwei/pj/pj_my/dataset_dl/csmsc/Wave/
├─ 000001.wav (48kHz, 16-bit, Mono)
├─ 000002.wav
├─ ...
└─ 010001.wav (虽然有10001个，但通常只用10000个)

总数: 10001个wav文件
采样率: 48000Hz (需要降采样到16kHz或22kHz)
编码: PCM signed 16-bit
时长: 约30-40分钟音频
```

**PhoneLabeling目录**:
```
/Users/rgwei/pj/pj_my/dataset_dl/csmsc/PhoneLabeling/
├─ 000001.interval (TextGrid格式)
├─ 000002.interval
├─ ...
└─ 010000.interval

总数: 10000个标注文件
格式: Praat TextGrid格式
内容: 时间-音素对齐信息
```

### 2. 标注文件格式（TextGrid）

**例子: 000001.interval**:
```
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0                           # 开始时间
xmax = 2.66                        # 结束时间
<exists>
1
"IntervalTier"                     # 层级名称
"000001.interval"
0
2.66
17                                 # 区间个数
0
0.27958612055419324               # 起始时间
"sil"                              # 标注内容（静音）
0.27958612055419324
0.406291189066745                 # 起始时间
"k"                                # 标注内容（音素）
0.406291189066745
0.5165142974475827
# ... 更多区间
```

**关键信息**:
- 每个区间包含: [start_time, end_time, label]
- 标注对象: 音素级别（如 k, i, n等）
- 时间精度: 毫秒级

### 3. 数据统计

```
总样本数: 10000条（通常10001个wav，去掉1个）
平均时长: 2.5-3.5秒/条
音素覆盖: 包含标准汉语普通话的全部音素
说话人: 1个女性说话人（Baker，数据堂）
录音环境: 专业录音棚（高质量，无噪音）
```

---

## 📝 PaddleSpeech预处理流程

### Stage 0: 时长提取（使用MFA结果）

```bash
python3 gen_duration_from_textgrid.py \
    --inputdir=./baker_alignment_tone \
    --output=durations.txt \
    --config=${config_path}
```

**输入**: TextGrid文件 (PhoneLabeling目录)
**处理**: 
- 解析每个TextGrid文件
- 提取音素-时长映射
- 生成 durations.txt

**输出**: durations.txt
```
000001 sil 268 k 134 i 107 n 80 ...
000002 sil 300 z h 95 ong 120 ...
# 格式: utterance_id [音素 时长(帧) 音素 时长(帧) ...]
```

### Stage 1: 特征提取

```bash
python3 preprocess.py \
    --dataset=baker \
    --rootdir=~/datasets/BZNSYP/ \
    --dumpdir=dump \
    --dur-file=durations.txt \
    --config=${config_path} \
    --num-cpu=20 \
    --cut-sil=True
```

**输入**:
- Wave文件 (48kHz)
- TextGrid标注文件
- durations.txt

**处理步骤**:

1. **音频加载**:
   ```python
   # 加载wav文件
   wav, sr = librosa.load(wav_file, sr=16000)  # 降采样到16kHz
   ```

2. **Mel频谱提取**:
   ```python
   mel_spec = librosa.feature.melspectrogram(
       y=wav,
       sr=16000,
       n_fft=1024,
       hop_length=256,
       n_mels=80,
       fmin=80,
       fmax=7600
   )
   # 输出shape: (80, time_steps)
   ```

3. **文本处理**:
   - 获取标注文件中的音素序列
   - 转换为phone ID
   - 保存对应关系

4. **分割**:
   - cut-sil=True: 去除静音段
   - 创建连续的特征序列

**输出结构**:
```
dump/
├─ train/
│   └─ raw/
│       ├─ metadata.jsonl         # 元数据
│       └─ feats/                  # mel特征
│           ├─ 000001.npy
│           ├─ 000002.npy
│           └─ ...
├─ dev/
└─ test/
```

**metadata.jsonl格式**:
```json
{
    "utt_id": "000001",
    "text": "各 位 听 众",
    "phones": "g e4 w ei4 t ing1 z ong4",
    "feats": "dump/train/raw/feats/000001.npy",
    "duration": [0.27, 0.13, 0.10, 0.08],
    "start_tone": 4,
    "end_tone": 4,
    "num_phone": 8,
    "num_frame": 345
}
```

### Stage 2: 特征统计

```bash
python3 compute_statistics.py \
    --metadata=dump/train/raw/metadata.jsonl \
    --field-name="feats"
```

**目的**: 计算mel特征的均值和方差，用于后续归一化

**输出**:
```
dump/train/feats_stats.npy
# 包含: [mean_array, std_array]
# shape: (80,)  # mel频率维数
```

### Stage 3: 特征归一化

```bash
python3 normalize.py \
    --metadata=dump/train/raw/metadata.jsonl \
    --dumpdir=dump/train/norm \
    --feats-stats=dump/train/feats_stats.npy \
    --phones-dict=dump/phone_id_map.txt \
    --speaker-dict=dump/speaker_id_map.txt \
    --add-blank=true
```

**处理步骤**:

1. **特征归一化**:
   ```python
   mean = load(feats_stats.npy)[0]
   std = load(feats_stats.npy)[1]
   
   normalized_feat = (feat - mean) / std
   ```

2. **文本转ID**:
   ```python
   # phones-dict: 音素→ID映射
   phones_dict = {
       "<blank>": 0,
       "g": 1,
       "e": 2,
       "4": 3,
       ...
   }
   
   # 文本: "g e4 w ei4 t ing1 z ong4"
   # 转换: [1, 2, 3, 4, 5, 3, 6, ...]
   ```

3. **说话人编码**:
   ```python
   # speaker-dict: 说话人→ID
   speaker_dict = {
       "baker_female": 0
   }
   speaker_id = 0
   ```

4. **最终元数据**:
   ```json
   {
       "utt_id": "000001",
       "phones": [1, 2, 3, 4, 5, 3, 6],
       "feats": "dump/train/norm/feats/000001.npy",
       "duration": [45, 32, 24, 20],
       "text": "g e4 w ei4",
       "speaker": 0,
       "add_blank": true
   }
   ```

---

## 🔄 数据流处理对比

### PaddleSpeech处理流程

```
原始wave (48kHz)
    ↓ [Stage 0]
TextGrid → durations.txt
    ↓ [Stage 1]
预处理: 降采样(48→16kHz) + Mel提取 + 去静音 + 文本处理
    ↓
dump/train/raw/
├─ metadata.jsonl
└─ feats/*.npy (原始mel)
    ↓ [Stage 2]
计算统计: mean, std
    ↓ [Stage 3]
归一化: (feat - mean) / std
    ↓
dump/train/norm/
├─ metadata.jsonl
└─ feats/*.npy (归一化mel)
    ↓
训练数据准备完成
```

### ESPnet处理流程（对比）

```
原始wave (22.05kHz)
    ↓
生成Kaldi格式:
├─ wav.scp (路径索引)
├─ text (文本)
├─ utt2spk (说话人)
└─ spk2utt (反向映射)
    ↓
直接训练 (特征在线提取)
```

**关键差异**:
| 方面 | PaddleSpeech | ESPnet |
|------|-------------|--------|
| 特征 | 离线提取mel | 在线提取Mel |
| 保存方式 | .npy二进制 | 动态生成 |
| 预处理 | 完整(4个stage) | 简化版 |
| 时长信息 | 显式保存 | 隐式推导 |
| 训练速度 | 快(特征预计算) | 中等(实时计算) |

---

## 📂 完整的数据处理链路

### 输入 (原始CSMSC)

```
CSMSC/
├─ Wave/000001.wav (48kHz, 2.6s)
├─ PhoneLabeling/000001.interval (TextGrid格式)
└─ metadata.txt (可选: 文本标注)
```

### 处理步骤1: 时长提取

```python
# 伪代码
def extract_duration(interval_file):
    """从TextGrid提取音素序列和时长"""
    textgrid = parse_textgrid(interval_file)
    
    phones = []
    durations = []  # 单位: 帧 (hop_length=256)
    
    for interval in textgrid.intervals:
        phone = interval.label  # "k", "i", "n"等
        start_time = interval.start_time
        end_time = interval.end_time
        
        # 转换时间到帧数
        start_frame = int(start_time * sr / hop_length)
        end_frame = int(end_time * sr / hop_length)
        duration_frames = end_frame - start_frame
        
        phones.append(phone)
        durations.append(duration_frames)
    
    return phones, durations
```

### 处理步骤2: 特征提取

```python
def extract_features(wav_file, durations):
    """提取mel频谱特征"""
    
    # 加载音频
    wav, _ = librosa.load(wav_file, sr=16000)  # 降采样
    
    # 提取mel频谱
    mel = librosa.feature.melspectrogram(
        y=wav, sr=16000, n_mels=80,
        n_fft=1024, hop_length=256
    )
    # shape: (80, time_steps)
    
    # 验证时长
    assert mel.shape[1] == sum(durations)
    
    return mel, durations
```

### 处理步骤3: 归一化

```python
def normalize(mel, feats_stats):
    """归一化mel特征"""
    mean, std = feats_stats
    
    # 逐帧归一化
    normalized_mel = (mel - mean[:, None]) / (std[:, None] + 1e-5)
    
    return normalized_mel
```

---

## 💾 最终训练数据格式

### metadata.jsonl

```json
{
    "utt_id": "000001",
    "text": "各位听众",
    "phones": "g e4 w ei4 t ing1 z ong4",
    "phone_ids": [12, 45, 20, 67, 33, 58, 44, 89],
    "feats_path": "dump/train/norm/feats/000001.npy",
    "duration": [45, 32, 24, 20, 18, 16, 14, 12],
    "speaker": 0,
    "num_phone": 8,
    "num_frame": 181,
    "text_len": 4
}
```

### 特征文件(.npy)

```python
# 000001.npy
# shape: (80, 181)  # (mel_freq_bins, time_frames)
# dtype: float32
# range: [-3.0 ~ 3.0]  # 归一化后的值

# 使用:
mel_features = np.load('000001.npy')
```

---

## 🎯 关键处理细节

### 1. 采样率处理

**问题**: CSMSC原始为48kHz，但VITS通常用16kHz

**解决**:
```python
# PaddleSpeech处理
wav, _ = librosa.load(audio_path, sr=16000)  # 自动降采样

# 对应的时长调整:
# 原始: 48kHz下的时长 → 16kHz下的时长
# 比例: 16000/48000 = 1/3
frame_16k = frame_48k // 3
```

### 2. 时长对齐

**关键**: 音素时长必须与mel频谱时长对齐

```
音素序列: [g, e, i, n]
时长(帧):  [45, 32, 24, 20]  总计: 121帧

mel特征:   shape (80, 121)    ✓ 对齐
```

### 3. 特征统计

```python
# 在训练集上计算
train_feats = [load(f) for f in train_feat_files]
train_feats = np.concatenate(train_feats, axis=1)

mean = np.mean(train_feats, axis=1)  # shape: (80,)
std = np.std(train_feats, axis=1)    # shape: (80,)

# 保存用于归一化
np.save('feats_stats.npy', [mean, std])
```

### 4. 文本处理

```python
# 汉字 → 拼音 → 音素

input: "各位听众"
    ↓ (g2p_phone转换)
"g e4 w ei4 t ing1 z ong4"
    ↓ (phones_dict)
[12, 45, 20, 67, 33, 58, 44, 89]
```

---

## 📊 对比: 通用数据→TTS语料

### 通用语音数据集特性

```
✗ 采样率不统一 (8/16/48kHz混在一起)
✗ 格式不统一 (wav/mp3/flac混合)
✗ 长度差异大 (1秒到5分钟都有)
✗ 质量参差不齐 (有噪音/杂音)
✗ 标注不完整 (可能缺少音素对齐)
```

### CSMSC处理结果特性

```
✓ 采样率统一 (16kHz)
✓ 格式统一 (npy二进制)
✓ 时长适中 (2-4秒)
✓ 质量高 (专业录音棚)
✓ 标注完整 (音素级对齐)
```

### 转换过程

```
通用数据
  ↓
1. 采样率转换 ← sox/librosa
  ↓
2. 格式转换 ← ffmpeg/librosa
  ↓
3. 音频分割 ← VAD/手动
  ↓
4. 文本标注 ← 手动/ASR
  ↓
5. 音素对齐 ← MFA (强制对齐器)
  ↓
6. 特征提取 ← librosa
  ↓
7. 特征归一化 ← numpy
  ↓
TTS语料库
```

---

## ✨ 总结

**PaddleSpeech VITS的数据处理方式**:

1. **离线预计算**: 所有特征在训练前提前计算好，加速训练
2. **完整流程**: 从原始音频到最终归一化的完整4阶段处理
3. **格式标准**: 使用jsonl元数据 + npy特征文件
4. **质量保证**: 统计归一化确保训练数据分布一致

**与ESPnet对比**:
- ESPnet: 简化流程，特征在线提取
- PaddleSpeech: 完整流程，离线特征预计算

**可应用于其他数据集**:
- 任何中文普通话语料库都可按此流程处理
- 关键是获得音素级的时间对齐信息（MFA完成）
