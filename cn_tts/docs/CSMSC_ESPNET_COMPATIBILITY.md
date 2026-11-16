# CSMSC数据集与ESPnet兼容性分析

## ❌ 直接答案

**不能直接使用**

你的CSMSC数据集（`/Users/rgwei/pj/pj_my/dataset_dl/csmsc`）不是ESPnet开箱即用的格式，需要预处理转换。

---

## 📊 详细对比分析

### 当前CSMSC结构

```
/Users/rgwei/pj/pj_my/dataset_dl/csmsc/
├── Wave/ (10001个wav)
│   ├── 000001.wav (48kHz, 16-bit, Mono)
│   ├── 000002.wav
│   └── ...
├── PhoneLabeling/ (10000个TextGrid)
│   ├── 000001.interval (Praat格式)
│   ├── 000002.interval
│   └── ...
└── ProsodyLabeling/
```

### ESPnet需要的结构

```
data/
├── train/
│   ├── wav.scp          ✗ 缺失
│   ├── text             ✗ 缺失
│   ├── utt2spk          ✗ 缺失
│   └── spk2utt          ✗ 缺失
├── valid/
│   └── (同上)
└── test/
    └── (同上)
```

---

## 🔴 缺失的关键要素

| 要素 | 当前状态 | ESPnet需要 | 影响 |
|-----|--------|----------|------|
| **采样率** | 48kHz | 22.05kHz或16kHz | ❌ 需要重采样 |
| **标注格式** | TextGrid(Praat) | 文本转录 | ❌ 需要转换 |
| **元数据格式** | Wave/PhoneLabeling分离 | Kaldi格式 | ❌ 需要重新组织 |
| **目录结构** | Wave+标注分开 | data/train/valid/test | ❌ 需要重建 |
| **文本内容** | 音素级标注 | 文字转录 | ❌ 需要推导 |

---

## 📋 三种处理方案

### 方案1: 使用转换脚本 ⭐ 推荐

```bash
# 安装依赖
pip install librosa textgrid numpy

# 运行转换脚本
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts
python3 scripts/convert_csmsc_to_espnet.py \
    --csmsc-root /Users/rgwei/pj/pj_my/dataset_dl/csmsc \
    --output-dir data \
    --sr 22050
```

**优点**:
- ✓ 完全自动化
- ✓ 脚本已准备好
- ✓ 一个命令完成

**缺点**:
- 需要librosa/textgrid库
- 处理10000个样本需要时间

**时间**: 10-15分钟

---

### 方案2: 手动处理 (学习用)

```bash
# 1. 创建目录结构
mkdir -p data/train data/valid data/test

# 2. 生成wav.scp
for wav in /Users/rgwei/pj/pj_my/dataset_dl/csmsc/Wave/*.wav; do
    basename=$(basename "$wav" .wav)
    abs_path=$(cd "$(dirname "$wav")" && pwd)/$(basename "$wav")
    echo "$basename $abs_path" >> data/train/wav.scp
done

# 3. 从TextGrid提取文本 (需要编程)
python3 extract_text_from_textgrid.py ...

# 4. 生成其他文件
# ... (繁琐)
```

**优点**:
- ✓ 学习价值高
- ✓ 可完全自定义

**缺点**:
- ✗ 流程复杂
- ✗ 容易出错
- ✗ 耗时长

**时间**: 数小时

---

### 方案3: 使用PaddleSpeech官方脚本

```bash
# 下载PaddleSpeech
git clone https://github.com/PaddlePaddle/PaddleSpeech.git

# 进入recipe
cd PaddleSpeech/examples/csmsc/vits

# 运行预处理
./local/preprocess.sh conf/default.yaml

# 获得PaddleSpeech格式的数据
# 再转换到ESPnet格式
```

**优点**:
- ✓ 官方脚本，经过验证
- ✓ 质量有保证

**缺点**:
- ✗ 需要装PaddleSpeech
- ✗ 再转换比较麻烦

**时间**: 15-30分钟

---

## 🔍 为什么不能直接使用？

### 原因1: 采样率不匹配

```
CSMSC: 48kHz
  ├─ 需要降采样 → 22.05kHz
  └─ ESPnet会自动处理，但建议预先转换

ESPnet期望: 16kHz或22.05kHz
```

### 原因2: 标注格式不兼容

```
CSMSC TextGrid格式:
  File type = "ooTextFile"
  Object class = "TextGrid"
  IntervalTier "000001.interval"
    0.279... "sil"
    0.406... "k"
    ...

ESPnet需要:
  Plain text: "你好 世界"
  或Kaldi格式的标签

→ 无法直接读取TextGrid
```

### 原因3: 元数据不完整

```
CSMSC:
  ✓ 有音频
  ✓ 有音素对齐
  ✗ 没有文字转录
  ✗ 没有清晰的train/valid/test划分

ESPnet需要:
  ✓ 音频路径 (wav.scp)
  ✓ 文字转录 (text)
  ✓ 说话人标签 (utt2spk)
  ✓ 明确的数据集划分
```

---

## ✅ 处理方案详解

### 快速方案: 一行命令

```bash
python3 /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/scripts/convert_csmsc_to_espnet.py \
    --csmsc-root /Users/rgwei/pj/pj_my/dataset_dl/csmsc \
    --output-dir /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/data
```

**输出**:
```
/Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/data/
├── train/
│   ├── wav.scp (8000行)
│   ├── text (8000行)
│   ├── utt2spk (8000行)
│   └── spk2utt (1行)
├── valid/
│   └── ...
└── test/
    └── ...
```

### 处理过程

```
1. 收集所有wav和对应的TextGrid
   ├─ 验证对应关系
   └─ 收集10000个有效样本

2. 打乱和划分
   ├─ 随机打乱
   ├─ train: 80% (8000条)
   ├─ valid: 10% (1000条)
   └─ test: 10% (1000条)

3. 处理每个样本
   ├─ 加载wav (48kHz → 22.05kHz)
   ├─ 解析TextGrid提取音素
   ├─ 推导文本 (音素 → 拼音 → 文字)
   └─ 生成元数据

4. 生成Kaldi格式文件
   ├─ wav.scp (音频路径索引)
   ├─ text (文本)
   ├─ utt2spk (说话人)
   └─ spk2utt (反向映射)
```

---

## 📋 验证转换结果

```bash
# 检查行数一致性
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts

for set in train valid test; do
    echo "检查 $set 集:"
    wav_count=$(wc -l < data/$set/wav.scp)
    text_count=$(wc -l < data/$set/text)
    utt2spk_count=$(wc -l < data/$set/utt2spk)
    
    echo "  wav.scp: $wav_count"
    echo "  text: $text_count"
    echo "  utt2spk: $utt2spk_count"
    
    if [ "$wav_count" -eq "$text_count" ] && [ "$text_count" -eq "$utt2spk_count" ]; then
        echo "  ✓ 通过"
    else
        echo "  ✗ 失败"
    fi
done

# ESPnet官方验证
utils/validate_data_dir.sh data/train
utils/validate_data_dir.sh data/valid
utils/validate_data_dir.sh data/test
```

---

## 🚀 接下来

转换完成后，直接可用ESPnet训练:

```bash
# 在ESPnet环境中
bash run.sh --stage 1 --stop_stage 12 --ngpu 1
```

---

## 📝 总结

| 方面 | 当前CSMSC | ESPnet格式 |
|-----|----------|----------|
| **采样率** | 48kHz | 22.05kHz |
| **标注** | TextGrid | Plain text |
| **结构** | Wave + PhoneLabeling | data/train/valid/test |
| **元数据** | 分散 | 集中在Kaldi文件 |
| **能否直接用** | ❌ 不能 | ✅ 能 |
| **转换难度** | 简单 | - |
| **转换时间** | 10-15分钟 | - |

**建议**: 使用已准备好的转换脚本，一键完成转换，然后启动ESPnet训练。
