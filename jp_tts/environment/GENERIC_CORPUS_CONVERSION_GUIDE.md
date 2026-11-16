# 通用语音语料库转换为ESPnet VITS格式完整指南

## 执行摘要

**你的问题：** 
- 如果我有通用的语音语料库（音频+字幕/文本），能否转换为ESPnet需要的格式？
- 是否已经有配套工具？

**直接答案：**

| 问题 | 回答 |
|-----|------|
| **能否转换？** | ✅ **可以**，通用语料库完全可以转换 |
| **有现成工具？** | ⚠️ **部分有**，但没有通用自动工具 |
| **需要手动处理？** | ✅ **需要**，但相对简单（bash/Python脚本） |
| **难度** | ⭐⭐ 简单（1-2小时，取决于格式） |

---

## 1. 通用语料库的常见格式

### 1.1 典型的五种格式

```
格式1: 简单对应 (最常见)
data/
├─ audio/
│  ├─ 001.wav
│  ├─ 002.wav
│  └─ ...
└─ transcript.txt
   001 你好世界
   002 今天天气真好
   ...

格式2: CSV格式
data/
├─ audio/
│  ├─ 001.wav
│  ├─ 002.wav
│  └─ ...
└─ metadata.csv
   audio_id, text, speaker, duration
   001, 你好世界, speaker_1, 2.5
   002, 今天天气真好, speaker_1, 3.0
   ...

格式3: JSON格式
data/
├─ audio/
│  ├─ 001.wav
│  └─ ...
└─ data.json
   [
     {"audio": "001.wav", "text": "你好世界"},
     {"audio": "002.wav", "text": "今天天气真好"}
   ]

格式4: SRT字幕格式
data/
├─ video001.mp4 (或 audio001.wav)
├─ video001.srt
│  1
│  00:00:02,000 --> 00:00:05,000
│  你好世界
│  2
│  00:00:05,000 --> 00:00:08,000
│  今天天气真好
│  ...
└─ ...

格式5: VTT字幕格式
data/
├─ audio001.wav
├─ audio001.vtt
│  WEBVTT
│  00:00:02.000 --> 00:00:05.000
│  你好世界
│  00:00:05.000 --> 00:00:08.000
│  今天天气真好
│  ...
└─ ...
```

---

## 2. ESPnet VITS需要的格式

### 2.1 最小必需的文件

```
data/train/                     # 训练集
├─ wav.scp                      # ← 必需
├─ text                         # ← 必需
├─ utt2spk                      # ← 必需
└─ spk2utt                      # ← 自动生成

data/valid/                     # 验证集 (同上)
data/test/                      # 测试集 (同上)
```

### 2.2 详细的文件格式

**wav.scp (必需)**
```
000001 /absolute/path/to/audio/000001.wav
000002 /absolute/path/to/audio/000002.wav
...
```

**text (必需)**
```
000001 你好世界
000002 今天天气真好
...
```

**utt2spk (必需)**
```
000001 speaker_1
000002 speaker_1
...
```

**spk2utt (自动生成)**
```
speaker_1 000001 000002 000003 ...
```

---

## 3. ESPnet官方提供的工具

### 3.1 已有工具

**1. 数据验证工具**
```bash
# 检查data目录完整性
utils/validate_data_dir.sh data/train

# 修复数据问题 (排序、去重等)
utils/fix_data_dir.sh data/train
```

**2. Kaldi格式生成工具**
```bash
# 从utt2spk生成spk2utt
utils/utt2spk_to_spk2utt.pl data/train/utt2spk > data/train/spk2utt
```

**3. 各数据集的prep脚本 (参考实现)**
```
ESPnet recipes中各数据集的prep脚本:
├─ egs2/csmsc/tts1/local/prep_data.sh
├─ egs2/ljspeech/tts1/local/prep_data.sh
├─ egs2/opencpop/tts1/local/prep_data.sh
└─ ... 等等

这些脚本展示了如何从原始格式转换
可以作为模板
```

### 3.2 没有的工具

- ❌ 没有通用的"任意格式→ESPnet"自动转换工具
- ❌ 原因：每个语料库格式差异太大
- ✅ 但你可以根据这个指南自己写脚本（很简单）

---

## 4. 转换步骤详解

### 步骤1: 数据准备

```bash
# 检查采样率
ffprobe audio_001.wav | grep "Sample rate"
# 应该看到: 22050 Hz

# 如果不是22.05kHz，需要转换
# 使用sox:
sox input.wav -r 22050 output.wav

# 或使用ffmpeg:
ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav
```

### 步骤2: 文本清理

```python
# Python文本清理脚本
import re

def clean_text(text):
    # 移除不可见字符
    text = text.encode('utf-8', errors='ignore').decode('utf-8')
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    # 规范化标点符号
    text = text.replace('，', '，').replace('。', '。')
    return text
```

### 步骤3: 生成Kaldi格式

```python
# 最简单的转换脚本
import os

def convert_to_espnet(audio_dir, transcript_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    wav_scp = open(f"{output_dir}/wav.scp", "w")
    text_f = open(f"{output_dir}/text", "w")
    utt2spk = open(f"{output_dir}/utt2spk", "w")
    
    # 读取转录
    transcripts = {}
    with open(transcript_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                audio_id = parts[0]
                text = parts[1]
                transcripts[audio_id] = text
    
    # 生成Kaldi格式文件
    utt_id = 0
    for audio_id in sorted(transcripts.keys()):
        text = transcripts[audio_id]
        audio_file = f"{audio_dir}/{audio_id}.wav"
        
        if not os.path.exists(audio_file):
            continue
        
        abs_path = os.path.abspath(audio_file)
        utt_str = f"{utt_id:06d}"
        
        wav_scp.write(f"{utt_str} {abs_path}\n")
        text_f.write(f"{utt_str} {text}\n")
        utt2spk.write(f"{utt_str} speaker_1\n")
        
        utt_id += 1
    
    wav_scp.close()
    text_f.close()
    utt2spk.close()
    
    # 生成spk2utt
    os.system(f"utils/utt2spk_to_spk2utt.pl {output_dir}/utt2spk > {output_dir}/spk2utt")
    
    print(f"✓ Conversion complete! ({utt_id} utterances)")

# 使用
convert_to_espnet("audio_dir", "transcript.txt", "data/train")
```

### 步骤4: 数据集划分

```bash
# 划分train/valid/test (70/10/20)

total=$(wc -l < data/train/wav.scp)
train_num=$((total * 70 / 100))
valid_num=$((total * 10 / 100))

# 获取所有utterance IDs
ids=$(cut -d' ' -f1 data/train/wav.scp | shuf)

# 划分
train_ids=$(echo "$ids" | head -n $train_num)
valid_ids=$(echo "$ids" | head -n $((train_num + valid_num)) | tail -n $valid_num)
test_ids=$(echo "$ids" | tail -n $((total - train_num - valid_num)))

# 生成各集合
mkdir -p data/{train,valid,test}

# ... 根据ID分割wav.scp, text, utt2spk ...
```

### 步骤5: 数据验证

```bash
# 检查采样率
ffprobe data/train/001.wav | grep "Sample rate"

# 检查文件对应关系
diff <(cut -d' ' -f1 data/train/wav.scp | sort) \
     <(cut -d' ' -f1 data/train/text | sort)
# 应该没有输出（完全对应）

# 检查所有音频文件存在
while read line; do
    path=$(echo "$line" | cut -d' ' -f2-)
    [ ! -f "$path" ] && echo "Missing: $path"
done < data/train/wav.scp

# 运行ESPnet验证
utils/validate_data_dir.sh data/train
# 应该显示 "OK"
```

---

## 5. 不同格式的具体转换脚本

### 格式1: 简单的(audio_id, text)对应

**原始数据:**
```
transcript.txt:
001 你好世界
002 今天天气真好
```

**转换脚本 (Bash):**
```bash
#!/bin/bash

output_dir=data/train
mkdir -p $output_dir

# 清空文件
> $output_dir/wav.scp
> $output_dir/text
> $output_dir/utt2spk

# 处理每一行
cat transcript.txt | while read audio_id text; do
    audio_file="audio/${audio_id}.wav"
    abs_path=$(cd "$(dirname "$audio_file")"; pwd)/$(basename "$audio_file")
    
    echo "${audio_id} ${abs_path}" >> $output_dir/wav.scp
    echo "${audio_id} ${text}" >> $output_dir/text
    echo "${audio_id} speaker_1" >> $output_dir/utt2spk
done

# 生成spk2utt
utils/utt2spk_to_spk2utt.pl $output_dir/utt2spk > $output_dir/spk2utt
```

---

### 格式2: CSV格式

**原始数据 (metadata.csv):**
```
audio, text, speaker
001.wav, 你好世界, speaker_1
002.wav, 今天天气真好, speaker_1
```

**转换脚本 (Bash):**
```bash
#!/bin/bash

output_dir=data/train
mkdir -p $output_dir

> $output_dir/wav.scp
> $output_dir/text
> $output_dir/utt2spk

# 跳过header，处理数据行
tail -n +2 metadata.csv | while IFS=',' read audio text speaker; do
    # 去空格
    audio=$(echo "$audio" | xargs)
    text=$(echo "$text" | xargs)
    speaker=$(echo "$speaker" | xargs)
    
    audio_file="audio/${audio}"
    abs_path=$(cd "$(dirname "$audio_file")"; pwd)/$(basename "$audio_file")
    
    utt_id=$(basename "$audio" .wav)
    
    echo "${utt_id} ${abs_path}" >> $output_dir/wav.scp
    echo "${utt_id} ${text}" >> $output_dir/text
    echo "${utt_id} ${speaker}" >> $output_dir/utt2spk
done

utils/utt2spk_to_spk2utt.pl $output_dir/utt2spk > $output_dir/spk2utt
```

---

### 格式3: JSON格式

**原始数据 (data.json):**
```json
[
  {"audio": "001.wav", "text": "你好世界", "speaker": "speaker_1"},
  {"audio": "002.wav", "text": "今天天气真好", "speaker": "speaker_1"}
]
```

**转换脚本 (Python):**
```python
import json
import os

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

output_dir = "data/train"
os.makedirs(output_dir, exist_ok=True)

with open(f"{output_dir}/wav.scp", "w", encoding="utf-8") as wav_scp, \
     open(f"{output_dir}/text", "w", encoding="utf-8") as text_f, \
     open(f"{output_dir}/utt2spk", "w", encoding="utf-8") as utt2spk:
    
    for idx, item in enumerate(data):
        utt_id = f"{idx:06d}"
        audio = item["audio"]
        text = item["text"]
        speaker = item.get("speaker", "speaker_1")
        
        audio_file = f"audio/{audio}"
        abs_path = os.path.abspath(audio_file)
        
        wav_scp.write(f"{utt_id} {abs_path}\n")
        text_f.write(f"{utt_id} {text}\n")
        utt2spk.write(f"{utt_id} {speaker}\n")

os.system("utils/utt2spk_to_spk2utt.pl data/train/utt2spk > data/train/spk2utt")
print("✓ Conversion complete!")
```

---

### 格式4: SRT字幕格式

**原始数据 (video.srt):**
```
1
00:00:02,000 --> 00:00:05,000
你好世界

2
00:00:05,000 --> 00:00:08,000
今天天气真好
```

**转换脚本 (Python, 从完整音频提取片段):**
```python
import librosa
import soundfile as sf
import os
import re

def extract_subtitle_audio(audio_file, srt_file, output_dir, sr=22050):
    """从SRT和完整音频提取片段"""
    
    # 读取SRT
    subtitles = []
    with open(srt_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 正则提取字幕块
    blocks = re.findall(r'(\d+)\n([\d:,\.]+)\s*-->\s*([\d:,\.]+)\n(.+?)(?=\n\n|\Z)', 
                        content, re.DOTALL)
    
    for idx, start_time, end_time, text in blocks:
        start_sec = parse_time(start_time)
        end_sec = parse_time(end_time)
        subtitles.append({
            "start": start_sec,
            "end": end_sec,
            "text": text.strip()
        })
    
    # 加载音频
    y, _ = librosa.load(audio_file, sr=sr)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取片段
    with open(f"{output_dir}/wav.scp", "w") as wav_scp, \
         open(f"{output_dir}/text", "w") as text_f, \
         open(f"{output_dir}/utt2spk", "w") as utt2spk:
        
        for idx, sub in enumerate(subtitles):
            utt_id = f"{idx:06d}"
            
            start_sample = int(sub["start"] * sr)
            end_sample = int(sub["end"] * sr)
            
            # 提取片段
            segment = y[start_sample:end_sample]
            
            # 保存
            output_file = f"{output_dir}/{utt_id}.wav"
            sf.write(output_file, segment, sr)
            
            abs_path = os.path.abspath(output_file)
            wav_scp.write(f"{utt_id} {abs_path}\n")
            text_f.write(f"{utt_id} {sub['text']}\n")
            utt2spk.write(f"{utt_id} speaker_1\n")
    
    os.system(f"utils/utt2spk_to_spk2utt.pl {output_dir}/utt2spk > {output_dir}/spk2utt")
    print(f"✓ Extracted {len(subtitles)} segments!")

def parse_time(time_str):
    """SRT时间格式 (HH:MM:SS,mmm) 转秒"""
    time_str = time_str.strip()
    h, m, s = time_str.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)

# 使用
extract_subtitle_audio("video.wav", "video.srt", "data/train")
```

---

## 6. 关键注意事项

### 采样率
- ✓ ESPnet VITS必须使用22.05kHz
- ✗ 其他采样率需要转换

```bash
# 检查采样率
ffprobe audio.wav | grep "Sample rate"

# 转换采样率
sox input.wav -r 22050 output.wav
ffmpeg -i input.wav -acodec pcm_s16le -ar 22050 output.wav
```

### 文本编码
- ✓ UTF-8编码（中文）
- ✗ 其他编码可能出现乱码

```bash
# 检查编码
file -i transcript.txt

# 转换为UTF-8
iconv -f GB2312 -t UTF-8 input.txt > output.txt
```

### Utterance ID
- ✓ 推荐6位数字（000001, 000002, ...）
- ✓ 或有意义的ID（speaker_sentence_001）
- ✗ 避免特殊字符、空格、中文

### 音频长度
- ✓ 推荐长度3-10秒
- ✗ 太短(<1秒)可能无法训练
- ✗ 太长(>15秒)可能导致显存不足

```python
# 检查音频长度
import librosa

y, sr = librosa.load("audio.wav")
duration = len(y) / sr
print(f"Duration: {duration:.2f} seconds")

# 分割长音频
if duration > 10:
    segment_length = 8  # 8秒每段
    # 使用librosa或pydub分割
```

### 说话人ID
- ✓ 单说话人：任意命名（speaker_1, baker_female等）
- ✓ 多说话人：确保对应正确
- ✗ 不能重复或冲突

---

## 7. 转换完成后的验证

```bash
# 1. 检查采样率
ffprobe data/train/000001.wav | grep "Sample rate"

# 2. 检查文件数量
wc -l data/train/wav.scp
wc -l data/train/text
wc -l data/train/utt2spk

# 3. 检查对应关系 (应该无输出)
diff <(cut -d' ' -f1 data/train/wav.scp | sort) \
     <(cut -d' ' -f1 data/train/text | sort)

# 4. 检查所有音频文件存在
while read line; do
    path=$(echo "$line" | cut -d' ' -f2-)
    [ ! -f "$path" ] && echo "Missing: $path"
done < data/train/wav.scp

# 5. ESPnet官方验证
utils/validate_data_dir.sh data/train
# 应该显示 "OK"

# 6. 查看样本
head -3 data/train/wav.scp
head -3 data/train/text
head -3 data/train/utt2spk
```

---

## 8. 推荐的工具和库

### 安装

```bash
# Python库
pip install librosa soundfile pydub pandas srt-parser

# Linux工具
apt-get install sox ffmpeg

# macOS工具
brew install sox ffmpeg
```

### 常用命令

```bash
# 采样率转换
sox input.wav -r 22050 output.wav

# 格式转换
ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav

# 文本处理
grep "pattern" file.txt
sed 's/old/new/g' file.txt
awk '{print $1, $2}' file.txt

# 文件操作
sort file.txt
uniq file.txt
cut -d' ' -f1 file.txt
paste file1.txt file2.txt
```

---

## 9. 难度评估和时间预计

| 格式 | 难度 | 时间预计 | 备注 |
|-----|------|--------|------|
| 简单audio+text | ⭐ | 30分钟-1小时 | 最简单，直接对应 |
| CSV/JSON | ⭐⭐ | 1-2小时 | 需要文本清理 |
| SRT/VTT字幕 | ⭐⭐⭐ | 2-4小时 | 需要提取片段 |
| 混合格式 | ⭐⭐⭐⭐ | 4-8小时 | 需要大量清理 |
| 完全无格式 | ⭐⭐⭐⭐⭐ | >8小时 | 需要手动标注 |

---

## 10. 完整的转换工作流示例

```bash
#!/bin/bash
# 完整的转换脚本

set -e

# 参数
input_dir="raw_data"
output_dir="data"
transcript_file="$input_dir/transcript.txt"
sr=22050
speaker_id="my_speaker"

# 1. 创建输出目录
mkdir -p "$output_dir/train"

# 2. 准备音频 (采样率转换)
echo "Converting audio to 22.05kHz..."
mkdir -p "$output_dir/audio"
for wav_file in "$input_dir/audio"/*.wav; do
    basename_file=$(basename "$wav_file")
    sox "$wav_file" -r $sr "$output_dir/audio/$basename_file"
done

# 3. 生成Kaldi格式文件
echo "Generating Kaldi format files..."
python3 << 'PYTHON_EOF'
import os

input_dir = "raw_data"
output_dir = "data/train"
sr = 22050
speaker_id = "my_speaker"

# 读取转录
transcripts = {}
with open(f"{input_dir}/transcript.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            transcripts[parts[0]] = parts[1]

# 生成Kaldi文件
with open(f"{output_dir}/wav.scp", "w") as wav_scp, \
     open(f"{output_dir}/text", "w") as text_f, \
     open(f"{output_dir}/utt2spk", "w") as utt2spk:
    
    utt_id = 0
    for audio_id in sorted(transcripts.keys()):
        audio_file = f"data/audio/{audio_id}.wav"
        if not os.path.exists(audio_file):
            continue
        
        utt_str = f"{utt_id:06d}"
        abs_path = os.path.abspath(audio_file)
        
        wav_scp.write(f"{utt_str} {abs_path}\n")
        text_f.write(f"{utt_str} {transcripts[audio_id]}\n")
        utt2spk.write(f"{utt_str} {speaker_id}\n")
        
        utt_id += 1
    
    print(f"Generated {utt_id} utterances")
PYTHON_EOF

# 4. 生成spk2utt
echo "Generating spk2utt..."
utils/utt2spk_to_spk2utt.pl "$output_dir/utt2spk" > "$output_dir/spk2utt"

# 5. 验证数据
echo "Validating data..."
utils/validate_data_dir.sh "$output_dir"

echo "✓ Conversion complete!"
```

---

## 总结

**你可以完全转换通用语音语料库到ESPnet格式！**

✅ **可行性**: 100% 可行  
⚠️ **工具**: ESPnet提供验证工具，需要自己写转换脚本  
⭐ **难度**: ⭐⭐ 简单（1-2小时）  
📚 **参考**: ESPnet各recipe中的prep_data.sh脚本

---

*更新时间: 2026-11-11*  
*ESPnet版本: 202301+*
