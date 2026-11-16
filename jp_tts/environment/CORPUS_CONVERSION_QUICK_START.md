# 通用语料库转换 - 快速开始指南

## 30秒快速答案

**Q: 通用的音频+字幕能转换为ESPnet格式吗？**
✅ **完全可以** - 非常简单

**Q: 有现成工具吗？**
⚠️ **部分有** - ESPnet提供验证工具，转换脚本需要自己写（但很简单）

**Q: 难度如何？**
⭐⭐ **简单** - 1-2小时搞定

---

## 转换流程概览

```
你的原始语料库
    ↓
采样率转换 (→22.05kHz)
    ↓
生成Kaldi格式文件
  ├─ wav.scp (音频索引)
  ├─ text (文本)
  ├─ utt2spk (说话人)
  └─ spk2utt (自动生成)
    ↓
数据验证
    ↓
开始训练!
```

---

## 最小化转换脚本 (核心)

### 如果是简单的 audio_id + text 对应:

**Bash版本** (最简单):
```bash
#!/bin/bash

output_dir=data/train
mkdir -p $output_dir

cat transcript.txt | while read audio_id text; do
    abs_path=$(pwd)/audio/${audio_id}.wav
    echo "${audio_id} ${abs_path}" >> $output_dir/wav.scp
    echo "${audio_id} ${text}" >> $output_dir/text
    echo "${audio_id} speaker_1" >> $output_dir/utt2spk
done

utils/utt2spk_to_spk2utt.pl $output_dir/utt2spk > $output_dir/spk2utt
```

**Python版本** (更灵活):
```python
import os

output_dir = "data/train"
os.makedirs(output_dir, exist_ok=True)

with open(f"{output_dir}/wav.scp", "w") as wav_scp, \
     open(f"{output_dir}/text", "w") as text_f, \
     open(f"{output_dir}/utt2spk", "w") as utt2spk:
    
    with open("transcript.txt", "r") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split("\t")
            audio_id, text = parts[0], parts[1]
            
            utt_id = f"{idx:06d}"
            abs_path = os.path.abspath(f"audio/{audio_id}.wav")
            
            wav_scp.write(f"{utt_id} {abs_path}\n")
            text_f.write(f"{utt_id} {text}\n")
            utt2spk.write(f"{utt_id} speaker_1\n")

os.system("utils/utt2spk_to_spk2utt.pl data/train/utt2spk > data/train/spk2utt")
print("✓ Done!")
```

---

## 五个常见格式的处理方法

| 格式 | 难度 | 时间 | 脚本 |
|-----|------|------|------|
| audio + text对应 | ⭐ | 5分钟 | 上面的简单脚本 |
| CSV格式 | ⭐⭐ | 15分钟 | 用pandas读取 |
| JSON格式 | ⭐⭐ | 15分钟 | 用json读取 |
| SRT字幕 | ⭐⭐⭐ | 30分钟 | 提取音频片段 |
| VTT字幕 | ⭐⭐⭐ | 30分钟 | 提取音频片段 |

---

## 关键检查

转换后一定要检查:

```bash
# 1. 采样率
ffprobe data/train/000001.wav | grep "Sample rate"
# 应该看到: 22050 Hz

# 2. 对应关系
diff <(cut -d' ' -f1 data/train/wav.scp | sort) \
     <(cut -d' ' -f1 data/train/text | sort)
# 应该无输出

# 3. 文件存在
while read line; do
    path=$(echo "$line" | cut -d' ' -f2-)
    [ ! -f "$path" ] && echo "Missing: $path"
done < data/train/wav.scp
# 应该无输出

# 4. ESPnet验证
utils/validate_data_dir.sh data/train
# 应该显示 OK
```

---

## Kaldi格式文件示例

**data/train/wav.scp:**
```
000001 /abs/path/to/audio/000001.wav
000002 /abs/path/to/audio/000002.wav
...
```

**data/train/text:**
```
000001 你好世界
000002 今天天气真好
...
```

**data/train/utt2spk:**
```
000001 speaker_1
000002 speaker_1
...
```

**data/train/spk2utt: (自动生成)**
```
speaker_1 000001 000002 000003 ...
```

---

## CSV格式转换示例

**原始数据 (metadata.csv):**
```
audio_id, text, speaker
001, 你好世界, speaker_1
002, 今天天气真好, speaker_1
```

**转换 (Python):**
```python
import pandas as pd
import os

df = pd.read_csv("metadata.csv")
output_dir = "data/train"
os.makedirs(output_dir, exist_ok=True)

with open(f"{output_dir}/wav.scp", "w") as wav_scp, \
     open(f"{output_dir}/text", "w") as text_f, \
     open(f"{output_dir}/utt2spk", "w") as utt2spk:
    
    for idx, row in df.iterrows():
        utt_id = f"{idx:06d}"
        abs_path = os.path.abspath(f"audio/{row['audio_id']}.wav")
        
        wav_scp.write(f"{utt_id} {abs_path}\n")
        text_f.write(f"{utt_id} {row['text']}\n")
        utt2spk.write(f"{utt_id} {row['speaker']}\n")

os.system("utils/utt2spk_to_spk2utt.pl data/train/utt2spk > data/train/spk2utt")
```

---

## 采样率转换 (如果需要)

```bash
# 检查采样率
ffprobe audio.wav | grep "Sample rate"

# 如果不是22050Hz，转换
sox input.wav -r 22050 output.wav

# 或用ffmpeg
ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav

# 批量转换
for f in audio/*.wav; do
    sox "$f" -r 22050 temp.wav && mv temp.wav "$f"
done
```

---

## 必需工具

```bash
# 安装Python库
pip install librosa soundfile pandas

# 安装Linux工具
apt-get install sox ffmpeg      # Ubuntu/Debian
brew install sox ffmpeg          # macOS

# ESPnet工具 (ESPnet中自带)
# egs2/*/tts1/utils/ 目录下已有
```

---

## 完整的一行命令验证

```bash
# 检查所有文件是否对应
[ $(wc -l < data/train/wav.scp) -eq $(wc -l < data/train/text) ] && \
[ $(wc -l < data/train/text) -eq $(wc -l < data/train/utt2spk) ] && \
echo "✓ All files match!" || echo "✗ File count mismatch!"

# 查看数据样本
echo "=== 样本 ===" && \
head -1 data/train/wav.scp && \
head -1 data/train/text && \
head -1 data/train/utt2spk
```

---

## 常见问题

**Q: 音频是MP3格式怎么办?**
```bash
ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav
```

**Q: 文本是GBK编码怎么办?**
```bash
iconv -f GBK -t UTF-8 input.txt > output.txt
```

**Q: 音频太长(>10秒)怎么办?**
```python
# 需要分割,或使用VAD自动分段
# 详见 GENERIC_CORPUS_CONVERSION_GUIDE.md
```

**Q: 多说话人怎么处理?**
```bash
# utt2spk中填入不同的speaker_id即可
000001 speaker_A
000002 speaker_B
# 其他流程相同
```

---

## 下一步

1. ✅ 准备你的原始语料库
2. ✅ 根据格式选择转换脚本
3. ✅ 运行转换脚本生成Kaldi格式文件
4. ✅ 运行验证检查
5. ✅ 开始ESPnet训练!

```bash
# 开始训练
bash run.sh --stage 1 --stop_stage 12 \
    --tts_task gan_tts \
    --train_config conf/tuning/train_vits.yaml
```

---

## 详细指南

查看 **GENERIC_CORPUS_CONVERSION_GUIDE.md** 获取:
- SRT/VTT字幕处理
- JSON格式详细处理
- 字幕提取音频片段的方法
- 多说话人场景处理
- 完整的数据验证流程

---

*快速参考 - 详细信息见 GENERIC_CORPUS_CONVERSION_GUIDE.md*
