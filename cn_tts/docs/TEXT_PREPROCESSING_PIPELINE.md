# 汉字字幕转换为VITS语料的完整流程

## ❓ 你的问题

"我如果是普通的音频数据集，我的汉字字幕转换成VITS的语料，是否是调用G2P来进行转换的？"

## ✅ 答案

**是的，调用G2P进行转换**

但这只是完整流程中的一个步骤。

---

## 📊 完整的数据预处理流程

### 从汉字字幕到VITS语料的完整过程

```
【原始数据】
├─ 音频文件 (wav)
│  000001.wav, 000002.wav, ...
│
└─ 汉字字幕 (text)
   000001 各位听众欢迎收听
   000002 今天我们来讨论
   000003 人工智能的发展

【第1步：G2P转换】(调用G2P模块)
输入: 汉字字幕
  000001 各位听众欢迎收听
  ↓ G2P
输出: 拼音序列
  000001 ge4 wei4 ting1 zhong4 huan2 ying2 shou1 ting1

【第2步：提取Mel谱图】(从音频提取)
输入: 音频文件
  000001.wav
  ↓ 特征提取
输出: Mel谱图
  000001.npy (mel_spectrogram)

【第3步：生成VITS语料】
输入:
  - 拼音序列 (来自G2P)
  - Mel谱图 (来自音频)
  
输出:
  - data/train/text ← 拼音序列
  - data/train/wav.scp ← 音频路径
  - mel/ ← Mel谱图文件

【最终的VITS训练数据】
data/train/
├─ text (拼音序列)
├─ wav.scp (音频路径)
├─ utt2spk (说话人)
└─ spk2utt (反向映射)
```

---

## 🔄 详细的转换步骤

### 步骤1: G2P转换 (汉字→拼音)

```python
from g2p_module import G2P

g2p = G2P()

# 原始汉字字幕
raw_texts = {
    "000001": "各位听众欢迎收听",
    "000002": "今天我们来讨论",
    "000003": "人工智能的发展"
}

# 调用G2P进行转换
converted_texts = {}
for utt_id, text in raw_texts.items():
    pinyin_seq = g2p(text)  # ← 这里调用G2P!
    converted_texts[utt_id] = pinyin_seq
    print(f"{utt_id}: {text} → {pinyin_seq}")

# 输出
# 000001: 各位听众欢迎收听 → ge4 wei4 ting1 zhong4 huan2 ying2 shou1 ting1
# 000002: 今天我们来讨论 → jin1 tian1 wo3 men5 lai2 tao3 lun4
# 000003: 人工智能的发展 → ren2 gong1 zhi4 neng2 de5 fa1 zhan3
```

### 步骤2: 提取Mel谱图 (音频→频谱)

```python
import librosa
import numpy as np

def extract_mel_spectrogram(wav_path, sr=22050, n_mels=80):
    """从音频文件提取Mel谱图"""
    # 加载音频
    wav, _ = librosa.load(wav_path, sr=sr)
    
    # 提取Mel谱图
    mel_spec = librosa.feature.melspectrogram(
        y=wav, 
        sr=sr, 
        n_mels=n_mels
    )
    
    # 转为dB刻度
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db

# 对所有音频提取Mel
wav_dir = "/path/to/wav/"
mel_dir = "/path/to/mel/"

for utt_id in ["000001", "000002", "000003"]:
    wav_path = f"{wav_dir}/{utt_id}.wav"
    mel_path = f"{mel_dir}/{utt_id}.npy"
    
    mel_spec = extract_mel_spectrogram(wav_path)
    np.save(mel_path, mel_spec)
    print(f"Saved {mel_path}")
```

### 步骤3: 生成VITS语料文件

```python
# 1. 生成text文件 (拼音序列)
with open("data/train/text", "w", encoding="utf-8") as f:
    for utt_id, pinyin_seq in converted_texts.items():
        f.write(f"{utt_id} {pinyin_seq}\n")

# 输出: data/train/text
# 000001 ge4 wei4 ting1 zhong4 huan2 ying2 shou1 ting1
# 000002 jin1 tian1 wo3 men5 lai2 tao3 lun4
# 000003 ren2 gong1 zhi4 neng2 de5 fa1 zhan3

# 2. 生成wav.scp文件 (音频路径)
with open("data/train/wav.scp", "w", encoding="utf-8") as f:
    for utt_id in converted_texts.keys():
        abs_path = f"/absolute/path/to/wav/{utt_id}.wav"
        f.write(f"{utt_id} {abs_path}\n")

# 输出: data/train/wav.scp
# 000001 /absolute/path/to/wav/000001.wav
# 000002 /absolute/path/to/wav/000002.wav
# 000003 /absolute/path/to/wav/000003.wav

# 3. 生成utt2spk文件 (说话人映射)
with open("data/train/utt2spk", "w", encoding="utf-8") as f:
    for utt_id in converted_texts.keys():
        f.write(f"{utt_id} speaker_01\n")  # 单说话人

# 输出: data/train/utt2spk
# 000001 speaker_01
# 000002 speaker_01
# 000003 speaker_01

# 4. 生成spk2utt文件
with open("data/train/spk2utt", "w", encoding="utf-8") as f:
    utt_ids = " ".join(converted_texts.keys())
    f.write(f"speaker_01 {utt_ids}\n")

# 输出: data/train/spk2utt
# speaker_01 000001 000002 000003
```

---

## 🎯 完整的Python脚本

### 一键转换脚本

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
将汉字字幕转换为VITS语料的完整脚本
"""

import os
import argparse
import librosa
import numpy as np
from pathlib import Path
from g2p_module import G2P

class DatasetPreprocessor:
    def __init__(self, wav_dir, text_file, output_dir, sr=22050, n_mels=80):
        self.wav_dir = Path(wav_dir)
        self.text_file = text_file
        self.output_dir = Path(output_dir)
        self.sr = sr
        self.n_mels = n_mels
        
        # 初始化G2P模块
        self.g2p = G2P()
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "mel").mkdir(exist_ok=True)
    
    def load_raw_texts(self):
        """加载汉字字幕"""
        texts = {}
        with open(self.text_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    utt_id, text = parts
                    texts[utt_id] = text
        return texts
    
    def convert_g2p(self, texts):
        """调用G2P转换汉字为拼音"""
        print("【第1步】G2P转换 (汉字→拼音)")
        converted = {}
        for utt_id, text in texts.items():
            try:
                pinyin = self.g2p(text)
                converted[utt_id] = pinyin
                print(f"  {utt_id}: {text[:20]}... → {pinyin[:30]}...")
            except Exception as e:
                print(f"  ✗ 错误处理 {utt_id}: {e}")
        return converted
    
    def extract_mel(self, utt_ids):
        """提取Mel谱图"""
        print("【第2步】提取Mel谱图 (音频→特征)")
        for utt_id in utt_ids:
            wav_path = self.wav_dir / f"{utt_id}.wav"
            mel_path = self.output_dir / "mel" / f"{utt_id}.npy"
            
            if not wav_path.exists():
                print(f"  ⚠ 找不到 {wav_path}")
                continue
            
            try:
                # 加载音频
                wav, _ = librosa.load(str(wav_path), sr=self.sr)
                
                # 提取Mel
                mel_spec = librosa.feature.melspectrogram(
                    y=wav, sr=self.sr, n_mels=self.n_mels
                )
                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                
                # 保存
                np.save(str(mel_path), mel_spec_db)
                print(f"  ✓ {utt_id}: shape={mel_spec_db.shape}")
            
            except Exception as e:
                print(f"  ✗ 错误处理 {utt_id}: {e}")
    
    def generate_kaldi_files(self, converted_texts):
        """生成Kaldi格式文件"""
        print("【第3步】生成VITS语料文件")
        
        # text文件
        text_path = self.output_dir / "text"
        with open(text_path, "w", encoding="utf-8") as f:
            for utt_id, pinyin in converted_texts.items():
                f.write(f"{utt_id} {pinyin}\n")
        print(f"  ✓ {text_path} ({len(converted_texts)}行)")
        
        # wav.scp文件
        wav_scp_path = self.output_dir / "wav.scp"
        with open(wav_scp_path, "w", encoding="utf-8") as f:
            for utt_id in converted_texts.keys():
                abs_path = (self.wav_dir / f"{utt_id}.wav").resolve()
                f.write(f"{utt_id} {abs_path}\n")
        print(f"  ✓ {wav_scp_path} ({len(converted_texts)}行)")
        
        # utt2spk文件
        utt2spk_path = self.output_dir / "utt2spk"
        with open(utt2spk_path, "w", encoding="utf-8") as f:
            for utt_id in converted_texts.keys():
                f.write(f"{utt_id} speaker_1\n")
        print(f"  ✓ {utt2spk_path} ({len(converted_texts)}行)")
        
        # spk2utt文件
        spk2utt_path = self.output_dir / "spk2utt"
        with open(spk2utt_path, "w", encoding="utf-8") as f:
            utt_ids = " ".join(converted_texts.keys())
            f.write(f"speaker_1 {utt_ids}\n")
        print(f"  ✓ {spk2utt_path}")
    
    def run(self):
        """执行完整的预处理流程"""
        print("════════════════════════════════════════")
        print("汉字字幕 → VITS语料 转换")
        print("════════════════════════════════════════")
        print()
        
        # 加载汉字
        texts = self.load_raw_texts()
        print(f"加载了 {len(texts)} 条汉字字幕\n")
        
        # G2P转换
        converted_texts = self.convert_g2p(texts)
        print(f"成功转换 {len(converted_texts)} 条\n")
        
        # 提取Mel
        self.extract_mel(converted_texts.keys())
        print()
        
        # 生成文件
        self.generate_kaldi_files(converted_texts)
        print()
        
        print("════════════════════════════════════════")
        print("✅ 预处理完成！")
        print(f"输出目录: {self.output_dir}")
        print("════════════════════════════════════════")

# 主程序
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="汉字转VITS语料")
    parser.add_argument("--wav-dir", required=True, help="音频文件目录")
    parser.add_argument("--text-file", required=True, help="汉字字幕文件")
    parser.add_argument("--output-dir", required=True, help="输出目录")
    parser.add_argument("--sr", type=int, default=22050, help="采样率")
    parser.add_argument("--n-mels", type=int, default=80, help="Mel频率维数")
    
    args = parser.parse_args()
    
    processor = DatasetPreprocessor(
        wav_dir=args.wav_dir,
        text_file=args.text_file,
        output_dir=args.output_dir,
        sr=args.sr,
        n_mels=args.n_mels
    )
    
    processor.run()
```

### 使用方法

```bash
# 准备输入数据
# wav/
#   ├─ 000001.wav
#   ├─ 000002.wav
#   └─ ...
# text.txt:
#   000001 各位听众欢迎收听
#   000002 今天我们来讨论
#   ...

# 执行转换
python3 preprocess.py \
    --wav-dir ./wav \
    --text-file ./text.txt \
    --output-dir ./data/train \
    --sr 22050 \
    --n-mels 80

# 输出
# data/train/
#   ├─ text (拼音序列)
#   ├─ wav.scp (音频路径)
#   ├─ utt2spk (说话人映射)
#   ├─ spk2utt (反向映射)
#   └─ mel/ (Mel谱图)
```

---

## 📊 数据流总结

```
【输入】
汉字字幕 + 音频文件

    ↓ [G2P转换]
    
拼音序列 + Mel谱图

    ↓ [生成文件]
    
【输出 - VITS语料】
├─ text (拼音序列)
├─ wav.scp (音频路径)
├─ utt2spk (说话人)
├─ spk2utt (反向映射)
└─ mel/ (Mel谱图)
```

---

## 🎯 关键要点

### 1️⃣ G2P是否被调用？

**是的，必须调用G2P**

```
原始汉字 → [G2P转换] → 拼音序列 → text文件
```

G2P是汉字转换为VITS语料的关键一步。

### 2️⃣ 完整的转换过程

```
【三个步骤】

第1步: G2P转换
  输入: 汉字字幕
  输出: 拼音序列
  使用: g2p_module

第2步: 提取特征
  输入: 音频文件
  输出: Mel谱图
  使用: librosa

第3步: 生成文件
  输入: 拼音 + 音频路径
  输出: VITS格式文件
  生成: text, wav.scp等
```

### 3️⃣ 对于你的0202cn数据

```
【你的情况】
原始: /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/
      ├─ wav/ (语音)
      └─ transcript_utf8.txt (汉字字幕)

【转换步骤】
1. 读取 transcript_utf8.txt (汉字)
2. 调用G2P转换 (汉字→拼音)
3. 读取wav文件，提取Mel
4. 生成 data/train/ 目录

【结果】
可以直接用于VITS训练！
```

---

## ✅ 总结

### 答案

**是的，调用G2P进行转换**

```
汉字字幕 
  ↓ [调用G2P]
拼音序列 (这是VITS训练需要的)
  ↓
与音频一起保存到 data/train/text
  ↓
VITS语料完成
```

### 完整过程

```
汉字 → 【G2P】→ 拼音
音频 → 【特征提取】→ Mel
                ↓
         生成VITS语料
```

### 对你的项目

```
transcription_utf8.txt (汉字)
         ↓ G2P
    拼音序列
         ↓
    data/train/text
```

这正是你需要做的！
