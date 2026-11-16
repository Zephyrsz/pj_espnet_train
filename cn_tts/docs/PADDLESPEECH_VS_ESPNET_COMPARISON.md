# PaddleSpeech vs ESPnet VITS - 数据处理对比和迁移指南

## 🎯 核心差异总结

| 维度 | PaddleSpeech | ESPnet |
|-----|-------------|--------|
| **特征存储** | 离线预计算(.npy) | 在线生成 |
| **预处理阶段** | 4阶段(Stage 0-3) | 1-2阶段 |
| **元数据格式** | jsonl | Kaldi格式 |
| **对齐方式** | 显式(durations.txt) | 隐式(从文本推导) |
| **训练数据量** | ~10GB(CSMSC) | ~200MB(CSMSC) |
| **训练速度** | 快(预计算) | 中等(实时计算) |
| **灵活性** | 低(特征固定) | 高(动态处理) |

---

## 🔄 对应转换关系

### PaddleSpeech → ESPnet

```
PaddleSpeech预处理结果:
├─ metadata.jsonl (包含text, phones, phone_ids)
├─ feats/*.npy (mel特征)
└─ phone_id_map.txt

转换为ESPnet格式:
├─ data/train/wav.scp (音频路径)
├─ data/train/text (文本)
├─ data/train/utt2spk (说话人)
└─ data/train/spk2utt

关键点:
- wav.scp: 指向原始Wave/目录
- text: 从metadata.jsonl的"text"字段
- ESPnet在线提取mel，不需要保存.npy
```

### ESPnet → PaddleSpeech

```
ESPnet需要的:
├─ data/train/wav.scp
├─ data/train/text
└─ TextGrid对齐信息

转换为PaddleSpeech:
1. 运行MFA: wav + text → TextGrid
2. 特征提取: wav → mel
3. 归一化: 计算stats → 归一化
4. 生成metadata.jsonl

工作量: 中等 (需要运行MFA)
```

---

## 🔨 实践转换脚本

### 从PaddleSpeech CSMSC导出到ESPnet格式

```python
import json
import os
from pathlib import Path

def convert_paddlespeech_to_espnet(
    paddlespeech_root,
    csmsc_root,
    output_dir
):
    """
    转换PaddleSpeech格式到ESPnet格式
    
    输入:
    - paddlespeech_root: dump/train/norm/
    - csmsc_root: CSMSC数据集根目录
    - output_dir: 输出ESPnet格式的目录
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    wav_scp = open(f"{output_dir}/wav.scp", "w")
    text_file = open(f"{output_dir}/text", "w")
    utt2spk = open(f"{output_dir}/utt2spk", "w")
    
    # 读取metadata.jsonl
    metadata_file = f"{paddlespeech_root}/metadata.jsonl"
    
    with open(metadata_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            utt_id = data['utt_id']
            
            # 获取wav文件路径
            wav_path = os.path.join(csmsc_root, 'Wave', f'{utt_id}.wav')
            abs_wav_path = os.path.abspath(wav_path)
            
            # 获取文本
            text = data['text']
            
            # 写入文件
            wav_scp.write(f"{utt_id} {abs_wav_path}\n")
            text_file.write(f"{utt_id} {text}\n")
            utt2spk.write(f"{utt_id} baker_female\n")
    
    wav_scp.close()
    text_file.close()
    utt2spk.close()
    
    # 生成spk2utt
    os.system(f"utils/utt2spk_to_spk2utt.pl {output_dir}/utt2spk > {output_dir}/spk2utt")
    
    print(f"✓ 转换完成: {output_dir}")
```

### 从ESPnet格式提取到PaddleSpeech格式

```python
def convert_espnet_to_paddlespeech(
    espnet_data_dir,
    csmsc_root,
    output_dir,
    mfa_results_dir=None
):
    """
    转换ESPnet格式到PaddleSpeech格式
    
    注意: 需要MFA对齐结果获得音素时长信息
    """
    
    import librosa
    import numpy as np
    from pathlib import Path
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 特征提取和统计
    print("第一步: 提取特征...")
    
    all_mels = []
    metadata_list = []
    
    # 读取wav.scp
    with open(f"{espnet_data_dir}/wav.scp", 'r') as f:
        for line in f:
            parts = line.strip().split()
            utt_id = parts[0]
            wav_path = parts[1]
            
            # 加载音频
            wav, sr = librosa.load(wav_path, sr=16000)
            
            # 提取mel
            mel = librosa.feature.melspectrogram(
                y=wav, sr=16000, n_mels=80,
                n_fft=1024, hop_length=256
            )
            
            all_mels.append(mel.T)  # (time, 80)
    
    # 2. 计算统计量
    print("第二步: 计算统计量...")
    all_mels_concat = np.vstack(all_mels)
    mean = np.mean(all_mels_concat, axis=0)  # (80,)
    std = np.std(all_mels_concat, axis=0)    # (80,)
    
    # 3. 归一化和保存
    print("第三步: 归一化...")
    os.makedirs(f"{output_dir}/feats", exist_ok=True)
    
    with open(f"{espnet_data_dir}/wav.scp", 'r') as wav_f, \
         open(f"{espnet_data_dir}/text", 'r') as text_f:
        
        for wav_line, text_line in zip(wav_f, text_f):
            utt_id = wav_line.strip().split()[0]
            text = text_line.strip().split(None, 1)[1]
            
            # 加载原始mel
            wav_path = wav_line.strip().split()[1]
            wav, sr = librosa.load(wav_path, sr=16000)
            mel = librosa.feature.melspectrogram(
                y=wav, sr=16000, n_mels=80,
                n_fft=1024, hop_length=256
            ).T  # (time, 80)
            
            # 归一化
            normalized_mel = (mel - mean[None, :]) / (std[None, :] + 1e-5)
            
            # 保存
            feat_path = f"{output_dir}/feats/{utt_id}.npy"
            np.save(feat_path, normalized_mel.astype(np.float32))
            
            # 从MFA结果获取时长
            if mfa_results_dir:
                # 读取MFA TextGrid结果
                textgrid_path = f"{mfa_results_dir}/{utt_id}.TextGrid"
                # ... 解析TextGrid获取durations ...
            
            # 构建metadata
            metadata = {
                "utt_id": utt_id,
                "text": text,
                "feats": feat_path,
                "num_frame": mel.shape[0],
                "text_len": len(text.split()),
                "speaker": 0
            }
            metadata_list.append(metadata)
    
    # 4. 保存metadata.jsonl
    print("第四步: 保存metadata...")
    with open(f"{output_dir}/metadata.jsonl", 'w') as f:
        for metadata in metadata_list:
            f.write(json.dumps(metadata, ensure_ascii=False) + '\n')
    
    print(f"✓ 转换完成: {output_dir}")
```

---

## 🚀 根据你的实际情况

### 对于你的0202cn数据集

```
你的数据: /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn
├─ wav/ (298个)
└─ transcript_utf8.txt

转换方案:
1. 使用ESPnet格式 (因为数据量小，298条)
   ├─ 生成data/train, data/valid, data/test
   ├─ 特征在线提取
   └─ 启动ESPnet训练

2. 如需PaddleSpeech格式:
   ├─ 运行MFA对齐 (生成TextGrid)
   ├─ 提取时长
   ├─ 提取mel特征
   ├─ 归一化
   └─ 启动PaddleSpeech训练

推荐: 方案1 (ESPnet)
理由: 数据量小，无需预计算特征
```

### 对于CSMSC完整数据集

```
CSMSC: /Users/rgwei/pj/pj_my/dataset_dl/csmsc
├─ Wave/ (10000个)
├─ PhoneLabeling/ (10000个TextGrid)
└─ ProsodyLabeling/

使用方案:
1. ESPnet → 需要下载预处理好的CSMSC
2. PaddleSpeech → 按官方流程处理
3. 自定义 → 按照本文档的预处理流程

推荐: PaddleSpeech官方脚本
理由: 已有完整的预处理流程，开箱即用
```

---

## 📚 关键文件清单

### 需要保存的文件

对于ESPnet格式:
```
data/train/
├─ wav.scp (必需)
├─ text (必需)
├─ utt2spk (必需)
└─ spk2utt (自动生成)
```

对于PaddleSpeech格式:
```
dump/train/norm/
├─ metadata.jsonl (必需)
├─ feats/ (必需)
│  ├─ 000001.npy
│  ├─ 000002.npy
│  └─ ...
└─ phones_dict.txt (必需)
```

### 可选的辅助文件

```
dump/train/
├─ raw/
│  ├─ metadata.jsonl (未归一化的)
│  └─ feats/ (原始特征)
├─ feats_stats.npy (归一化参数)
├─ phone_id_map.txt (音素字典)
└─ speaker_id_map.txt (说话人字典)
```

---

## ✅ 验证检查清单

### ESPnet格式验证

```bash
# 检查行数一致
[ $(wc -l < data/train/wav.scp) -eq $(wc -l < data/train/text) ]

# 检查文件存在
while read line; do
    path=$(echo "$line" | cut -d' ' -f2-)
    [ ! -f "$path" ] && echo "Missing: $path"
done < data/train/wav.scp

# ESPnet验证
utils/validate_data_dir.sh data/train
```

### PaddleSpeech格式验证

```bash
# 检查metadata行数
wc -l dump/train/norm/metadata.jsonl

# 检查特征文件
ls dump/train/norm/feats/ | wc -l

# 验证特征形状
python3 -c "
import numpy as np
feat = np.load('dump/train/norm/feats/000001.npy')
print(f'Shape: {feat.shape}')  # 应该是 (time_steps, 80)
"

# 检查归一化
python3 -c "
import json
with open('dump/train/norm/metadata.jsonl') as f:
    data = json.loads(f.readline())
    print(f'Utterance ID: {data[\"utt_id\"]}')
    print(f'Text: {data[\"text\"]}')
    print(f'Num frames: {data[\"num_frame\"]}')
"
```

---

## 🎓 学习建议

**如果你想深入理解**:

1. 阅读CSMSC数据集论文
2. 学习Praat TextGrid格式
3. 研究MFA(Montreal Forced Aligner)工作原理
4. 对比不同TTS框架的预处理方式

**实践建议**:

1. 先用ESPnet处理你的0202cn数据
2. 理解预处理流程后，试试PaddleSpeech
3. 最后尝试自定义数据集转换
