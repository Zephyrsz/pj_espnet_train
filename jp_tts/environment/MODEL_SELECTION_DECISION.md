# ESPnet中文TTS模型选型决策清单

## 快速决策树（针对CPU部署场景）

```
你的需求: 中文+日语双语CPU推理服务

├─ 已有日语VITS服务？
│  └─ 是 → 直接选择 VITS ✓✓✓
│         (架构一致，集成成本最低)
│
├─ 数据量充足（>5小时清洁数据）？
│  └─ 是 → VITS 稳定性可靠 ✓
│
├─ 团队有GAN训练经验？
│  └─ 否 → 仍然选VITS
│         (ESPnet的VITS配方足够稳定，
│          kan-bayashi已验证可复现)
│
└─ 推理速度RTF <0.3 可接受？
   └─ 是 → VITS ✓
```

## 模型方案优先级（2026年最佳实践）

### Tier 1: 推荐生产使用 ✅

| 模型 | 场景 | 理由 |
|-----|------|------|
| **VITS** (22.05kHz) | 通用场景 | 音质优/推理快/单阶段/与日语VITS一致 |
| **Full-band VITS** (44.1kHz) | 高保真需求 | 音质最佳，CPU负载可接受 |

### Tier 2: 特定场景备选 ⚠️

| 模型 | 场景 | 前提条件 |
|-----|------|---------|
| **FastSpeech2** | 极低延迟要求 (RTF<0.1) | 需要duration/pitch/energy标注流程 |
| **Conformer FastSpeech2** | 同上 + 需要最佳可控性 | 同上 + 更高训练成本 |

### Tier 3: 不推荐（可直接pass）❌

| 模型 | Pass理由 |
|-----|---------|
| **Tacotron2** | 推理慢(RTF~0.8) / 音质一般 / 需vocoder / 无任何优势 |
| **Transformer TTS** | 同上，且比Tacotron2更慢 |
| **FastSpeech** | 被FastSpeech2完全取代（无variance predictors） |

## Tacotron2/Transformer 的唯一保留场景

**仅在以下ALL条件同时满足时考虑：**

```python
conditions = [
    "VITS训练连续失败3次以上",
    "数据集<3小时（极小数据量）",
    "团队无GAN调参能力",
    "可以接受RTF>0.5的推理速度",
    "仅用于研究/demo，非生产部署"
]

if all(conditions):
    fallback_to_tacotron2 = True  # 极端情况的fallback
else:
    use_vits = True  # 99%的场景
```

**即使在上述场景，更好的fallback路径是：**
```
VITS训练失败 
  → 先用Tacotron2提取duration标注 
  → 转向FastSpeech2 (速度快+稳定)
  
而不是：
  → 部署Tacotron2到生产 ❌
```

## 你的项目决策

### 当前状态
- ✅ 已有日语VITS CPU推理服务
- ✅ 需要添加中文TTS能力
- ✅ 统一推理框架要求

### 最终选择
```python
PRIMARY_CHOICE = "kan-bayashi/csmsc_vits"  # 22.05kHz

BACKUP_CHOICE = "kan-bayashi/csmsc_full_band_vits"  # 44.1kHz
# 仅在以下情况切换backup:
# - 音质要求极高（广播级别）
# - CPU性能充足（RTF ~0.4 可接受）

REJECTED_OPTIONS = [
    "tacotron2",      # 推理慢，音质无优势
    "transformer",    # 同上
    "fastspeech",     # 已被fastspeech2取代
]
```

### 集成验证清单

```bash
# 1. 下载并测试VITS
python -c "
from espnet2.bin.tts_inference import Text2Speech
model = Text2Speech.from_pretrained('kan-bayashi/csmsc_vits', device='cpu')
wav = model('你好世界')['wav']
import soundfile as sf
sf.write('test.wav', wav, model.fs)
print(f'✓ 采样率: {model.fs}Hz')
"

# 2. 性能基准
python -c "
import time
from espnet2.bin.tts_inference import Text2Speech
model = Text2Speech.from_pretrained('kan-bayashi/csmsc_vits', device='cpu')
text = '语音合成技术在人工智能领域有着广泛的应用'
_ = model(text)  # warmup
start = time.time()
result = model(text)
elapsed = time.time() - start
duration = len(result['wav']) / model.fs
rtf = elapsed / duration
print(f'RTF: {rtf:.3f} {'✓ 实时' if rtf < 1.0 else '✗ 非实时'}')
"

# 3. 与日语VITS集成测试
python -c "
from espnet2.bin.tts_inference import Text2Speech
ja_model = Text2Speech.from_pretrained('kan-bayashi/jsut_vits', device='cpu')
zh_model = Text2Speech.from_pretrained('kan-bayashi/csmsc_vits', device='cpu')
ja_wav = ja_model('こんにちは')['wav']
zh_wav = zh_model('你好')['wav']
print(f'✓ 日语: {ja_model.fs}Hz, {len(ja_wav)} samples')
print(f'✓ 中文: {zh_model.fs}Hz, {len(zh_wav)} samples')
"
```

## 决策总结

**对于你的场景：**
- ✅ **直接pass Tacotron2/Transformer**
- ✅ **VITS是唯一合理选择**
- ⚠️ **FastSpeech2仅在VITS推理速度不满足时考虑（但需额外标注工作）**

**2026年的现状：**
- Tacotron2/Transformer已是事实上的deprecated方案
- 保留在ESPnet是为了学术基准和历史兼容
- 新项目没有理由再选择它们

---

*决策依据: ESPnet Model Zoo实测数据, 2026-11-10*  
*目标场景: 中日双语CPU推理服务*
