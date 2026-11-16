# 为什么text文件中的拼音没有音调数字？

## 🔍 问题根源

你的 `data/train/text` 中是这样的：
```
003772 ha pa qi ji za ga u ji ga e ba i i ji zha zha ra cha ga za
```

而不是这样的：
```
003772 ha4 pa4 qi2 ji1 za1 ga1 u5 ji1 ga1 e1 ba3 i3 i3 ji1 zha1 zha1 ra2 cha2 ga1 za1
```

## ❓ 根本原因

**在你的转换脚本中，音调数字被主动移除了！**

关键代码位置：`convert_csmsc_to_espnet.py` 第86行：

```python
# 提取主要音素 (去掉声调数字)
main_phones = [re.sub(r'\d', '', p) for p, _, _ in phones]
```

这行代码明确地移除了所有数字（包括音调）。

---

## 🤔 为什么要移除音调数字？

### 原因1: CSMSC的TextGrid数据特点

```
CSMSC的PhoneLabeling/000001.interval 中存储的是:

时间范围          | 音素标注
0.00 - 0.10      | "ha4"  或 "h a 4"
0.10 - 0.20      | "pa4"
...

问题:
  ✓ 有些行可能只有音素: "h", "a"
  ✓ 有些行有音调: "4"
  ✓ 不一致的格式导致难以处理
```

### 原因2: 脚本的简化策略

```python
【原始的TextGrid数据】
音素行: 包含字母和数字的混合
       例: "h", "a", "4" 分别在不同行

【处理策略】
提取所有非空行 → 混合了音素和音调
去掉数字 → 只保留纯音素
组合成拼音 → "ha", "pa"等

这样做的好处:
  ✓ 处理简单
  ✓ 避免复杂的拆分逻辑
  
缺点:
  ✗ 丧失了音调信息！
```

### 原因3: 这可能是一个bug或设计缺陷

```
【问题】
音调信息对中文TTS很重要:
  妈 (mā, 第一声)
  麻 (má, 第二声)
  马 (mǎ, 第三声)
  骂 (mà, 第四声)

【当前处理】
都变成: "ma" (无音调)

【结果】
VITS模型无法从文本层面区分四声
只能从mel频谱中学习
⚠️ 这会降低音调的准确性
```

---

## 📊 应该如何处理？

### 方案1: 保留音调数字（推荐）

修改 `convert_csmsc_to_espnet.py` 的第86行：

```python
# 【修改前】- 移除数字
main_phones = [re.sub(r'\d', '', p) for p, _, _ in phones]

# 【修改后】- 保留数字
main_phones = [p for p, _, _ in phones]

# 结果: "ha4 pa4 qi2 ji1 ..."
```

### 方案2: 保留并规范化音调

```python
def normalize_phones_with_tone(phones):
    """规范化音素序列，保留音调"""
    
    main_phones = []
    tone_marks = []
    
    for phone, _, _ in phones:
        # 分离音素和音调
        tone = re.search(r'\d', phone)
        if tone:
            phone_without_tone = re.sub(r'\d', '', phone)
            tone_digit = tone.group()
        else:
            phone_without_tone = phone
            tone_digit = '5'  # 轻声
        
        main_phones.append(phone_without_tone)
        tone_marks.append(tone_digit)
    
    # 返回: ["ha", "pa", "qi"] 和 ["4", "4", "2"]
    # 或合并: ["ha4", "pa4", "qi2"]
    return zip(main_phones, tone_marks)
```

---

## 🔄 完整的改进方案

### 改进后的脚本

```python
def extract_text_from_phones_with_tone(phones):
    """
    从音素序列推导文本，保留音调
    """
    
    # 提取音素（保留数字作为音调）
    main_phones = []
    
    for p, _, _ in phones:
        if not p:
            continue
        
        # 检查是否包含音调数字
        if re.search(r'\d', p):
            # 已有音调: "ha4" → 保持
            main_phones.append(p)
        else:
            # 无音调: "ha" → 添加默认轻声
            main_phones.append(p + '5')
    
    # 简单的音素→拼音映射
    phone_to_pinyin = {
        'b': 'ba', 'p': 'pa', 'm': 'ma', 'f': 'fa',
        'd': 'da', 't': 'ta', 'n': 'na', 'l': 'la',
        'g': 'ga', 'k': 'ka', 'h': 'ha',
        'j': 'ji', 'q': 'qi', 'x': 'xi',
        'zh': 'zha', 'ch': 'cha', 'sh': 'sha', 'r': 'ra',
        'z': 'za', 'c': 'ca', 's': 'sa',
        'a': 'a', 'o': 'o', 'e': 'e',
        'i': 'i', 'u': 'u', 'ü': 'v',
    }
    
    pinyins = []
    i = 0
    
    while i < len(main_phones):
        p = main_phones[i]
        
        # 分离音素和音调
        phone_only = re.sub(r'\d', '', p)
        tone = re.search(r'\d', p)
        tone_digit = tone.group() if tone else ''
        
        # 尝试双字组合
        if i + 1 < len(main_phones):
            next_p = main_phones[i + 1]
            next_phone_only = re.sub(r'\d', '', next_p)
            combo = phone_only + next_phone_only
            
            if combo in phone_to_pinyin:
                # 双字组合成功，音调来自第一个
                pinyin = phone_to_pinyin[combo] + tone_digit
                pinyins.append(pinyin)
                i += 2
                continue
        
        # 单字
        if phone_only in phone_to_pinyin:
            pinyin = phone_to_pinyin[phone_only] + tone_digit
            pinyins.append(pinyin)
        
        i += 1
    
    # 返回带音调的拼音序列
    # 例: "ha4 pa4 qi2 ji1 za1 ga1"
    return ' '.join(pinyins)


# 在主处理函数中替换调用
# 【改前】
# text = extract_text_from_phones(phones)

# 【改后】
# text = extract_text_from_phones_with_tone(phones)
```

---

## ✅ 修复步骤

### 步骤1: 备份原始文件

```bash
cp /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/scripts/convert_csmsc_to_espnet.py \
   /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts/scripts/convert_csmsc_to_espnet.py.bak
```

### 步骤2: 修改脚本

```python
# 在 convert_csmsc_to_espnet.py 中，替换第86行

# 【原来】
main_phones = [re.sub(r'\d', '', p) for p, _, _ in phones]

# 【替换为】
main_phones = [p if re.search(r'\d', p) else p + '5' 
               for p, _, _ in phones]
```

### 步骤3: 重新处理数据

```bash
cd /Users/rgwei/pj/pj_my/pj_espnet_train/cn_tts

# 删除旧的处理结果
rm -rf data/train data/valid data/test

# 使用修改后的脚本重新处理
python3 scripts/convert_csmsc_to_espnet.py \
    --csmsc-root /Users/rgwei/pj/pj_my/dataset_dl/csmsc \
    --output-dir data \
    --sr 22050 \
    --train-ratio 0.8 \
    --valid-ratio 0.1
```

### 步骤4: 验证结果

```bash
# 检查新的text文件
head -5 data/train/text

# 应该看到:
# 003772 ha4 pa4 qi2 ji1 za1 ga1 u5 ji1 ...
# (带有音调数字)
```

---

## 📊 对比分析

### 当前状态（无音调）

```
【文本】
data/train/text: "ha pa qi ji za ga u ji"

【VITS学习的内容】
从mel频谱中推断音调
  ✗ 难度高
  ✗ 容易出错
  ✗ 训练样本需要更多

【音质影响】
可能导致音调生成不准确
```

### 改进后（有音调）

```
【文本】
data/train/text: "ha4 pa4 qi2 ji1 za1 ga1 u5 ji1"

【VITS学习的内容】
✓ 直接从文本获得音调信息
✓ 可以显式建模拼音-音调对应
✓ 训练更容易收敛

【音质影响】
更准确的音调生成
```

---

## 🎯 对你的项目的影响

### 如果保持现状（无音调）

```
训练VITS时:
  ✗ 音调学习完全依赖mel频谱
  ✗ 容易出现"四声不分"的问题
  ✗ 音质可能不够理想

测试时:
  对于同音字:
    妈 (mā) 和 麻 (má)
    生成的音频可能无法区分
```

### 如果修复（有音调）

```
训练VITS时:
  ✓ 直接指导模型学习正确音调
  ✓ 训练更稳定
  ✓ 最终音质更好

测试时:
  对于同音字:
    妈 (mā) 和 麻 (má)
    生成明显不同的音调
```

---

## 💡 推荐方案

### 现在就修复（强烈推荐）

理由：
1. 修改只需要改一行代码
2. 重新处理数据即可
3. 对最终音质有显著提升
4. 不会有其他副作用

```python
# 修改前 (第86行)
main_phones = [re.sub(r'\d', '', p) for p, _, _ in phones]

# 修改后 (第86行)
main_phones = [p for p, _, _ in phones]  # 保留音调数字
```

### 如果不想改脚本

可以考虑用G2P在预处理时添加音调：

```python
# 在生成text文件后，添加音调信息
from g2p_module import G2P

g2p = G2P()

with open("data/train/text", "r") as f_in:
    with open("data/train/text.with_tone", "w") as f_out:
        for line in f_in:
            utt_id, text = line.strip().split(maxsplit=1)
            
            # 用G2P添加音调
            pinyin_with_tone = g2p(text)
            
            f_out.write(f"{utt_id} {pinyin_with_tone}\n")

# 替换原文件
os.rename("data/train/text.with_tone", "data/train/text")
```

---

## ✅ 总结

### 问题的根源

你的`text`文件中没有音调数字是因为：
- 转换脚本在第86行主动移除了音调
- `re.sub(r'\d', '', p)` 删除了所有数字

### 为什么这样做

- 可能是为了简化处理
- 可能是原始代码的bug
- 没有充分考虑音调的重要性

### 如何修复

只需改一行代码，重新处理数据即可

### 建议

强烈建议修复这个问题，保留音调数字，这会显著提升VITS模型的音调准确性
