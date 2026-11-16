#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CSMSC原始数据集 → ESPnet Kaldi格式转换脚本
处理: Wave + TextGrid标注 → data/train/valid/test

使用:
  python3 convert_csmsc_to_espnet.py \
    --csmsc-root /Users/rgwei/pj/pj_my/dataset_dl/csmsc \
    --output-dir data \
    --sr 22050 \
    --train-ratio 0.8 \
    --valid-ratio 0.1
"""

import os
import sys
import json
import argparse
import re
from pathlib import Path
from collections import defaultdict
import random
import shutil

try:
    import librosa
    import numpy as np
except ImportError:
    print("Error: librosa/numpy not found. Install with: pip install librosa numpy")
    sys.exit(1)

import textgrid


def parse_textgrid(textgrid_path):
    """
    解析TextGrid文件，提取音素序列

    返回:
        [(phone, start_time, end_time), ...]
    """
    try:
        tg = textgrid.TextGrid.fromFile(str(textgrid_path))

        # 通常第一个Tier是音素层
        if len(tg) == 0:
            return []

        tier = tg[0]
        result = []

        for interval in tier:
            phone = interval.mark.strip()
            if phone and phone != 'sil':  # 过滤静音和空标注
                start_time = float(interval.minTime)
                end_time = float(interval.maxTime)
                result.append((phone, start_time, end_time))

        return result
    except Exception as e:
        print(f"Error parsing {textgrid_path}: {e}")
        return []


def extract_text_from_phones(phones):
    """
    从音素序列推导文本
    注: 仅用于演示，实际需要更复杂的音素→文字映射
    """
    # 简单的音素→汉字映射 (实际需要完整的拼音→汉字数据库)
    phone_to_pinyin = {
        'b': 'ba', 'p': 'pa', 'm': 'ma', 'f': 'fa',
        'd': 'da', 't': 'ta', 'n': 'na', 'l': 'la',
        'g': 'ga', 'k': 'ka', 'h': 'ha',
        'j': 'ji', 'q': 'qi', 'x': 'xi',
        'zh': 'zha', 'ch': 'cha', 'sh': 'sha', 'r': 'ra',
        'z': 'za', 'c': 'ca', 's': 'sa',
        'y': 'ya', 'w': 'wa',
        'a': 'a', 'o': 'o', 'e': 'e',
        'i': 'i', 'u': 'u', 'ü': 'v',
    }

    # 提取主要音素 (保留声调数字)
    main_phones = [p for p, _, _ in phones]

    # 组合成拼音
    pinyins = []
    i = 0
    while i < len(main_phones):
        p = main_phones[i]
        # 分离音素和音调
        phone_only = re.sub(r'\d', '', p)
        tone = re.search(r'\d', p)
        tone_suffix = tone.group() if tone else ''

        # 尝试双字组合
        if i + 1 < len(main_phones):
            next_p = main_phones[i + 1]
            next_phone_only = re.sub(r'\d', '', next_p)
            combo = phone_only + next_phone_only
            if combo in phone_to_pinyin:
                pinyin = phone_to_pinyin[combo] + tone_suffix
                pinyins.append(pinyin)
                i += 2
                continue

        # 单字
        if phone_only in phone_to_pinyin:
            pinyin = phone_to_pinyin[phone_only] + tone_suffix
            pinyins.append(pinyin)

        i += 1

    # 返回拼音序列 (保含声调数字)
    return ' '.join(pinyins)


def process_csmsc(
    csmsc_root,
    output_dir,
    target_sr=22050,
    train_ratio=0.8,
    valid_ratio=0.1,
    num_workers=1
):
    """
    处理CSMSC数据集到ESPnet格式
    """

    csmsc_root = Path(csmsc_root)
    output_dir = Path(output_dir)

    wave_dir = csmsc_root / 'Wave'
    label_dir = csmsc_root / 'PhoneLabeling'

    # 检查输入
    if not wave_dir.exists():
        print(f"✗ 错误: 找不到 {wave_dir}")
        return False

    if not label_dir.exists():
        print(f"✗ 错误: 找不到 {label_dir}")
        return False

    print("【CSMSC → ESPnet格式转换】")
    print(f"源数据: {csmsc_root}")
    print(f"输出目录: {output_dir}")
    print(f"目标采样率: {target_sr}Hz")
    print()

    # 收集所有样本
    print("【第1步: 收集样本】")
    samples = []

    wave_files = sorted(wave_dir.glob('*.wav'))
    print(f"找到 {len(wave_files)} 个音频文件")

    for wav_file in wave_files:
        utt_id = wav_file.stem  # e.g., "000001"
        label_file = label_dir / f"{utt_id}.interval"

        if not label_file.exists():
            print(f"⚠ 警告: 缺少标注文件 {label_file}")
            continue

        samples.append({
            'utt_id': utt_id,
            'wav_path': str(wav_file.absolute()),
            'label_path': str(label_file.absolute())
        })

    print(f"有效样本: {len(samples)}")
    print()

    # 打乱和划分
    print("【第2步: 划分数据集】")
    random.seed(42)
    random.shuffle(samples)

    test_ratio = 1.0 - train_ratio - valid_ratio
    n_train = int(len(samples) * train_ratio)
    n_valid = int(len(samples) * valid_ratio)

    train_samples = samples[:n_train]
    valid_samples = samples[n_train:n_train + n_valid]
    test_samples = samples[n_train + n_valid:]

    print(f"训练集: {len(train_samples)} ({train_ratio*100:.0f}%)")
    print(f"验证集: {len(valid_samples)} ({valid_ratio*100:.0f}%)")
    print(f"测试集: {len(test_samples)} ({test_ratio*100:.0f}%)")
    print()

    # 处理每个数据集
    for stage_name, stage_samples in [('train', train_samples),
                                       ('valid', valid_samples),
                                       ('test', test_samples)]:

        if len(stage_samples) == 0:
            continue

        print(f"【第3步: 处理{stage_name}集】")

        stage_dir = output_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        wav_scp = open(stage_dir / 'wav.scp', 'w', encoding='utf-8')
        text_file = open(stage_dir / 'text', 'w', encoding='utf-8')
        utt2spk = open(stage_dir / 'utt2spk', 'w', encoding='utf-8')

        processed_count = 0

        for idx, sample in enumerate(stage_samples):
            utt_id = sample['utt_id']
            wav_path = sample['wav_path']
            label_path = sample['label_path']

            try:
                # 加载和处理音频
                wav, sr = librosa.load(wav_path, sr=target_sr)

                # 解析标注 (仅用于验证，文本从TextGrid推导)
                phones = parse_textgrid(label_path)

                if not phones:
                    print(f"  ⚠ {utt_id}: 无音素标注，跳过")
                    continue

                # 推导文本
                text = extract_text_from_phones(phones)

                if not text:
                    print(f"  ⚠ {utt_id}: 无法推导文本，跳过")
                    continue

                # 写入元数据
                wav_scp.write(f"{utt_id} {wav_path}\n")
                text_file.write(f"{utt_id} {text}\n")
                utt2spk.write(f"{utt_id} baker_female\n")

                processed_count += 1

                if (idx + 1) % 100 == 0:
                    print(f"  处理进度: {idx + 1}/{len(stage_samples)}")

            except Exception as e:
                print(f"  ✗ 错误处理 {utt_id}: {e}")
                continue

        wav_scp.close()
        text_file.close()
        utt2spk.close()

        print(f"✓ {stage_name}集: 处理 {processed_count}/{len(stage_samples)} 个样本")
        print()

    # 生成spk2utt
    print("【第4步: 生成spk2utt】")
    for stage_name in ['train', 'valid', 'test']:
        stage_dir = output_dir / stage_name
        if (stage_dir / 'utt2spk').exists():
            os.system(f"utils/utt2spk_to_spk2utt.pl {stage_dir}/utt2spk > {stage_dir}/spk2utt")
            print(f"✓ {stage_name}/spk2utt 生成完成")

    print()
    print("【第5步: 数据验证】")

    for stage_name in ['train', 'valid', 'test']:
        stage_dir = output_dir / stage_name
        if not (stage_dir / 'wav.scp').exists():
            continue

        wav_count = sum(1 for _ in open(stage_dir / 'wav.scp', 'r', encoding='utf-8'))
        text_count = sum(1 for _ in open(stage_dir / 'text', 'r', encoding='utf-8'))
        utt2spk_count = sum(1 for _ in open(stage_dir / 'utt2spk', 'r', encoding='utf-8'))

        print(f"{stage_name}集:")
        print(f"  wav.scp: {wav_count} 行")
        print(f"  text: {text_count} 行")
        print(f"  utt2spk: {utt2spk_count} 行")

        if wav_count == text_count == utt2spk_count:
            print(f"  ✓ 验证通过")
        else:
            print(f"  ✗ 行数不一致!")

    print()
    print("✅ 转换完成!")
    print(f"输出目录: {output_dir}")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="转换CSMSC到ESPnet格式")
    parser.add_argument("--csmsc-root", required=True,
                        help="CSMSC数据集根目录")
    parser.add_argument("--output-dir", default="data",
                        help="输出目录")
    parser.add_argument("--sr", type=int, default=22050,
                        help="目标采样率 (Hz)")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="训练集比例")
    parser.add_argument("--valid-ratio", type=float, default=0.1,
                        help="验证集比例")

    args = parser.parse_args()

    success = process_csmsc(
        csmsc_root=args.csmsc_root,
        output_dir=args.output_dir,
        target_sr=args.sr,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio
    )

    sys.exit(0 if success else 1)
