#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成spk2utt文件
从utt2spk反向生成spk2utt
"""

import sys
from collections import defaultdict
from pathlib import Path

def generate_spk2utt(data_dir):
    """
    从utt2spk生成spk2utt

    输入: data_dir/utt2spk (格式: utterance_id speaker_id)
    输出: data_dir/spk2utt (格式: speaker_id utterance_id1 utterance_id2 ...)
    """

    data_dir = Path(data_dir)
    utt2spk_file = data_dir / 'utt2spk'
    spk2utt_file = data_dir / 'spk2utt'

    if not utt2spk_file.exists():
        print(f"✗ 错误: {utt2spk_file} 不存在")
        return False

    # 读取utt2spk，反向生成spk2utt
    spk_to_utts = defaultdict(list)

    with open(utt2spk_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                utt_id = parts[0]
                speaker_id = parts[1]
                spk_to_utts[speaker_id].append(utt_id)

    # 写入spk2utt
    with open(spk2utt_file, 'w', encoding='utf-8') as f:
        for speaker_id in sorted(spk_to_utts.keys()):
            utts = spk_to_utts[speaker_id]
            f.write(f"{speaker_id} " + " ".join(utts) + "\n")

    print(f"✓ 生成: {spk2utt_file}")
    print(f"  说话人数: {len(spk_to_utts)}")
    for speaker_id, utts in sorted(spk_to_utts.items()):
        print(f"  {speaker_id}: {len(utts)} 条utterance")

    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python3 generate_spk2utt.py <data_dir>")
        print("例子: python3 generate_spk2utt.py data/train")
        sys.exit(1)

    data_dir = sys.argv[1]

    success = generate_spk2utt(data_dir)
    sys.exit(0 if success else 1)
