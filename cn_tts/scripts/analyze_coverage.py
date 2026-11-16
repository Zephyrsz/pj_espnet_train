#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音素覆盖度分析工具
分析 ESPnet text 文件中的拼音音节覆盖情况，检查中文TTS训练集质量

text 文件格式: 每行 "utt_id 音节1 音节2 ..."
音节格式: 完整拼音（可能含声调数字），如 ha pa4 qi2 zha u4

使用:
  python3 scripts/analyze_coverage.py data/train/text
  python3 scripts/analyze_coverage.py data/train/text --min-count 50
"""

import sys
import re
import argparse
from collections import Counter
from pathlib import Path


# 声母集合（按长度降序排列，确保优先匹配双字母）
INITIALS_ORDERED = [
    'zh', 'ch', 'sh',
    'b', 'p', 'm', 'f',
    'd', 't', 'n', 'l',
    'g', 'k', 'h',
    'j', 'q', 'x',
    'r', 'z', 'c', 's',
]
INITIALS_SET = set(INITIALS_ORDERED)

# 韵母集合
FINALS_SET = {
    'a', 'o', 'e', 'i', 'u', 'v',
    'ai', 'ei', 'ui', 'ao', 'ou', 'iu',
    'ie', 've', 'er',
    'an', 'en', 'in', 'un', 'vn',
    'ang', 'eng', 'ing', 'ong',
    'ia', 'iao', 'ian', 'iang', 'iong',
    'ua', 'uo', 'uai', 'uan', 'uang', 'ueng',
}


def split_syllable(token: str):
    """
    将拼音音节拆分为 (声母, 韵母, 声调)
    例:
      'ha'  → ('h', 'a', '')
      'ha4' → ('h', 'a', '4')
      'zha' → ('zh', 'a', '')
      'u4'  → ('', 'u', '4')
      'qi2' → ('q', 'i', '2')

    Returns:
        (initial: str, final: str, tone: str)
        无法解析时返回 ('', token_no_tone, tone)
    """
    # 1. 提取声调
    m = re.search(r'\d', token)
    tone = m.group() if m else ''
    no_tone = re.sub(r'\d', '', token)

    # 2. 提取声母（优先双字母）
    initial = ''
    for ini in INITIALS_ORDERED:
        if no_tone.startswith(ini):
            initial = ini
            break

    # 3. 剩余部分为韵母
    final = no_tone[len(initial):]

    return initial, final, tone


def analyze_phoneme_coverage(text_file: str, min_count: int = 50):
    """
    分析 Kaldi text 文件的拼音/音素覆盖度

    Args:
        text_file: ESPnet data/*/text 文件路径
        min_count: 低频阈值，出现次数低于此值视为低频
    """
    path = Path(text_file)
    if not path.exists():
        print(f'错误: 文件不存在 {text_file}', file=sys.stderr)
        sys.exit(1)

    all_tokens = []
    total_utts = 0

    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                total_utts += 1
                all_tokens.extend(parts[1].split())

    if not all_tokens:
        print('错误: 文件为空或格式不正确', file=sys.stderr)
        sys.exit(1)

    # 分类统计
    token_counts = Counter(all_tokens)
    initial_counts: Counter = Counter()
    final_counts: Counter = Counter()
    tone_counts: Counter = Counter()

    for token, cnt in token_counts.items():
        ini, fin, tone = split_syllable(token)
        if ini:
            initial_counts[ini] += cnt
        if fin:
            final_counts[fin] += cnt
        if tone:
            tone_counts[tone] += cnt

    sep = '─' * 52

    print(sep)
    print('  音素覆盖度分析报告')
    print(sep)
    print(f'  文件     : {text_file}')
    print(f'  总条数   : {total_utts:,}')
    print(f'  总音节数 : {len(all_tokens):,}')
    print(f'  唯一音节 : {len(token_counts)}')
    print()

    # ── 声母 ─────────────────────────────────────────────────
    print('【声母覆盖】')
    missing_ini = INITIALS_SET - set(initial_counts.keys())
    covered_ini = len(INITIALS_SET) - len(missing_ini)
    print(f'  已覆盖: {covered_ini}/{len(INITIALS_SET)}  '
          f'缺失: {sorted(missing_ini) if missing_ini else "无 ✓"}')

    low_ini = {k: v for k, v in initial_counts.items() if v < min_count}
    if low_ini:
        print(f'  低频 (<{min_count}次): ' +
              ', '.join(f'{k}={v}' for k, v in sorted(low_ini.items())))

    for ini in INITIALS_ORDERED:
        cnt = initial_counts.get(ini, 0)
        flag = '⚠' if cnt < min_count else ' '
        bar = '█' * min(cnt // 1000, 25)
        print(f'  {flag} {ini:3s}  {cnt:6,}  {bar}')
    print()

    # ── 韵母 ─────────────────────────────────────────────────
    print('【韵母覆盖】')
    missing_fin = FINALS_SET - set(final_counts.keys())
    covered_fin = len(FINALS_SET) - len(missing_fin)
    print(f'  已覆盖: {covered_fin}/{len(FINALS_SET)}  '
          f'缺失: {sorted(missing_fin) if missing_fin else "无 ✓"}')

    low_fin = {k: v for k, v in final_counts.items() if v < min_count}
    if low_fin:
        print(f'  低频 (<{min_count}次): ' +
              ', '.join(f'{k}={v}' for k, v in sorted(low_fin.items())))

    for fin, cnt in final_counts.most_common(25):
        flag = '⚠' if cnt < min_count else ' '
        bar = '█' * min(cnt // 1000, 25)
        print(f'  {flag} {fin:6s}  {cnt:6,}  {bar}')
    if len(final_counts) > 25:
        print(f'  ... (共 {len(final_counts)} 种韵母)')
    print()

    # ── 声调 ─────────────────────────────────────────────────
    print('【声调分布】')
    total_toned = sum(tone_counts.values())
    names = {'1': '阴平', '2': '阳平', '3': '上声', '4': '去声', '5': '轻声'}
    for tone in '12345':
        cnt = tone_counts.get(tone, 0)
        pct = cnt / total_toned * 100 if total_toned else 0
        bar = '█' * int(pct / 2)
        print(f'  第{tone}声 ({names[tone]}): {cnt:6,}  {pct:5.1f}%  {bar}')

    missing_tones = [t for t in '12345' if tone_counts.get(t, 0) == 0]
    if missing_tones:
        print(f'  ⚠ 缺失声调: {missing_tones}')
    elif total_toned == 0:
        print('  ⚠ 未检测到声调数字——请确认text文件保留了音调')
    print()

    # ── 低频音节 ──────────────────────────────────────────────
    low_tokens = [(t, c) for t, c in token_counts.items() if c < min_count]
    print(f'【低频音节 (出现 < {min_count} 次, 共 {len(low_tokens)} 个)】')
    for t, c in sorted(low_tokens, key=lambda x: x[1])[:20]:
        print(f'  {t}: {c}')
    if len(low_tokens) > 20:
        print(f'  ... 还有 {len(low_tokens) - 20} 个')
    if not low_tokens:
        print('  无 ✓')
    print()

    # ── 综合评分 ──────────────────────────────────────────────
    ini_cov = covered_ini / len(INITIALS_SET)
    fin_cov = covered_fin / len(FINALS_SET)
    tone_cov = len([t for t in '12345' if tone_counts.get(t, 0) > 0]) / 5
    overall = ini_cov * 0.35 + fin_cov * 0.35 + tone_cov * 0.3

    print('【综合评分】')
    print(f'  声母覆盖率: {ini_cov*100:.1f}%  ({covered_ini}/{len(INITIALS_SET)})')
    print(f'  韵母覆盖率: {fin_cov*100:.1f}%  ({covered_fin}/{len(FINALS_SET)})')
    print(f'  声调覆盖率: {tone_cov*100:.1f}%')
    print(f'  综合音素覆盖: {overall*100:.1f}%')

    grade = 'A' if overall >= 0.9 else ('B' if overall >= 0.75 else ('C' if overall >= 0.6 else 'D'))
    print(f'  评级: {grade}')
    print(sep)


def main():
    parser = argparse.ArgumentParser(
        description='分析ESPnet text文件的拼音音节/音素覆盖度')
    parser.add_argument('text_file', help='ESPnet data/*/text 文件路径')
    parser.add_argument('--min-count', type=int, default=50,
                        help='低频阈值，默认50')
    args = parser.parse_args()
    analyze_phoneme_coverage(args.text_file, args.min_count)


if __name__ == '__main__':
    main()
