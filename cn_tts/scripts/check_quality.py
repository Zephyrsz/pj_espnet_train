#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音频质量检查工具
检查 ESPnet wav.scp 中所有音频的信噪比、时长、采样率等指标

使用:
  python3 scripts/check_quality.py data/train/wav.scp
  python3 scripts/check_quality.py data/train/wav.scp --max-files 200
  python3 scripts/check_quality.py data/train/wav.scp --snr-threshold 20
"""

import sys
import argparse
from collections import Counter
from pathlib import Path

try:
    import numpy as np
    import librosa
except ImportError:
    print('错误: 需要安装 librosa 和 numpy')
    print('  pip install librosa numpy')
    sys.exit(1)


def calc_snr(wav: 'np.ndarray') -> float:
    """
    估算信噪比 (dB)
    以最低10%能量帧作为噪声底，其余为信号
    """
    energy = librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0]
    if len(energy) < 2:
        return float('nan')
    threshold = float(np.percentile(energy, 10))
    noise_mask = energy <= threshold
    signal_mask = ~noise_mask

    noise_pwr = float(np.mean(energy[noise_mask] ** 2)) if noise_mask.any() else 1e-10
    signal_pwr = float(np.mean(energy[signal_mask] ** 2)) if signal_mask.any() else 1e-10

    if noise_pwr <= 0:
        return float('nan')
    return 10.0 * float(np.log10(signal_pwr / noise_pwr))


def grade_snr(snr: float) -> str:
    if snr >= 40:
        return '优秀'
    if snr >= 30:
        return '良好'
    if snr >= 20:
        return '可接受'
    return '较差'


def check_audio_quality(wav_scp: str,
                        max_files: int = 0,
                        snr_threshold: float = 20.0):
    """
    遍历 wav.scp，统计音频质量

    Args:
        wav_scp:       ESPnet data/*/wav.scp 路径
        max_files:     最多检查多少条，0 = 全部
        snr_threshold: SNR低于此值视为质量较差 (dB)
    """
    path = Path(wav_scp)
    if not path.exists():
        print(f'错误: 文件不存在 {wav_scp}', file=sys.stderr)
        sys.exit(1)

    entries = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                entries.append((parts[0], parts[1]))

    if max_files > 0:
        entries = entries[:max_files]

    total = len(entries)
    print(f'检查 {total} 条音频 (共 {sum(1 for _ in open(wav_scp))} 条)')
    print()

    durations = []
    sample_rates = []
    snr_values = []
    errors = []

    for idx, (utt_id, wav_path) in enumerate(entries, 1):
        try:
            wav, sr = librosa.load(wav_path, sr=None, mono=True)
            dur = len(wav) / sr
            snr = calc_snr(wav)

            durations.append(dur)
            sample_rates.append(sr)
            if not np.isnan(snr):
                snr_values.append(snr)

            if (idx % 100) == 0 or idx == total:
                print(f'  [{idx}/{total}] 处理中...')
        except Exception as e:
            errors.append((utt_id, str(e)))

    sep = '─' * 50
    print()
    print(sep)
    print('  音频质量统计报告')
    print(sep)

    # 时长
    if durations:
        dur_arr = np.array(durations)
        print('【时长分布】')
        print(f'  最短: {dur_arr.min():.2f}s')
        print(f'  最长: {dur_arr.max():.2f}s')
        print(f'  平均: {dur_arr.mean():.2f}s')
        print(f'  中位数: {float(np.median(dur_arr)):.2f}s')
        print(f'  总时长: {dur_arr.sum()/3600:.2f}h')
        buckets = [
            ('<1s',  (dur_arr < 1).sum()),
            ('1-2s', ((dur_arr >= 1) & (dur_arr < 2)).sum()),
            ('2-6s', ((dur_arr >= 2) & (dur_arr < 6)).sum()),
            ('6-10s', ((dur_arr >= 6) & (dur_arr < 10)).sum()),
            ('10-15s', ((dur_arr >= 10) & (dur_arr < 15)).sum()),
            ('>15s', (dur_arr >= 15).sum()),
        ]
        for label, cnt in buckets:
            pct = cnt / len(durations) * 100
            bar = '█' * int(pct / 3)
            print(f'  {label:8s}: {cnt:5,}  {pct:5.1f}%  {bar}')
        print()

    # 采样率
    if sample_rates:
        sr_counter = Counter(sample_rates)
        print('【采样率分布】')
        for sr, cnt in sorted(sr_counter.items()):
            pct = cnt / len(sample_rates) * 100
            print(f'  {sr}Hz: {cnt} ({pct:.1f}%)')
        print()

    # SNR
    if snr_values:
        snr_arr = np.array(snr_values)
        print('【信噪比 (SNR)】')
        print(f'  最低: {snr_arr.min():.1f}dB')
        print(f'  最高: {snr_arr.max():.1f}dB')
        print(f'  平均: {snr_arr.mean():.1f}dB')
        excellent = int((snr_arr >= 40).sum())
        good      = int(((snr_arr >= 30) & (snr_arr < 40)).sum())
        ok        = int(((snr_arr >= 20) & (snr_arr < 30)).sum())
        poor      = int((snr_arr < 20).sum())
        n = len(snr_values)
        print(f'  优秀 (≥40dB):     {excellent:5,}  {excellent/n*100:5.1f}%')
        print(f'  良好 (30-40dB):   {good:5,}  {good/n*100:5.1f}%')
        print(f'  可接受 (20-30dB): {ok:5,}  {ok/n*100:5.1f}%')
        print(f'  较差 (<20dB):     {poor:5,}  {poor/n*100:5.1f}%')
        if poor > 0:
            print(f'\n  ⚠ {poor} 条音频 SNR < {snr_threshold}dB，建议重录或去噪')
        print()

    # 错误
    if errors:
        print(f'【加载失败 ({len(errors)} 条)】')
        for uid, err in errors[:10]:
            print(f'  {uid}: {err}')
        if len(errors) > 10:
            print(f'  ... 还有 {len(errors) - 10} 条')
        print()

    # 综合评估
    print('【综合评估】')
    score = 0.0
    if snr_values:
        avg_snr = float(np.mean(snr_values))
        snr_score = min(avg_snr / 40.0, 1.0)
        score += snr_score * 0.4
        print(f'  平均SNR {avg_snr:.1f}dB → 音质得分 {snr_score*100:.0f}/100')
    if durations:
        ideal = sum(1 for d in durations if 2 <= d <= 10) / len(durations)
        score += ideal * 0.4
        print(f'  理想时长(2-10s)占比 {ideal*100:.1f}% → 时长得分 {ideal*100:.0f}/100')
    if errors:
        err_rate = len(errors) / total
        err_score = max(1 - err_rate * 10, 0)
        score += err_score * 0.2
    else:
        score += 0.2

    grade = 'A' if score >= 0.9 else ('B' if score >= 0.75 else ('C' if score >= 0.6 else 'D'))
    print(f'  综合得分: {score*100:.1f}/100  评级: {grade}')
    print(sep)


def main():
    parser = argparse.ArgumentParser(description='检查ESPnet音频质量')
    parser.add_argument('wav_scp', help='ESPnet data/*/wav.scp 路径')
    parser.add_argument('--max-files', type=int, default=0,
                        help='最多检查条数，0=全部')
    parser.add_argument('--snr-threshold', type=float, default=20.0,
                        help='SNR警告阈值(dB)，默认20')
    args = parser.parse_args()
    check_audio_quality(args.wav_scp, args.max_files, args.snr_threshold)


if __name__ == '__main__':
    main()
