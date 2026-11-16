#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Python版本的数据预处理脚本
转换通用语料库为ESPnet Kaldi格式
"""

import os
import sys
import random
from pathlib import Path

def prepare_data(
    transcript_file,
    wav_dir,
    output_base,
    speaker_id="cn_audio",
    train_ratio=0.8,
    valid_ratio=0.1,
    seed=42
):
    """
    生成ESPnet Kaldi格式的数据文件

    参数:
        transcript_file: 转录文件路径
        wav_dir: 音频文件目录
        output_base: 输出目录
        speaker_id: 说话人ID
        train_ratio: 训练集比例 (0-1)
        valid_ratio: 验证集比例 (0-1)
        seed: 随机种子
    """

    print("=" * 60)
    print("ESPnet Kaldi格式数据生成脚本 (Python版)")
    print("=" * 60)
    print()

    # 设置随机种子
    random.seed(seed)

    # 检查输入文件
    if not os.path.exists(transcript_file):
        print(f"✗ 错误: 找不到 {transcript_file}")
        return False

    if not os.path.exists(wav_dir):
        print(f"✗ 错误: 找不到 {wav_dir}")
        return False

    print("输入配置:")
    print(f"  transcript: {transcript_file}")
    print(f"  wav目录: {wav_dir}")
    print(f"  输出目录: {output_base}")
    print(f"  说话人ID: {speaker_id}")
    print()

    # 读取转录文件
    print("【解析转录文件】")
    samples = []

    with open(transcript_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)

    with open(transcript_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' not in line:
                continue

            audio_id, text = line.split(':', 1)
            audio_id = audio_id.strip()
            text = text.strip()

            # 检查wav文件是否存在
            wav_file = os.path.join(wav_dir, f"{audio_id}.wav")
            if os.path.exists(wav_file):
                abs_path = os.path.abspath(wav_file)
                samples.append({
                    'audio_id': audio_id,
                    'wav_path': abs_path,
                    'text': text
                })
            else:
                print(f"⚠ 警告: 找不到 {wav_file}，跳过")

    valid_samples = len(samples)
    print(f"✓ 有效样本: {valid_samples} / {total_lines}")
    print()

    if valid_samples == 0:
        print("✗ 错误: 没有有效的样本!")
        return False

    # 数据集划分
    print("【数据集划分】")
    test_ratio = 1.0 - train_ratio - valid_ratio

    train_count = int(valid_samples * train_ratio)
    valid_count = int(valid_samples * valid_ratio)
    test_count = valid_samples - train_count - valid_count

    print(f"训练集: {train_count} ({train_ratio*100:.0f}%)")
    print(f"验证集: {valid_count} ({valid_ratio*100:.0f}%)")
    print(f"测试集: {test_count} ({test_ratio*100:.0f}%)")
    print()

    # 打乱并划分
    print("【生成数据集分割】")
    random.shuffle(samples)

    train_samples = samples[:train_count]
    valid_samples_list = samples[train_count:train_count+valid_count]
    test_samples = samples[train_count+valid_count:]

    # 创建输出目录
    os.makedirs(output_base, exist_ok=True)

    # 生成Kaldi格式文件的函数
    def generate_kaldi_files(sample_list, output_dir, stage_name):
        os.makedirs(output_dir, exist_ok=True)

        wav_scp_file = os.path.join(output_dir, 'wav.scp')
        text_file = os.path.join(output_dir, 'text')
        utt2spk_file = os.path.join(output_dir, 'utt2spk')

        with open(wav_scp_file, 'w', encoding='utf-8') as wav_scp, \
             open(text_file, 'w', encoding='utf-8') as text_f, \
             open(utt2spk_file, 'w', encoding='utf-8') as utt2spk:

            for idx, sample in enumerate(sample_list):
                utt_id = f"{idx:06d}"

                wav_scp.write(f"{utt_id} {sample['wav_path']}\n")
                text_f.write(f"{utt_id} {sample['text']}\n")
                utt2spk.write(f"{utt_id} {speaker_id}\n")

        # 生成spk2utt (从utt2spk自动生成)
        spk2utt_file = os.path.join(output_dir, 'spk2utt')
        with open(spk2utt_file, 'w', encoding='utf-8') as spk2utt:
            # 读取utt2spk获取所有utterance
            utts = []
            with open(utt2spk_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        utts.append(parts[0])

            # 写入spk2utt
            spk2utt.write(f"{speaker_id} " + " ".join(utts) + "\n")

        print(f"✓ {stage_name} 集: {len(sample_list)} 个样本")

        return len(sample_list)

    # 生成三个数据集
    print("【生成训练集】")
    generate_kaldi_files(train_samples, os.path.join(output_base, 'train'), 'train')

    print("【生成验证集】")
    generate_kaldi_files(valid_samples_list, os.path.join(output_base, 'valid'), 'valid')

    print("【生成测试集】")
    generate_kaldi_files(test_samples, os.path.join(output_base, 'test'), 'test')

    # 验证
    print()
    print("【验证数据完整性】")

    for stage in ['train', 'valid', 'test']:
        print()
        print(f"验证 {stage} 集:")

        stage_dir = os.path.join(output_base, stage)

        wav_count = sum(1 for _ in open(os.path.join(stage_dir, 'wav.scp'), 'r', encoding='utf-8'))
        text_count = sum(1 for _ in open(os.path.join(stage_dir, 'text'), 'r', encoding='utf-8'))
        utt2spk_count = sum(1 for _ in open(os.path.join(stage_dir, 'utt2spk'), 'r', encoding='utf-8'))

        print(f"  wav.scp: {wav_count} 行")
        print(f"  text: {text_count} 行")
        print(f"  utt2spk: {utt2spk_count} 行")

        if wav_count == text_count == utt2spk_count:
            print(f"  ✓ 行数一致")
        else:
            print(f"  ✗ 错误: 行数不一致!")
            return False

        # 检查所有wav都存在
        missing = 0
        with open(os.path.join(stage_dir, 'wav.scp'), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    wav_path = parts[1]
                    if not os.path.exists(wav_path):
                        missing += 1

        if missing == 0:
            print(f"  ✓ 所有wav文件都存在")
        else:
            print(f"  ⚠ 警告: {missing} 个wav文件缺失")

    # 样本预览
    print()
    print("【生成样本预览】")
    print()
    print("训练集样本 (前3条):")

    with open(os.path.join(output_base, 'train', 'text'), 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            parts = line.strip().split(None, 1)
            if len(parts) >= 2:
                print(f"  {parts[1]}")

    # 统计信息
    print()
    print("【统计信息】")
    print(f"总样本数: {valid_samples}")
    print(f"训练集: {train_count}")
    print(f"验证集: {valid_count}")
    print(f"测试集: {test_count}")
    print()

    print("✓ 完成! 数据已生成到", output_base)
    print()
    print("下一步:")
    print("  1. 验证数据: utils/validate_data_dir.sh data/train")
    print("  2. 修改配置: conf/tuning/train_vits.yaml")
    print("  3. 开始训练: bash run.sh --stage 1 --stop_stage 12 ...")

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="生成ESPnet Kaldi格式数据")
    parser.add_argument("--transcript", default="/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/transcript_utf8.txt",
                        help="转录文件路径")
    parser.add_argument("--wav-dir", default="/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/wav",
                        help="音频文件目录")
    parser.add_argument("--output", default="data",
                        help="输出目录")
    parser.add_argument("--speaker-id", default="cn_audio",
                        help="说话人ID")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="训练集比例 (0-1)")
    parser.add_argument("--valid-ratio", type=float, default=0.1,
                        help="验证集比例 (0-1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")

    args = parser.parse_args()

    success = prepare_data(
        transcript_file=args.transcript,
        wav_dir=args.wav_dir,
        output_base=args.output,
        speaker_id=args.speaker_id,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed
    )

    sys.exit(0 if success else 1)
