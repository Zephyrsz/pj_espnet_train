#!/bin/bash

# 脚本1: 音频采样率转换和格式检查
# 用途: 确保所有音频采样率为22.05kHz (ESPnet VITS要求)

set -e

echo "【音频采样率检查和转换脚本】"
echo "=================================================="
echo ""

# 配置
data_root="/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn"
wav_dir="${data_root}/wav"
output_dir="$(pwd)/audio_prepared"
target_sr=22050

# 创建输出目录
mkdir -p "$output_dir"

echo "输入目录: $wav_dir"
echo "输出目录: $output_dir"
echo "目标采样率: ${target_sr}Hz"
echo ""

# 统计信息
total=$(ls "$wav_dir"/*.wav 2>/dev/null | wc -l)
echo "发现 $total 个音频文件"
echo ""

# 检查采样率
echo "【检查音频采样率】"
sample_rates=$(ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate -of default=noprint_wrappers=1:nokey=1:noinvert_match=0 "$wav_dir"/000001.wav)
echo "第一个音频采样率: ${sample_rates}Hz"
echo ""

# 如果采样率已经是22050Hz，直接复制；否则转换
if [ "$sample_rates" -eq "$target_sr" ]; then
    echo "✓ 采样率已是${target_sr}Hz，直接复制文件..."
    cp "$wav_dir"/*.wav "$output_dir/"
else
    echo "✗ 采样率不是${target_sr}Hz，开始转换..."
    count=0
    for wav_file in "$wav_dir"/*.wav; do
        basename=$(basename "$wav_file")
        echo -n "转换 ($((++count))/$total): $basename ... "
        sox "$wav_file" -r "$target_sr" "$output_dir/$basename" 2>/dev/null
        echo "✓"
    done
fi

echo ""
echo "【转换完成】"
echo "✓ 所有音频已处理到: $output_dir"
echo "✓ 采样率: ${target_sr}Hz"
echo "✓ 数量: $(ls "$output_dir"/*.wav | wc -l)"
echo ""

# 验证采样率
echo "【验证转换结果】"
verify_sr=$(ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate -of default=noprint_wrappers=1:nokey=1:noinvert_match=0 "$output_dir"/000001.wav)
echo "验证第一个音频: ${verify_sr}Hz"

if [ "$verify_sr" -eq "$target_sr" ]; then
    echo "✓ 验证通过!"
else
    echo "✗ 验证失败，采样率不正确"
    exit 1
fi

echo ""
echo "完成! 音频已保存到 $output_dir"
