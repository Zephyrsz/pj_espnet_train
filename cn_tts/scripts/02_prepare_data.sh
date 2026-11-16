#!/bin/bash

# 脚本2: 生成ESPnet Kaldi格式的数据文件
# 用途: 转换通用语料库为ESPnet需要的格式
# 输入: wav文件和transcript_utf8.txt
# 输出: data/train/valid/test 中的 wav.scp, text, utt2spk, spk2utt

set -e

echo "【生成ESPnet Kaldi格式数据脚本】"
echo "=================================================="
echo ""

# 配置
data_root="/Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn"
transcript_file="${data_root}/transcript_utf8.txt"
wav_dir="${data_root}/wav"
output_base="$(pwd)/data"
speaker_id="cn_audio"  # 说话人ID

# 检查输入文件
if [ ! -f "$transcript_file" ]; then
    echo "✗ 错误: 找不到 $transcript_file"
    exit 1
fi

if [ ! -d "$wav_dir" ]; then
    echo "✗ 错误: 找不到 $wav_dir"
    exit 1
fi

echo "输入配置:"
echo "  transcript: $transcript_file"
echo "  wav目录: $wav_dir"
echo "  输出目录: $output_base"
echo "  说话人ID: $speaker_id"
echo ""

# 统计信息
total_lines=$(wc -l < "$transcript_file")
echo "✓ 发现 $total_lines 条转录"
echo "✓ 发现 $(ls "$wav_dir"/*.wav | wc -l) 个wav文件"
echo ""

# 创建临时文件存储所有数据
echo "【解析转录文件】"
temp_list=$(mktemp)
cat "$transcript_file" | while IFS=: read -r audio_id text; do
    # 去除可能的空格和特殊字符
    audio_id=$(echo "$audio_id" | xargs)
    text=$(echo "$text" | xargs)

    # 检查对应的wav文件是否存在
    wav_file="$wav_dir/${audio_id}.wav"
    if [ -f "$wav_file" ]; then
        abs_path=$(cd "$wav_dir" && pwd)/${audio_id}.wav
        echo "$audio_id|$abs_path|$text" >> "$temp_list"
    else
        echo "⚠ 警告: 找不到 $wav_file，跳过"
    fi
done

# 统计有效的样本
valid_samples=$(wc -l < "$temp_list" 2>/dev/null || echo 0)
echo "✓ 有效样本: $valid_samples / $total_lines"
echo ""

# 数据集划分比例
train_ratio=0.8    # 80%用于训练
valid_ratio=0.1    # 10%用于验证
# test_ratio=0.1   # 10%用于测试

train_count=$((valid_samples * train_ratio / 100))
valid_count=$((valid_samples * valid_ratio / 100))
test_count=$((valid_samples - train_count - valid_count))

echo "【数据集划分】"
echo "训练集: $train_count ($train_ratio%)"
echo "验证集: $valid_count ($valid_ratio%)"
echo "测试集: $test_count"
echo ""

# 打乱顺序并划分
echo "【生成数据集分割】"
shuffled=$(mktemp)
sort -R "$temp_list" > "$shuffled"

train_file=$(mktemp)
valid_file=$(mktemp)
test_file=$(mktemp)

head -n $train_count "$shuffled" > "$train_file"
head -n $((train_count + valid_count)) "$shuffled" | tail -n $valid_count > "$valid_file"
tail -n $test_count "$shuffled" > "$test_file"

# 生成Kaldi格式文件函数
generate_kaldi_files() {
    local data_file=$1
    local output_dir=$2
    local stage=$3

    mkdir -p "$output_dir"

    > "$output_dir/wav.scp"
    > "$output_dir/text"
    > "$output_dir/utt2spk"

    local utt_id=0
    while IFS='|' read -r audio_id wav_path text; do
        utt_str=$(printf "%06d" $utt_id)

        echo "$utt_str $wav_path" >> "$output_dir/wav.scp"
        echo "$utt_str $text" >> "$output_dir/text"
        echo "$utt_str $speaker_id" >> "$output_dir/utt2spk"

        utt_id=$((utt_id + 1))
    done < "$data_file"

    # 生成spk2utt (自动)
    sort "$output_dir/utt2spk" | uniq | awk '{print $2}' > /tmp/speakers.txt
    for speaker in $(cat /tmp/speakers.txt); do
        utts=$(grep "^[^ ]* $speaker$" "$output_dir/utt2spk" | cut -d' ' -f1 | tr '\n' ' ')
        echo "$speaker $utts" >> "$output_dir/spk2utt"
    done

    echo "✓ $stage 集: $(wc -l < "$output_dir/wav.scp") 个样本"
}

# 生成三个数据集
echo "【生成训练集】"
generate_kaldi_files "$train_file" "$output_base/train" "train"

echo "【生成验证集】"
generate_kaldi_files "$valid_file" "$output_base/valid" "valid"

echo "【生成测试集】"
generate_kaldi_files "$test_file" "$output_base/test" "test"

echo ""
echo "【验证数据完整性】"

for stage in train valid test; do
    echo ""
    echo "验证 $stage 集:"

    wav_count=$(wc -l < "$output_base/$stage/wav.scp")
    text_count=$(wc -l < "$output_base/$stage/text")
    utt2spk_count=$(wc -l < "$output_base/$stage/utt2spk")

    echo "  wav.scp: $wav_count 行"
    echo "  text: $text_count 行"
    echo "  utt2spk: $utt2spk_count 行"

    if [ "$wav_count" -eq "$text_count" ] && [ "$text_count" -eq "$utt2spk_count" ]; then
        echo "  ✓ 行数一致"
    else
        echo "  ✗ 错误: 行数不一致!"
        exit 1
    fi

    # 检查是否所有wav都存在
    missing=0
    while read line; do
        wav_path=$(echo "$line" | cut -d' ' -f2-)
        if [ ! -f "$wav_path" ]; then
            missing=$((missing + 1))
        fi
    done < "$output_base/$stage/wav.scp"

    if [ $missing -eq 0 ]; then
        echo "  ✓ 所有wav文件都存在"
    else
        echo "  ✗ 警告: $missing 个wav文件缺失"
    fi
done

echo ""
echo "【生成样本预览】"
echo ""
echo "训练集样本 (前3条):"
for i in 1 2 3; do
    echo "  $(sed -n "${i}p" "$output_base/train/text")"
done

echo ""
echo "【统计信息】"
echo "总样本数: $valid_samples"
echo "训练集: $train_count"
echo "验证集: $valid_count"
echo "测试集: $test_count"
echo ""

# 清理临时文件
rm -f "$temp_list" "$shuffled" "$train_file" "$valid_file" "$test_file" /tmp/speakers.txt

echo "✓ 完成! 数据已生成到 $output_base"
echo ""
echo "下一步:"
echo "  1. 验证数据: utils/validate_data_dir.sh data/train"
echo "  2. 修改配置: conf/tuning/train_vits.yaml"
echo "  3. 开始训练: bash run.sh --stage 1 --stop_stage 12 ..."
