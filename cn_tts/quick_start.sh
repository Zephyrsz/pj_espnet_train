#!/bin/bash

# 中文TTS完整训练快速脚本
# 一键执行数据预处理和训练
# 使用: bash quick_start.sh [--ngpu 1|2|4]

set -e

echo "╔════════════════════════════════════════════════════╗"
echo "║     中文TTS模型训练快速启动脚本 (ESPnet VITS)      ║"
echo "╚════════════════════════════════════════════════════╝"
echo ""

# 解析参数
ngpu=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --ngpu)
            ngpu=$2
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "配置:"
echo "  GPU数量: $ngpu"
echo "  训练脚本: run.sh"
echo "  配置文件: conf/tuning/train_vits.yaml"
echo ""

# 检查必需文件
echo "【检查必需文件】"
required_files=(
    "scripts/02_prepare_data.py"
    "conf/tuning/train_vits.yaml"
    "run.sh"
)

for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "✓ $file"
    else
        echo "✗ 错误: 缺少 $file"
        exit 1
    fi
done
echo ""

# 步骤1: 生成数据
echo "【步骤1: 生成ESPnet Kaldi格式数据】"
if [ -d data/train ]; then
    echo "⚠ data/train 已存在，跳过数据生成"
    echo "  (如需重新生成，请执行: rm -rf data && python3 scripts/02_prepare_data.py)"
else
    echo "生成Kaldi格式数据..."
    python3 scripts/02_prepare_data.py
    echo "✓ 数据生成完成"
fi
echo ""

# 步骤2: 验证数据
echo "【步骤2: 数据验证】"
for stage in train valid test; do
    if [ -d "data/$stage" ]; then
        echo "验证 $stage 集..."
        # 检查必需文件
        for file in wav.scp text utt2spk spk2utt; do
            if [ -f "data/$stage/$file" ]; then
                lines=$(wc -l < "data/$stage/$file")
                echo "  ✓ $file ($lines 行)"
            else
                echo "  ✗ 缺少 $file"
                exit 1
            fi
        done
    fi
done
echo ""

# 步骤3: 调整训练参数
echo "【步骤3: 根据GPU数量调整参数】"
case $ngpu in
    1)
        echo "单GPU模式 (保持默认配置)"
        # 保持默认
        ;;
    2)
        echo "双GPU模式 (调整参数以获得~2x加速)"
        # 需要修改配置文件
        sed -i '' 's/batch_bins: 5000000/batch_bins: 8000000/' conf/tuning/train_vits.yaml
        sed -i '' 's/num_workers: 4/num_workers: 8/' conf/tuning/train_vits.yaml
        sed -i '' 's/lr: 2.0e-4/lr: 2.5e-4/' conf/tuning/train_vits.yaml
        echo "✓ 参数已调整"
        ;;
    4)
        echo "四GPU模式 (调整参数以获得~3.5-4x加速)"
        sed -i '' 's/batch_bins: 5000000/batch_bins: 16000000/' conf/tuning/train_vits.yaml
        sed -i '' 's/num_workers: 4/num_workers: 16/' conf/tuning/train_vits.yaml
        sed -i '' 's/lr: 2.0e-4/lr: 3.6e-4/' conf/tuning/train_vits.yaml
        echo "✓ 参数已调整"
        ;;
    *)
        echo "⚠ 不支持的GPU数量: $ngpu (支持: 1, 2, 4)"
        exit 1
        ;;
esac
echo ""

# 步骤4: 启动训练
echo "【步骤4: 启动VITS模型训练】"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "✓ 所有准备完成，启动训练..."
echo ""
echo "提示:"
echo "  • 实时查看训练日志: tail -f exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/train.log"
echo "  • 查看TensorBoard: tensorboard --logdir exp/"
echo "  • 监控GPU: watch nvidia-smi"
echo ""

bash run.sh \
    --stage 1 \
    --stop_stage 12 \
    --ngpu $ngpu

echo ""
echo "✓ 训练完成!"
echo ""
echo "模型位置: exp/tts_train_vits_raw_phn_pypinyin_g2p_phone/model.pth"
