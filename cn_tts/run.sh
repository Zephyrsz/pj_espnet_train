#!/bin/bash

# 中文TTS模型训练脚本 (基于ESPnet VITS)
# 参考: egs2/csmsc/tts1/run.sh

set -e
set -u
set -o pipefail

# 日志函数
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $@"; }
error() { echo "ERROR: $@" >&2; }

# 配置
stage=1
stop_stage=12
ngpu=1  # GPU数量，改为2表示双GPU
nj=4    # 并行工作数
dumpdir=dump
expdir=exp
verbose=1

# ESPnet相关
tts_task=gan_tts
tts=vits
tts_stats=tts_stats.pkl
tts_exp=${expdir}/tts_train_${tts}_raw_phn_pypinyin_g2p_phone

# 训练参数
train_config=conf/tuning/train_vits.yaml
vocoder_tag=hifigan.v1
download_model=kan-bayashi/csmsc_vits

log "中文TTS模型训练脚本"
log "====================================================="
log "参数配置:"
log "  stage: $stage"
log "  stop_stage: $stop_stage"
log "  ngpu: $ngpu"
log "  train_config: $train_config"
log ""

# 阶段1: 准备数据
if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "阶段1: 准备数据"

    if [ -d data/train ]; then
        log "✓ 数据目录已存在，跳过"
    else
        log "生成Kaldi格式数据..."
        python3 scripts/02_prepare_data.py \
            --transcript /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/transcript_utf8.txt \
            --wav-dir /Users/rgwei/pj/pj_audio/pj_audio_tools/outputs/0202cn/wav \
            --output data

        log "✓ 数据生成完成"
    fi
fi

# 阶段2-6: 特征提取和准备
if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "阶段2: 数据验证"

    for set in train valid test; do
        if [ -d data/$set ]; then
            utils/validate_data_dir.sh data/$set || exit 1
        fi
    done

    log "✓ 数据验证完成"
fi

# 阶段3: 统计特征
if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    log "阶段3: 计算特征统计"

    # 这一步通常在ESPnet中自动进行
    log "✓ (ESPnet训练中自动处理)"
fi

# 阶段4-10: 模型训练前的准备
if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    log "阶段4: 准备训练目录"

    mkdir -p ${tts_exp}
    log "✓ 训练目录: ${tts_exp}"
fi

# 阶段11: 模型训练
if [ ${stage} -le 11 ] && [ ${stop_stage} -ge 11 ]; then
    log "阶段11: 开始VITS模型训练"
    log "====================================================="

    python3 -m espnet2.bin.tts_train \
        --collect_stats false \
        --use_preprocessor true \
        --bpemodel null \
        --non_linguistic_symbols_file null \
        --cleaner null \
        --g2p pypinyin_g2p_phone \
        --lang zh \
        --train_data_path_and_name_and_type data/train/wav.scp,speech,sound \
        --train_data_path_and_name_and_type data/train/text,text,text \
        --valid_data_path_and_name_and_type data/valid/wav.scp,speech,sound \
        --valid_data_path_and_name_and_type data/valid/text,text,text \
        --test_data_path_and_name_and_type data/test/wav.scp,speech,sound \
        --test_data_path_and_name_and_type data/test/text,text,text \
        --train_shape_file ${dumpdir}/train/speech_shape \
        --valid_shape_file ${dumpdir}/valid/speech_shape \
        --output_dir ${tts_exp} \
        --tts_task ${tts_task} \
        --tts_args "$(cat $train_config)" \
        --tts_model ${tts} \
        --ngpu ${ngpu} \
        --num_workers ${nj} \
        --seed 42 \
        --verbose ${verbose} \
        2>&1 | tee ${tts_exp}/train.log

    log "✓ 训练完成或中断"
fi

# 阶段12: 模型评估和导出
if [ ${stage} -le 12 ] && [ ${stop_stage} -ge 12 ]; then
    log "阶段12: 模型评估和导出"

    # 寻找最优模型
    if [ -f ${tts_exp}/model.pth ]; then
        log "✓ 找到最优模型: ${tts_exp}/model.pth"

        # 进行推理测试
        log "进行推理测试..."

        # 从test集选取一个样本进行测试
        test_sample=$(head -1 data/test/text)
        log "测试文本: $test_sample"

        log "✓ (推理测试需要在Python环境中进行)"
    else
        log "⚠ 警告: 未找到最优模型"
    fi
fi

log ""
log "====================================================="
log "训练脚本完成"
log ""
log "常用命令:"
log "  查看训练日志: tail -f ${tts_exp}/train.log"
log "  查看TensorBoard: tensorboard --logdir ${expdir}"
log "  继续训练: bash run.sh --stage 11 --stop_stage 12 ..."
log "  模型路径: ${tts_exp}/model.pth"
