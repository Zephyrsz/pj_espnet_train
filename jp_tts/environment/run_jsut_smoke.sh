#!/usr/bin/env bash
# Bounded real-data pipeline check: 10 batches + restart + 10 batches.
set -euo pipefail
cd /app/jp_tts_tr
source ./activate.sh
trap 'rc=$?; echo "$rc" > logs/jsut-smoke.exit; exit "$rc"' EXIT
test -s artifacts/jsut-smoke-data.json
test -s artifacts/base-model-paths.json
python -u scripts/prepare_smoke_config.py
data=$PWD/data/jsut_smoke
stats=$PWD/exp/jsut_smoke_stats
output=$PWD/exp/jsut_vits_smoke
conf=$PWD/recipes/jsut_smoke/train.yaml
common=(--config "$conf"
    --train_data_path_and_name_and_type "$data/train/text,text,text"
    --train_data_path_and_name_and_type "$data/train/wav.scp,speech,sound"
    --valid_data_path_and_name_and_type "$data/dev/text,text,text"
    --valid_data_path_and_name_and_type "$data/dev/wav.scp,speech,sound")
python -m espnet2.bin.gan_tts_train "${common[@]}" \
    --collect_stats true --ngpu 0 --output_dir "$stats" \
    --train_shape_file "$data/train/wav.scp" \
    --valid_shape_file "$data/dev/wav.scp" > logs/jsut-stats.log 2>&1
# Append the vocabulary dimension in the same way as the ESPnet egs2 recipe.
python -u scripts/prepare_smoke_config.py
train=(python -m espnet2.bin.gan_tts_train "${common[@]}"
    --ngpu 1 --output_dir "$output" --resume true
    --train_shape_file "$stats/train/text_shape.phn"
    --train_shape_file "$stats/train/speech_shape"
    --valid_shape_file "$stats/valid/text_shape.phn"
    --valid_shape_file "$stats/valid/speech_shape")
if [[ ! -s "$output/checkpoint.pth" ]]; then
    "${train[@]}" --max_epoch 1 > logs/jsut-train-epoch1.log 2>&1
    test -s "$output/checkpoint.pth"
    python scripts/inspect_smoke_checkpoint.py 1 > artifacts/jsut-checkpoint-epoch1.json
fi
"${train[@]}" --max_epoch 2 > logs/jsut-train-resume.log 2>&1
python scripts/inspect_smoke_checkpoint.py 2 > artifacts/jsut-checkpoint-epoch2.json
python -u scripts/synthesize_smoke.py > logs/jsut-synthesis.log 2>&1
echo 'JSUT real-data training, resume, and CPU synthesis checks passed.'
