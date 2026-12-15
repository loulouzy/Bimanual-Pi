#!/usr/bin/env bash
set -euo pipefail

# Bimanual Pouring Soda Water — π0.5 SFT (ZeRO-1 Sharded FP32 Master-Weight AdamW)
# Recommended GPU scaling (80 GB A800/A100):
#   - 8x A800 (reference): NPROC=8 BATCH_SIZE=256 STEPS=30000  (32/GPU)
#   - 4x A800:             NPROC=4 BATCH_SIZE=256 STEPS=30000  (64/GPU)
#   - 1x A800:             NPROC=1 BATCH_SIZE=64  STEPS=30000  (or BATCH_SIZE=32)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export PI05_TRAIN_ROOT="${PI05_TRAIN_ROOT:-$HOME/pi05_train}"
source "$PI05_TRAIN_ROOT/env_openpi.sh"
export PYTHONPATH="$REPO_ROOT:$SCRIPT_DIR/experiments${PYTHONPATH:+:$PYTHONPATH}"
export OPENPI_TENSORBOARD_DIR="${OPENPI_TENSORBOARD_DIR:-$PI05_TRAIN_ROOT/logs/tensorboard}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-max_split_size_mb:128,expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

NPROC="${NPROC:-8}"
DATASET_DIR="${DATASET_DIR:-$PI05_TRAIN_ROOT/data/lerobot_stage_soda_water}"
REPO_ID="${REPO_ID:-local/x1_stage_soda_water}"
CONFIG_NAME="${CONFIG_NAME:-pi05_x1_stage_soda_water}"
EXP_NAME="${EXP_NAME:-x1_stage_soda_water}"
INIT_CKPT="${INIT_CKPT:-$PI05_TRAIN_ROOT/models/pi05_base_pytorch}"
STEPS="${STEPS:-30000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
PEAK_LR="${PEAK_LR:-2.5e-5}"
DECAY_LR="${DECAY_LR:-2.5e-6}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_OPTIMIZER="${SAVE_OPTIMIZER:-latest}"
SEED="${SEED:-42}"
PROFILE_LABEL="${PROFILE_LABEL:-倒苏打水 SFT FP32 · 双臂（无主视角几何增强）}"

cd "$PI05_TRAIN_ROOT"

mkdir -p "$HF_LEROBOT_HOME/$(dirname "$REPO_ID")"
ln -sfn "$DATASET_DIR" "$HF_LEROBOT_HOME/$REPO_ID"

NORM_PATH="$PI05_TRAIN_ROOT/assets/h50/$CONFIG_NAME/$REPO_ID/norm_stats.json"
if [[ ! -f "$NORM_PATH" ]]; then
    echo "[$(date '+%F %T')] Computing H=50 normalization statistics -> $NORM_PATH"
    python -u "$SCRIPT_DIR/experiments/train_sft_fp32.py" norms \
        --dataset "$DATASET_DIR" \
        --repo-id "$REPO_ID" \
        --config-name "$CONFIG_NAME" \
        --assets-base-dir "$PI05_TRAIN_ROOT/assets/h50" \
        --action-horizon 50
else
    echo "[$(date '+%F %T')] Reusing existing norm_stats: $NORM_PATH"
fi

echo "[$(date '+%F %T')] Launching ${NPROC}-GPU DDP SFT FP32-master: exp=$EXP_NAME steps=$STEPS bs=$BATCH_SIZE (disable_base_geo_aug=1, avoid_nested_checkpoint=1)"
exec python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    "$SCRIPT_DIR/experiments/train_sft_fp32.py" train \
    --exp-name "$EXP_NAME" \
    --config-name "$CONFIG_NAME" \
    --repo-id "$REPO_ID" \
    --init-ckpt "$INIT_CKPT" \
    --train-root "$PI05_TRAIN_ROOT" \
    --dimension 14 \
    --action-horizon 50 \
    --steps "$STEPS" \
    --save-interval "$SAVE_INTERVAL" \
    --batch-size "$BATCH_SIZE" \
    --peak-lr "$PEAK_LR" \
    --decay-lr "$DECAY_LR" \
    --warmup-steps "$WARMUP_STEPS" \
    --num-workers "$NUM_WORKERS" \
    --log-interval 100 \
    --seed "$SEED" \
    --save-optimizer "$SAVE_OPTIMIZER" \
    --profile-label "$PROFILE_LABEL" \
    --task-kind soda_water \
    --disable-base-geo-aug \
    --avoid-nested-checkpoint \
    "$@"
