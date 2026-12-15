#!/usr/bin/env bash
# End-to-end RECAP advantage-conditioned post-training pipeline (recommended: 4 x A800 80GB GPUs).
# Stages:
#   Stage 1: Hardlink-merge ~60 demos + ~60 reviewed rollouts/interventions -> canonical 1x dataset + return targets
#   Stage 2: Multi-GPU DDP (default 4x A800) PaliGemma 201-bin HL-Gauss distributional value model V_phi(o_t, l)
#   Stage 3: Distributed value inference (or fast CPU --reuse-pred-values) + N=50 advantage labeling + 2x train view
#   Stage 4: Fast parquet norm_stats + Multi-GPU DDP (default 4x A800) advantage-conditioned pi0.5 training (Sharded FP32 Master AdamW) + packaging
set -euo pipefail

source "${PI05_TRAIN_ROOT:?Set PI05_TRAIN_ROOT or use launch_recap.sh}/env_openpi.sh"
export OPENPI_TENSORBOARD_DIR="${OPENPI_TENSORBOARD_DIR:-$PI05_TRAIN_ROOT/logs/tensorboard}"
mkdir -p "$OPENPI_TENSORBOARD_DIR"

RUN_TAG="${X1_RECAP_RUN_TAG:-round1}"
EXP_NAME="${X1_RECAP_EXP_NAME:-x1_recap_r1_${RUN_TAG}}"
NPROC="${X1_RECAP_NPROC:-4}"

DEMO_DATA="${X1_RECAP_DEMO_DATA:-$PI05_TRAIN_ROOT/data/lerobot_stage_soda_water}"
ROLLOUT_DATA="${X1_RECAP_ROLLOUT_DATA:-$PI05_TRAIN_ROOT/data/lerobot_x1_recap_rollouts_${RUN_TAG}}"
CANONICAL_DATA="${X1_RECAP_CANONICAL_DATA:-$PI05_TRAIN_ROOT/data/lerobot_${EXP_NAME}}"
CANONICAL_REPO="${X1_RECAP_CANONICAL_REPO:-local/$(basename "$CANONICAL_DATA" | sed 's/^lerobot_//')}"
TRAIN_DATA="${X1_RECAP_TRAIN_DATA:-$PI05_TRAIN_ROOT/data/lerobot_${EXP_NAME}_train}"
TRAIN_REPO="${X1_RECAP_TRAIN_REPO:-local/${EXP_NAME}_train}"

INIT_CKPT="${X1_RECAP_INIT_CKPT:-$PI05_TRAIN_ROOT/models/x1_stage_soda_water/30000}"
VALUE_DIR="${X1_RECAP_VALUE_DIR:-$PI05_TRAIN_ROOT/checkpoints/x1_recap_value/${EXP_NAME}}"
POLICY_DIR="$PI05_TRAIN_ROOT/checkpoints/pi05_x1_recap_r1/${EXP_NAME}"
LOG_DIR="$PI05_TRAIN_ROOT/logs/recap/${EXP_NAME}"
mkdir -p "$LOG_DIR"

VALUE_EPOCHS="${X1_RECAP_VALUE_EPOCHS:-2}"
VALUE_BATCH_SIZE="${X1_RECAP_VALUE_BATCH_SIZE:-128}"
VALUE_LR="${X1_RECAP_VALUE_LR:-2.0e-5}"
POS_FRACTION="${X1_RECAP_POS_FRACTION:-0.40}"
HYBRID_REPEAT="${X1_RECAP_HYBRID_REPEAT:-2}"
REUSE_PRED_VALUES="${X1_RECAP_REUSE_PRED_VALUES:-}"

export X1_RECAP_SUBOPTIMAL_MODE="${X1_RECAP_SUBOPTIMAL_MODE:-always_negative}"
export X1_RECAP_FP32_MASTER="${X1_RECAP_FP32_MASTER:-1}"
export X1_RECAP_SAVE_OPTIMIZER="${X1_RECAP_SAVE_OPTIMIZER:-latest}"
export X1_RECAP_PROFILE_LABEL="${X1_RECAP_PROFILE_LABEL:-RECAP R1 FP32 · 双臂}"

export X1_RECAP_REPO_ID="$TRAIN_REPO"
export X1_RECAP_DATA_DIR="$TRAIN_DATA"
export X1_RECAP_ADV_LOOKUP="$TRAIN_DATA/recap_advantage_lookup.npy"
export X1_RECAP_INIT_CKPT="$INIT_CKPT"
export X1_RECAP_UNCOND_PROB="${X1_RECAP_UNCOND_PROB:-0.10}"
export X1_RECAP_STEPS="${X1_RECAP_STEPS:-10000}"
export X1_RECAP_SAVE_INTERVAL="${X1_RECAP_SAVE_INTERVAL:-2500}"
export X1_RECAP_PEAK_LR="${X1_RECAP_PEAK_LR:-1.5e-5}"
export X1_RECAP_DECAY_LR="${X1_RECAP_DECAY_LR:-1.5e-6}"
export X1_RECAP_WARMUP_STEPS="${X1_RECAP_WARMUP_STEPS:-500}"
export X1_RECAP_BATCH_SIZE="${X1_RECAP_BATCH_SIZE:-128}"
export X1_RECAP_NUM_WORKERS="${X1_RECAP_NUM_WORKERS:-2}"

echo "============================================================"
echo "X1 RECAP Remote Pipeline: ${EXP_NAME}"
echo "  DEMO_DATA:        ${DEMO_DATA}"
echo "  ROLLOUT_DATA:     ${ROLLOUT_DATA}"
echo "  CANONICAL_DATA:   ${CANONICAL_DATA}"
echo "  TRAIN_DATA:       ${TRAIN_DATA}"
echo "  INIT_CKPT:        ${INIT_CKPT}"
echo "  VALUE_DIR:        ${VALUE_DIR}"
echo "  POLICY_DIR:       ${POLICY_DIR}"
echo "  SUBOPTIMAL_MODE:  ${X1_RECAP_SUBOPTIMAL_MODE}"
echo "  FP32_MASTER:      ${X1_RECAP_FP32_MASTER} (save_opt=${X1_RECAP_SAVE_OPTIMIZER})"
echo "  STEPS/SAVE:       ${X1_RECAP_STEPS} / ${X1_RECAP_SAVE_INTERVAL}"
echo "============================================================"
df -h "$PI05_TRAIN_ROOT"

# Stage 1: Merge baseline demos + reviewed rollouts into canonical 1x dataset
if [[ ! -f "$CANONICAL_DATA/recap_frames.parquet" ]]; then
    echo "[Stage 1] Merging demos + rollouts -> ${CANONICAL_DATA}"
    python -m x1_recap.merge_recap_dataset \
        --demo-dataset "$DEMO_DATA" \
        --rollout-dataset "$ROLLOUT_DATA" \
        --output "$CANONICAL_DATA"
    mkdir -p "$HF_LEROBOT_HOME/local"
    ln -sfn "$CANONICAL_DATA" "$HF_LEROBOT_HOME/$CANONICAL_REPO"
else
    echo "[Stage 1] Skipping (already exists: $CANONICAL_DATA/recap_frames.parquet)"
    mkdir -p "$HF_LEROBOT_HOME/local"
    ln -sfn "$CANONICAL_DATA" "$HF_LEROBOT_HOME/$CANONICAL_REPO"
fi

# Stage 2: Train 201-bin HL-Gauss PaliGemma value function
if [[ ! -f "$VALUE_DIR/value_model.pt" ]]; then
    echo "[Stage 2] Training PaliGemma 201-bin HL-Gauss value model (${VALUE_EPOCHS} epochs, bs=${VALUE_BATCH_SIZE})"
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" \
        -m x1_recap.train_value_model \
        --dataset "$CANONICAL_DATA" \
        --repo-id "$CANONICAL_REPO" \
        --init-checkpoint "$INIT_CKPT" \
        --output-dir "$VALUE_DIR" \
        --epochs "$VALUE_EPOCHS" \
        --batch-size "$VALUE_BATCH_SIZE" \
        --lr "$VALUE_LR" \
        --num-workers "$X1_RECAP_NUM_WORKERS" \
        2>&1 | tee "$LOG_DIR/stage2_value.log"
else
    echo "[Stage 2] Skipping (already exists: $VALUE_DIR/value_model.pt)"
fi

# Stage 3: Distributed value inference (or fast CPU pred_value reuse) + N=50 advantages + 2x train view
if [[ ! -f "$TRAIN_DATA/recap_advantage_lookup.npy" ]]; then
    if [[ -n "$REUSE_PRED_VALUES" && -f "$REUSE_PRED_VALUES" ]]; then
        echo "[Stage 3] Fast CPU relabeling from $REUSE_PRED_VALUES (suboptimal_mode=${X1_RECAP_SUBOPTIMAL_MODE})"
        python -m x1_recap.label_advantages \
            --dataset "$CANONICAL_DATA" \
            --repo-id "$CANONICAL_REPO" \
            --reuse-pred-values "$REUSE_PRED_VALUES" \
            --pos-fraction "$POS_FRACTION" \
            --suboptimal-mode "$X1_RECAP_SUBOPTIMAL_MODE" \
            --hybrid-repeat "$HYBRID_REPEAT" \
            --train-view-output "$TRAIN_DATA" \
            --train-repo-id "$TRAIN_REPO" \
            --overwrite-train-view \
            2>&1 | tee "$LOG_DIR/stage3_advantages.log"
    else
        echo "[Stage 3] Labeling N=50 advantages (suboptimal_mode=${X1_RECAP_SUBOPTIMAL_MODE}) & building ${HYBRID_REPEAT}x train view"
        python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" \
            -m x1_recap.label_advantages \
            --dataset "$CANONICAL_DATA" \
            --repo-id "$CANONICAL_REPO" \
            --value-checkpoint "$VALUE_DIR/value_model.pt" \
            --pos-fraction "$POS_FRACTION" \
            --suboptimal-mode "$X1_RECAP_SUBOPTIMAL_MODE" \
            --hybrid-repeat "$HYBRID_REPEAT" \
            --train-view-output "$TRAIN_DATA" \
            --train-repo-id "$TRAIN_REPO" \
            --overwrite-train-view \
            --num-workers "$X1_RECAP_NUM_WORKERS" \
            2>&1 | tee "$LOG_DIR/stage3_advantages.log"
    fi
else
    echo "[Stage 3] Skipping (already exists: $TRAIN_DATA/recap_advantage_lookup.npy)"
    mkdir -p "$HF_LEROBOT_HOME/local"
    ln -sfn "$TRAIN_DATA" "$HF_LEROBOT_HOME/$TRAIN_REPO"
fi

# Stage 4a: Fast parquet norm_stats for the RECAP train view
NORM_STATS_PATH="$PI05_TRAIN_ROOT/assets/h50/pi05_x1_recap_r1/$TRAIN_REPO/norm_stats.json"
if [[ ! -f "$NORM_STATS_PATH" ]]; then
    echo "[Stage 4a] Computing fast parquet norm_stats -> ${NORM_STATS_PATH}"
    python -m x1_recap.run_recap_train norms \
        --dataset "$TRAIN_DATA" \
        --repo-id "$TRAIN_REPO" \
        --config-name pi05_x1_recap_r1 \
        --assets-base-dir "$PI05_TRAIN_ROOT/assets/h50"
else
    echo "[Stage 4a] Skipping (already exists: $NORM_STATS_PATH)"
fi

# Disk space guard before launching full policy training
FREE_GB=$(df -BG --output=avail "$PI05_TRAIN_ROOT" | tail -n 1 | tr -dc '0-9')
echo "[Stage 4b] Available disk on $PI05_TRAIN_ROOT: ${FREE_GB} GB"
if (( FREE_GB < 55 )); then
    echo "[ERROR] Free disk (${FREE_GB} GB) < 55 GB required for policy checkpoints; aborting before policy train." >&2
    exit 1
fi

# Stage 4b: Multi-GPU DDP (default 4x A800) advantage-conditioned pi0.5 fine-tuning (warm-started from baseline 30k checkpoint)
RESUME_FLAG=""
if [[ -d "$POLICY_DIR" ]] && ls "$POLICY_DIR"/*/model.safetensors >/dev/null 2>&1; then
    RESUME_FLAG="--resume"
fi

echo "[Stage 4b] Training advantage-conditioned pi0.5 policy (fp32_master=${X1_RECAP_FP32_MASTER}, ${X1_RECAP_STEPS} steps, bs=${X1_RECAP_BATCH_SIZE}, lr=${X1_RECAP_PEAK_LR})"
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    -m x1_recap.run_recap_train train \
    pi05_x1_recap_r1 \
    --exp-name "$EXP_NAME" \
    $RESUME_FLAG \
    2>&1 | tee -a "$LOG_DIR/stage4_policy.log"

# Stage 4c: Ensure every saved step checkpoint is packaged with SHA256SUMS + recap_profile.json
for step_dir in "$POLICY_DIR"/*/; do
    step_name=$(basename "$step_dir")
    if [[ "$step_name" =~ ^[0-9]+$ ]] && [[ -f "$step_dir/model.safetensors" ]]; then
        if [[ ! -f "$step_dir/SHA256SUMS" ]]; then
            echo "[Stage 4c] Packaging checkpoint $step_dir"
            python -m x1_recap.run_recap_train package \
                --step-dir "$step_dir" \
                --asset-id "$TRAIN_REPO" \
                --label "$X1_RECAP_PROFILE_LABEL" \
                --assets-source "$NORM_STATS_PATH"
        fi
    fi
done

echo "[DONE] X1 RECAP pipeline ${EXP_NAME} completed!"
