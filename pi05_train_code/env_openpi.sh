# Activate the isolated OpenPI PyTorch CUDA training environment (recommended: 4x A800 80GB).
export PI05_TRAIN_ROOT="${PI05_TRAIN_ROOT:-$HOME/pi05_train}"
if [[ -f "$PI05_TRAIN_ROOT/.venv/bin/activate" ]]; then
  source "$PI05_TRAIN_ROOT/.venv/bin/activate"
fi
export OPENPI_CODE_DIR="${OPENPI_CODE_DIR:-$PI05_TRAIN_ROOT/code/openpi}"
export OPENPI_MODEL_DIR="${OPENPI_MODEL_DIR:-$PI05_TRAIN_ROOT/models/openpi/pi05_base_pytorch}"
export OPENPI_DATA_DIR="${OPENPI_DATA_DIR:-$PI05_TRAIN_ROOT/data/lerobot_bimanual_stage}"
export PYTHONPATH="$PI05_TRAIN_ROOT/training:$OPENPI_CODE_DIR/src:$OPENPI_CODE_DIR/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export HF_HOME="$PI05_TRAIN_ROOT/.cache/huggingface"
export HF_LEROBOT_HOME="$PI05_TRAIN_ROOT/data"
export XDG_CACHE_HOME="$PI05_TRAIN_ROOT/.cache"
export OPENPI_DATA_HOME="$PI05_TRAIN_ROOT/.cache/openpi"
export TORCH_HOME="$PI05_TRAIN_ROOT/.cache/torch"
export TRITON_CACHE_DIR="$PI05_TRAIN_ROOT/.cache/triton"
export UV_CACHE_DIR="$PI05_TRAIN_ROOT/.cache/uv"
export TMPDIR="$PI05_TRAIN_ROOT/.tmp"
export WANDB_DIR="$PI05_TRAIN_ROOT/logs"
export OPENPI_TENSORBOARD_DIR="$PI05_TRAIN_ROOT/logs/tensorboard"
