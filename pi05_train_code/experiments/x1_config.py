import os
from dataclasses import replace
from pathlib import Path
from openpi.training import config as c
from openpi_adapter import X1TransformFactory

ROOT = Path(os.environ.get("PI05_TRAIN_ROOT", str(Path.home() / "pi05_train")))
REPO_ID = os.environ.get("X1_LEGACY_REPO_ID", "local/x1_soda_water_legacy")
# Per-frame 3-stage pouring soda water prompts, bimanual demonstrations (recommended default).
STAGE_REPO_ID = os.environ.get("X1_STAGE_REPO_ID", "local/x1_stage_soda_water")
STAGE_DATA = Path(os.environ.get("X1_STAGE_DATA_DIR", str(ROOT / "data/lerobot_stage_soda_water")))
# Recommended global batch size: 256 for 8x A800 (32/GPU) or 4x A800 (64/GPU);
# for 1x A800 (80 GB), set X1_BATCH_SIZE=32 or X1_BATCH_SIZE=64 (30,000 steps).
DEFAULT_BATCH_SIZE = int(os.environ.get("X1_BATCH_SIZE", "256"))


def make_config(name, repo_id, steps=30_000):
    base = c.get_config("pi05_libero")
    data = c.SimpleDataConfig(
        repo_id=repo_id,
        base_config=c.DataConfig(prompt_from_task=True, action_sequence_keys=("action",)),
        data_transforms=X1TransformFactory(14),
    )
    return replace(
        base,
        name=name,
        data=data,
        save_interval=5000,
        model=replace(base.model, action_horizon=50, discrete_state_input=True),
        batch_size=DEFAULT_BATCH_SIZE,
        num_train_steps=steps,
        lr_schedule=replace(
            base.lr_schedule,
            warmup_steps=1000,
            peak_lr=2.5e-5,
            decay_steps=steps,
            decay_lr=2.5e-6,
        ),
        pytorch_weight_path=str(ROOT / "models/openpi/pi05_base_pytorch"),
        assets_base_dir=str(ROOT / "assets/h50"),
        checkpoint_base_dir=str(ROOT / "checkpoints"),
        policy_metadata={
            "robot_type": "quanta_x1",
            "action_mode": "absolute",
            "adapt_to_pi": False,
            "dimension": 14,
        },
    )


def get_config():
    return make_config("pi05_x1", REPO_ID)


def register():
    c._CONFIGS_DICT["pi05_x1"] = get_config()
    c._CONFIGS_DICT["pi05_x1_stage_soda_water"] = make_config("pi05_x1_stage_soda_water", STAGE_REPO_ID, steps=30_000)
