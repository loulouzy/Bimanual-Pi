# Third-Party Notices & License Compliance

This repository is released under the **Apache License 2.0** (see [LICENSE](LICENSE)) and builds upon, vendors, or optionally integrates the following third-party components. Each component retains its own upstream license and terms.

## 1. Vendored Source Components

- **OpenPI** (`third_party/openpi/`): Physical Intelligence OpenPI source snapshot (Apache-2.0). Upstream `LICENSE` and `LICENSE_GEMMA.txt` are preserved in `third_party/openpi/`.
  - **Base Model Terms (Gemma / PaliGemma)**: Pretrained PaliGemma / Gemma weights used with π0.5 are **not** bundled here and are governed by the **Gemma Terms of Use** (`third_party/openpi/LICENSE_GEMMA.txt`). Users must comply with Google's Gemma Terms of Use when downloading, fine-tuning, or redistributing derived checkpoints.
- **LingBot-Depth** (`third_party/lingbot-depth/`): Transparent-object depth completion inference module (`f3a237e`, without model weights). Upstream: <https://github.com/Robbyant/lingbot-depth> (Apache-2.0).
- **AgileX Piper URDF** (`piper_x1_teleop/models/piper_description.urdf`): Derived from `agilexrobotics/piper_ros` (`ac41fcb`). License preserved in `piper_x1_teleop/models/PIPER_LICENSE` (MIT).
- **Quanta X1 URDF & Meshes** (`piper_x1_teleop/models/ex001_robot.urdf`, `piper_x1_teleop/models/x1_meshes/`): License preserved in `piper_x1_teleop/models/X2ROBOT_LICENSE` (Apache-2.0).

## 2. Optional & Runtime Copyleft Dependencies (Important for Commercial Users)

The following packages are **not bundled** in this repository, but are imported at runtime when specific optional features or desktop GUIs are enabled:

- **Ultralytics YOLO (`ultralytics`, AGPL-3.0 — Optional Perception Backend)**:
  - Imported lazily inside `x1_probes/lingbot_depth_worker.py` (`from ultralytics import YOLO`) only when BKFS vision mode is set to `lingbot_yolo26` (the default in `x1_inference/presets/recommended_bimanual_rtc_bkfs.json` for semantic segmentation).
  - `ultralytics` is licensed under **AGPL-3.0** (or a commercial Ultralytics Enterprise license). Commercial or closed-source deployments that cannot comply with AGPL-3.0 should **disable YOLO** by setting `"bkfs_vision_mode": "lingbot"` (pure LingBot-Depth geometric clustering, Apache-2.0) or `X1_LINGBOT_DEPTH_ENABLE=0` (raw RGB-D depth clustering), or substitute a permissive segmentation backend.
- **PyQt5 (`GPL-3.0` — Desktop GUI Runtime Dependency)**:
  - Imported by the optional desktop GUI tools (`x1_data_collection/gui.py`, `trajectory_editor/gui/`, `x1_inference/gui.py`).
  - PyQt5 is licensed under **GPL-3.0** (or a Riverbank Commercial License). Commercial closed-source distributions that package or ship the desktop GUIs must comply with GPL-3.0, obtain a commercial PyQt5 license, or port the Qt bindings to **PySide6 (LGPL-3.0)**. Headless/CLI modules (training, RECAP, policy serving, BKFS runtime, offline export) do not require PyQt5.

## 3. Other External Python & System Packages

PyTorch, Triton, Transformers, LeRobot, MuJoCo, Ruckig, NumPy, SciPy, OpenCV, Pillow, MCAP, Zstd, grpcio, betterproto2, and FFmpeg are installed separately under their respective upstream licenses and are not bundled here.

## 4. Excluded Assets

Proprietary robot SDK wheels (`x2robot`), vendor host helper scripts (`control_robot.py`), raw demonstration datasets, rollout recordings, and trained model weights are not distributed in this repository.
