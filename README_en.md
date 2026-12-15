<div align="center">

<img src="docs/media/bimanual-hero.jpg" alt="Bimanual-π Bimanual Manipulation Stack" width="100%" />

# 🤖 Bimanual-π

**End-to-End Open-Source VLA Engineering Stack for Long-Horizon Real-World Bimanual Manipulation**

*Per-Frame Stage Prompts + Causal FSM · Stage-Scoped Partial-State DAgger · Open-Source Trajectory Editor & Data Flywheel · 8×/4×/1×A800 FP32-Master π0.5 / RECAP Recipes · 50 Hz RTC + Ruckig + BKFS Real-Robot Closed Loop*

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0" /></a>
  <a href="https://github.com/loulouzy/Bimanual-Pi/actions/workflows/ci.yml"><img src="https://github.com/loulouzy/Bimanual-Pi/actions/workflows/ci.yml/badge.svg" alt="Offline CI" /></a>
  <a href="docs/training-4xa800.md"><img src="https://img.shields.io/badge/Training-8%C3%97%2F4%C3%97%2F1%C3%97A800%20%7C%20%CF%800.5%20%2B%20RECAP-2563EB?style=flat-square" alt="A800 Training" /></a>
  <a href="https://github.com/loulouzy/long-horizon-stage-segmentation"><img src="https://img.shields.io/badge/Stage%20Segmentation-Causal%20FSM-7C3AED?style=flat-square&logo=github" alt="Stage Segmentation" /></a>
  <a href="x1_inference/README.md"><img src="https://img.shields.io/badge/Control-50Hz%20RTC%20%2B%20Ruckig%20%2B%20BKFS-059669?style=flat-square" alt="Control" /></a>
  <a href="x1_data_collection/README.md"><img src="https://img.shields.io/badge/Data-~60%20Demos%20%2B%20~60%20Rollouts-0F766E?style=flat-square" alt="Data Flywheel" /></a>
</p>

<p align="center">
  <a href="#-official-companion-task-bimanual-pouring-soda-water">Companion Task</a> •
  <a href="#-seven-core-engineering-contributions">Core Contributions</a> •
  <a href="#-recommended-full-stack-configuration">Recommended Setup</a> •
  <a href="#-system-architecture--pipeline">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-desktop-gui-toolchain">GUI Suite</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-license--third-party-notices">License</a>
</p>

</div>

---

> **Why open-source this stack?**
> Bringing a VLA checkpoint from paper weights to a **reliable, long-horizon real-world bimanual robot** rarely fails because of model architecture alone. The real engineering bottleneck is the closed-loop workflow around it: **How do you bootstrap a strong baseline with ~40–60 demonstrations? How do you prevent stage confusion in multi-step tasks? How do you apply targeted human corrections (DAgger) without redoing the entire episode? How do you eliminate action-chunk seams and jerk at 50 Hz? How do you generalize a frozen VLA to large spatial offsets and moving targets without retraining?**
>
> **Bimanual-π** open-sources the full real-robot engineering stack—paired with its official companion task **Bimanual Pouring Soda Water**—including desktop teleop, synchronized collection, usable-only causal auto-segmentation, a multi-track trajectory/rollout editor, 4×A800 π0.5 + RECAP recipes, and a 50 Hz RTC + Ruckig + BKFS closed-loop controller ready to adapt to your own bimanual tasks.

---

## 🥤 Official Companion Task: Bimanual Pouring Soda Water

> Whole-episode English task prompt (14D dual-arm): **`Pour the soda water into the cup using both arms.`**

### Real-robot inference comparison

| **1 · VLA baseline** | **2 · VLA + inference optimizations** | **3 · VLA + inference optimizations + BKFS** |
| :---: | :---: | :---: |
| [![VLA baseline](docs/media/vla-baseline.webp)](docs/media/vla-baseline.mp4) | [![VLA + inference optimizations](docs/media/vla-optimized.webp)](docs/media/vla-optimized.mp4) | [![VLA + inference optimizations + BKFS](docs/media/vla-bkfs.webp)](docs/media/vla-bkfs.mp4) |
| [41.4 s · MP4](docs/media/vla-baseline.mp4) | [32.3 s · MP4](docs/media/vla-optimized.mp4) | [31.4 s · MP4](docs/media/vla-bkfs.mp4) |

Previews play at 2× speed. Click a preview to watch the full 720p recording at normal speed.

**What to look for**

1. **The baseline VLA** shows severe jitter as the arms approach and grasp the objects.
2. **Inference optimizations** make both arms move much more smoothly, but the grippers still close slightly off target.
3. **Adding BKFS** improves gripper alignment while keeping the motion smooth. This run shows the best combination of smoothness and grasp accuracy across the three demos.

These observations apply to the three runs shown here. The times are clip lengths. Watch the recordings at normal speed to compare jitter and gripper placement.

### Teleoperation data collection

<p align="center">
  <a href="docs/media/soda-water-collection-demo.mp4">
    <img src="docs/media/soda-water-collection-demo.webp" alt="Real-Robot Teleoperation Data Collection Demo — Bimanual Pouring Soda Water (2x Preview)" width="88%" />
  </a>
  <br />
  <sub><b>Real-Robot Data Collection Demo (2× inline preview)</b> · Click the preview or <a href="docs/media/soda-water-collection-demo.mp4">watch the full 720p 1× MP4</a></sub>
</p>

### Task stages

<p align="center">
  <img src="docs/media/stages-concept.jpg" alt="Three-Stage Bimanual Pouring Soda Water Decomposition" width="88%" />
</p>

Bimanual Pouring Soda Water exercises simultaneous dual-arm grasping (rigid soda water bottle on the left + deformable plastic cup on the right, in arbitrary grasp order), coordinated mid-air pouring alignment over a center tray, and dual placement/return. Both offline auto-segmentation ([auto_segment.py](x1_data_collection/auto_segment.py)) and the online causal FSM ([stage_tracker.py](x1_inference/stage_tracker.py)) are calibrated directly against 40 real Quanta X1 demonstrations:

| Stage | Per-Frame Stage Prompt | Causal Entry / Exit Boundary | BKFS / Partial-State DAgger |
| --- | --- | --- | --- |
| **1. `grasp_soda_and_cup`** | `[both arms] grasp the soda water with the left hand and the cup with the right hand` | Two-latch gripper barrier: both left (`>0.55` → `[0.15, 0.45)`) and right (`>0.60` → `[0.15, 0.50)`) open and settle closed in either order | BKFS `grasp_right_pregrasp` (nominal cup `[0.733, -0.243, 0.194] m`) **or** right-arm Partial-State DAgger takeover |
| **2. `pour_soda_water`** | `[both arms] lift both and pour the soda water into the cup` | Left wrist roll `L_J6` peaks `>= 0.80 rad` and returns upright `< 0.30 × peak` (plus optional top-hold timeout) | BKFS `bimanual_pour_relative` (calibrated offset `L−R = [0.021, 0.076, 0.135] m`) |
| **3. `place_soda_and_cup`** | `[both arms] place the cup on the tray, put the soda water back on the left, and return` | Tracks cup release over tray (`R_GRIP > 0.60`, `R_J1 >= 0.15`) and soda release on left (`L_GRIP > 0.44`, `L_J1 >= -0.18`) | 100% policy passthrough |

- **Offline Usable-Only Auto-Segmentation**: Runs automatically on every newly saved usable episode (`collector.py`), achieving **40/40 clean segmentations** (0 failures, 0 hard flags; median durations `10.0 s / 15.3 s / 7.9 s`).
- **Online Causal FSM Verification** (`python -m x1_inference.stage_tracker_eval`): **40/40** monotonic completion & dual release, **99.17%** mean frame agreement (**99.35%** median), boundary lag median `+0.17 s` (`pour_soda_water`) and `+0.07 s` (`place_soda_and_cup`).

---

## ✨ Seven Core Engineering Contributions

| # | Module | Real-Robot Bottleneck Solved | Entry Points |
| :---: | --- | --- | --- |
| **1** | **🧭 Per-Frame Stage Prompts + Causal FSM** | Single task-level prompts cause stage looping or premature transitions in long-horizon tasks. Offline usable-only causal joint/gripper signals segment the 3 pouring soda water stages; online `StageTracker + StageHarness` drives per-frame prompt switching and timeout alerts. | [stage_tracker.py](x1_inference/stage_tracker.py) · [auto_segment.py](x1_data_collection/auto_segment.py) · [long-horizon-stage-segmentation ↗](https://github.com/loulouzy/long-horizon-stage-segmentation) |
| **2** | **🤝 Stage-Scoped Partial-State Takeover (Partial-State DAgger)** | Instead of taking over all DoFs across an entire episode, operators can take over **only the bottleneck arm during `grasp_soda_and_cup`** (right-arm leader takeover to grasp the deformable cup while the left arm remains autonomously controlled by π0.5 + 7D RTC). Intervention windows are automatically logged, intersected with stage intervals, and upweighted with positive advantage in RECAP. | [controller.py](x1_inference/controller.py) · [export_rollouts.py](x1_recap/export_rollouts.py) · [docs/training-4xa800.md](docs/training-4xa800.md#2-阶段局部状态接管另类-dagger) |
| **3** | **🔄 Lightweight Data Flywheel (~40–60 + ~60 Paradigm)** | Start with **~40–60 curated stage-labeled demonstrations** for the baseline policy, then collect **~60 real-robot rollouts** (mixing autonomous successes, suboptimal/failure episodes, and stage-scoped takeovers), review in the rollout editor, and run **π0.6-RECAP** advantage-conditioned post-training. | [docs/training-4xa800.md](docs/training-4xa800.md) · [x1_recap/README.md](x1_recap/README.md) |
| **4** | **✂️ Full Open-Source Desktop Toolchain (with Trajectory Editor)** | Native PyQt5 applications covering the entire lifecycle: **cross-embodiment teleop & MuJoCo sim** → **30 Hz causally synced 3-camera collector** → **multi-track trajectory editor & rollout reviewer** (measured vs. target overlays, non-destructive slicing, one-click LeRobot v2.1 export). | [x1_data_collection/README.md](x1_data_collection/README.md) · [trajectory_editor/README.md](trajectory_editor/README.md) · [piper_x1_teleop/README.md](piper_x1_teleop/README.md) |
| **5** | **🏋️ 8×/4×/1×A800 FP32-Master π0.5 & RECAP Recipes** | Battle-tested **8×A800 (80 GB)** SFT recipe (`global batch 256`, `30k` steps, **ZeRO-1 sharded FP32 master-weight AdamW**, `--disable-base-geo-aug` preserving head-camera 3D geometry, `--avoid-nested-checkpoint` 53→36 layer forwards/step) with direct **4×A800 (`64/GPU`, global `256`)** and **1×A800 (`32/64`, `30k`)** scaling + RECAP orchestration. | [launch_soda_water_sft_fp32.sh](pi05_train_code/launch_soda_water_sft_fp32.sh) · [train_sft_fp32.py](pi05_train_code/experiments/train_sft_fp32.py) · [launch_recap_4xa800.sh](x1_recap/launch_recap_4xa800.sh) |
| **6** | **⚡ 50 Hz RTC + Ruckig Real-Robot Execution** | Production control stack combining zero-overhead `inpaint` Real-Time Chunking (with automatic fallback/recovery), spike repair + cubic B-spline conditioning + anti-slingshot stage-entry bridging, Ruckig online C2 smoothing with in-bounds braking certification, and 5 s local policy cold start. | [x1_inference/README.md](x1_inference/README.md) · [recommended_bimanual_rtc_bkfs.json](x1_inference/presets/recommended_bimanual_rtc_bkfs.json) |
| **7** | **🎯 BKFS Zero-Retraining Spatial Guidance** | No retraining, no VLA backprop: injects RGB-D 3D target localization, collision-free Standoff waypoints, and bimanual relative-pose corridors into the late π0.5 denoising steps ($t \le 0.5$) via a single-kernel Triton FK+DGN solver (`< 1 ms`). See **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** for open-source ablation and RoboTwin 2.0 benchmark code. | [docs/bkfs.md](docs/bkfs.md) · [x1_probes/README.md](x1_probes/README.md) |

---

## 📋 Recommended Full-Stack Configuration

> Adapting this pipeline to your own long-horizon bimanual task? Start with these battle-tested defaults:

### 1. Data Scale & Flywheel

| Round | Recommended Scale | Collection & Curation Notes |
| --- | --- | --- |
| **Round 0 · Baseline Demos** | **~40–60 curated demonstrations** | 30 Hz causally aligned 3 views (head + left wrist + right wrist), auto-segmented on usable save (`grasp_soda_and_cup` → `pour_soda_water` → `place_soda_and_cup`), reviewed in the trajectory editor, exported as LeRobot v2.1 (224×224 H.264) |
| **Round 1 · Real-Robot Flywheel** | **~60 rollouts + partial takeovers** | Mix of autonomous successes, suboptimal/failure trajectories, and `grasp_soda_and_cup` **partial-state human takeovers (DAgger)**; stage-graded in the rollout editor and fed into RECAP |

### 2. Training & Post-Training Hyperparameters (8× / 4× / 1× A800 80 GB)

| Setting | Baseline π0.5 Stage SFT (`pi05_x1_stage_soda_water`, Reference 8×A800) | π0.6-RECAP Post-Training (`pi05_x1_recap_r1`) |
| --- | --- | --- |
| **Reference Compute** | **8 × A800 (80 GB)** (`NPROC=8`, `32/GPU`, global `256`) via `launch_soda_water_sft_fp32.sh` | **4–8 × A800 (80 GB)**, `launch_recap_4xa800.sh` |
| **Multi-GPU Scaling** | **4×A800**: **`64/GPU` (global `256`, `30,000` steps)** · **1×A800**: **`32` or `64` batch (`30,000` steps)** | Value model `batch = 128` (2 epochs); Policy `batch = 128` or `256` |
| **Backbone & Horizon** | π0.5 PyTorch BF16 fwd/bwd, `action_horizon = 50`, `discrete_state_input = True` | Warm-start from baseline checkpoint; PaliGemma 201-bin HL-Gauss value model |
| **Steps & LR Schedule** | **`30,000` steps** (save every `5k`, `--save-optimizer latest`), warmup `1,000`, peak LR **`2.5e-5`** → cosine **`2.5e-6`** | `10,000` steps (`5,000` at `bs=256`), peak LR `1.5e-5` → `1.5e-6` |
| **Optimizer & Key Flags** | **ZeRO-1 sharded FP32 master AdamW** (`betas=(0.9,0.95)`, `wd=1e-10`, clip `1.0`) + **`--disable-base-geo-aug`** + **`--avoid-nested-checkpoint`** (`num_workers=4`) | **ZeRO-1 sharded FP32 master AdamW** (`X1_RECAP_FP32_MASTER=1`) + `2×` takeover repeat + `10%` unconditional dropout |

See **[docs/training-4xa800.md](docs/training-4xa800.md)** for full 8× / 4× / 1× A800 SFT & RECAP instructions.

### 3. Real-Robot Inference Preset ([recommended_bimanual_rtc_bkfs.json](x1_inference/presets/recommended_bimanual_rtc_bkfs.json))

| Layer | Recommended Defaults | Purpose |
| --- | --- | --- |
| **Real-Time Chunking (RTC)** | `fps = 50`, `command_fps = 50`, `rtc_method = inpaint`, `rtc_execute_steps = 20`, `rtc_blend_ms = 680`, `denoise_steps = 10` | Zero-overhead frozen executed prefix, zero seam jump across chunks, automatic fallback/recovery |
| **Chunk Conditioning** | `condition_chunks = true`, `blend_chunks = true`, `track_velocity = true` | Isolated spike repair, cubic B-spline smoothing ($\le 0.025\text{ rad}$ deviation), stage-entry anti-slingshot bridge |
| **Ruckig Online Smoothing** | `v = 1.5 rad/s`, `a = 7.5 rad/s²`, `j = 75 rad/s³`, `joint_limit_inset = 0.055 rad` | Full polynomial & in-bounds braking path certification before every SDK command |
| **BKFS Spatial Guidance** | `bkfs_mode = bkfs_t05` ($t \le 0.5$), `bkfs_vision_mode = lingbot_yolo26` *(or pure `lingbot`)*, `bkfs_live_track = true`, `bkfs_standoff = true` | `< 1 ms` single-kernel Triton DGN + 4 Hz 3D target tracking + collision-free Standoff + bimanual relative alignment *(note: optional YOLO backend uses AGPL-3.0 `ultralytics`; switch to Apache-2.0 `lingbot` if needed)* |
| **Partial-State Takeover** | Toggle single-arm leader takeover per stage in the inference console (mutually exclusive with BKFS) | Collect bottleneck-stage Partial-State DAgger corrective rollouts |

---

## 🏗️ System Architecture & Pipeline

### 1. Hardware Topology & End-to-End Closed Loop

<p align="center">
  <img src="docs/architecture/deployment.webp" alt="System Deployment Topology" width="90%" />
</p>

### 2. Per-Frame Stage Prompts + Causal FSM Inference Loop

<p align="center">
  <img src="docs/architecture/inference.webp" alt="Stage-Prompted Causal FSM Inference Loop" width="90%" />
</p>

### 3. BKFS Zero-Retraining Spatial Guidance

<p align="center">
  <img src="docs/architecture/bkfs.webp" alt="BKFS Zero-Retraining Spatial Guidance" width="90%" />
</p>

<details>
<summary><b>Expand: Demonstration-to-LeRobot v2.1 Pipeline</b></summary>
<br />
<p align="center">
  <img src="docs/architecture/dataset.webp" alt="Demonstration to LeRobot Dataset Pipeline" width="88%" />
</p>
</details>

---

## 🚀 Quick Start

> Anyone with a **Linux workstation** can run Step 0 with zero robot hardware or GPU. See [docs/getting-started.md](docs/getting-started.md) for the detailed walkthrough.

### Step 0 · Clone & Run Zero-Hardware Smoke Test

```bash
git clone https://github.com/loulouzy/Bimanual-Pi.git && cd Bimanual-Pi

# Verify desktop/scientific packages and install MCAP+Zstd storage support
/usr/bin/python3 -c 'from PyQt5 import QtWidgets; import numpy, scipy, cv2, PIL, pytest'
./x1_data_collection/install_storage_deps.sh

# No robot or GPU needed: verify auto-segmentation, reviewed export planning & online causal FSM
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest -q \
  tests/x1_data_collection \
  tests/x1_collection/test_soda_water_editor_integration.py \
  tests/x1_inference_stage/test_stage_tracker.py
```

### Step 1 · Collect ~40–60 Soda Water Demos, Edit & Export LeRobot v2.1

```bash
# 1) Launch 3-camera synchronized collector (W start / A success / S suboptimal / D unusable)
./x1_data_collection/launch.sh

# 2) Open trajectory editor: inspect auto-segmented 3-stage labels, Ctrl+S & mark reviewed
./x1_data_collection/launch_editor.sh

# 3) Build export plan and convert to standard LeRobot v2.1 (224x224 H.264)
/usr/bin/python3 -m x1_data_collection.export_edited \
  --source-root ~/x1_data/demos --replays "$HOME/x1_trajectory_editor/replays" --plan-only /tmp/plan.json
.venvs/x1-openpi-export/bin/python -m x1_data_collection.export_edited \
  ~/x1_data/lerobot_stage_soda_water --plan /tmp/plan.json --repo-id local/x1_stage_soda_water
```

### Step 2 · Train Baseline π0.5 with FP32-Master SFT (8× / 4× / 1× A800)

```bash
export PI05_TRAIN_ROOT="$HOME/pi05_train"
mkdir -p "$PI05_TRAIN_ROOT"/{code,data,models,assets/h50,checkpoints,logs}
cp -r third_party/openpi "$PI05_TRAIN_ROOT/code/openpi"
cp pi05_train_code/env_openpi.sh "$PI05_TRAIN_ROOT/"

# Reference 8x A800 (80 GB): 32/GPU -> global batch 256, 30,000 steps
NPROC=8 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 4x A800 (80 GB): 64/GPU -> global batch 256, 30,000 steps
# NPROC=4 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 1x A800 (80 GB): single-GPU batch 64 (or 32), 30,000 steps
# NPROC=1 BATCH_SIZE=64 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh
```

### Step 3 · Run 50 Hz RTC + Ruckig + BKFS Inference & Partial Takeover

```bash
# Launch inference console with a local copy of the recommended preset
cp x1_inference/presets/recommended_bimanual_rtc_bkfs.json my_run.local.json
./x1_inference/launch.sh --settings-file my_run.local.json

# Review real-robot rollouts and assign per-stage quality labels
./x1_inference/launch.sh --rollouts
```

### Step 4 · Collect ~60 Rollouts / Partial Takeovers & Run 4×A800 RECAP

```bash
# 1) Export reviewed rollouts (automatically merges grasp_soda_and_cup takeover intervals)
python -m x1_recap.export_rollouts \
  --rollout-root ~/x1_data/rollouts \
  --editor-root "$HOME/x1_rollout_editor/replays" \
  --output ~/x1_data/lerobot_recap_rollouts

# 2) Run end-to-end 4xA800 RECAP (merge -> value model -> advantages -> FP32-master policy FT)
X1_RECAP_DEMO_DATA=/path/to/lerobot_stage_soda_water \
X1_RECAP_ROLLOUT_DATA=/path/to/lerobot_recap_rollouts \
X1_RECAP_INIT_CKPT=/path/to/x1_stage_soda_water/30000 \
  bash x1_recap/launch_recap_4xa800.sh
```

---

## 🖥️ Desktop GUI Toolchain

| Data Collector (`./x1_data_collection/launch.sh`) | Trajectory Editor (`./x1_data_collection/launch_editor.sh`) |
| :---: | :---: |
| ![Data Collector](docs/media/gui/data-collection.png) | ![Trajectory Editor](docs/media/gui/demonstration-editor.png) |
| **Inference Console + BKFS Panel (`./x1_inference/launch.sh`)** | **Rollout Review & Stage Grading (`--rollouts`)** |
| ![Inference Console](docs/media/gui/inference-console.png) | ![Rollout Review](docs/media/gui/rollout-review.png) |

---

## 📂 Repository Structure

```text
Bimanual-Pi/
├── 📄 LICENSE                   # Apache-2.0 license
├── 📄 README.md                 # Project overview and recommended setup (Simplified Chinese, default)
├── 📄 README_en.md              # Project overview and recommended setup (English)
├── 📄 THIRD_PARTY_NOTICES.md    # Upstream licenses, Gemma Terms, optional AGPL/GPL notices
├── 📂 .github/workflows/ci.yml  # Zero-hardware offline GitHub Actions CI
├── 📂 docs/                     # In-depth guides, architecture diagrams & GUI screenshots
│   ├── getting-started.md       #   Step-by-step setup guide
│   ├── training-4xa800.md       #   8×/4×/1×A800 FP32-master π0.5 SFT, Partial-State DAgger & RECAP guide
│   ├── bkfs.md                  #   BKFS zero-retraining spatial guidance overview
│   ├── pi05-rtc-inference.md    #   Synchronous execution vs. Real-Time Chunking analysis
│   ├── architecture.md          #   Cross-embodiment leader-follower kinematics & link design
│   └── robot-home.md            #   Homing backends & vendor host script boundaries
├── 📂 piper_x1_teleop/          # 🕹️ Piper -> X1 cross-embodiment teleop, Ruckig & MuJoCo sim
├── 📂 x1_data_collection/       # 📹 30 Hz causal 3-camera collector, MCAP, auto-segment & export
├── 📂 trajectory_editor/        # ✂️ Open-source PyQt5 trajectory editor & rollout reviewer
├── 📂 pi05_train_code/          # 🧠 4×A800 stage-prompted training configs & norm scripts
├── 📂 x1_recap/                 # 🔄 π0.6-RECAP value model, advantage labeling & 4×A800 runner
├── 📂 x1_inference/             # 🤖 50 Hz RTC + Ruckig + Causal FSM + Partial-State DAgger
├── 📂 x1_probes/                # 🎯 BKFS live runtime, fused Triton DGN & RGB-D 3D tracking
├── 📂 third_party/              # 📦 Single canonical upstream snapshots (OpenPI / LingBot-Depth)
└── 📂 tests/                    # 🧪 1,100+ offline unit tests (zero hardware required)
```

**Related Ecosystem Repositories**:
- 🧩 **[long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)** — Per-frame stage prompt design and causal automatic trajectory segmentation methodology.
- 🎯 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** — Open-source code for BKFS ablation studies, RoboTwin 2.0 benchmark reproduction and paired statistical analysis. This repository’s [`x1_probes/`](x1_probes/README.md) focuses on the real-robot runtime and MuJoCo integration.

---

## 🧪 Offline Verification Suite

```bash
# 1. Workstation suite: collection, auto-segmentation, causal FSM, controller, Ruckig & partial takeover
QT_QPA_PLATFORM=offscreen x1_inference/.venv/bin/python -m pytest -q \
  tests/x1_collection tests/x1_data_collection tests/x1_inference tests/x1_inference_stage

# 2. PyTorch + Triton suite: BKFS runtime, single-kernel DGN, RTC sampling & RECAP pipeline
.venvs/x1-openpi-inference/bin/python -m pytest -q \
  tests/x1_inference/test_bkfs_integration.py tests/x1_probes tests/x1_recap

# 3. Cross-embodiment teleop, MuJoCo simulation & trajectory editor regression tests
piper_x1_teleop/.venv/bin/python -m pytest -q piper_x1_teleop/tests
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest -q trajectory_editor/tests
```

---

## 📜 License & Third-Party Notices

- **Code License**: This repository is released under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Base Model Terms (Gemma / PaliGemma)**: Pretrained PaliGemma / Gemma weights used with OpenPI π0.5 are **not** bundled here and are governed by Google's **Gemma Terms of Use** ([third_party/openpi/LICENSE_GEMMA.txt](third_party/openpi/LICENSE_GEMMA.txt)).
- **Optional & Runtime Copyleft Dependencies** (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details):
  - **Ultralytics (`ultralytics`, AGPL-3.0)** is an **optional perception backend** imported lazily only when `bkfs_vision_mode = "lingbot_yolo26"`. Commercial/closed-source deployments that cannot comply with AGPL-3.0 can switch to `"bkfs_vision_mode": "lingbot"` (Apache-2.0) or disable depth completion via `X1_LINGBOT_DEPTH_ENABLE=0`.
  - **PyQt5 (`GPL-3.0`)** is a runtime dependency of the optional desktop GUIs (`x1_data_collection`, `trajectory_editor`, `x1_inference`). Closed-source GUI redistribution must comply with GPL-3.0, use a commercial PyQt5 license, or port GUI bindings to `PySide6` (LGPL-3.0).

---

## 📖 Citation

If you find **Bimanual-π** helpful in your robotics research or engineering workflow, please consider citing:

```bibtex
@misc{bimanual_pi_2026,
  title        = {Bimanual-$\pi$: An End-to-End Open-Source VLA Engineering Stack for Long-Horizon Bimanual Manipulation},
  author       = {Bimanual-$\pi$ Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/loulouzy/Bimanual-Pi}}
}
```

---

## 🤝 Contributors

<p>
  <a href="https://github.com/loulouzy" title="@loulouzy · Developer and maintainer"><img src="docs/media/contributors/loulouzy.svg" width="64" height="64" alt="@loulouzy" /></a>
  <a href="https://github.com/Aero-ee" title="@Aero-ee · Contributor"><img src="docs/media/contributors/Aero-ee.svg" width="64" height="64" alt="@Aero-ee" /></a>
  <a href="https://github.com/fingt" title="Fan Xuyang (@fingt) · Contributor"><img src="docs/media/contributors/fingt.svg" width="64" height="64" alt="Fan Xuyang (@fingt)" /></a>
  <a href="https://github.com/aoshi2002" title="@aoshi2002 · Contributor"><img src="docs/media/contributors/aoshi2002.svg" width="64" height="64" alt="@aoshi2002" /></a>
</p>

---

## 🤝 Acknowledgements

Special thanks to [可lip](https://www.douyin.com/user/MS4wLjABAAAAOLrN9mvM9He6YnJ7OuBxGhdPUwzO-naRnuZivEo-HOY) for sharing their work on Douyin.

Built upon the open-source contributions of [OpenPI](https://github.com/Physical-Intelligence/openpi), [π*₀.₆ / RECAP](https://www.pi.website/blog/pistar06), [LeRobot](https://github.com/huggingface/lerobot), [LingBot-Depth](https://github.com/Robbyant/lingbot-depth), [Ruckig](https://github.com/pantor/ruckig), and [AgileX Piper](https://github.com/agilexrobotics/piper_ros).

---

<a id="fast-rua"></a>
<details>
<summary><strong>🥚 Easter egg · Fast-RUA on the real robot (click to reveal)</strong></summary>

<p align="center">
  <a href="docs/media/fast-rua.mp4"><img src="docs/media/fast-rua.webp" width="576" alt="Fast-RUA bimanual robot demo at 2× speed" /></a>
  <br />
  <sub>2× preview · <a href="docs/media/fast-rua.mp4">Watch at normal speed (55.4 s, 720p, no audio)</a></sub>
</p>

**[Fast-RUA model inputs and outputs by turn (offline HTML in Chinese, ~9 MB)](docs/fast-rua.html)**

Download the HTML from the file page and open it in a browser. The report includes the task prompt, head-camera observations, generated Python code and execution results across 12 turns. Follow turns 2–6 to match the video from approach through pouring and placement. Later turns show what happened after the clip ends.

</details>
