<div align="center">

<img src="docs/media/bimanual-hero.jpg" alt="Bimanual-π Bimanual Manipulation Stack" width="100%" />

# 🤖 Bimanual-π

**面向真实长程双臂操作的端到端开源 VLA 工程全栈：分阶段提示词 + 因果状态机 · 阶段局部接管 DAgger · 轨迹剪辑与数据飞轮 · 8×/4×/1×A800 FP32 主权重 π0.5/RECAP 配方 · 50 Hz RTC + Ruckig + BKFS 实机闭环**

<p align="center">
  <b>简体中文</b> | <a href="README_en.md">English</a>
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
  <a href="#-官方配套任务双臂倒苏打水">配套任务</a> •
  <a href="#-七大核心工程贡献">核心贡献</a> •
  <a href="#-全栈推荐配置速查">推荐配置</a> •
  <a href="#-系统架构与流程">系统架构</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-桌面-gui-工具套件">GUI 套件</a> •
  <a href="#-仓库结构">仓库结构</a> •
  <a href="#-开源协议与合规说明">协议说明</a>
</p>

</div>

---

> **为什么开源这个项目？**
> 把一个 VLA 模型从论文权重真正搬上**双臂真机**并稳定跑通**多阶段长程任务**，真正的门槛往往不在模型结构本身，而在一整套工程闭环：**怎么用少量数据（~40–60 条示教）跑通基线？怎么切分长程阶段而不让策略“失忆”？怎么在不打断整条任务的前提下做局部纠偏（DAgger）？怎么消除实机抖动与换块跳变？怎么在不重新训练的情况下让冻结 VLA 泛化到移动目标与大范围空间偏移？**
>
> **Bimanual-π** 以 **双臂倒苏打水（Bimanual Pouring Soda Water）** 为官方配套任务，完整开源这套经过真机验证的全栈流程、桌面工具链（含开源轨迹剪辑台与可用片段自动分段）、4×A800 训练配方与 50 Hz 实机推理最佳实践，方便直接迁移到你的双臂操作任务。

---

## 🥤 官方配套任务：双臂倒苏打水

> 整段英文任务指令（14D 双臂）：**`Pour the soda water into the cup using both arms.`**

### 双臂倒苏打水实机推理对比

| **1 · 原始 VLA 模型（基线）** | **2 · VLA + 推理侧优化** | **3 · VLA + 推理侧优化 + BKFS** |
| :---: | :---: | :---: |
| [![原始 VLA 模型（基线）](docs/media/vla-baseline.webp)](docs/media/vla-baseline.mp4) | [![VLA + 推理侧优化](docs/media/vla-optimized.webp)](docs/media/vla-optimized.mp4) | [![VLA + 推理侧优化 + BKFS](docs/media/vla-bkfs.webp)](docs/media/vla-bkfs.mp4) |
| [41.4 秒 · MP4](docs/media/vla-baseline.mp4) | [32.3 秒 · MP4](docs/media/vla-optimized.mp4) | [31.4 秒 · MP4](docs/media/vla-bkfs.mp4) |

动图以 2 倍速播放，点击画面可查看完整的 720p 原速视频。

**实机表现对比**

1. **原始 VLA 模型**在接近目标和抓取时抖动严重，双臂动作断续。
2. **加入推理侧优化后**，双臂运动明显更平滑，但夹爪闭合时仍有位置偏差，抓取不够准确。
3. **进一步加入 BKFS 后**，夹爪能更准确地对准目标，同时保持动作平滑。在这三段演示中，第三组的综合表现最好。

以上观察仅针对这三次实机演示。表中时长为视频长度，建议播放原速视频对比抖动和抓取位置。

### 遥操数据采集

<p align="center">
  <a href="docs/media/soda-water-collection-demo.mp4">
    <img src="docs/media/soda-water-collection-demo.webp" alt="真机遥操数采演示：双臂倒苏打水（2× 预览）" width="88%" />
  </a>
  <br />
  <sub><b>真机遥操数采实拍演示（2× 动图预览）</b> · 点击画面或 <a href="docs/media/soda-water-collection-demo.mp4">查看完整 720p 原速 MP4 视频</a></sub>
</p>

### 任务阶段划分

<p align="center">
  <img src="docs/media/stages-concept.jpg" alt="双臂倒苏打水三阶段分解示意" width="88%" />
</p>

双臂倒苏打水任务完整覆盖了**双臂并行抓握**（左臂抓硬质苏打水瓶 + 右臂轻抓易变形塑料杯，支持任意先后抓握顺序）、**悬空协同对准倾倒**以及**托盘放杯与苏打水归位**。离线自动分段（[auto_segment.py](x1_data_collection/auto_segment.py)）与在线因果状态机（[stage_tracker.py](x1_inference/stage_tracker.py)）均基于 40 条真实 Quanta X1 双臂倒苏打水示教完成实测标定：

| 阶段 | 逐帧阶段提示词（Per-Frame Stage Prompt） | 因果进出判据 | BKFS / 阶段局部接管 |
| --- | --- | --- | --- |
| **1. `grasp_soda_and_cup`** | `[both arms] grasp the soda water with the left hand and the cup with the right hand` | 双侧夹爪锁存屏障：左爪（`>0.55` → `[0.15, 0.45)`）与右爪（`>0.60` → `[0.15, 0.50)`）按任意顺序完成张开并稳态闭合 | BKFS `grasp_right_pregrasp`（杯子标称 `[0.733, -0.243, 0.194] m`）**或** 右臂 Partial-State DAgger 接管 |
| **2. `pour_soda_water`** | `[both arms] lift both and pour the soda water into the cup` | 左腕滚转 `L_J6` 达到峰值 `>= 0.80 rad` 后回正至 `< 0.30 × peak`（支持可选高位保持超时兜底） | BKFS `bimanual_pour_relative`（实测标定偏移 `L−R = [0.021, 0.076, 0.135] m`） |
| **3. `place_soda_and_cup`** | `[both arms] place the cup on the tray, put the soda water back on the left, and return` | 跟踪托盘放杯释放（`R_GRIP > 0.60`, `R_J1 >= 0.15`）与左侧苏打水释放（`L_GRIP > 0.44`, `L_J1 >= -0.18`） | 100% 直通原策略 |

- **离线可用片段自动切分**：采集保存「可用」示教时自动触发（`collector.py`），在 40 条真机示教上达到 **40/40 零失败、零硬报警**（阶段中位时长 `10.0 s / 15.3 s / 7.9 s`）。
- **在线因果状态机实测评估**（`python -m x1_inference.stage_tracker_eval`）：**40/40** 单调完成与双释放、**99.17%** 平均逐帧一致率（中位数 **99.35%**），阶段切分延迟中位数 `+0.17 s`（`pour_soda_water`）与 `+0.07 s`（`place_soda_and_cup`）。

---

## ✨ 七大核心工程贡献

| # | 核心模块 | 解决的真机痛点与设计思路 | 关键入口 |
| :---: | --- | --- | --- |
| **1** | **🧭 分阶段提示词 + 因果状态机** | 长程多步骤任务用单句整段 Prompt 极易混淆进度。离线基于关节/夹爪因果信号自动切分双臂倒苏打水三阶段；在线由 `StageTracker + StageHarness` 实时驱动逐帧提示词切换与超时报警。 | [stage_tracker.py](x1_inference/stage_tracker.py) · [auto_segment.py](x1_data_collection/auto_segment.py) · [long-horizon-stage-segmentation ↗](https://github.com/loulouzy/long-horizon-stage-segmentation) |
| **2** | **🤝 阶段局部状态接管（另类 DAgger）** | 针对双臂倒苏打水 `grasp_soda_and_cup` 抓杯瓶颈阶段，提供**单侧手臂实时人工接管**（右臂主臂接管抓取易变形水杯，左臂仍由 π0.5 + 7D RTC 自主抓苏打水）。系统自动记录接管时间戳并与阶段区间求交，在后续 RECAP 微调中对纠偏动作精准赋正权，无需重采整条任务。 | [controller.py](x1_inference/controller.py) · [export_rollouts.py](x1_recap/export_rollouts.py) · [docs/training-4xa800.md](docs/training-4xa800.md#2-阶段局部状态接管另类-dagger) |
| **3** | **🔄 轻量数据飞轮（~40–60 + ~60 范式）** | 推荐 **~40–60 条高质量分阶段示教** 起步训出基线策略，再采集 **~60 条实机 Rollout（含阶段局部接管与失败/次优案例）**，经剪辑台审阅打标后进入 **π0.6-RECAP** 优势条件化微调，低成本完成闭环跃升。 | [docs/training-4xa800.md](docs/training-4xa800.md) · [x1_recap/README.md](x1_recap/README.md) |
| **4** | **✂️ 全栈开源桌面工具链（含剪辑台）** | 提供完整 PyQt5 原生桌面工具：**跨本体遥操 & MuJoCo 仿真** → **30 Hz 因果同步三视角采集台** → **多轨道轨迹剪辑台 & Rollout 复盘台**（实测/目标双曲线对照、分块删段、一键导出标准 LeRobot v2.1）。 | [x1_data_collection/README.md](x1_data_collection/README.md) · [trajectory_editor/README.md](trajectory_editor/README.md) · [piper_x1_teleop/README.md](piper_x1_teleop/README.md) |
| **5** | **🏋️ 8×/4×/1×A800 FP32 主权重 π0.5 & RECAP 配方** | 开源最新实训的 **8×A800 (80 GB)** 全参 SFT 配方（全局 `batch=256`、`30k` 步、**ZeRO-1 分片 FP32 主权重 AdamW**、禁用主视角几何增强 `--disable-base-geo-aug`、单层梯度检查点 `--avoid-nested-checkpoint` 53→36 次层前向），并给出 **4×A800（每卡 64、全局 256）** 与 **单卡（32/64、30k 步）** 推荐配置及 RECAP 一键编排。 | [launch_soda_water_sft_fp32.sh](pi05_train_code/launch_soda_water_sft_fp32.sh) · [train_sft_fp32.py](pi05_train_code/experiments/train_sft_fp32.py) · [launch_recap_4xa800.sh](x1_recap/launch_recap_4xa800.sh) |
| **6** | **⚡ 50 Hz RTC + Ruckig 平滑实机执行** | 开箱即用的推理控制栈：`inpaint` RTC 实时动作分块与自动恢复、动作块去尖峰 + 三次 B 样条 + 阶段入场防弹弓桥接、Ruckig 在线时间最优平滑规划与界内制动认证、5 s 本地策略冷启动。 | [x1_inference/README.md](x1_inference/README.md) · [recommended_bimanual_rtc_bkfs.json](x1_inference/presets/recommended_bimanual_rtc_bkfs.json) |
| **7** | **🎯 BKFS 零重训空间引导** | 不重训模型、不对 VLA 反向传播：在 π0.5 去噪后半段（$t \le 0.5$）用单核 Triton FK+DGN（`< 1 ms`）注入 RGB-D 目标位姿、防撞 Standoff 路径与双臂相对偏移约束。消融实验与 RoboTwin 2.0 基准复现代码已在 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** 开源。 | [docs/bkfs.md](docs/bkfs.md) · [x1_probes/README.md](x1_probes/README.md) |

---

## 📋 全栈推荐配置速查

> 如果你想把这套流程迁移到自己的双臂长程任务，下面是一套经过真机反复打磨的**推荐默认配置**，可直接作为第一版基线：

### 1. 数据规模与数据飞轮建议

| 阶段 | 推荐数据规模 | 采集与标注要点 |
| --- | --- | --- |
| **Round 0 · 基线示教** | **~40–60 条高质量示教** | 30 Hz 因果对齐三视角（头 + 左腕 + 右腕），可用片段保存后自动切分三阶段（`grasp_soda_and_cup` → `pour_soda_water` → `place_soda_and_cup`），在剪辑台复核后导出 LeRobot v2.1（224×224 H.264） |
| **Round 1 · 实机闭环飞轮** | **~60 条实机 Rollout + 阶段局部接管** | 保留自主成功、次优、失败以及 `grasp_soda_and_cup` 抓杯瓶颈阶段的**单侧人工接管（Partial-State DAgger）**回合；在 Rollout 剪辑台分阶段评定质量后送入 RECAP |

### 2. 训练与后训练推荐超参（8× / 4× / 1× A800 80 GB）

| 配置项 | 基线 π0.5 分阶段 SFT（`pi05_x1_stage_soda_water`，8×A800 基准实训） | π0.6-RECAP 优势条件化后训练（`pi05_x1_recap_r1`） |
| --- | --- | --- |
| **基准算力** | **8 × A800 (80 GB)**（每卡 `32`、全局 `256`），`launch_soda_water_sft_fp32.sh` | **4–8 × A800 (80 GB)**，`launch_recap_4xa800.sh` |
| **多卡/单卡推荐** | **4×A800**：**每卡 `64`（全局 `256`、`30,000` 步）** · **单卡 A800**：**单卡 `32` 或 `64`（`30,000` 步）** | 价值模型 `batch = 128`（2 epoch）；策略 `batch = 128`（或 `256`） |
| **模型与动作窗** | π0.5 PyTorch BF16 前反向，`action_horizon = 50`，`discrete_state_input = True` | 从基线检查点热启动；价值模型用 PaliGemma 201 档 HL-Gauss |
| **步数与学习率** | **`30,000` 步**（每 `5,000` 步保存，`--save-optimizer latest`），Warmup `1,000`，Peak LR **`2.5e-5`** → 余弦衰减至 **`2.5e-6`** | `10,000` 步（`bs=256` 时 `5,000` 步），Peak LR `1.5e-5` → `1.5e-6` |
| **优化器与关键技巧** | **ZeRO-1 分片 FP32 主权重 AdamW**（`betas=(0.9,0.95)`, `wd=1e-10`, clip `1.0`）+ **`--disable-base-geo-aug`** + **`--avoid-nested-checkpoint`**（`num_workers=4`） | **ZeRO-1 分片 FP32 主权重 AdamW**（`X1_RECAP_FP32_MASTER=1`）+ 接管回合 `2×` 采样 + `10%` 无条件丢弃 |

完整 8× / 4× / 1× A800 命令与原理见 **[docs/training-4xa800.md](docs/training-4xa800.md)**。

### 3. 实机推理推荐配置（预设文件：[recommended_bimanual_rtc_bkfs.json](x1_inference/presets/recommended_bimanual_rtc_bkfs.json)）

| 模块 | 推荐参数 | 作用 |
| --- | --- | --- |
| **RTC 实时动作分块** | `fps = 50`, `command_fps = 50`, `rtc_method = inpaint`, `rtc_execute_steps = 20`, `rtc_blend_ms = 680`, `denoise_steps = 10` | 零额外耗时冻结已执行前缀，换块接缝误差为 0，失配时自动退回并恢复 |
| **动作块整形** | `condition_chunks = true`, `blend_chunks = true`, `track_velocity = true` | 消除孤立毛刺、三次 B 样条平滑（偏差 $\le 0.025\text{ rad}$）与阶段切换防弹弓桥接 |
| **Ruckig 在线平滑** | `v = 1.5 rad/s`, `a = 7.5 rad/s²`, `j = 75 rad/s³`, `joint_limit_inset = 0.055 rad` | 完整多项式路径与界内制动实时预检，安全且丝滑 |
| **BKFS 空间引导** | `bkfs_mode = bkfs_t05` ($t \le 0.5$), `bkfs_vision_mode = lingbot_yolo26` *（或纯 `lingbot`）*, `bkfs_live_track = true`, `bkfs_standoff = true` | `< 1 ms` 单核 Triton DGN + 4 Hz 目标 3D 定位 + 防撞 Standoff + 双臂相对对齐 *（注意：可选 YOLO 后端依赖 AGPL-3.0 `ultralytics`，商业闭源可改用纯 `lingbot`）* |
| **阶段局部接管** | 在推理台阶段面板开启单侧主臂接管开关（与 BKFS 互斥） | 采集瓶颈阶段的 Partial-State DAgger 纠偏数据 |

---

## 🏗️ 系统架构与流程

### 1. 硬件拓扑与端到端闭环

<p align="center">
  <img src="docs/architecture/deployment.webp" alt="系统部署拓扑" width="90%" />
</p>

### 2. 分阶段提示词 + 因果状态机推理闭环

<p align="center">
  <img src="docs/architecture/inference.webp" alt="分阶段提示词 + 因果状态机推理闭环" width="90%" />
</p>

### 3. BKFS 零重训空间引导

<p align="center">
  <img src="docs/architecture/bkfs.webp" alt="BKFS 零重训空间引导原理图" width="90%" />
</p>

<details>
<summary><b>展开查看：示教剪辑到 LeRobot v2.1 训练集链路图</b></summary>
<br />
<p align="center">
  <img src="docs/architecture/dataset.webp" alt="从示教到训练集" width="88%" />
</p>
</details>

---

## 🚀 快速开始

> 首次接触可在任意 **Linux 工作站** 直接跑通 Step 0 的零硬件冒烟验证。完整分步教程见 [docs/getting-started.md](docs/getting-started.md)。

### Step 0 · 克隆仓库与零硬件离线冒烟验证

```bash
git clone https://github.com/loulouzy/Bimanual-Pi.git && cd Bimanual-Pi

# 确认基础桌面/科学计算依赖并安装 MCAP+Zstd 存储支持
/usr/bin/python3 -c 'from PyQt5 import QtWidgets; import numpy, scipy, cv2, PIL, pytest'
./x1_data_collection/install_storage_deps.sh

# 无需真机或 GPU：验证倒苏打水自动分段、剪辑导出计划与在线因果状态机
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest -q \
  tests/x1_data_collection \
  tests/x1_collection/test_soda_water_editor_integration.py \
  tests/x1_inference_stage/test_stage_tracker.py
```

### Step 1 · 采集 ~40–60 条倒苏打水示教并剪辑导出 LeRobot v2.1

```bash
# 1) 启动三视角同步采集台（W 开始 / A 成功 / S 次优 / D 不可用）
./x1_data_collection/launch.sh

# 2) 打开轨迹剪辑台：复核自动切分的三阶段标签、Ctrl+S 保存并标记已审阅
./x1_data_collection/launch_editor.sh

# 3) 生成导出计划并转换标准 LeRobot v2.1 (224x224 H.264)
/usr/bin/python3 -m x1_data_collection.export_edited \
  --source-root ~/x1_data/demos --replays "$HOME/x1_trajectory_editor/replays" --plan-only /tmp/plan.json
.venvs/x1-openpi-export/bin/python -m x1_data_collection.export_edited \
  ~/x1_data/lerobot_stage_soda_water --plan /tmp/plan.json --repo-id local/x1_stage_soda_water
```

### Step 2 · 启动 FP32 主权重基线 π0.5 训练（8× / 4× / 1× A800）

```bash
export PI05_TRAIN_ROOT="$HOME/pi05_train"
mkdir -p "$PI05_TRAIN_ROOT"/{code,data,models,assets/h50,checkpoints,logs}
cp -r third_party/openpi "$PI05_TRAIN_ROOT/code/openpi"
cp pi05_train_code/env_openpi.sh "$PI05_TRAIN_ROOT/"

# 基准实训 8x A800 (80 GB)：每卡 32 -> 全局 batch 256，30,000 步
NPROC=8 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 4x A800 (80 GB) 推荐：每卡 64 -> 全局 batch 256，30,000 步
# NPROC=4 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 单卡 A800 (80 GB) 推荐：单卡 batch 64（或 32），30,000 步
# NPROC=1 BATCH_SIZE=64 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh
```

### Step 3 · 启动 50 Hz RTC + Ruckig + BKFS 实机推理与局部接管

```bash
# 使用推荐预设副本启动推理控制台
cp x1_inference/presets/recommended_bimanual_rtc_bkfs.json my_run.local.json
./x1_inference/launch.sh --settings-file my_run.local.json

# 复盘实机 Rollout 并按阶段打标
./x1_inference/launch.sh --rollouts
```

### Step 4 · 收集 ~60 条 Rollout / 局部接管数据并启动 4×A800 RECAP 迭代

```bash
# 1) 工作站导出已审阅的 Rollout（自动合并 grasp_soda_and_cup 局部接管时间戳）
python -m x1_recap.export_rollouts \
  --rollout-root ~/x1_data/rollouts \
  --editor-root "$HOME/x1_rollout_editor/replays" \
  --output ~/x1_data/lerobot_recap_rollouts

# 2) 4xA800 训练机一键运行 RECAP（合并 → 价值模型 → 优势标注 → FP32 主权重条件化微调）
X1_RECAP_DEMO_DATA=/path/to/lerobot_stage_soda_water \
X1_RECAP_ROLLOUT_DATA=/path/to/lerobot_recap_rollouts \
X1_RECAP_INIT_CKPT=/path/to/x1_stage_soda_water/30000 \
  bash x1_recap/launch_recap_4xa800.sh
```

---

## 🖥️ 桌面 GUI 工具套件

| 数据采集台（`./x1_data_collection/launch.sh`） | 轨迹剪辑台（`./x1_data_collection/launch_editor.sh`） |
| :---: | :---: |
| ![数据采集台](docs/media/gui/data-collection.png) | ![轨迹剪辑台](docs/media/gui/demonstration-editor.png) |
| **推理控制台 + BKFS 面板（`./x1_inference/launch.sh`）** | **Rollout 复盘与阶段打标（`--rollouts`）** |
| ![推理控制台](docs/media/gui/inference-console.png) | ![Rollout 复盘](docs/media/gui/rollout-review.png) |

---

## 📂 仓库结构

```text
Bimanual-Pi/
├── 📄 LICENSE                   # Apache-2.0 开源协议
├── 📄 README.md                 # 项目总览与全栈推荐配置（简体中文，默认）
├── 📄 README_en.md              # 英文版项目总览与全栈推荐配置
├── 📄 THIRD_PARTY_NOTICES.md    # 第三方组件授权、Gemma 条款与可选 AGPL/GPL 提示
├── 📂 .github/workflows/ci.yml  # 零硬件离线 GitHub Actions CI
├── 📂 docs/                     # 深度工程文档、架构图与演示媒体
│   ├── getting-started.md       #   从零复现分步指南
│   ├── training-4xa800.md       #   8×/4×/1×A800 FP32 主权重 π0.5、阶段局部接管 DAgger 与 RECAP 手册
│   ├── bkfs.md                  #   BKFS 零重训空间引导原理与仓库边界说明
│   ├── pi05-rtc-inference.md    #   同步执行与 RTC 实时动作分块对照分析
│   ├── architecture.md          #   跨本体主从控制算法与通信链路
│   └── robot-home.md            #   归位后端与机器人端厂商脚本边界说明
├── 📂 piper_x1_teleop/          # 🕹️ Piper → X1 跨本体双臂遥操、Ruckig 与 MuJoCo 仿真
├── 📂 x1_data_collection/       # 📹 30 Hz 因果三视角采集、MCAP 压缩、自动分段与 LeRobot 导出
├── 📂 trajectory_editor/        # ✂️ 开源 PyQt5 轨迹剪辑与 Rollout 多轨道复盘台
├── 📂 pi05_train_code/          # 🧠 4×A800 分阶段训练实验配置与统计脚本
├── 📂 x1_recap/                 # 🔄 π0.6-RECAP 价值模型、优势标注与 4×A800 编排脚本
├── 📂 x1_inference/             # 🤖 50 Hz RTC + Ruckig + 因果状态机 + 局部接管 DAgger 推理台
├── 📂 x1_probes/                # 🎯 BKFS 实机流引导运行时、单核 Triton DGN 与 RGB-D 3D 定位
├── 📂 third_party/              # 📦 单一来源上游快照（OpenPI / LingBot-Depth）
└── 📂 tests/                    # 🧪 1,100+ 项离线单元测试（零硬件依赖）
```

**相关生态仓库**：
- 🧩 **[long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)** — 长程操作任务逐帧阶段提示词设计与因果自动切分方法
- 🎯 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)**（已开源）— 提供 BKFS 消融实验、RoboTwin 2.0 基准复现代码和配对统计分析工具。本仓库的 [`x1_probes/`](x1_probes/README.md) 专注于实机运行时与 MuJoCo 联调。

---

## 🧪 离线测试

```bash
# 1. 工作站环境：采集、自动切分、状态机、控制器、Ruckig 与阶段局部接管
QT_QPA_PLATFORM=offscreen x1_inference/.venv/bin/python -m pytest -q \
  tests/x1_collection tests/x1_data_collection tests/x1_inference tests/x1_inference_stage

# 2. 推理/训练环境（PyTorch + Triton）：BKFS、单核 DGN、RTC 采样与 RECAP
.venvs/x1-openpi-inference/bin/python -m pytest -q \
  tests/x1_inference/test_bkfs_integration.py tests/x1_probes tests/x1_recap

# 3. 跨本体遥操、MuJoCo 仿真与轨迹剪辑台离线回归
piper_x1_teleop/.venv/bin/python -m pytest -q piper_x1_teleop/tests
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest -q trajectory_editor/tests
```

---

## 📜 开源协议与合规说明

- **本仓代码协议**：采用 **Apache License 2.0**（详见 [LICENSE](LICENSE)）。
- **底模权重条款（Gemma / PaliGemma）**：π0.5 所依赖的 PaliGemma / Gemma 预训练权重不随本仓库分发，下载、微调或再分发衍生权重均受 Google **Gemma Terms of Use** 约束（详见 [third_party/openpi/LICENSE_GEMMA.txt](third_party/openpi/LICENSE_GEMMA.txt)）。
- **可选与运行时传染性协议提示**（详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：
  - **Ultralytics (`ultralytics`, AGPL-3.0)** 仅作为 BKFS 视觉定位的可选感知后端（`bkfs_vision_mode = "lingbot_yolo26"` 时延迟导入）。商业闭源部署若无法满足 AGPL-3.0 要求，可将预设切换为纯 `"lingbot"`（Apache-2.0）或设置 `X1_LINGBOT_DEPTH_ENABLE=0`。
  - **PyQt5 (`GPL-3.0`)** 为可选桌面 GUI 的运行依赖（未打包入仓库）。商业闭源分发 GUI 时需遵守 GPL-3.0、获取商业授权，或自行切换至 `PySide6`（LGPL-3.0）；无界面训练/推理/BKFS/RECAP 模块不依赖 PyQt5。

---

## 📖 引用

如果 **Bimanual-π** 对你的双臂机器人研究或工程落地有所帮助，欢迎引用：

```bibtex
@misc{bimanual_pi_2026,
  title        = {Bimanual-$\pi$: An End-to-End Open-Source VLA Engineering Stack for Long-Horizon Bimanual Manipulation},
  author       = {Bimanual-$\pi$ Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/loulouzy/Bimanual-Pi}}
}
```

---

## 🤝 贡献者

<p>
  <a href="https://github.com/loulouzy" title="@loulouzy · 项目开发与维护"><img src="docs/media/contributors/loulouzy.svg" width="64" height="64" alt="@loulouzy" /></a>
  <a href="https://github.com/Aero-ee" title="@Aero-ee · 贡献者"><img src="docs/media/contributors/Aero-ee.svg" width="64" height="64" alt="@Aero-ee" /></a>
  <a href="https://github.com/fingt" title="Fan Xuyang (@fingt) · 贡献者"><img src="docs/media/contributors/fingt.svg" width="64" height="64" alt="Fan Xuyang (@fingt)" /></a>
  <a href="https://github.com/aoshi2002" title="@aoshi2002 · 贡献者"><img src="docs/media/contributors/aoshi2002.svg" width="64" height="64" alt="@aoshi2002" /></a>
</p>

---

## 🤝 致谢

特别致谢抖音创作者 [可lip](https://www.douyin.com/user/MS4wLjABAAAAOLrN9mvM9He6YnJ7OuBxGhdPUwzO-naRnuZivEo-HOY) 的分享。

感谢 [OpenPI](https://github.com/Physical-Intelligence/openpi)、[π*₀.₆ / RECAP](https://www.pi.website/blog/pistar06)、[LeRobot](https://github.com/huggingface/lerobot)、[LingBot-Depth](https://github.com/Robbyant/lingbot-depth)、[Ruckig](https://github.com/pantor/ruckig) 与 [AgileX Piper](https://github.com/agilexrobotics/piper_ros) 社区的开源工作。

---

<a id="fast-rua"></a>
<details>
<summary><strong>🥚 彩蛋 · Fast-RUA 真机演示（点击展开）</strong></summary>

<p align="center">
  <a href="docs/media/fast-rua.mp4"><img src="docs/media/fast-rua.webp" width="576" alt="Fast-RUA 双臂真机演示，2 倍速预览" /></a>
  <br />
  <sub>2 倍速预览 · <a href="docs/media/fast-rua.mp4">观看原速视频（55.4 秒，720p，静音）</a></sub>
</p>

**[Fast-RUA 逐轮回顾 · 模型输入与输出（离线 HTML，约 9 MB）](docs/fast-rua.html)**

点击文件页右上角的下载按钮，用浏览器打开保存的 HTML。报告包含 12 轮任务输入、头部相机观测、模型生成的 Python 代码和执行返回。对照视频时，选第 2–6 轮查看双臂从接近目标到倾倒、放杯的过程。报告还保留了视频结束后的操作记录。

</details>
