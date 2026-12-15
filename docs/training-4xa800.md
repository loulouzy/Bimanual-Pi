<div align="center">

# 🏋️ 8×/4×/1×A800 训练、阶段局部接管 DAgger 与 RECAP 数据飞轮指南

**以双臂倒苏打水三阶段配套任务为例：~40–60 条高质量分阶段示教 + ~60 条实机 Rollout / 阶段局部接管数据，基于最新 8×A800 FP32 主权重实训配方（含 4×A800 / 单卡推荐缩放）完成端到端迭代**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="#1-基线训练841a800-分阶段提示词-fp32-主权重-π05">8×/4×/1×A800 基线训练</a> •
  <a href="#2-阶段局部状态接管另类-dagger">阶段局部接管 DAgger</a> •
  <a href="#3-π06-recap-优势条件化后训练">RECAP 后训练</a> •
  <a href="#4-部署核对与离线测试">部署与测试</a>
</p>

</div>

---

## 1. 基线训练：8×/4×/1×A800 分阶段提示词 FP32 主权重 π0.5

### 1.1 推荐数据规模与格式
- **推荐规模**：**~40–60 条高质量双臂倒苏打水示教**（30 Hz 三视角 224×224 H.264 + 14D 绝对关节/夹爪状态与动作；整段任务指令 `Pour the soda water into the cup using both arms.`）。
- **核心秘诀（分阶段提示词）**：不要对整条长程轨迹使用同一句任务指令。先通过 [auto_segment.py](../x1_data_collection/auto_segment.py) 与 [轨迹剪辑台](../trajectory_editor/README.md) 按因果信号自动切分 **3 个语义阶段**（方法论见 [long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)），导出为带逐帧阶段提示词的 LeRobot v2.1 数据集：
  1. `grasp_soda_and_cup`：`[both arms] grasp the soda water with the left hand and the cup with the right hand`
  2. `pour_soda_water`：`[both arms] lift both and pour the soda water into the cup`
  3. `place_soda_and_cup`：`[both arms] place the cup on the tray, put the soda water back on the left, and return`

### 1.2 最新 8×A800 实训基准超参与多卡/单卡推荐缩放

#### 基准实训超参（8 × NVIDIA A800 80 GB）

| 参数 | 最新实训配置 | 说明 |
| --- | --- | --- |
| **基准算力** | **8 × NVIDIA A800 (80 GB)** | `torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8`（8 卡自动启用 TF32 / cuDNN benchmark / `static_graph=True`） |
| **模型与动作窗** | π0.5 PyTorch 基座，BF16 前反向，`action_horizon = 50`，`discrete_state_input = True` | 训练器：[train_sft_fp32.py](../pi05_train_code/experiments/train_sft_fp32.py) · 启动脚本：[launch_soda_water_sft_fp32.sh](../pi05_train_code/launch_soda_water_sft_fp32.sh) |
| **批量大小** | 全局 **`batch_size = 256`**（每卡 `32`） | 见下表 4 卡与单卡推荐缩放 |
| **步数与学习率** | **`30,000` 步**；Warmup **`1,000`**；Peak LR **`2.5e-5`** → 余弦衰减至 **`2.5e-6`** | 每 `5,000` 步保存一次（`5k..30k`），`--save-optimizer latest` 仅保留最新步优化器分片节省磁盘 |
| **优化器与精度** | **ZeRO-1 分片 FP32 主权重 AdamW**（`betas=(0.9, 0.95)`, `eps=1e-8`, `wd=1e-10`, grad clip `1.0`） | 彻底避免 `2.5e-5 → 2.5e-6` 小学习率下纯 BF16 权重更新被舍入吞噬 |
| **两项关键工程开关** | **`--disable-base-geo-aug`** + **`--avoid-nested-checkpoint`** | 1) 禁用头部主视角 `base_0_rgb` 随机裁剪/旋转（仅保留亮度/对比度/饱和度增强），保护 3D 空间几何与 BKFS 对齐；2) 消除外层冗余嵌套 checkpoint，每步单层前向由 **53 次降至 36 次**，梯度完全等价 |
| **数据加载与显存** | `num_workers = 4`，`seed = 42`，`PYTORCH_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"` | 保持 X1 原始 14D 绝对关节（rad）与绝对夹爪（0–1），`adapt_to_pi = False` |

#### 不同卡数推荐配置（A800 / A100 80 GB）

| 算力规模 | 每卡 Batch | 全局 Batch | 训练步数 | 启动参数 | 说明 |
| --- | :---: | :---: | :---: | --- | --- |
| **8 × A800 (80 GB)** *(基准实训)* | **`32`** | **`256`** | **`30,000`** | `NPROC=8 BATCH_SIZE=256 STEPS=30000` | 与最新提交的倒苏打水实训完全一致 |
| **4 × A800 (80 GB)** *(四卡推荐)* | **`64`** | **`256`** | **`30,000`** | `NPROC=4 BATCH_SIZE=256 STEPS=30000` | 保持与 8 卡完全相同的全局 `256` 批量与 `30k` 步数，配合 `--avoid-nested-checkpoint` 充分利用 80 GB 显存 |
| **1 × A800 (80 GB)** *(单卡推荐)* | **`32` 或 `64`** | **`32` 或 `64`** | **`30,000`** | `NPROC=1 BATCH_SIZE=64`（或 `32`）`STEPS=30000` | 单卡建议 `32` 或 `64` batch 跑满 `30k` 步（显存充裕优先 `64`，留余量选 `32`） |

### 1.3 启动命令

```bash
export PI05_TRAIN_ROOT="$HOME/pi05_train"
mkdir -p "$PI05_TRAIN_ROOT"/{code,data,models,assets/h50,checkpoints,logs}

# 1. 准备 OpenPI 源码与环境脚本（放入导出的数据集与 pi05_base_pytorch 基座）
cp -r third_party/openpi "$PI05_TRAIN_ROOT/code/openpi"
cp pi05_train_code/env_openpi.sh "$PI05_TRAIN_ROOT/"

# 2. 一键计算 H=50 归一化统计量并启动 FP32 主权重 SFT（默认 8xA800, global batch=256, 30k steps）
DATASET_DIR="$PI05_TRAIN_ROOT/data/lerobot_stage_soda_water" \
NPROC=8 BATCH_SIZE=256 STEPS=30000 \
  bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 4xA800 推荐（每卡 64 -> 全局 batch=256, 30k steps）：
# NPROC=4 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 单卡 A800 推荐（单卡 64 或 32 batch, 30k steps）：
# NPROC=1 BATCH_SIZE=64 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh
```

---

## 2. 阶段局部状态接管（另类 DAgger）

传统全段 DAgger 要求操作者接管全部自由度并重走整条长程任务，人力成本高且容易破坏原本已经很稳的阶段。本项目在推理台中内置了**按阶段触发的局部状态接管（Stage-Scoped Partial-State DAgger）**（实现见 [controller.py](../x1_inference/controller.py)）：

- **只接管瓶颈侧，其余自由度保持策略自主**：在双臂倒苏打水任务的 `grasp_soda_and_cup` 抓握瓶颈阶段，左臂继续由 π0.5（带 7D 左臂 RTC）自主抓取苏打水；操作者仅通过主臂接管右臂稳健抓取易变形水杯并抬稳，因果状态机检测到双侧抓稳且右臂平稳后立即自动切入 `pour_soda_water`，无缝交还给策略模型完成双臂倒水与 `place_soda_and_cup` 放杯归位。
- **因果审计与精准赋权**：
  - `RolloutRecorder` 精确记录每一帧的接管起止时间戳与实际 SDK 确认目标。
  - [export_rollouts.py](../x1_recap/export_rollouts.py) 自动将接管区间与对应 `grasp_soda_and_cup` 阶段求交，生成逐帧 `is_intervention` 标记写入 `recap_sidecar.parquet`。
  - 进入 RECAP 后，所有人工接管纠偏帧自动获得最高优先级的**正优势标签**，且含接管的混合回合在策略训练集中默认重复采样 `2×`，高效修复策略分布盲区。
- **推荐采集配比**：基线策略跑通后，建议再收集 **~60 条实机 Rollout**（混合自主成功、次优/失败案例以及约 1/3 的阶段局部接管回合），全部在 Rollout 剪辑台审阅打标后进入下节 RECAP。

---

## 3. π0.6-RECAP 优势条件化后训练

复现 Physical Intelligence 的 [RECAP 方法](https://www.pi.website/blog/pistar06)，在 4×A800 上把 **~40–60 条示教 + ~60 条实机 Rollout 与局部接管** 转化为三阶段正/负优势条件化 π0.5 策略：

### 算法流水线
1. **分阶段归一化回报**（[returns.py](../x1_recap/returns.py)）：成功段按剩余步数除以该阶段 $T_{\max}$（95% 分位，下限 90 帧）取负截断至 $[-1, 0]$；次优段额外扣 `0.25`；失败段全程 `-1`。
2. **分布状态价值模型**（[train_value_model.py](../x1_recap/train_value_model.py)）：用基线权重初始化 PaliGemma 主干 + 201 档 HL-Gauss 价值头，2 epoch 预测期望进展价值 $V(t)$。
3. **50 步进展优势与条件化标注**（[label_advantages.py](../x1_recap/label_advantages.py)）：计算 $A(t) = -50/T_{\max} + V(t+50) - V(t)$，按各阶段前 40% 校准阈值；人工接管帧与成功示教强制标正，失败/次优帧标负。
4. **FP32 分片主权重微调**（[fp32_master_optim.py](../x1_recap/fp32_master_optim.py) · [run_recap_train.py](../x1_recap/run_recap_train.py)）：每帧添加 `Advantage: positive. ` / `Advantage: negative. `（10% 概率丢弃条件），以 **FP32 分片主权重 AdamW** 避免 `1.5e-5` 小学习率下的 BF16 精度下溢。

### 4×A800 一键启动

```bash
# 1. 工作站导出已审阅的 Rollout（生成 LeRobot v2.1 + recap_sidecar.parquet）
python -m x1_recap.export_rollouts \
  --rollout-root ~/x1_data/rollouts \
  --editor-root "$HOME/x1_rollout_editor/replays" \
  --output /path/to/lerobot_recap_rollouts

# 2. 4xA800 训练机端到端编排（支持按产物断点续跑）
export PI05_TRAIN_ROOT="$HOME/pi05_train"
export PYTHONPATH="$PWD:$PWD/pi05_train_code/experiments${PYTHONPATH:+:$PYTHONPATH}"

X1_RECAP_EXP_NAME=x1_recap_soda_r1 \
X1_RECAP_NPROC=4 \
X1_RECAP_BATCH_SIZE=128 \
X1_RECAP_DEMO_DATA=/path/to/lerobot_stage_soda_water \
X1_RECAP_ROLLOUT_DATA=/path/to/lerobot_recap_rollouts \
X1_RECAP_INIT_CKPT=/path/to/x1_stage_soda_water/30000 \
  bash x1_recap/launch_recap_4xa800.sh
```

> 若仅需微调正/负阈值或次优策略，无需重跑 GPU 价值推理，可通过 `X1_RECAP_REUSE_PRED_VALUES=/path/to/recap_advantages.parquet` 在 CPU 秒级重标。

---

## 4. 部署核对与离线测试

交付推理机时保留 `<实验名>/<步数>/`、`assets/`、`SHA256SUMS` 与 `recap_profile.json`，推理台连接服务后会自动识别 `recap=true` 并为每条阶段提示词加上 `Advantage: positive. ` 前缀。

```bash
# 核对检查点完整性
(cd /path/to/checkpoint_step && sha256sum -c SHA256SUMS)

# 验证新录制 Rollout 中正优势提示词生效情况
jq -r 'select(.kind == "policy_observation") | .prompt | startswith("Advantage: positive. ")' \
  /path/to/rollout/events.jsonl | sort | uniq -c

# RECAP 离线单元测试
.venvs/x1-openpi-inference/bin/python -m pytest -q tests/x1_recap
```
