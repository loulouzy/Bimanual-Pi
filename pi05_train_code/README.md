<div align="center">

# 🧠 π0.5 训练源码与 8×/4×/1×A800 分阶段 FP32 主权重配方（`pi05_train_code`）

**OpenPI PyTorch 源码快照与双臂倒苏打水三阶段 SFT（ZeRO-1 FP32 主权重 AdamW）训练模板**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="../docs/training-4xa800.md">完整训练与 RECAP 指南</a> •
  <a href="#双臂分阶段提示词训练参数">推荐训练参数</a> •
  <a href="#-一键复现命令">复现命令</a>
</p>

</div>

---

## 📂 目录布局

| 路径 | 作用 |
| --- | --- |
| `../third_party/openpi/` | 唯一规范的 OpenPI PyTorch 源码快照（训练与推理共用，锁定 LeRobot v2.1、`datasets 3.x` 与 Transformers 4.53.2 补丁） |
| `launch_soda_water_sft_fp32.sh` | 一键 H=50 统计量计算 + 多卡/单卡 DDP FP32 主权重 SFT 启动脚本（支持 `NPROC=8 / 4 / 1`） |
| `experiments/` | FP32 主权重训练器（`train_sft_fp32.py`）、OpenPI 入口与配置（`run_x1.py`、`x1_config.py`、`openpi_adapter.py`、`compute_x1_norms_stage.py`） |
| `env_openpi.sh` | 通用 PyTorch CUDA 环境变量模板（通过 `PI05_TRAIN_ROOT` 统一指定根目录） |

---

## 双臂分阶段提示词训练参数

以下参数同步自最新 **8×A800 (80 GB)** 双臂倒苏打水三阶段实训（`pi05_x1_stage_soda_water`），同时给出 **4×A800** 与 **单卡 A800** 推荐配比：

| 参数 | 基准实训配置（8×A800 80 GB） |
| --- | --- |
| **基准算力** | **8 × A800 (80 GB)**（每卡 `32` → 全局 `batch_size = 256`） |
| **四卡 / 单卡推荐** | **4 × A800**：**每卡 `64`（全局 `256`、`30,000` 步）** · **单卡 A800**：**单卡 `32` 或 `64`（`30,000` 步）** |
| **基座与精度** | π0.5 PyTorch 基座，BF16 前反向 + **ZeRO-1 分片 FP32 主权重 AdamW** |
| **模型输入** | 头部/左腕/右腕三路图像 + 逐帧三阶段提示词 + 离散化关节与夹爪状态（`discrete_state_input=True`） |
| **预测动作窗** | `action_horizon = 50`（30 Hz 约 1.67 s），每步 **14D 绝对关节与夹爪目标** |
| **步数与学习率** | **`30,000` 步**：前 `1,000` 步线性预热至 **`2.5e-5`**，余弦衰减至 **`2.5e-6`** |
| **优化器与裁剪** | `ShardedFP32MasterAdamW`（`betas=(0.9, 0.95)`，`eps=1e-8`，`weight_decay=1e-10`，grad clip `1.0`） |
| **关键工程开关** | `--disable-base-geo-aug`（禁用主视角几何裁剪/旋转，仅保留色彩增强）+ `--avoid-nested-checkpoint`（53→36 次层前向）+ `num_workers=4` |
| **检查点保存** | 每 `5,000` 步自动写出 `model.safetensors`、`metadata.pt`、`assets/.../norm_stats.json`、`SHA256SUMS` 与 `recap_profile.json`（`--save-optimizer latest`） |

### 逐帧阶段提示词的意义
将离线因果切分（见 [long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)）与剪辑台审阅后的三阶段区间（`grasp_soda_and_cup` → `pour_soda_water` → `place_soda_and_cup`）映射回每一帧（[stage_prompts.py](../x1_data_collection/stage_prompts.py)），让模型在长程任务每一步都明确当前子任务，避免单句整段 Prompt 引起的阶段循环或早切。

---

## 🚀 一键复现命令

```bash
export PI05_TRAIN_ROOT="$HOME/pi05_train"
mkdir -p "$PI05_TRAIN_ROOT"/{code,data,models,assets/h50,checkpoints,logs}

cp -r third_party/openpi "$PI05_TRAIN_ROOT/code/openpi"
cp pi05_train_code/env_openpi.sh "$PI05_TRAIN_ROOT/"

# 1) 基准 8x A800 (80 GB)：每卡 32 -> 全局 batch 256，30,000 步
NPROC=8 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 2) 推荐 4x A800 (80 GB)：每卡 64 -> 全局 batch 256，30,000 步
# NPROC=4 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 3) 推荐单卡 A800 (80 GB)：单卡 batch 64（或 32），30,000 步
# NPROC=1 BATCH_SIZE=64 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh
```

`train_sft_fp32.py` 已在每次保存步数目录时自动生成 `SHA256SUMS`，交付推理机前直接校验即可：

```bash
cd "$PI05_TRAIN_ROOT/checkpoints/pi05_x1_stage_soda_water/x1_stage_soda_water/30000"
sha256sum --check SHA256SUMS
```
