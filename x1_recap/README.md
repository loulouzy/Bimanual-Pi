<div align="center">

# 🔄 π0.6-RECAP 优势条件化后训练（`x1_recap`）

**在 4×A800 上将 ~40–60 条倒苏打水示教与 ~60 条实机 Rollout / 阶段局部接管（Partial-State DAgger）转化为三阶段正/负优势条件化 π0.5 策略**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="../docs/training-4xa800.md">4×A800 完整训练与 DAgger/RECAP 指南</a> •
  <a href="#-模块结构">模块结构</a> •
  <a href="#-4a800-快速运行">快速运行</a>
</p>

</div>

---

## 🧩 模块结构

| 文件 | 职责 |
| --- | --- |
| [export_rollouts.py](export_rollouts.py) | 将剪辑台审阅的 `x1_rollout_v1` 导出为 LeRobot v2.1 + `recap_sidecar.parquet`（自动求交阶段局部接管区间并生成逐帧 `is_intervention` 标记） |
| [merge_recap_dataset.py](merge_recap_dataset.py) | 硬链接合并基线示教与实机 Rollout，计算分阶段回报与时长尺度 $T_{\max}$ |
| [returns.py](returns.py) | 分阶段归一化回报、50 步进展优势 $A(t) = -50/T_{\max} + V(t+50) - V(t)$ 及各阶段正例阈值校准 |
| [value_model.py](value_model.py) · [value_dataset.py](value_dataset.py) · [train_value_model.py](train_value_model.py) | PaliGemma 201 档 HL-Gauss 分布状态价值模型与分层验证训练脚本 |
| [label_advantages.py](label_advantages.py) | 逐帧生成正/负优势查表（接管帧优先标正，混合接管回合默认 `2×` 采样），支持 CPU 复用 `pred_value` 秒级重标 |
| [openpi_recap_adapter.py](openpi_recap_adapter.py) · [fp32_master_optim.py](fp32_master_optim.py) · [run_recap_train.py](run_recap_train.py) | 条件化提示词适配器、FP32 分片主权重 AdamW 与多卡 DDP 微调入口 |
| [launch_recap_4xa800.sh](launch_recap_4xa800.sh) | 面向 **4×A800** 的四阶段端到端编排脚本（按产物自动断点续跑） |

---

## 🚀 4×A800 快速运行

```bash
# 1. 工作站导出已审阅的 Rollout 与阶段局部接管数据
python -m x1_recap.export_rollouts \
  --rollout-root ~/x1_data/rollouts \
  --editor-root "$HOME/x1_rollout_editor/replays" \
  --output /path/to/lerobot_recap_rollouts

# 2. 4xA800 训练机启动四阶段 RECAP 管线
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

离线单元测试：

```bash
.venvs/x1-openpi-inference/bin/python -m pytest -q tests/x1_recap
```
