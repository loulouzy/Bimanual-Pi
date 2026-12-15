# 从零复现长程双臂 VLA 闭环

这份指南以官方配套任务 **双臂倒苏打水（Pouring Soda Water）** 为例，演示如何从零走通 **示教采集（~40–60 条）→ 轨迹剪辑与三阶段因果自动切分 → 8×/4×/1×A800 FP32 主权重训练 π0.5 → 50 Hz RTC + Ruckig + BKFS 实机闭环 → 抓取阶段局部接管 DAgger 与 RECAP 迭代**。[项目总览](../README.md) · [8×/4×/1×A800 训练与 RECAP 指南](training-4xa800.md)

| 你手上有什么 | 从哪里开始 | 可以验证什么 |
| --- | --- | --- |
| 只有 Linux 工作站 | 第 1 节 | 用合成数据验证剪辑导出计划、在线因果状态机与 BKFS 集成测试 |
| 工作站 + 双主臂 + 双臂机器人与三路相机 | 第 2 节 | 录制示教，剪辑并导出带逐帧阶段提示词的 LeRobot v2.1 数据集 |
| 已有阶段数据集 + π0.5 基座 + 1/4/8×A800 | 第 4 节 | 计算归一化统计量，训练并导出双臂分阶段策略检查点 |
| 已有策略检查点与双臂机器人 | 完成第 2 节工作站准备，直接到第 5 节 | 使用推荐预设启动 50 Hz RTC + Ruckig + BKFS 实机闭环与复盘 |

---

## 1. 在工作站跑通零硬件离线验证

在 Linux 工作站（Ubuntu，Python 3.10–3.12）确认系统已安装 PyQt5、NumPy、SciPy、OpenCV、Pillow、pytest、FFmpeg、jq 和 Git 后，运行无硬件冒烟测试：

```bash
git clone https://github.com/loulouzy/Bimanual-Pi.git && cd Bimanual-Pi
/usr/bin/python3 -c 'from PyQt5 import QtWidgets; import numpy, scipy, cv2, PIL, pytest'
./x1_data_collection/install_storage_deps.sh
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest -q \
  tests/x1_collection/test_export_edited.py::test_plan_uses_latest_reviewed_ranges_without_original_duplicate \
  tests/x1_inference_stage/test_stage_tracker.py
```

两组全绿即可继续接设备；想先熟悉剪辑时间轴，可直接运行 `cd trajectory_editor && bash run_editor.sh` 并点击 **体验演示**。

![系统部署拓扑](architecture/deployment.webp)

---

## 2. 准备设备环境并采集 ~40–60 条双臂倒苏打水示教

**创建工作站运行环境**（将厂商 SDK wheel 路径替换成你的实际文件）：

```bash
python3.12 -m venv piper_x1_teleop/.venv
piper_x1_teleop/.venv/bin/pip install -r piper_x1_teleop/requirements.txt -r piper_x1_teleop/requirements-planner.txt
piper_x1_teleop/.venv/bin/pip install --no-deps /path/to/x2robot-1.0.9-py3-none-any.whl

/usr/bin/python3 -m venv --system-site-packages x1_inference/.venv
x1_inference/.venv/bin/pip install -r x1_inference/requirements.txt
```

按现场配置核对 [x1_data_collection/config.json](../x1_data_collection/config.json)（SSH 主机、相机话题、数据目录）和 [piper_x1_teleop/config.dual-live.json](../piper_x1_teleop/config.dual-live.json)（SDK 地址、CAN 接口、USB 序列号与主从映射），然后启动采集台：

```bash
WORK="$HOME/x1_workspace"
RAW="$WORK/raw_demos"
EDITOR_DIR="$WORK/editor_workspace"
mkdir -p "$RAW" "$EDITOR_DIR"
./x1_data_collection/launch.sh
```

1. 核对三路画面、主从对应关系并确认硬件急停就绪后开启「示教跟随」。
2. 确认英文双臂任务指令 `Pour the soda water into the cup using both arms.` 与 14D 双侧记录：按 **`W`** 开始录制，**`A`** 保存成功（保存后自动对该可用片段执行三阶段因果切分），**`S`** 保存次优，**`D`** 标记不可用。
3. 建议首轮采集 **~40–60 条高质量示教**（配套基准参数基于 40 条真机双臂倒苏打水示教标定；详见 [x1_data_collection/README.md](../x1_data_collection/README.md)）。

![数据采集台](media/gui/data-collection.png)

---

## 3. 剪辑标注并导出分阶段 LeRobot v2.1 数据集

```bash
./x1_data_collection/launch_editor.sh --data-root "$RAW" --workspace "$EDITOR_DIR"
```

在剪辑台裁掉准备停顿或失误（每块至少 1 s），手动或结合 `x1_data_collection.auto_segment` / `stage_prompts` / `stage_writeback` 写入逐帧阶段标签（方法论见 [long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)），按 `Ctrl+S` 保存并点击 **标记已审阅**。

![轨迹剪辑台](media/gui/demonstration-editor.png)

生成导出计划并在锁定版本 LeRobot v2.1 环境中导出 224×224 H.264 数据集：

```bash
# 1) 生成审阅导出计划（可加 --stage-index /path/to/auto_segment_index.json）
/usr/bin/python3 -m x1_data_collection.export_edited \
  --source-root "$RAW" --replays "$EDITOR_DIR/replays" --plan-only "$WORK/plan.json"

# 2) 准备 LeRobot v2.1 导出环境（首次）
python3.10 -m venv .venvs/x1-openpi-export
.venvs/x1-openpi-export/bin/python -m pip install \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5" \
  "datasets==3.6.0" "huggingface-hub==0.35.3" \
  "lerobot @ git+https://github.com/huggingface/lerobot.git@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"

# 3) 导出标准 LeRobot v2.1 数据集
DATA_OUT="$WORK/lerobot_stage_soda_water"
.venvs/x1-openpi-export/bin/python -m x1_data_collection.export_edited \
  "$DATA_OUT" --plan "$WORK/plan.json" --repo-id local/x1_stage_soda_water
```

![从示教到训练集](architecture/dataset.webp)

---

## 4. 在 8×/4×/1×A800 上训练分阶段双臂 π0.5（FP32 主权重）

将数据集与 `pi05_base_pytorch` 基座权重放到训练机后，按 [docs/training-4xa800.md](training-4xa800.md) 与 [pi05_train_code/README.md](../pi05_train_code/README.md) 自动计算 `H=50` 归一化统计并启动训练（默认 **8×A800，每卡 32 / 全局 256 / 30,000 步**；**4×A800 推荐每卡 64 / 全局 256 / 30,000 步**；**单卡 A800 推荐 32 或 64 / 30,000 步**）：

```bash
# 8xA800 基准实训（每卡 32 -> 全局 256, 30k steps）
NPROC=8 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 4xA800 推荐（每卡 64 -> 全局 256, 30k steps）
# NPROC=4 BATCH_SIZE=256 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh

# 单卡 A800 推荐（单卡 64 或 32, 30k steps）
# NPROC=1 BATCH_SIZE=64 STEPS=30000 bash pi05_train_code/launch_soda_water_sft_fp32.sh
```

训练脚本在每个保存步（`5k..30k`）自动写出 `SHA256SUMS`，直接复制 `<实验名>/<步数>/`（含 `model.safetensors`、`metadata.pt`、`assets/.../norm_stats.json`、`SHA256SUMS`）到推理机即可。

---

## 5. 启动 50 Hz RTC + Ruckig + BKFS 实机闭环与数据飞轮

```bash
cp x1_inference/presets/recommended_bimanual_rtc_bkfs.json my_run.local.json
./x1_inference/launch.sh --settings-file my_run.local.json
```

1. **先预览，再实机**：点击 **一键准备并预览** 核对升降高度、三路画面与干推理目标，确认无误后再勾选 **实机执行**。
2. **启用 BKFS 空间引导**：展开 **BKFS 空间引导** 面板，选择 `bkfs_t05` 与 `LingBot+YOLO26` 实时定位，即可获得 3D 目标追踪、防撞 Standoff 抓握与双臂相对位姿对齐（详见 [docs/bkfs.md](bkfs.md)）。
3. **阶段局部接管（Partial-State DAgger）与 RECAP**：遇到局部瓶颈阶段时，可在阶段面板启用单侧主臂接管录制纠偏 Rollout；累计 **~60 条实机 Rollout 与接管数据** 后，在 `--rollouts` 复盘剪辑台审阅打标并执行 `bash x1_recap/launch_recap_4xa800.sh` 完成数据飞轮迭代（详见 [docs/training-4xa800.md](training-4xa800.md)）。
