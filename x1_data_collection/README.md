<div align="center">

# 📹 Bimanual-π 双臂数据采集与轨迹剪辑（`x1_data_collection`）

**三视角因果同步采集、Piper 内置示教、MCAP+Zstd 离线压缩、自动分段标注与 LeRobot v2.1 导出全流程**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="#-快速启动与快捷键">快速启动</a> •
  <a href="#-数据契约与同步机制">数据契约</a> •
  <a href="#-轨迹剪辑台与素材库">剪辑台</a> •
  <a href="#-存储压缩与-lerobot-导出">压缩与导出</a> •
  <a href="#-主从配对与归位恢复">配对与归位</a>
</p>

<img src="../docs/media/gui/data-collection.png" alt="Bimanual-π 双臂数据采集台" width="90%" />

</div>

---

## 🚀 快速启动与快捷键

```bash
# 安装离线 MCAP / Zstd 存储依赖（首次）
./x1_data_collection/install_storage_deps.sh

# 启动数据采集台
./x1_data_collection/launch.sh

# 单独启动轨迹剪辑台（支持指定数据目录与工作区）
./x1_data_collection/launch_editor.sh
```

### 采集台标准流程

1. **连接相机与 CAN**：启动后自动以只读方式连接头部、左腕、右腕相机与 X1 状态（复用机器人端驱动，不抢占设备）。若两路 Piper USB-CAN 未启用，点击顶部 **启用 CAN** 按 USB 序列号以 1 Mbps 拉起。
2. **选择配套任务指令（英文）与双臂 14D 模式**：
   - 双臂 14D 倒苏打水配套任务：`Pour the soda water into the cup using both arms.`（亦支持按自定义长程任务自由编辑英文提示词）
3. **开启内置示教跟随**：点击 **开始示教跟随**（复用 `piper_x1_teleop/.venv` 子进程与同一设备控制锁；暂停/断开不是硬件急停）。
4. **使用键盘快捷录制**（焦点不在输入框/下拉框时生效）：

| 快捷键 | 动作 | 写入结果 |
| :---: | --- | --- |
| **`W`** | 开始采集 | 跨机测时 → 准备目录 → 建立单调采样时钟 |
| **`A`** | 停止并保存为 **成功** | `outcome=success`（通过校验后标可用） |
| **`S`** | 停止并保存为 **次优** | `outcome=partial`（导入剪辑台显示「次优」，仍可参与训练/RL） |
| **`D`** | 停止并标记 **不可用** | 保留原始素材供复盘，不纳入训练集 |

> 右下方「采集统计」汇总全部已完成录制（按剪辑台保留区间的最新评审与提示词统计，混合质量取较低等级）。

### 实机遥操数采演示（双臂倒苏打水）

<p align="center">
  <a href="../docs/media/soda-water-collection-demo.mp4">
    <img src="../docs/media/soda-water-collection-demo.webp" alt="双臂倒苏打水真机数采演示（2× 预览）" width="88%" />
  </a>
  <br />
  <sub>点击预览图查看 <a href="../docs/media/soda-water-collection-demo.mp4">完整 720p 30 fps 原速 MP4</a></sub>
</p>

---

## 📐 数据契约与同步机制

### 1. 维度顺序与相机话题

- **状态与动作维度**：双臂 14D（`左 J1..J6, 左夹爪, 右 J1..J6, 右夹爪`），单臂 7D；关节单位为 **rad**，夹爪为 **`0=闭合、1=全开`** 绝对开度比例。
  - `observation.state`：X1 实测六轴关节 + 夹爪实测值除以满开上限 `1.53`。
  - `action`：六轴取内置示教 `command_accepted`（SDK 确认接收的目标，不从实测伪造）；夹爪取 Piper `0x159` 控制目标按标定满量程（默认 `0.07 m`）归一化并裁剪至 `[0, 1]`。
- **三路默认相机话题**（界面布局从左到右：左腕 — 头部正前方 — 右腕，可在「采集设置」交换腕部话题）：

| 视角 | 训练字段 | 默认 ROS 2 压缩话题 |
| --- | --- | --- |
| 头部 | `observation.images.front` | `/camera_head_front/color/image_raw/compressed` |
| 左腕 | `observation.images.left` | `/camera1/usb_cam1/image_raw/image_compressed` |
| 右腕 | `observation.images.right` | `/camera3/usb_cam3/image_raw/image_compressed` |

### 2. 跨机时钟与因果 30 Hz 对齐

- **跨机校时**：连接、开始与结束录制时通过有线 SSH 往返测时（取 7 次最小 RTT 中点），直接使用机器人系统时钟减偏差，结束时复核漂移。
- **因果对齐与缓冲**：默认 30 Hz、400 ms 缓冲，为每个采样点选取**不晚于该时刻**的最新真实数据（相机允许年龄 200 ms、三相机最大时间差 120 ms、X1 实测状态允许 500 ms），**绝不插值或伪造高频时间戳**。
- **主臂等待保持（`hold_last_valid`）**：操作者静止等待超过 500 ms 时，自动保持最后有效主臂与动作目标并记录 `held_sources` 及真实年龄，同时继续采集新鲜相机与从臂实测状态；非法 CAN 报文或超时回退则隔离至 `source/rejected` 并在 `0.5 s` 未恢复时安全停录。
- **相机短时抖动容错**：单拍缺图跳过该帧并记录 `camera_skipped_frames`，连续超时 `camera_gap_timeout_s`（默认 2 s）才停录；原始质量检查与帧间隔校验保持严格不放宽。

---

## ✂️ 轨迹剪辑台与素材库

点击采集台右上角 **打开剪辑台**（或运行 `./x1_data_collection/launch_editor.sh`）启动共享 PyQt5 轨迹剪辑台（底层源码见 [trajectory_editor/README.md](../trajectory_editor/README.md)）：

<p align="center">
  <img src="../docs/media/gui/demonstration-editor.png" alt="Bimanual-π 轨迹剪辑台" width="90%" />
</p>

### 示教素材库

- **自动导入与可用片段自动切分**：采集结束时自动仅对「可用」示教运行 `auto_segment_raw_episode`，按因果关节与夹爪信号切分 **双臂倒苏打水三阶段**（`grasp_soda_and_cup` → `pour_soda_water` → `place_soda_and_cup`，在 40 条真机示教上达到 40/40 零硬报警、支持左右任意抓握先后顺序），后台自动导入并在剪辑台展示和填充阶段边界。
- **同步预览与曲面对照**：默认三视角同步播放，轨迹区叠加 **青色实线实测反馈** 与 **橙色虚线动作目标** 及实时差值。
- **剪辑与审阅快捷键**：`Space` 播放/暂停 · `← / →` 逐帧 · `I / O` 入出点 · `B` 分割 · `Delete` 删块 · `Ctrl+Z/Y` 撤销重做 · **`Ctrl+S`** 原子保存工程与 `saved_data/` 剪后数据（中间删段两侧拆分为独立 `episode_*`，不拼成假连续轨迹）。支持 **修改提示词** 与 **标记已审阅**（后续编辑会自动清除已审阅标记）。
- **安全删除**：所有删除操作均移入系统回收站，禁止永久删除或操作正在录制/保存的片段。

### Rollout 素材库

在剪辑台左侧点击 **打开 Rollout 素材库**（或在推理台点击 **在剪辑台中打开**），或命令行指定路径：

```bash
./x1_data_collection/launch_editor.sh --rollout-root /path/to/x1_rollouts --rollout-workspace "$HOME/x1_rollout_editor"
```

- 自动对齐实机 Rollout 的推理观测、三路画面、实测关节与最近一次 SDK 确认目标。
- 支持 **自动填充阶段**（优先采用记录中的阶段切换）、批量多选修改质量/阶段/备注（`Ctrl+A` / `Shift+点击` / `Shift+拖拽`）、`Ctrl+S` 原子写出保留块原始字节并自动标记为 **已审阅**，直接衔接 [4×A800 RECAP 后训练指南](../docs/training-4xa800.md) 的数据导出管线。

---

## 📦 存储压缩与 LeRobot 导出

### 1. 实时文件保存 & 离线 MCAP+Zstd 压缩

实时采集默认保存原字节 JPEG + JSON（降低在线 CPU 负载），采集结束后可批量无损压缩为标准 **MCAP + Zstd**（保留原始图像字节、全部事件与 SHA-256 校验，不修改原目录）：

```bash
/usr/bin/python3 -m x1_data_collection.compress \
  /path/to/raw_episodes_dir \
  /path/to/compressed_mcap_dir
```

### 2. 已审阅工程导出为 LeRobot v2.1 数据集

导出器以剪辑台最新保存的已审阅工程为唯一权威来源，自动剔除删段与未审阅素材，生成 **224×224 RGB letterbox H.264 MP4（CRF 18）+ Parquet** 的 LeRobot v2.1（锁定 OpenPI 兼容 revision `0cf8648`、`datasets==3.6.0`），并回读全量数值与首/中/尾图像校验后才原子发布：

```bash
# 1) 生成固定导出计划（可加 --stage-index /path/to/auto_segment_index.json 注入自动分段）
/usr/bin/python3 -m x1_data_collection.export_edited \
  --source-root /path/to/raw_episodes \
  --replays "$HOME/x1_trajectory_editor/replays" \
  --plan-only /path/to/plan.json

# 2) 在 OpenPI 配套导出环境中生成 LeRobot v2.1 数据集（加 --storage image 可输出无损 PNG）
.venvs/x1-openpi-export/bin/python -m x1_data_collection.export_edited \
  /path/to/new_lerobot_dataset \
  --plan /path/to/plan.json \
  --repo-id local/x1_stage_soda_water \
  --image-size 224

# （可选）已有 image 模式数据集直接无损迁移为 video 模式
.venvs/x1-openpi-export/bin/python -m x1_data_collection.video_storage \
  /path/to/image_dataset /path/to/new_video_dataset
```

> **自动分段辅助脚本**：批量因果分段见 `x1_data_collection.auto_segment` / `stage_prompts` / `stage_writeback`。通用长程操作自动切分与阶段提示词设计规范见独立开源仓库 **[long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)**。

---

## 🔧 主从配对与归位恢复

- **主从对应（`arm_pairing`）与运动方向（`motion_direction`）**：支持「同名对应（左→左、右→右）」/「左右交换（左→右、右→左）」及「原方向」/「左右方向补偿」独立切换（需先断开采集与示教），不改动物理 CAN 身份；导出的数据始终按机器人自身左右顺序排列。
- **双臂归位与 SDK 恢复**：
  - 默认 **采集姿态归零**（双夹爪全开、升降 `0.304 m`、双臂零位），另提供 **厂家 ROS 归位**（详见 [归位说明](../docs/robot-home.md)）。
  - **恢复 SDK（必要时重启）**：仅在确认任务空闲且 SDK 仍为 `ERROR` 时重启一次远端 SDK 服务，不清除底层硬件保护，不自动恢复跟随。

---

## 🧪 测试与验证

```bash
/usr/bin/python3 -m pytest tests/x1_collection -q
```
