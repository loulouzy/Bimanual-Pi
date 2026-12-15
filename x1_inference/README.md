<div align="center">

# 🤖 实机推理控制台与实时执行栈（`x1_inference`）

**50 Hz RTC 实时动作分块 · Ruckig C2 平滑与界内制动 · 因果阶段状态机 · 阶段局部状态接管（DAgger）· BKFS 空间引导 · Rollout 复盘**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="#-快速上手与推荐预设">快速上手</a> •
  <a href="#-bkfs-零重训空间引导">BKFS 空间引导</a> •
  <a href="#-阶段局部状态接管另类-dagger">阶段局部接管</a> •
  <a href="#rtc-流水线执行real-time-chunking">RTC 与 Ruckig</a> •
  <a href="#rollout-记录与质量标注">Rollout 复盘</a>
</p>

<img src="../docs/media/gui/inference-console.png" alt="推理控制台（展开 BKFS 空间引导面板）" width="90%" />

</div>

---

## 双臂倒苏打水实机推理对比

| **1 · 原始 VLA 模型（基线）** | **2 · VLA + 推理侧优化** | **3 · VLA + 推理侧优化 + BKFS** |
| :---: | :---: | :---: |
| [![原始 VLA 模型（基线）](../docs/media/vla-baseline.webp)](../docs/media/vla-baseline.mp4) | [![VLA + 推理侧优化](../docs/media/vla-optimized.webp)](../docs/media/vla-optimized.mp4) | [![VLA + 推理侧优化 + BKFS](../docs/media/vla-bkfs.webp)](../docs/media/vla-bkfs.mp4) |
| [41.4 秒 · MP4](../docs/media/vla-baseline.mp4) | [32.3 秒 · MP4](../docs/media/vla-optimized.mp4) | [31.4 秒 · MP4](../docs/media/vla-bkfs.mp4) |

动图以 2 倍速播放，点击画面可查看完整的 720p 原速视频。

**实机表现对比**

1. **原始 VLA 模型**在接近目标和抓取时抖动严重，双臂动作断续。
2. **加入推理侧优化后**，双臂运动明显更平滑，但夹爪闭合时仍有位置偏差，抓取不够准确。
3. **进一步加入 BKFS 后**，夹爪能更准确地对准目标，同时保持动作平滑。在这三段演示中，第三组的综合表现最好。

以上观察仅针对这三次实机演示。表中时长为视频长度，建议播放原速视频对比抖动和抓取位置。

## ✨ 核心特性

- **原生 14D/7D 绝对动作协议**：直接执行左右双臂 14D（`左 J1..J6, 左夹爪, 右 J1..J6, 右夹爪`，关节 rad、夹爪 0–1）绝对动作与三视角输入（头部/左腕/右腕）。
- **5 s 冷启动本地策略服务**：设备端直接构建 PyTorch 模型 + 并行 SHA-256 校验 + 合成帧预热，稳态显存 ~7.5 GB；亦支持通过 SSH 隧道连接远端 GPU 服务。
- **50 Hz RTC + Ruckig 平滑执行**：`inpaint` RTC 零开销冻结前缀 + 动作块去尖峰/三次 B 样条/阶段入场防弹弓桥接 + Ruckig B 档（`1.5 rad/s, 7.5 rad/s², 75 rad/s³`, 内缩 `0.055 rad`）实时界内制动认证。
- **因果阶段状态机 + 阶段局部状态接管**：在线 `StageTracker + StageHarness` 驱动逐帧阶段提示词切换；支持在瓶颈阶段单侧主臂实时接管（另类 DAgger），自动审计记录用于后续 RECAP 微调。
- **BKFS 零重训空间引导**：集成 LingBot-Depth + YOLO26 4 Hz 目标 3D 定位、防撞 Standoff 抓握路径与双臂相对位姿对齐。

---

## 🚀 快速上手与推荐预设

```bash
# 推荐：基于内置的 50 Hz RTC + Ruckig + BKFS 最佳实践预设启动
cp x1_inference/presets/recommended_bimanual_rtc_bkfs.json my_run.local.json
./x1_inference/launch.sh --settings-file my_run.local.json

# 直接进入 Rollout 复盘与质量标注管理页
./x1_inference/launch.sh --rollouts
```

### 标准实机操作流
1. 点击 **一键准备并预览**：自动连接三相机与机器人状态、启动/握手本地模型服务、只读核对升降高度并完成一次干推理预览。
2. 可选使用 **对比示教 / 场景对齐**（半透明首帧叠图）与 **移至训练初始姿态（双臂）**（五次平滑插值，`./x1_inference/move_to_initial_pose.sh --profile both_arms --execute`）。
3. 确认干推理预测无误后勾选 **实机执行** 并点击 **开始连续推理**；点击 **暂停 / 停止执行** 或按 `Esc` 立即终止下发（软件暂停不能替代硬件急停）。

---

## 本地检查点服务

在「模型 / 连接」页选择本机检查点或外部 WebSocket 服务（默认 `ws://127.0.0.1:8000`）。本机服务通过环境变量 `X1_CHECKPOINTS_DIR`（默认 `~/x1_checkpoints`）发现权重目录，启动时严格校验 `SHA256SUMS` 与协议元数据（`robot_type=quanta_x1`、`action_mode=absolute`、`adapt_to_pi=false`）：

```bash
.venvs/x1-openpi-inference/bin/python -m x1_inference.serve \
  --checkpoint /path/to/checkpoint_step --device cuda --port 8000
```

---

## 🎯 BKFS 零重训空间引导

在推理控制台展开 **BKFS 空间引导** 面板。引导原理见 [BKFS 文档](../docs/bkfs.md)，消融实验和基准复现代码见已开源的 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)**。

- **引导模式**：推荐 **`bkfs_t05`（后 5 步去噪 $t \le 0.5$）**，单核 Triton DGN `< 1 ms`，精确兼容 14D / 7D RTC。
- **视觉定位**：支持 **`LingBot + YOLO26`** 可选语义融合与纯 `LingBot` 两种后端（环境变量 `X1_LINGBOT_DEPTH_CKPT`、`X1_YOLO_CUP_CKPT` 指定权重；注意 `ultralytics` 采用 AGPL-3.0 协议，商业闭源部署可改用纯 `lingbot` 后端，详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)）。
- **防撞 Standoff 路径**：在双臂抓握阶段（`grasp_soda_and_cup`）自动生成杯子后 8 cm 预备点 → 平滑接近 → 抓取 → 竖直抬升路径点（标称杯子位姿 `(0.733, -0.243, 0.194) m`），同时严格保持左臂 7D 原样动作。
- **双臂相对对齐**：在倒苏打水阶段（`pour_soda_water`）维持标定倒水相对偏移（默认 `(0.021, 0.076, 0.135) m`），可在面板实时微调。

---

## 🤝 阶段局部状态接管（另类 DAgger）

在双臂倒苏打水任务中，右臂抓取易变形塑料杯是主要瓶颈。可在阶段面板开启 **抓取阶段局部右臂人工接管（Partial-State DAgger）**（与 BKFS 互斥，实现见 [controller.py](controller.py)）：

- 在 `grasp_soda_and_cup` 阶段，策略模型继续自主控制左臂（配合 7D 左臂 RTC）抓取苏打水，操作者仅用主臂接管右臂稳健抓杯并抬稳；
- 抓稳保持平稳后由因果状态机自动切入 `pour_soda_water`，无缝交还给策略模型完成双臂倒水与放杯归位；
- 接管时间戳与实际发令目标完整记入 `events.jsonl`，在 [x1_recap/export_rollouts.py](../x1_recap/export_rollouts.py) 导出时自动打标为高权重正优势样本用于 RECAP 数据飞轮（详见 [docs/training-4xa800.md](../docs/training-4xa800.md#2-阶段局部状态接管另类-dagger)）。

---

<a id="rtc-流水线执行real-time-chunking"></a>

## ⚡ RTC 流水线与平滑执行

| 层次 | 推荐默认配置 | 作用 |
| --- | --- | --- |
| **RTC 动作续接** | `50 Hz`, `H=50`, `method=inpaint`, `execute_steps=20`, `blend_ms=680`, `denoise_steps=10` | 零额外延迟冻结已执行前缀，换块接缝为 0，拒绝时自动降级并恢复（[docs/pi05-rtc-inference.md](../docs/pi05-rtc-inference.md)） |
| **块内与换阶段整形** | 孤立尖峰修复 + 6 帧三次 B 样条（$\le 0.025\text{ rad}$） + `stage_entry_bridge` | 消除块内毛刺与阶段切换弹弓跳变 |
| **Ruckig 在线平滑** | `v=1.5 rad/s`, `a=7.5 rad/s²`, `j=75 rad/s³`, 关节内缩 `0.055 rad` | 每拍预检整条多项式及制动路径边界，仅 SDK ACK 后提交规划状态 |
| **实时安全门控** | 目标相对实测限幅 `±0.40 rad`，跟踪误差保护 `0.12 rad`，连续拒绝上限 `30` | 非法预测丢弃并「等待合法解」，不中断当前安全会话 |

---

## 阶段状态机的研发与验证

`StageTracker`（[stage_tracker.py](stage_tracker.py)）以实测 14D 状态因果维护双臂倒苏打水的 **三阶段**（`grasp_soda_and_cup` 双臂抓握 → `pour_soda_water` 抬升倾倒 → `place_soda_and_cup` 放杯与归位），配合 [harness.py](harness.py) 提供超时提示、倒水回正兜底与人工切换（通用方法论见 [long-horizon-stage-segmentation](https://github.com/loulouzy/long-horizon-stage-segmentation)）。在 40 条真机示教上离线因果回放（[stage_tracker_eval.py](stage_tracker_eval.py)）达到 **40/40 单调完成与双释放、99.17% 平均逐帧一致率（中位数 99.35%）**，边界延迟中位数 `+0.17 s` / `+0.07 s`。

---

## Rollout 记录与质量标注

实机连续运行默认异步保存 `x1_rollout_v1`（含失败回合，默认目录 `~/x1_data/rollouts`，可用 `X1_ROLLOUTS_DIR` 覆写），包含三路原图分块、224×224 观测、策略请求/响应、BKFS/RTC/接管事件与 SDK `joint_ack`/`gripper_ack`。

### 如何复盘一次双臂长程 Rollout

运行 `./x1_inference/launch.sh --rollouts` 或点击主界面右上角 **打开剪辑台** 进入 [Rollout 素材库](../x1_data_collection/README.md#rollout-素材库)，在同一时间轴对照三路画面、实测关节、SDK 确认目标并完成分阶段 **成功 / 次优 / 失败** 标注：

<p align="center">
  <img src="../docs/media/gui/rollout-review.png" alt="Rollout 剪辑台逐帧复盘" width="90%" />
</p>

```bash
# 离线校验与导出 Rollout 清单
x1_inference/.venv/bin/python -m x1_inference.rollout verify /path/to/rollout_dir
x1_inference/.venv/bin/python -m x1_inference.rollout manifest ~/x1_data/rollouts /path/to/manifest.jsonl
```

---

## 🧪 实验性子模块与离线测试

> **说明**：`x1_inference/expo/` 为可选的实验性在线残差强化学习（EXPO-FT）原型模块，不是 π0.5 + RTC + Ruckig + BKFS + RECAP 主线流程的必选组件。

```bash
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m pytest tests/x1_inference tests/x1_inference_stage -q
.venvs/x1-openpi-inference/bin/python -m pytest tests/x1_inference/test_bkfs_integration.py -q
```
