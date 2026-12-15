# 统一数据结构：采集、纠正、转换、训练、测试

本文档说明剪辑台衔接的原始录制、人工纠正、LeRobot v2.1 与 checkpoint 数据契约；剪辑台使用说明见 [README.md](../README.md)，工作流脚本见 [workflow.py](../scripts/workflow.py)。

```text
普通遥操作示范 ─> episode_*/bag/*.mcap + episode/validation/annotations.json
                                         │
                  parcel_conversion（30Hz 同步）
                                         ▼
                                   普通 LeRobot

TEST 模型执行/人工接管 ─> corrections/session_*/bag/*.mcap + audit.jsonl + session.json
                                         │
               只选闭合 HUMAN 段，排除 MODEL/HOLD/RESET
                                         ▼
                                   纠正 LeRobot
                                         │
              普通/纠正完整 50 帧窗口混合 ──┴─> π0.5 训练 ─> checkpoint
```

## 共同物理契约

三相机：`/camera_f/color/image_raw`、`/camera_l/color/image_raw`、`/camera_r/color/image_raw`。
测量状态：`/puppet/joint_left`、`/puppet/joint_right`。
14 维固定顺序：左 J1–J6、左夹爪、右 J1–J6、右夹爪；旋转关节单位 rad，夹爪 m。
普通采集有 12 个原始 topic，转换只读取三图像＋双臂状态；相机内参、EEF 和 arm_status 留在 MCAP 中。

## 普通原始数据

```text
/path/to/workspace/data/episode_*/
├── bag/bag_0.mcap
├── bag/metadata.yaml
├── episode.json
├── validation.json
├── annotations.json       可选
└── recorder.log
```

普通转换动作来自示范测量轨迹：`action[t] = observation.state[t]`，后续 50 帧构成预测目标。
不是 master command，也不是 EEF 动作。

## 人工纠正原始数据

```text
/path/to/workspace/data-test/corrections/session_*/
├── bag/bag_0.mcap
├── bag/metadata.yaml
├── audit.jsonl
├── session.json
├── recorder.log
└── recorder_qos.yaml
```

`audit.jsonl` 的控制边界包含 `source`、`generation`、ROS/monotonic 时间。
命令记录包含 `source`、`generation`、`sequence`、`state_at_publish`、14D `action`、
`paired_publish_succeeded`。`session.json` 记录实际 checkpoint、prompt、最终状态、
`bag_finalized` 和 `reset_included=false`。

纠正 action 来自已经成功成对下发、与 bag 中实际命令匹配的 HUMAN 目标；
observation.state 仍来自从臂测量。因此纠正 action 通常不等于 state。
MODEL/HOLD/RESET 不作为训练目标，未收尾会话和未闭合 HUMAN 段不训练；
命令长停顿切段，短于 50 帧的片段跳过。每个有效 HUMAN 段独立保存为一个 episode。

## LeRobot v2.1

```text
lerobot_home/local/<dataset>/
├── meta/info.json
├── meta/episodes.jsonl
├── meta/episodes_stats.jsonl
├── meta/tasks.jsonl
├── meta/corrections.json            仅纠正数据：来源、边界、完整性
├── data/chunk-000/episode_*.parquet
└── videos/chunk-000/
    ├── observation.images.front/episode_*.mp4
    ├── observation.images.left/episode_*.mp4
    └── observation.images.right/episode_*.mp4
```

| 字段 | 结构 |
| --- | --- |
| 三路 `observation.images.*` | 30Hz、640×480 RGB 视频 |
| `observation.state` | float32[14] 实测位置 |
| `action` | float32[14] 绝对示范/纠正目标 |
| `timestamp` | episode 内秒数 |
| `frame_index` | episode 内帧号 |
| `episode_index` / `index` | episode 与全局帧索引 |
| `task_index` | 对应任务文字 |

动作 horizon 为 50；模型 pad 到 32 维，12 个旋转关节转为相对当前状态的 delta，
夹爪保持绝对；模型输出恢复成绝对14维。模型图像经过 OpenPI resize，Pi0.5 状态进入 token。
纠正训练仅取完整窗口，不能跨 episode 或人工控制边界；当前虚拟样本中普通/纠正各占 50%。

## checkpoint 与测试日志

```text
<checkpoint-base>/<config>/<experiment>/<step>/
├── assets/local/<asset_id>/norm_stats.json
├── params/
├── train_state/
└── _CHECKPOINT_METADATA

<workspace>/logs/
├── inference/              主版运行日志与轨迹
└── inference_testing/      接管 TEST 运行日志与轨迹
```

checkpoint 必须与对应归一化文件一起使用。重新从 params 初始化与恢复 train_state 不同。
推理 JSONL 日志不是直接的纠正训练数据；纠正训练以收尾的 MCAP＋审计为准。

普通原始数据、纠正原始数据、转换输出和 checkpoint 目录均可通过 config/环境变量指定。
原始 MCAP 不改写、不移动，数据采集的 `.trash` 不参与训练。评测仍记录成功率、耗时、接管次数和安全停止次数，不能以 loss 替代实机结果。
