# BKFS：双臂运动学流引导

> 本仓库的 [`x1_probes/`](../x1_probes/README.md) 提供实机 BKFS 运行时、单核 Triton DGN 求解器和 RGB-D 三维定位，支持 MuJoCo 联调。BKFS 消融实验与 RoboTwin 2.0 基准复现代码已在 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** 开源。

BKFS（Bimanual Kinematic Flow Steering）在推理时为冻结的 π0.5 双臂策略补上三维空间泛化能力。它**不重新训练模型，也不对 VLA 反向传播**，而是在 π0.5 的 flow matching 去噪循环中，用机械臂 URDF 解析正运动学把动作块拉向实时几何目标与双臂相对约束。

![BKFS 零重训空间引导架构](architecture/bkfs.webp)

## 为什么要做

双臂 VLA 策略从少量示教（~60 条）中可以学到完整动作流程，但示教中目标物体的桌面分布通常有限。当目标物体被平移 8–17 cm、更换外观或在伸手途中发生位移时，纯冻结策略仍倾向按示教分布伸手，容易扑空或碰倒目标。在双臂精准对接阶段，左右末端之间的相对位置也会随双臂姿态误差发生漂移。

常见的事后补救（Post-Hoc IK）先让模型生成完整动作块，再逐帧做 IK 拉向目标；这会使轨迹脱离策略学到的动作流形，容易产生生硬运动甚至碰撞。BKFS 将同样的几何投影嵌入去噪中后期（$t \le 0.5$），后续去噪步仍由 π0.5 负责，从而同时满足三维空间约束与自然流畅的策略风格。

## 怎样起作用

1. **按三阶段倒苏打水任务决定引导目标**。
   - **双臂抓握阶段（`grasp_soda_and_cup`）**：只引导右臂去抓取杯子（`grasp_right_pregrasp`），左臂 7 维抓取苏打水的动作保持原样不变。
   - **抬升倾倒阶段（`pour_soda_water`）**：先用融合 Triton 单侧调平兜底右臂杯子高度与腕部俯仰，再按实际执行频率（如 50 Hz）以 C1 速度继承相对走廊与协调 C2 整形，让左右末端（苏打水瓶口相对杯口）保持标定的相对三维偏移（默认 `(0.021, 0.076, 0.135) m`，对应杯子标称位姿 `(0.733, -0.243, 0.194) m`，均可在推理台实时微调；左腕倒水倾角仍由策略自主决定）。
   - **放杯归位阶段（`place_soda_and_cup`）**：100% 直通原策略，不做任何修改。
2. **防撞 Standoff 抓握路径**。根据实测关节和目标 3D 坐标，依次给出后撤预备点（目标后 8 cm）、C1 平滑接近点、抓取点与抓稳后的竖直抬升点，避免手指横扫撞翻目标物体。
3. **去噪环内 DGN 投影**。在 10 步 Euler 去噪中，对预测动作块做解析 FK 和雅可比，用 3×3 阻尼高斯-牛顿（DGN）更新关节并投影回关节限位。推荐模式 `bkfs_t05` 仅在 $t \le 0.5$ 的后 5 步注入引导，前半段保留 VLA 自身的多模态决策先验。
4. **单核 Triton GPU 融合求解**。FK、雅可比、DGN 迭代与限位投影融合在单个 Triton 内核内，去噪环中零 CPU–GPU 同步；在 RTX 4090 上 10 步引导纯内核耗时仅 `0.14–0.25 ms`（`< 1 ms` 总开销）。
5. **精确兼容 RTC**。支持 14D 全臂 RTC、7D 单臂 RTC、软/硬 `inpaint` 与 `guided` RTC；已执行前缀严格冻结，新旧动作块衔接误差为 0。
6. **头部 RGB-D 3D 目标定位（LingBot-Depth + YOLO26）**。控制台通过只读 SSH + ROS 2 读取头部深度图与实时 TF，利用 LingBot-Depth 补全深度并结合 YOLO26 语义分割掩码（亦支持切换纯 LingBot 几何聚类），剔除双臂与手持主件点云后定位目标 3D 中心并转换到 `lift_link` 坐标系；开启实时追踪后在右臂进入近场或夹爪闭合时自动锁存目标。
7. **安全包络与限位兜底**。目标坐标须处于 `lift_link` 工作空间包络内（$X \in [0.40, 0.96]$、$Y \in [-0.42, 0.30]$、$Z \in [0.00, 0.50]\text{ m}$），相对偏移须在安全区间内，超出即拒绝引导；关节限位内缩与 Ruckig 限速/限加速度照常生效。

## 基准性能概览

> 在 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** 中可查看 [RoboTwin 2.0 评测脚本](https://github.com/loulouzy/BKFS-VLA/tree/main/bkfs/benchmarks/robotwin)、[配对统计检验代码](https://github.com/loulouzy/BKFS-VLA/blob/main/bkfs/stats.py)和[实验结果](https://github.com/loulouzy/BKFS-VLA/tree/main/results)。

- **双臂 MuJoCo 基准**（冻结 π0.5，115 配对回合 / 1,265 rollouts，涵盖大范围位移、外观变化与动态移位）：`bkfs_t05` 将任务成功率由原策略 **24.3%** 提升至 **71.3%**（事后满收敛 IK 为 63.5%，单臂消融为 61.7%），配对 McNemar 检验显著优于基线与事后 IK。
- **RoboTwin 2.0 第三方双臂基准**（`demo_randomized`，3 任务 600 rollouts）：BKFS 平均成功率 **54.0%**，显著高于原策略（33.3%）与事后 IK（45.3%）。
- **求解耗时**（RTX 4090，10 步 × 4 内迭代）：单核 Triton **`0.14–0.25 ms`** vs 编译 C++ CPU `0.20–1.14 ms` vs PyTorch eager `42–79 ms`。

## 在推理台中使用

1. 使用 `./x1_inference/launch.sh` 加载检查点并启动本地服务，服务端会自动加载 BKFS 并预热 Triton 内核（握手元数据 `bkfs.supported = true`）。也可运行 `python -m x1_probes.serve_steered` 单独启动引导服务。
2. 展开 **BKFS 空间引导** 面板，选择 **BKFS 中后期 (`bkfs_t05`, t≤0.5 · 推荐)**，保持 **双臂相对位姿对齐** 和 **防撞 Standoff** 开启。开启 BKFS 后，阶段局部右臂接管等互斥选项会自动关闭。
3. 点击 **RGB-D 3D 定位** 获取目标坐标，头部画面叠加绿色十字并支持鼠标左键微调；勾选 **运行中实时追踪** 后持续跟踪目标。**相对偏移 (L−R)** 支持在面板微调，下次推理即时生效。
4. 通过 `X1_LINGBOT_DEPTH_CKPT` / `X1_YOLO_CUP_CKPT` 指定权重路径，或设置 `X1_LINGBOT_DEPTH_ENABLE=0` 退回原始深度聚类。

## 代码位置

| 路径 | 内容 |
| --- | --- |
| `x1_probes/bkfs_runtime.py` | 阶段路由、Standoff 路径点、引导模式与安全包络，接入 `x1_inference/rtc_policy.py` |
| `x1_probes/flow_steering.py` | 去噪循环内流引导与走廊目标定义 |
| `x1_probes/triton_dgn.py` | 单核 Triton 解析 FK + DGN + 关节限位投影求解器 |
| `x1_probes/kinematics_bimanual.py` | 双臂解析 FK 与雅可比（NumPy / PyTorch 双后端） |
| `x1_probes/cup_detector_rgbd.py` | 头部 RGB-D 目标 3D 定位与机械臂自遮挡点云掩码 |
| `x1_probes/lingbot_depth_worker.py` | LingBot-Depth 深度补全与可选 YOLO 语义分割常驻进程（YOLO 依赖 `ultralytics` AGPL-3.0，见 `THIRD_PARTY_NOTICES.md`，可切换纯 `lingbot` 模式规避） |
| `x1_inference/bkfs_depth.py`、`bkfs_depth_worker.py` | 推理台 3D 目标定位、实时追踪与画面叠加 |
| `x1_probes/sim_bimanual_env.py`、`bench_cpp_dgn.py` | MuJoCo 双臂仿真联调与单核 Triton / C++ 求解耗时微基准 |
| `tests/x1_inference/test_bkfs_integration.py`、`tests/x1_probes/` | BKFS 与 RTC 联调、运动学和求解器测试 |
