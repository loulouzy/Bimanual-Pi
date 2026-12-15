<div align="center">

# 🎯 BKFS 双臂运动学流引导与评测套件（`x1_probes`）

**无需重新训练或反向传播，在 π0.5 去噪循环中以 0.81 ms 单核 Triton 求解器注入 3D 几何与安全约束**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="../docs/bkfs.md">完整原理与边界说明</a> •
  <a href="#-核心模块地图">模块地图</a> •
  <a href="#-阶段引导路由">阶段引导路由</a> •
  <a href="#-快速测试与基准">测试与基准</a>
</p>

<img src="../docs/architecture/bkfs.webp" alt="BKFS 零重训空间引导架构" width="90%" />

</div>

---

## 🏆 核心指标速览

| 评测场景（冻结 π0.5，零微调） | 原策略 | 事后满收敛 IK (N=20) | **BKFS 中后期 (`bkfs_t05`, $t \le 0.5$)** |
| --- | ---: | ---: | ---: |
| **双臂 MuJoCo 基准**（115 配对回合 / 1,265 rollouts） | 24.3% | 63.5% | **71.3%** *(纯 RGB-D: 67.8%)* |
| **RoboTwin 2.0**（`demo_randomized` 3 双臂任务均值） | 33.3% | 45.3% | **54.0%** |

> RTX 4090 单块纯内核求解耗时（10 步 × 4 内迭代）：**单核 Triton `0.14–0.25 ms`** vs C++ CPU `0.20–1.14 ms` vs PyTorch eager `42–79 ms`。
>
> 本目录提供 Bimanual-π 实机 BKFS 运行时、单核 Triton DGN 求解器和 RGB-D 定位，支持 MuJoCo 联调。BKFS 消融实验与 RoboTwin 2.0 基准复现代码已在 **[BKFS-VLA](https://github.com/loulouzy/BKFS-VLA)** 开源。

---

## 🧩 核心模块地图

| 文件 | 职责 |
| --- | --- |
| [bkfs_runtime.py](bkfs_runtime.py) | 实机 BKFS 运行时：三阶段倒苏打水路由、Standoff/Approach/Grasp/Lift 路径点、安全包络与协调 C2 轨迹整形 |
| [flow_steering.py](flow_steering.py) | Euler 去噪循环内流引导（`bkfs_t05` / `bkfs_full10` / `posthoc_fullconv`）与 C1 速度继承双臂相对走廊 (`bimanual_rel_corridor`)，精确兼容软/硬 RTC 前缀 |
| [triton_dgn.py](triton_dgn.py) | 零 CPU-GPU 同步单内核 Triton 解析 FK + 阻尼高斯-牛顿（DGN）+ 关节限位投影求解器（含单侧高度/俯仰调平） |
| [kinematics_bimanual.py](kinematics_bimanual.py) | 双臂解析正运动学与位置/姿态雅可比（NumPy + PyTorch 双后端） |
| [cup_detector_rgbd.py](cup_detector_rgbd.py) | 头部 RGB-D 圆柱目标 3D 定位、前弧射线半径补偿与机械臂自遮挡点云掩码 |
| [lingbot_depth_worker.py](lingbot_depth_worker.py) | LingBot-Depth 深度补全与可选 YOLO 语义分割常驻推理进程（注意：`ultralytics` 为 AGPL-3.0 可选后端，可切换纯 `lingbot` 模式，详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)） |
| [serve_steered.py](serve_steered.py) | 独立可启动的 BKFS 引导策略服务入口（推理台 `x1_inference.serve` 亦默认内置 BKFS） |
| [sim_bimanual_env.py](sim_bimanual_env.py) & [bench_cpp_dgn.py](bench_cpp_dgn.py) | MuJoCo 双臂仿真联调与单核 Triton / C++ 求解耗时微基准 |

---

## 🛡️ 阶段引导路由（双臂倒苏打水三阶段）

| 任务阶段 | BKFS 行为（未列阶段 100% 直通原策略） |
| --- | --- |
| `grasp_soda_and_cup`（双臂抓握阶段） | `grasp_right_pregrasp`：杯子后 8 cm Standoff → C1 平滑接近 → 抓取 → 竖直抬升（标称杯子位姿 `[0.733, -0.243, 0.194] m`）；左臂 7D 原样保留 |
| `pour_soda_water`（抬升倾倒阶段） | `bimanual_pour_relative`：单侧调平右臂高度/腕部俯仰 + C1/C2 协调双臂倒水相对偏移 `(0.021, 0.076, 0.135) m`（按实际执行频率计时） |
| `place_soda_and_cup`（放杯归位阶段） | 100% 直通原策略，不做任何修改 |

---

## 🧪 快速测试与基准

```bash
# 运行全部运动学、Triton DGN、3D 定位与 BKFS-RTC 集成测试
.venvs/x1-openpi-inference/bin/python -m pytest -q \
  tests/x1_probes tests/x1_inference/test_bkfs_integration.py

# 单独启动引导策略服务
.venvs/x1-openpi-inference/bin/python -m x1_probes.serve_steered \
  --checkpoint /path/to/checkpoint_step --port 8000
```
