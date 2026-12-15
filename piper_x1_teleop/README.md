<div align="center">

# 🕹️ Piper → Quanta X1 跨本体双臂遥操作与仿真（`piper_x1_teleop`）

**读取双 AgileX Piper 主臂 CAN 帧，经前三轴映射 + 后三轴姿态 IK + Ruckig 在线规划，驱动 MuJoCo 仿真或 Quanta X1 真机**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="#-核心能力">核心能力</a> •
  <a href="#-环境安装">环境安装</a> •
  <a href="#-启动模式速查">启动模式</a> •
  <a href="#-安全机制与网络建议">安全与网络</a> •
  <a href="#-离线测试">测试</a>
</p>

<img src="../docs/piper-x1-control-scheme.png" alt="Piper 到 X1 跨本体控制方案" width="88%" />

</div>

---

## ✨ 核心能力

- **跨本体运动学映射**：前三轴按固定零位参考映射，后三轴通过有界最小二乘姿态 IK 实时补偿末端朝向（支持原方向与左右方向镜像，不扭曲腕部旋转；算法推导见 [docs/architecture.md](../docs/architecture.md)）。
- **单/双臂 MuJoCo 高频仿真**：内置 500 Hz 共享物理仿真与 URDF 几何，支持模拟滑块或真实双 Piper 主臂驱动预览，无需连接真机即可验证映射、限位与夹爪比例跟随。
- **Ruckig C2 在线轨迹规划**：支持原模式（直接跟随）与 **Ruckig 在线平滑模式**（`v=1.5 rad/s, a=7.5 rad/s², j=75 rad/s³`，自带 5/10/20 ms 同步余量回退与静止数值残差归一），仅在收到 SDK 成功回执后提交规划状态。
- **固定零位绝对映射与独立夹爪线程**：`mapping_mode: "absolute"` 保持主从参考恒定，起步/断流恢复时平滑接合目标；独立 10 Hz 夹爪发送线程将 Piper `0x159` 目标（满量程默认 `70 mm`）按比例映射至 X1 夹爪（`0–1.53`）。
- **通信超时等待与自动恢复**：遇到网络抖动或短暂 `DEADLINE_EXCEEDED` 时自动停发并等待在途调用结束，待源时间戳前进且反馈稳定 `250 ms` 后自动平滑续接；真实硬件保护、限位越界与非法数据则严格停机。
- **内置安全归位**：支持双臂采集姿态归零（双夹爪全开、升降 `0.304 m`、双臂零位）及原生 ROS 归位（详见 [docs/homing-backends.md](docs/homing-backends.md) 与 [docs/robot-home.md](../docs/robot-home.md)；机器人端主机脚本 `control_robot.py` 与 `arms_factory_home.sh` 需由厂商/现场机器人环境提供）。

---

## 📦 环境安装

需要 **Python 3.12**、Linux SocketCAN 与 Tk 支持（厂商 `x2robot 1.0.9` wheel 需另行获取，不随仓库分发）：

```bash
cd piper_x1_teleop
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-planner.txt

# 仅连接真机时需要安装厂商 SDK wheel（--no-deps 保持锁定依赖版本）
.venv/bin/python -m pip install --no-deps /path/to/x2robot-1.0.9-py3-none-any.whl
```

模型授权：Piper URDF 来自 `agilexrobotics/piper_ros`（MIT，`models/PIPER_LICENSE`）；Quanta X1 URDF 来自厂商 SDK 1.0.9（Apache-2.0，`models/X2ROBOT_LICENSE`）。

---

## 🚀 启动模式速查

| 场景 | 命令 | 说明 |
| --- | --- | --- |
| **1. 纯模拟 + MuJoCo 预览** | `./launch.sh --mujoco-demo` | 无需硬件，滑块驱动单臂 MuJoCo 模型 |
| **2. 纯 UI 理想跟随 Demo** | `./launch.sh --demo` | 不依赖 MuJoCo，快速检查界面与映射 |
| **3. 真实双 Piper → 双臂 MuJoCo** | `./launch_dual_mujoco.sh` | 双路 CAN（1 Mbps）驱动 500 Hz 共享双臂仿真；加 `--autostart` 自动对齐启动 |
| **4. 单臂真机对比入口** | `.venv/bin/python start_live_compare.py --side left --mode ruckig` | 启动后只读连接，支持断开后切换 `legacy` / `ruckig` 对比 |
| **5. 双臂真机控制面板（常用）** | `./launch_dual_live.sh` | 固定零位映射 + Ruckig + 通信恢复 + 归位按钮；启动后默认为只读，手动点击「开始双臂跟随」才发送运动 |

<p align="center">
  <img src="docs/mujoco-preview.png" alt="MuJoCo 中的 X1 预览" width="76%" />
</p>

### 首次真机配置核对

1. 复制 `config.example.json` 或核对 `config.dual-live.json` 及其引用的基础配置，按现场实际填写：
   - 机器人 SDK gRPC 地址（例如 `<robot_ip>:50051`）与 ROS 反馈 SSH 主机别名；
   - 左右主臂 SocketCAN 接口（如 `can0` / `can1`）及各自 USB 适配器序列号（运行时强制核对序列号，防重插漂移）；
   - `arm_pairing`（`same_side` / `cross_side`）与 `motion_direction`（`native` / `mirror_lateral`）。
2. 先保持 `live_motion_verified: false` 以只读模式连接，确认反馈时间戳持续前进（~100 Hz）、方向与主从侧别完全无误，并在确认硬件急停就绪后再开启实机跟随。

---

## 🛡️ 安全机制与网络建议

- **推荐千兆有线直连**：实测有线网口往返延迟均值 `< 0.5 ms`（Wi-Fi 省电模式下长尾可达数百毫秒）。如使用无线调试，可用 `tools/wifi_power_save.py` 核查 Wi-Fi 省电状态。
- **控制锁互斥**：独立控制面板与 `x1_data_collection` 内置示教、`x1_inference` 实机执行共用设备控制锁，禁止多窗口并发下发运动指令。
- **软件暂停 ≠ 硬件急停**：界面暂停仅停止后续发送（仍可能有 1 条在途 RPC），真机操作必须随时备好硬件急停；MuJoCo 仿真场景默认关闭碰撞检测，不替代真机避碰检查。
- **诊断日志**：每次会话异步记录 `logs/**/teleop-*.jsonl`（含求解耗时、RPC 耗时、规划导数与故障原因），可用 `tools/compare_live_sessions.py` 离线对比不同模式手感与指标。

---

## 🧪 离线测试

```bash
cd piper_x1_teleop
.venv/bin/python -m pytest -q tests
```

覆盖 CAN 解码、参考映射与姿态 IK、Ruckig 静止/同步余量/越界制动、独立夹爪线程、通信超时等待恢复、MuJoCo 动力学闭环与伪 gRPC SDK 校验（无需真机）。
