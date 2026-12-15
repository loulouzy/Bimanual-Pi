# 归零与 SDK 恢复部署

控制台和数采 GUI 均可显式请求归零。数采 GUI 提供两种后端，动作不同，不会在失败时自动切换：

| 后端 | 双臂 | 夹爪 | 升降 |
| --- | --- | --- | --- |
| 采集姿态归零（SDK） | 六轴零位，从实测姿态插值 | 全开，SDK目标1.53 | 0.304m |
| 厂家原生 ROS 归位 | 厂家 MoveIt / 状态机归位 | 厂家配置为闭合目标 | 由厂家流程决定 |

先关闭本窗口示教并等待在途请求结束，再检查任务、SDK实时状态和保护反馈。归零完成或失败后不自动恢复跟随。软件暂停/中断不等于硬件急停。

## 机器人端文件与厂商依赖边界

机器人主机部署目录（默认 `~/robot-homing/`）由**本仓库脚本**与**用户从机器人厂商/主机环境提供的外部脚本**共同组成：

### 1. 本仓库提供的脚本（`piper_x1_teleop/robot_scripts/`）

```text
arms_factory_home.py                # 采集姿态归零主脚本（依赖下方主机端 control_robot.py）
home_feedback.py / home_modes.py / sdk_task_state.py
readonly_supervisor.py
native_home.py / native_home_bridge.py
sdk_recovery_cli.py / sdk_recovery_worker.py / recover_sdk_task.py
```

（对应的终端/GUI 入口脚本 `piper_x1_teleop/recover_sdk.sh` 位于 `piper_x1_teleop/` 根目录。）

### 2. 需用户从机器人厂商/主机环境提供的外部文件（不包含在本仓库中）

- **`control_robot.py`**：厂商/机器人主机侧已有辅助模块，需与 `arms_factory_home.py` 位于同一 `PYTHONPATH` 目录，提供以下 4 个接口函数：
  - `acquire_process_lock()`：获取并持有 `/tmp/quanta_pico_teleop.lock` 排他锁，返回可 `.close()` 的句柄；
  - `arm_controller(robot, side)`：按 `'left'` / `'right'` 返回对应 SDK 手臂控制器；
  - `require_success(resp, label)`：校验 SDK RPC 返回成功；
  - `get_manipulator_mode_or_unset(robot, timeout)`：读取当前伺服控制模式。
  - **重要**：已有机器人部署请直接保留原厂/主机自带完整 `control_robot.py`，切勿覆盖。
- **`arms_factory_home.sh`**：部署在机器人主机 `~/robot-homing/arms_factory_home.sh` 的薄封装脚本，用于在主机虚拟环境中调用 `arms_factory_home.py`，例如：
  ```bash
  #!/usr/bin/env bash
  set -euo pipefail
  DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PY="${X1_HOME_PYTHON:-$DIR/.venv/bin/python}"
  exec "$PY" "$DIR/arms_factory_home.py" "$@"
  ```
  其中 `X1_HOME_PYTHON` 指向已安装 NumPy、SciPy、grpcio 与厂商 `x2robot` SDK 的 Python 解释器。

### 3. 主机别名与容器名配置

默认占位符为 SSH 主机 `robot-host`、SDK 容器 `<sdk-container>`（代码与配置默认占位 `x1-sdk-server`，可通过环境变量 `X1_ROBOT_SSH_HOST` / `X1_SDK_CONTAINER` 或 `x1_data_collection/config.json` 与 `piper_x1_teleop/config.*.json` 覆盖）。迁移到不同用户名、路径或容器名时请同步调整。更新本仓库不会自动部署或执行机器人端文件。

## 只读核对

在机器人端对应脚本目录中执行：

```bash
./arms_factory_home.sh --feedback ros --check
./recover_sdk.sh --check
```

`--check` 只读反馈或状态，不发送归零/恢复请求。只有用户明确执行归零或选择恢复动作时，才走各自的写操作。首次迁移应先核对物理侧别、目标高度、夹爪行程和运动路径。

采集姿态归零显式执行 `./arms_factory_home.sh --feedback ros --server <SDK地址>`。厂家原生归位通过 `native_home_bridge.py --execute` 调用厂家服务，保留原控制器/安全状态检查及心跳中断机制。

SDK恢复入口默认只读；`--recover`、`--recover-exception`、`--restart-sdk` 具有不同范围。GUI恢复按钮使用受限流程，检查预期故障任务、反馈和静止条件，必要时只重启配置中的SDK容器一次，不自动恢复遥操。详见 [SDK恢复说明](../piper_x1_teleop/docs/recover-sdk.md) 与 [两种归零后端](../piper_x1_teleop/docs/homing-backends.md)。
