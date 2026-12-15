# X1 SDK 异常恢复

在开发电脑运行（默认 SSH 主机占位符为 `robot-host`，可通过 `X1_ROBOT_SSH_HOST` 或 `--host` 指定；SDK 容器默认占位符为 `x1-sdk-server`，可通过 `X1_SDK_CONTAINER` 或 `--container` 指定）：

```bash
cd /path/to/Bimanual-Pi
./piper_x1_teleop/recover_sdk.sh --host <robot-host> --container <sdk-container> --check
./piper_x1_teleop/recover_sdk.sh --host <robot-host> --container <sdk-container> --restart-sdk
```

执行恢复前，在采集窗口点击“暂停双臂／取消等待”，再点“断开示教”；停止其他控制程序。恢复脚本不会强行关闭窗口或抢占控制锁。

`--check` 为默认操作，只读任务、SDK 状态、厂家监控和真实双臂反馈。

`--recover` 仅对 `type=5,status=4,error_code=4` 发送一次结束 SDK 任务请求。请求被拒绝、超时或状态发生变化时退出，不自动重发。健康 SDK 和其他任务会被拒绝处理。

`--restart-sdk` 先执行上述任务释放流程。只有确认任务空闲、SDK 仍为 ERROR、保护反馈正常且双臂静止时，才重启一次配置中的 SDK 容器（`--container <sdk-container>`），等待 ROS 环境就绪，再确认任务空闲及 SDK 状态为 UNINITIALIZED 或 STOPPED。若 SDK 已经处于这两种状态，不重复重启。脚本不启动 SDK 模式、不发送运动目标、不归位、不恢复遥操，也不重启其他容器。

`--recover-exception` 为单独的可选操作：通过厂家 `/application/recover_exception` 请求恢复。厂家硬件监控或综合监控存在故障时自动拒绝调用，也不会清除安全控制器保护；不是常规恢复步骤。

所有写操作都取得本机遥操锁和机器人控制锁。连接 EOF、心跳中断、Ctrl+C、反馈缺失或服务超时均停止后续操作。已经发送的请求可能仍在执行；先运行 `--check` 核实结果，不要直接重复恢复。脚本不能代替硬件急停，也不能阻止未使用本项目控制锁的外部客户端。

可通过 `--host <user>@<robot-ip>` 指定目标（例如 `--host user@192.0.2.10`）。在机器人主机上的部署副本使用 `--local`，例如：

```bash
bash ~/robot-homing/sdk-recovery/recover_sdk.sh --local --container <sdk-container> --check
bash ~/robot-homing/sdk-recovery/recover_sdk.sh --local --container <sdk-container> --restart-sdk
```

`.sh` 与 `robot_scripts/sdk_recovery_cli.py`、`sdk_recovery_worker.py`、`native_home_bridge.py` 一起使用，不要只复制入口文件。诊断 JSON 日志保存在脚本目录的 `logs/sdk-recovery/`。

采集窗口的“恢复SDK（必要时重启）”按钮已绑定机器人端入口。GUI 额外传入 `--stdin-heartbeat`，由窗口发送 alive 心跳；cancel、EOF 或心跳超时会中止后续恢复阶段。手工在终端运行时无需此参数。修改按钮后需重开采集窗口加载新代码。

## 典型恢复行为说明

当异常 SDK 任务通过厂家的 STOP 请求结束后，SDK 服务仍可能在 `/sdk/status` 报 ERROR（例如 `Task operation service timed out in 10 seconds`）。仅重启 SDK 容器后，SDK 状态会变为 UNINITIALIZED（0）并清空错误原因，任务恢复空闲 `type=0,status=1`，双臂位置保持不变。部分固件在任务结束后仍保留历史 `error_code=4`，因此空闲且 SDK 未运行时不将该残留码单独判为恢复失败。

该恢复流程仅负责释放异常任务及使 SDK 服务退出错误状态，不会自动启动 SDK 模式或下发运动；若存在底层厂家硬件监控异常仍需另行排查。
