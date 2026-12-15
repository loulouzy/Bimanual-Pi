# 两种归位方式与 SDK 超时排查说明

采集窗口的“归零方式”可以选择原有采集姿态，或厂家原生 ROS 归位。两者动作不同，不会自动切换，也不会失败后自动改走另一条路径。

| 方式 | 双臂 | 夹爪 | 升降 | 说明 |
| --- | --- | --- | --- | --- |
| 采集姿态归零（SDK，默认） | 六轴零位，实测位置起步插值 | 全开，目标 1.53 | 0.304 m | 通过 SDK 关节插值到达固定采集初始姿态 |
| 厂家 ROS 归位（可选） | 厂家 MoveIt `ik_homing`，安装配置为双臂零位 | 厂家配置目标 0，闭合 | 厂家流程决定，不保证 0.304 m | 通过厂家原生 ROS 服务调用；首次部署请先做只读核对 |

如需保持夹爪全开和高度 0.304 m，继续选第一项。第二项不是第一项的无 SDK 等价实现。不要手持物品试用会闭合夹爪的厂家流程。

## SDK 模式切换超时原因与防重发策略

早期机器人端 `arms_factory_home.py` 会无条件调用 `system.set_work_mode(SDK)`，客户端期限只有 0.5 秒，即使已在 SDK 模式也重复请求启动内部 SDK 任务。相机只读连接、任务英文文本及两个映射下拉框不会调用这个 setter；正常跟随的显式启动也有自己的模式激活过程。

当厂家日志出现 `Task operation service timed out in 10 seconds`，且 `GetCurrentTaskInfo` 返回 `type=5, status=4, error_code=4`（type 5 为 SDK，status 4 为暂停，error_code 4 为运行错误）时，仅延长客户端超时无法解除残留任务状态。即使停止旧任务并重新启动 SDK 后，厂家任务记录仍可能保留历史 `error_code=4`；`RobotArmState.current_control_mode` 仅反映伺服控制模式，也不能单独证明全局 SDK 工作模式正常。

因此归位与本地示教激活统一采用联合判据：历史 `error_code=4` 只有在任务为 `type=5,status=3` 且独立订阅的 `/sdk/status` 为 RUNNING（1）、错误原因为空时才接受；不修改或抹除厂家原始错误码。SDK 实时状态最大年龄 1.5 秒，任务最大年龄 0.75 秒，并保留原有保护和关节反馈新鲜度检查。模式请求后的确认要求两项数据均在本次请求开始后收到；任务初始化或短暂不一致时只等待最多 3 秒，不重发模式请求；SDK 真实 ERROR、暂停任务、其他错误码或其他控制任务仍会阻止启动。

关键保护机制：

- 从厂家 ROS 服务读任务状态，SDK 任务健康运行时直接复用，关节位置模式已生效时不重复设置。
- 模式切换最多发一次，期限设为 12 秒以覆盖厂家内部 10 秒等待；传输回执异常时只读确认，不重发模式请求。
- 错误任务、暂停 SDK 任务、其他正在运行的任务会阻止归位并显示原因；不自动清保护、重启服务或抢占外部控制（需先在厂家控制台或经 `recover_sdk.sh` 释放异常任务）。
- ROS 只读订阅复用容器现有环境，以心跳、EOF 和独立进程组管理生命周期；关闭后清理本次订阅，不遗留匿名 Python 订阅。

## ROS 路径如何执行

`robot_scripts/native_home.py` 不导入 x2robot、不调用 gRPC，也不直接发布关节目标；它通过 `/application/request/homing`（`protocol/srv/RequestHoming`）请求厂家状态机执行原生流程。保留厂家控制器、安全控制器和保护状态检查。运行时仍复用现有 SDK 容器的 ROS 环境，不要求客户端 SDK 正常，也不表示可以关闭整个容器。

启动前检查机型及真实双臂、夹爪、升降、保护与任务反馈的新鲜度，确认归位、任务查询和中断服务可用；等待其他任务释放，异常或超时则拒绝，不停止其他任务。

单次请求发出后，成功回执不等于归位完成：必须观察到本次归位任务／规划正在执行，再观察到厂家归位规划完成和双臂真实误差均小于 0.03 rad，稳定 0.3 秒后才报告完成。重复的旧完成状态不能直接判成功。

点击中断、退出窗口、输入管道断开或心跳失联时，请求 `/application/request/task_operation` 停止本次 HOMING 任务（type 6），等待回执和任务释放。不会向 SDK／遥操任务发送通用停止。反馈缺失、厂家拒绝或结果未知会停止后续操作并报告；客户端中断不能替代硬件急停。

`native_home_bridge.py` 在机器人主机持有原控制锁 `/tmp/quanta_pico_teleop.lock`，再进入配置中的 SDK 容器（`X1_SDK_CONTAINER` / `--container`）运行 ROS 客户端。采集端另持本项目控制锁，先完全关闭本窗口示教，防止和本地其他控制台同时发送。完成或中断不自动恢复示教。

机器人端只读检查：

```bash
cd ~/robot-homing
/usr/bin/python3 native_home_bridge.py --container <sdk-container>
```

该命令没有 `--execute`，不会请求运动。GUI 只有在用户选择方式并确认动作后才传 `--execute`。CLI 自行执行运动时还需要 stdin 心跳；不要直接复制 GUI 的执行参数作为独立运动命令。

## 厂家 ROS 接口参考

厂家原生归位依赖机器人端 ROS 安装目录（如 `<vendor_ros_root>`）下的以下接口与配置：

- `<vendor_ros_root>/protocol/share/protocol/srv/RequestHoming.srv`：无请求参数，返回 `res`/`error_code`，不支持传自定义升降高度。
- `<vendor_ros_root>/x2robot_realtime_controller_manager/.../manager.conf`：双臂零位、夹爪 0；归位子任务包含 MoveIt 与夹爪插值。
- `<vendor_ros_root>/ex001_moveit_config/.../ex001_robot.srdf`：`ik_homing` 的 12 个臂关节均为 0。

厂家的 MoveIt 使用其现有碰撞模型与场景，不能据此保证真实桌面物体已全部建模；首次在新场景使用前务必先清空工作区并备好硬件急停。
