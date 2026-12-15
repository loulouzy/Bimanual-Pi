# X1 数据采集适配说明

入口由 [x1_data_collection/trajectory_editor.py](../x1_data_collection/trajectory_editor.py) 提供，可通过采集台右上角「打开剪辑台」或 `./x1_data_collection/launch_editor.sh` 启动。使用系统 Python/PyQt5，无 ROS、CAN、SDK 或模型连接。

`x1_bimanual_v1` 已完成片段导入为独立 replay，源图像、frames/events/metadata 完整复制到 `source_episode/` 并校验 SHA-256。动作与反馈保持原始 7/14 维，`signal_contract.kind=x1_joint_rad_gripper_ratio_v1`，关节 rad、夹爪 0–1，明确 `arm_order`，不伪造另一侧的零数据。

窗口提供三相机同步预览、联动剪辑、阶段标注、保存工程、视频/动作导出，以及「另存 X1 采集片段」（将不连续保留块分别导出为独立片段，不篡改源时间戳或等待保持年龄）。详细用法见 [x1_data_collection/README.md](../x1_data_collection/README.md)。
