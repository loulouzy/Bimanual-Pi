# 轨迹剪辑台：初号机（已扩展边录边标与旧采集兼容）

独立的、剪映式布局的**机器人片段评价桌面平台**。
不是通用视频制作软件，也不是已经完成的强化学习系统。

现已新增顶部“技能编排”模式：技能接口、串行拖拽编排、无机械臂演练，以及受验收门控的
Harness执行适配与运行观察。原回放评价保持独立，详见 [技能编排首版](SKILL_COMPOSER_V1.md)。
现有左右对齐仍为候选技能，未登记实机验收，不能自动连续真机执行。

## 启动

```bash
bash /path/to/trajectory_editor/gui/run_feedback_editor.sh
```

也可以：

```bash
python3 /path/to/trajectory_editor/scripts/workflow.py feedback-editor
```

界面使用已有 `.venv-harness-client` 的 Qt/Pillow/numpy，不加载模型或 ROS，
不配置 CAN、不使能机械臂、不启动训练、不修改任何 checkpoint。
不需要同时打开真机推理窗口即可查看旧数据。

## 初号机可以做什么

- 左侧素材库，中间视频回放与双臂轨迹，底部四轨时间轴；片段检查器横向放在时间轴上方，集中显示起止时间、质量、阶段、备注、操作按钮和已标注片段。
- 四轨分别显示画面、双臂反馈概览、模型/人工/复位控制来源、质量标注。
- 0.25/0.5/1/2 倍速、逐动作步进、三相机视角切换、关节轨迹选择、缩放。
- 拖拽评价轨道选择范围；白色边缘调整范围；点击色块编辑。
- 优秀、正常、错误、无法判断四类标签；任务阶段和备注。
- 入点/出点、按播放头分割、撤销/重做、标注历史版本。
- 导出所选片段的实际动作、反馈状态、三相机画面和标签。

现新增**独立于评价标注的 rollout 视频＋动作联动剪辑**：视频/动作轨选块，B 分割，
选区分块、删除块/选区、裁边、撤销重做，剪后播放自动跳过删除段；可在推理持续录制时操作，
并导出已录制前缀的快照。导出包含真实 MP4、同步动作/反馈、分块 NPZ、三相机图片与时间映射。
不必先打质量标签。详见 [rollout 联动剪辑使用说明](ROLLOUT_EDITING.md)。

**目前支持推理过程中录制、回看、圈选标注，以及录制结束后的编辑。**
回放画面由真实相机帧构成，播放时间来自记录的 ROS 时间戳，
不是按固定视频帧率猜测动作时间；逐“帧”实际步进的是指令/观测采样。
相机低于指令频率时，连续两个动作可能显示同一张图，这不是重复采样错误。

## 第一次体验

点击右上角“体验演示”，会创建带有明显 **SYNTHETIC DEMO / NOT ROBOT DATA**
水印的合成录制。演示只用于熟悉界面，不对应任何机器人、模型或实际成功率。
导出仍会保留 `demo_only=true`、`training_ready=false`，不得作为机器人训练数据。

1. 在底部评价轨道拖拽圈选一段，或播放后用“设入点/设出点”。
2. 在时间轴上方的片段检查器选择质量，填写原因，点击“添加片段”。
3. 点击时间轴色块，拖白色边缘或修改起止秒数，点击“更新片段”。
4. 在所选片段内部移动播放头，点击“按播放头分割”。
5. 保存标注；再导出片段数据。

检查器中修改范围、标签或备注后，必须先添加/更新片段，再保存。
未应用修改会阻止保存并提示，不会悄悄丢失。
重新圈选可先点“新建选择”；Shift 拖拽可在已有色块上重新选择范围。
不同片段不能重叠，避免同一动作被赋互相冲突的标签；相邻区间可以共用边界。
起止采用半开区间 `[start_ns, end_ns)`，起止输入会吸附到实际指令时间。

快捷键（不在文字输入框内时）：Space 播放/暂停，左右键逐动作，I/O 入点/出点，
Ctrl+Z 撤销，Ctrl+Shift+Z 重做；Ctrl+S 保存。
评价检查器的“删除标注”只删标注；新增联动工具栏的“删除块/删除选区”会将对应视频与动作
一起从预览和导出结果移除。两者都不删除原始画面、动作或 MCAP。剪辑和标注通过
“保存工程”一起保存，旧版本保存在 `annotation_history`。

## 推理时边录边标

1. 重新打开普通推理窗口或 Harness 窗口，确认勾选“推理时录制…”（默认勾选）。
2. 点击推理窗口的“打开剪辑台 · 边录边标”，或执行：

```bash
bash /path/to/trajectory_editor/gui/run_feedback_editor.sh --follow-latest
```

3. 按原有安全流程启动推理。剪辑台等数据落盘后自动跟随，通常有约0.5秒以上缓冲；
   这不是硬实时监控或急停界面。
4. 取消“跟随直播”，或拖动播放器/选区，回看刚才的动作并添加、分割、保存标注。
   **播放器暂停不会停止推理或录制。** 机器人停止仍须在原推理窗口/硬件急停操作。
5. 勾回“跟随直播”返回最新位置。关闭剪辑台也不会停止记录器。

数据实时追加到 `data/feedback_editor/live/inference_*/`，不是等 MCAP 关闭才生成回放。
图片压缩、JSONL落盘在有界后台队列中执行，不增加机器人发布者。
发布指令前只读取14维状态及现有相机消息引用，发布成功后排队保存。
等待模型/暂停发指令期间，独立的10Hz只读采样继续记录画面和反馈，动作记为缺失，
**不会把最后一个动作重复伪造成新指令**。时间轴的“仅观测”就是这些区间。
命令密集时合并过近的观测采样，避免重复点；实际指令保留。
所有采样均包含实际时间戳，相机年龄超限仍会明确标记。

`live.json` 显示心跳、落盘数、丢弃数、错误和结束状态；`frames.jsonl` 每行只在图像已写好后提交。
前端忽略未写完整的最后一行。队列满或录制出错会显示/记录警告，不能认为数据完整。
标注绑定稳定 session_id，轨迹增长不会使之前标注失效。导出仍是中立反馈包，不自动训练。
现场负载/延迟和连续长时录制尚需实测；本次没有启动机器人。

## 导入旧采集和 Harness 录制

左侧素材库默认列出 `/path/to/trajectory_editor/data/recordings/episode_*`。
双击具体条目自动准备回放；也可点击“打开采集／录制目录”选择整个 recordings 根目录，
再从左侧双击具体 episode。不会尝试把根目录当成单条 Harness 会话。

旧采集只需要 `episode.json + bag/*.mcap`，不要求 `session.json` 或 `audit.jsonl`。
读取相机和真实关节反馈，若双臂可验证指令不足或原校验未通过，仍允许看画面、轨迹及标注，
但显示“只读回放/动作缺失”，导出 `action=null`、`action_available=false`、
`suggested_use=review_only_missing_action`。不会把测量状态当成已发布指令。
旧校验状态与任务好坏不是同一标签。没有 MCAP 的失败/未完成录制会单独提示，无法恢复不存在的图像。

已实际导入 `episode_sample_demo`，对应回放包
`data/feedback_editor/replays/legacy_example_v1`；可以直接双击，不需要重复转换。
该条有61个回放观察，但没有完整可验证的双臂动作，已按观察数据处理。

Harness 输入目录则是已正常关闭的会话，例如：

```text
data/corrections/session_实际时间戳/
  session.json
  audit.jsonl
  bag/bag_0.mcap
```

点击“打开采集／录制目录”，选择会话目录。平台会在后台生成回放包，显示导入状态。
处理期间请等待导入完成后关闭窗口。异常中断会保留不完整回放包，不能打开或用于训练；
重新导入会使用新目录，不覆盖旧包。

没有人工接管也可以导入：MODEL 指令保留，失败会话也不因为任务失败而被过滤。
原始 session 的 `bag_finalized` 与 audit 结束事件必须表明录制已正常关闭；
“任务失败”和“录包损坏/未关闭”不是同一件事。

任意 MP4 没有机器人时间戳与轨迹，本版仍不将其冒充机器人经验导入。

命令行等价入口：

```bash
python3 /path/to/trajectory_editor/scripts/workflow.py feedback-data prepare \
  --session /path/to/trajectory_editor/data/corrections/session_实际时间戳 \
  --output /path/to/trajectory_editor/data/feedback_editor/replays/实际素材名 \
  --max-camera-age-ms 120
```

导入做两遍 MCAP 扫描：先索引相机时间戳，再压缩被指令引用的相机画面，
不会把完整录制的所有 raw 图像同时塞入内存。原始 MCAP/audit 保持只读。
前端 `QProcess` 通过既有 model Python 读取 MCAP，不向 ROS 网络发消息。
大型录制仍受磁盘容量、解码与压缩速度限制；初号机尚无取消/断点续导功能。

## 同步与数据含义

- state：`audit.state_at_publish`，实际发布指令时读取的14维双臂反馈。
- action：`audit.action`，通过现有安全处理后实际发布的绝对14维目标。
- 上述字段是 Harness 格式；旧采集 state 来自关节反馈的因果重采样，action 只有通过原校验且落在可用区间才提供。
- 实时格式中 state/相机来自发布前的只读快照，action 在双臂发布返回后记录；它不是每次模型请求的完整输入封存。
- 图像：每个命令时刻之前最近的相机采集帧，不使用未来图像。
- 相机缺失或超过允许年龄的动作仍可回放，但导出会排除并记录原因。
- 默认允许相机年龄120ms；这是允许误差，不是对同步精度的保证，可按现场频率收紧。
- 指令日志缺少反馈、存在非有限值、控制权不匹配、时间倒退时拒绝导入。
- 命令序号、控制来源和 generation 保留；导出不会跨来源、generation、100ms指令断档。

## 文件与导出契约

默认工作区：`/path/to/trajectory_editor/data/feedback_editor/`

```text
replays/素材名/
  bundle.json                 # 完整性、任务、checkpoint、来源与哈希
  trajectory.npz              # 每条实际指令的状态/动作/时间/图像索引
  images/{front,left,right}/  # JPEG 回放画面（不是无损原始图像）
  annotations.json            # 片段标签、原因、起止ROS纳秒时间
  annotation_history/        # 历史版本
```

“导出片段数据”在所选位置创建全新目录，不覆盖已有数据：

```text
feedback_时间戳/
  feedback.json               # 来源、标签版本、片段列表、排除原因与文件摘要
  fragment_00000.npz          # 可变长片段数组，image_index 仍索引原回放包
  transitions.jsonl          # 图像相对路径、state/action、标签、下条状态
  images/                    # 本导出引用的画面副本
```

下游读取独立图像路径时使用 `transitions.jsonl`，不要用 NPZ 中原始 image_index
猜测新目录中的图像序号。所有画面副本和动作文件均有摘要；导出发现源画面变化会拒绝，
`feedback.json.complete` 保持 false。

导出按控制来源/代际/断档/相机失效切开，RESET 不进入训练候选片段。
短于50帧的片段保留，并报告完整50步窗口数量；不会用模型或复位动作填满它。
“无法判断”也保留，但不应当提供质量监督。

**这是中立反馈数据包，不是 LeRobot 训练集，也不是已接好的 RL replay buffer。**
`reward=null`、`terminal=null`；最后一条转移是 `transition_censored=true`，
标注片段结束不代表任务终止。包内 `next_state` 只是下一个记录指令时刻的反馈，
不会越过片段边界或控制切换。
优秀且具有已验证动作的 `positive_sft_candidate` 只是候选用途，尚需后续加载器核验并构造模型动作块。
没有实际动作的观测保留画面质量评价，不能因为标成优秀就成为动作示教。
所有包均为 `training_ready=false`；本版没有优化器、奖励模型、价值模型或模型部署按钮。

## 与原 HG-DAgger 的关系

原 `review-correction / convert-corrections / train-corrections` 路线保持不变。
新平台覆盖自主与人工轨迹的质量评价，不冒充“仅成功人工段”的旧数据格式。
初号机没有把导出的标注反馈直接接入旧微调入口，避免错误样本被当作示教。

后续扩展：优秀片段 LeRobot 导出及带掩码训练 → 片段奖励/偏好学习 →
RLinf RECAP 对接 → 新旧策略评测及手动切换。自动奖励仍未接入。

## 离线验证

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest -q -p no:cacheprovider \
  /path/to/trajectory_editor/tests/test_feedback_editor_data.py \
  /path/to/trajectory_editor/tests/test_feedback_editor_gui.py

/path/to/openpi-env/bin/python -S \
  /path/to/trajectory_editor/scripts/model_python.py \
  /path/to/trajectory_editor/tests/check_feedback_editor_e2e.py
```

测试覆盖真实 Qt 操作、标注冲突、并发版本、撤销分割、文件被改动、实际 ROS2 MCAP 格式解码、
自主优秀与错误区间、控制切换、复位排除及独立数据包。MCAP 内容为合成测试，
不代表已完成现场录制同步或训练效果验证。

2026-10-20 验证：新平台测试和原有数据/工作流回归共50项通过；合成 MCAP 端到端验证通过。
已准备 `data/feedback_editor/replays/demo_v0` 演示素材；启动后可在素材库双击打开。
界面截图位于 `docs/test-previews/feedback_editor_v0.png`，截图内容明确为合成演示。

同日扩展验证：编辑器/实时记录/原工作流数据测试共60项通过；普通推理Qt回归22项通过、1项跳过；
Harness/接管回归18项通过（两套推理GUI在独立进程测试，避免同名模块相互污染）。
新旧格式合成MCAP端到端测试均通过；真实旧采集已实际导入并由Qt显示，截图
`docs/test-previews/feedback_editor_legacy.png`。没有启动机械臂或正式训练。

时间轴布局调整后验证：共62项测试通过（新增常规/窄窗口布局检查），片段检查器已移至时间轴上方；
演示和真实旧采集的界面截图已更新。此项仅调整编辑器布局，不改变推理、数据记录或训练逻辑。
