# 从同步动作块到分阶段实时推理：π0.5 双臂实机 RTC 工程设计

本文总结 **Bimanual-π** 在真实双臂长程操作中，将 π0.5 策略从同步前缀执行演进为 **50 Hz 分阶段实时动作分块（Real-Time Chunking, RTC）+ 块内整形 + Ruckig 在线跟踪** 的核心工程设计与常见陷阱。[RTC 调度实现](../x1_inference/rtc.py) · [RTC 采样实现](../x1_inference/rtc_policy.py) · [控制器](../x1_inference/controller.py)

---

## 1. 实机执行的三个核心矛盾

在真实双臂长程任务中，策略每步接收三视角图像、14 维绝对关节/夹爪状态与当前阶段提示词，输出 50 步绝对动作块（$H = 50$）。仅看离线单块轨迹是否平滑远远不够，真机闭环必须同时解决三个问题：

1. **停顿（Pause）**：同步模式执行完前 $k$ 步才发下一次请求，单次推理延迟（~120–180 ms）会直接表现为机械臂周期性“走走停停”。
2. **接缝抖动（Seam Jitter）**：相邻动作块在同一物理时刻给出的关节目标存在微小分歧，换块处容易出现阶跃与高频速度反向。
3. **阶段进展拖延（Horizon Starvation）**：对于需要“保持一段时间再回正/退出”的长程阶段，如果每次推理过快换块（例如每 5 步重规划），模型规划在动作块后半段的退出动作会被反复推迟，导致机械臂停在高位迟迟不推进下一阶段。

---

## 2. 系统架构演进与推荐机制

### 2.1 RTC 按观测时间接手与窗口约束

RTC 允许策略在执行当前动作块的同时异步计算下一块：设观测取自控制拍 $t_o$、新块于拍 $t_a$ 到达，则新块从索引 $t_a - t_o$ 接手，计算期间已执行/即将执行的旧动作作为参考前缀约束新块去噪。

- 设 $d$ 为有效延迟拍数、$s$ 为两次请求间隔、$H_u$ 为观测有效期内可执行拍数，连续无欠载流水线要求：

$$d \le s \le H_u - d$$

- 采用 **`action_horizon = 50`**（在 30 Hz 下覆盖 1.67 s，在 50 Hz 下覆盖 1.0 s）为异步重推理与换块融合提供充足余量；短窗口（如 $H=10$）在真机网络/GPU 延迟下极易缓冲欠载。
- 采样方式默认选用 **`inpaint` 软掩码**：在每个去噪步以 $x \leftarrow w_i x_{\mathrm{ref}} + (1 - w_i) x$ 约束参考区（已冻结行 $w_i = 1$，重叠区内线性平滑衰减至 0），与 `guided` 相比无需反向传播梯度、零额外推理耗时且换块更柔和。

### 2.2 动作块整形 + 块间融合 + Ruckig 跟踪

原始 VLA 预测块往往包含较高比例的高频速度抖动与偶发单拍跳变，因此在下发前依次经过三道处理：

1. **块内离群修复与三次 B 样条平滑**（[chunk_trajectory.py](../x1_inference/chunk_trajectory.py)）：仅对**自由生成段**检测孤立尖峰或越界后缀（**绝不将冻结前缀边界误判为块内跳变**），随后对未来关节轨迹做偏离有界（$\le 0.025\text{ rad}$）的三次 B 样条平滑；夹爪保持离散目标。
2. **同时间轴块间融合**（`rtc_blend_ms = 680`）：新旧动作块按物理时间对齐，在重叠窗口内平滑过渡至新目标，消除换块阶跃。
3. **Ruckig 在线时间最优平滑规划**（[tracking_planner.py](../x1_inference/tracking_planner.py) · [motion_worker.py](../x1_inference/motion_worker.py)）：将带速度/加速度参考的目标交给 Ruckig（推荐限值 `v = 1.5 rad/s, a = 7.5 rad/s², j = 75 rad/s³`，关节限位内缩 `0.055 rad`），实时认证整段多项式轨迹与制动路径均在安全限位内。

### 2.3 按阶段分配重规划间隔与交接策略

**不同阶段对“重规划频率”与“旧计划保留时长”的需求截然不同**：

- **高反应阶段（如 `grasp_soda_and_cup` 双臂抓握阶段）**：需频繁吸收最新观测对准苏打水瓶与杯子，宜使用较短间隔（5 拍）或无旧块参考的异步采样，并支持开启 **7D 左臂 RTC + 右臂局部人工接管**（人工协助抓稳易变形水杯，左臂由策略自主抓苏打水）。
- **持续动作与自然回正阶段（如 `pour_soda_water` 倾倒与 `place_soda_and_cup` 放回阶段）**：观测变化小、倾倒回正动作位于预测块后段，宜使用较长重规划间隔与参考窗口（推荐 `execute_steps = 20`，约 0.4–0.67 s），确保模型有足够步数把已规划的倾倒回正动作执行到位。
- **阶段自然切换防弹弓**：自然切阶段时保留短时已验证旧轨迹尾部并保持夹爪开度，等待新阶段首块到达后通过 `stage_entry_bridge` 平滑衔接；人工切阶段或超时报警则立即撤销旧计划。
- **异常自动降级与恢复**：单个预测块被拒时继续执行仍合法新鲜的旧行并立刻重试；连续 3 块失败再退回无参考安全恢复，连续取得 3 个合格块后自动恢复 RTC。

---

## 3. 推荐实机配置汇总

完整配置见预设文件 [recommended_bimanual_rtc_bkfs.json](../x1_inference/presets/recommended_bimanual_rtc_bkfs.json)：

| 参数 | 推荐值 | 说明 |
| --- | --- | --- |
| `fps` / `command_fps` | `50` / `50` | 50 Hz 高频轨迹下发 |
| `rtc_method` | `inpaint` | 软掩码 inpaint，零额外去噪耗时 |
| `rtc_execute_steps` / `rtc_blend_ms` | `20` / `680` | 兼顾顺滑度与长程阶段推进 |
| `denoise_steps` | `10` | 保持标准 10 步 Euler 精度 |
| `condition_chunks` / `blend_chunks` / `track_velocity` | `true` / `true` / `true` | 开启块内去噪、块间融合与速度跟踪 |
| `inference_trajectory` | `ruckig` | `v=1.5, a=7.5, j=75`, `joint_limit_inset=0.055` |

---

## 参考文献

1. Physical Intelligence et al. (2025). [π0.5: A Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054).
2. Kevin Black, Manuel Y. Galliker, Sergey Levine (2025). [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339). NeurIPS 2025.
