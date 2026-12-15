<div align="center">

# ✂️ Bimanual-π 共享轨迹剪辑台（`trajectory_editor`）

**三视角同步回放、实测/目标关节叠加、多轨道阶段标注、Rollout 复盘与原子剪后导出的 PyQt5 桌面平台**

<p align="center">
  <a href="../README.md">← 返回项目首页</a> •
  <a href="#-核心功能">核心功能</a> •
  <a href="#-启动方式">启动方式</a> •
  <a href="#-快捷键速查">快捷键</a> •
  <a href="#-离线测试">测试</a>
</p>

<img src="../docs/media/gui/demonstration-editor.png" alt="轨迹剪辑台主界面" width="90%" />

</div>

---

## ✨ 核心功能

- **多源素材兼容**：原生支持 X1 原始文件录制、MCAP+Zstd 压缩录制及 `x1_rollout_v1` 实机推理 Rollout（14D 双臂 / 7D 单臂，关节 rad、夹爪 0–1）。
- **三视角 + 双曲线同步**：左腕 / 头部 / 右腕同步逐帧播放，叠加 **青色实线实测状态** 与 **橙色虚线动作目标** 及实时差值。
- **多轨道非破坏性剪辑**：独立「画面 / 阶段 / 控制来源 / 片段评价」四轨道，支持分块、删段、裁边、多选批量标注与完整撤销/重做；中间删段两侧自动拆为独立训练片段，绝不拼接伪连续轨迹。
- **原子保存与安全删除**：`Ctrl+S` 原子写出工程与 `saved_data/` 剪后数据；所有删除操作均送入系统回收站，保留原始录制目录完整不动。
- **X1 适配器架构**：详见 [X1_ADAPTER.md](X1_ADAPTER.md)。

---

## 🚀 启动方式

### 方式 1 · 作为 X1 双臂操作集成版启动（推荐）

从仓库根目录运行（自动挂载示教素材库与 Rollout 素材库）：

```bash
./x1_data_collection/launch_editor.sh

# 直接打开 Rollout 素材库
./x1_data_collection/launch_editor.sh --rollout-root /path/to/x1_rollouts
```

### 方式 2 · 独立运行（体验内置合成演示数据）

```bash
cd trajectory_editor
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 如需导入 MCAP / 旧采集数据，另装导入依赖；导出 MP4 需系统安装 ffmpeg
.venv/bin/python -m pip install -r requirements-import.txt

bash run_editor.sh
```
打开界面后点击 **体验演示** 即可在本地生成合成数据体验全部剪辑与标注流程。可通过 `BIMANUAL_EDITOR_PYTHON=/path/to/python` 指定自定义解释器。

---

## ⌨️ 快捷键速查

| 快捷键 | 作用 |
| :---: | --- |
| `Space` / `←` / `→` | 播放暂停 / 逐帧前后步进 |
| `I` / `O` | 设置选区入点 / 出点 |
| `B` / `Delete` | 在播放头分割 / 删除所选片段 |
| `Ctrl+A` / `Shift+点击` / `Shift+拖拽` | 列表或轨道批量多选片段 |
| `Ctrl+Z` / `Ctrl+Y` | 撤销 / 重做（含批量标注更新） |
| `Ctrl+S` | 保存工程与 `saved_data/` 剪后数据（Rollout 模式自动标记已审阅） |

---

## 🧪 离线测试

```bash
cd trajectory_editor
.venv/bin/python -m pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
PYTHONPATH=src .venv/bin/python -B tests/check_feedback_editor_e2e.py
PYTHONPATH=src .venv/bin/python -B tests/check_feedback_legacy_e2e.py
```
