"""Real-time PyQt5 learning curve & Q-value monitor for X1 EXPO-FT online training.

Reads ``outputs/expo_ft_assessment/online_run/online_log.jsonl`` and the latest rollout's
``events.jsonl`` every second. Completely read-only and independent of the inference GUI.
"""

import argparse
import json
from pathlib import Path
import sys

from PyQt5 import QtCore, QtGui, QtWidgets as W

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG = ROOT / "outputs/expo_ft_assessment/online_run/online_log.jsonl"
DEFAULT_ROLLOUTS = Path("~/x1_data/rollouts")

STYLE = """
QMainWindow, QWidget { background: #f3f6fa; color: #19304a; font-size: 13px; }
QLabel#title { font-size: 20px; font-weight: 700; color: #152b42; }
QLabel#subtitle { color: #5b7088; font-size: 12px; }
QFrame#card { background: white; border: 1px solid #d2dce8; border-radius: 8px; }
QLabel#kpiTitle { color: #647991; font-size: 11px; font-weight: 600; }
QLabel#kpiVal { color: #152b42; font-size: 16px; font-weight: 700; }
QTableWidget { background: white; border: 1px solid #d2dce8; border-radius: 6px; gridline-color: #e6edf5; }
QHeaderView::section { background: #eaf0f7; color: #2b435c; padding: 4px; border: none; font-weight: 600; }
"""


class LineChart(W.QFrame):
    """Lightweight anti-aliased multi-series line/scatter chart built with QPainter."""

    def __init__(
        self,
        title: str,
        *,
        y_range: tuple[float, float] | None = None,
        y_format: str = "{:.3f}",
        x_label: str = "步",
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("card")
        self.title = title
        self.subtitle = ""
        self.y_range = y_range
        self.y_format = y_format
        self.x_label = x_label
        self.series: list[dict] = []
        self.markers: list[tuple[float, float, str]] = []  # (x, y, hex_color)
        self.setMinimumSize(420, 240)

    def set_data(self, series: list[dict], *, subtitle: str = "", markers=None):
        self.series = series
        self.subtitle = subtitle
        self.markers = list(markers or [])
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect()

        # Header
        p.setPen(QtGui.QColor("#152b42"))
        f_title = QtGui.QFont(p.font())
        f_title.setBold(True)
        f_title.setPointSize(11)
        p.setFont(f_title)
        p.drawText(14, 24, self.title)

        f_small = QtGui.QFont(p.font())
        f_small.setBold(False)
        f_small.setPointSize(9)
        p.setFont(f_small)
        if self.subtitle:
            p.setPen(QtGui.QColor("#5b7088"))
            p.drawText(14, 41, self.subtitle)

        # Legend on top right
        lx = rect.width() - 14
        for s in reversed(self.series):
            vals = s.get("y", [])
            val_txt = f" {s['fmt'].format(vals[-1])}" if vals and s.get("fmt") else (
                f" {self.y_format.format(vals[-1])}" if vals else ""
            )
            label = f"{s['name']}{val_txt}"
            tw = p.fontMetrics().horizontalAdvance(label)
            lx -= tw
            p.setPen(QtGui.QColor("#2b435c"))
            p.drawText(lx, 24, label)
            lx -= 16
            p.setBrush(QtGui.QColor(s["color"]))
            p.setPen(QtCore.Qt.NoPen)
            p.drawEllipse(lx, 15, 9, 9)
            lx -= 12

        # Plot area
        left, top, right, bottom = 56, 52, rect.width() - 18, rect.height() - 28
        if right <= left + 20 or bottom <= top + 20:
            return
        plot = QtCore.QRectF(left, top, right - left, bottom - top)
        p.fillRect(plot, QtGui.QColor("#fafcfe"))
        p.setPen(QtGui.QPen(QtGui.QColor("#dce5ef"), 1))
        p.drawRect(plot)

        all_x = [x for s in self.series for x in s.get("x", [])] + [m[0] for m in self.markers]
        all_y = [y for s in self.series for y in s.get("y", [])] + [m[1] for m in self.markers]
        if not all_x or not all_y:
            p.setPen(QtGui.QColor("#8aa0b8"))
            p.drawText(plot, QtCore.Qt.AlignCenter, "等待数据…")
            return

        x_min, x_max = min(all_x), max(all_x)
        if x_max <= x_min:
            x_min, x_max = x_min - 0.5, x_max + 0.5

        if self.y_range is not None:
            y_min, y_max = self.y_range
        else:
            lo, hi = min(all_y), max(all_y)
            span = max(hi - lo, 0.05)
            y_min, y_max = lo - 0.12 * span, hi + 0.12 * span

        def map_pt(xv, yv):
            px = left + (xv - x_min) / (x_max - x_min) * (right - left)
            py = bottom - (yv - y_min) / (y_max - y_min) * (bottom - top)
            py = max(top, min(bottom, py))
            return QtCore.QPointF(px, py)

        # Horizontal grid & Y ticks
        grid_pen = QtGui.QPen(QtGui.QColor("#e8eff6"), 1, QtCore.Qt.DashLine)
        for k in range(5):
            frac = k / 4.0
            yv = y_min + frac * (y_max - y_min)
            py = bottom - frac * (bottom - top)
            p.setPen(grid_pen)
            p.drawLine(QtCore.QPointF(left, py), QtCore.QPointF(right, py))
            p.setPen(QtGui.QColor("#647991"))
            p.drawText(
                QtCore.QRectF(4, py - 8, left - 10, 16),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                self.y_format.format(yv),
            )

        # X ticks (start, mid, end)
        p.setPen(QtGui.QColor("#647991"))
        ticks = [x_min, x_max] if x_max - x_min < 2 else [x_min, 0.5 * (x_min + x_max), x_max]
        for xv in ticks:
            px = left + (xv - x_min) / (x_max - x_min) * (right - left)
            p.drawText(
                QtCore.QRectF(px - 26, bottom + 4, 52, 18),
                QtCore.Qt.AlignCenter,
                f"{int(round(xv))}{self.x_label}",
            )

        # Draw series lines & points
        for s in self.series:
            xs, ys = s.get("x", []), s.get("y", [])
            if not xs:
                continue
            color = QtGui.QColor(s["color"])
            style = QtCore.Qt.DashLine if s.get("dashed") else QtCore.Qt.SolidLine
            pen = QtGui.QPen(color, float(s.get("width", 2.2)), style)
            p.setPen(pen)
            pts = [map_pt(x, y) for x, y in zip(xs, ys)]
            if len(pts) >= 2:
                p.drawPolyline(QtGui.QPolygonF(pts))
            if len(pts) <= 60:
                p.setBrush(color)
                p.setPen(QtCore.Qt.NoPen)
                r = 3.2 if len(pts) <= 25 else 2.2
                for pt in pts:
                    p.drawEllipse(pt, r, r)

        # Extra scatter markers (e.g. episode success/fail dots)
        for xv, yv, col in self.markers:
            pt = map_pt(xv, yv)
            p.setBrush(QtGui.QColor(col))
            p.setPen(QtGui.QPen(QtGui.QColor("white"), 1.2))
            p.drawEllipse(pt, 4.5, 4.5)


def read_online_log(log_path: Path) -> list[dict]:
    if not log_path.is_file():
        return []
    rows = []
    try:
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def read_latest_rollout_q(rollouts_root: Path) -> dict | None:
    """Read live or latest rollout's ``expo_selected`` and ``expo_reward`` events."""
    if not rollouts_root.is_dir():
        return None
    dirs = sorted(
        (d for d in rollouts_root.iterdir() if d.is_dir() and (d / "events.jsonl").is_file()),
        key=lambda d: (d / "events.jsonl").stat().st_mtime,
        reverse=True,
    )
    for d in dirs[:6]:
        ev_path = d / "events.jsonl"
        steps, q_base, q_edit, q_sel = [], [], [], []
        reward_txt = "进行中"
        running = (d / ".recording.lock").exists()
        try:
            with ev_path.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"expo_selected"' not in line and '"expo_reward"' not in line and '"run_end"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kind = ev.get("kind")
                    if kind == "expo_selected":
                        scores = ev.get("scores")
                        if not scores or len(scores) < 2:
                            continue
                        half = len(scores) // 2
                        steps.append(len(steps) + 1)
                        q_base.append(max(scores[:half]))
                        q_edit.append(max(scores[half:]))
                        q_sel.append(float(ev.get("score", max(scores))))
                    elif kind == "expo_reward":
                        ok = ev.get("reward") == 1
                        reward_txt = f"{'成功' if ok else '失败'} ({ev.get('reason', '')})"
                    elif kind == "run_end" and reward_txt == "进行中":
                        reward_txt = "已结束"
        except OSError:
            continue
        if steps:
            return {
                "name": d.name,
                "running": running,
                "status": ("运行中 · " if running else "") + reward_txt,
                "steps": steps,
                "q_base": q_base,
                "q_edit": q_edit,
                "q_sel": q_sel,
            }
    return None


class MonitorWindow(W.QMainWindow):
    def __init__(self, log_path: Path, rollouts_root: Path):
        super().__init__()
        self.log_path = log_path
        self.rollouts_root = rollouts_root
        self.setWindowTitle("X1 EXPO-FT 实时学习曲线与 Q 值监控")
        self.resize(1120, 760)
        self.setStyleSheet(STYLE)

        root = W.QWidget()
        self.setCentralWidget(root)
        vbox = W.QVBoxLayout(root)
        vbox.setContentsMargins(14, 12, 14, 12)
        vbox.setSpacing(10)

        # Title bar
        hdr = W.QHBoxLayout()
        tbox = W.QVBoxLayout()
        title = W.QLabel("EXPO-FT 实时学习曲线 & Q 值监控")
        title.setObjectName("title")
        self.sub = W.QLabel(f"数据源：{log_path.name} + {rollouts_root}（每秒自动刷新，只读不干扰实机）")
        self.sub.setObjectName("subtitle")
        tbox.addWidget(title)
        tbox.addWidget(self.sub)
        hdr.addLayout(tbox, 1)
        vbox.addLayout(hdr)

        # KPI cards
        kpi_row = W.QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpis = {}
        for key, label in [
            ("episodes", "在线回合（成功 / 失败）"),
            ("sr", "近 20 轮成功率"),
            ("regime", "当前训练模式"),
            ("q", "训练 Q / 目标 Q / TD Loss"),
            ("rollout", "实时真机抓取目标 Q"),
        ]:
            card = W.QFrame()
            card.setObjectName("card")
            cl = W.QVBoxLayout(card)
            cl.setContentsMargins(12, 8, 12, 8)
            cl.setSpacing(2)
            t = W.QLabel(label)
            t.setObjectName("kpiTitle")
            v = W.QLabel("—")
            v.setObjectName("kpiVal")
            cl.addWidget(t)
            cl.addWidget(v)
            kpi_row.addWidget(card)
            self.kpis[key] = v
        vbox.addLayout(kpi_row)

        # 2x2 Charts
        grid = W.QGridLayout()
        grid.setSpacing(10)
        self.chart_sr = LineChart("1. 在线成功率 & 单回合结果", y_range=(-0.05, 1.08), y_format="{:.0%}", x_label="轮")
        self.chart_q = LineChart("2. 训练 Q 值演化（每次复位更新）", y_format="{:.3f}", x_label="轮")
        self.chart_live = LineChart("3. 实时真机抓取目标 Q 曲线（当前/最新一轮）", y_format="{:.3f}", x_label="步")
        self.chart_loss = LineChart("4. 编辑幅度 |u| & 损失收敛", y_format="{:.3f}", x_label="轮")
        grid.addWidget(self.chart_sr, 0, 0)
        grid.addWidget(self.chart_q, 0, 1)
        grid.addWidget(self.chart_live, 1, 0)
        grid.addWidget(self.chart_loss, 1, 1)
        vbox.addLayout(grid, 1)

        # Recent updates table
        self.table = W.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["回合", "轨迹", "结果", "新增转移", "模式", "Q均值", "目标Q", "TD Loss / 耗时"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setMaximumHeight(155)
        vbox.addWidget(self.table)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.refresh()

    def refresh(self):
        rows = read_online_log(self.log_path)
        live = read_latest_rollout_q(self.rollouts_root)

        if rows:
            last = rows[-1]
            on_ep = last.get("online_episodes", len(rows))
            fails = last.get("failure_episodes", 0)
            ok_on = sum(1 for r in rows if r.get("success"))
            fail_on = len(rows) - ok_on
            sr = float(last.get("rolling_20_success_rate", 0.0))
            regime = last.get("regime", "")
            m = last.get("metrics", {})

            self.kpis["episodes"].setText(f"{on_ep} 轮（成 {ok_on} / 败 {fail_on}）")
            self.kpis["sr"].setText(f"{sr:.1%}")
            self.kpis["sr"].setStyleSheet(
                f"color: {'#176b59' if sr >= 0.7 else '#b56700' if sr >= 0.4 else '#af343e'};"
            )
            if regime == "pure_online_expo_ft":
                self.kpis["regime"].setText("纯在线 EXPO-FT")
                self.kpis["regime"].setStyleSheet("color: #176b59;")
            else:
                need_ep = max(0, 10 - on_ep)
                need_f = max(0, 3 - fails)
                self.kpis["regime"].setText(f"CQL 保守（还差 {need_ep}轮/{need_f}败）")
                self.kpis["regime"].setStyleSheet("color: #b56700;")

            qm = m.get("q_mean", 0.0)
            tm = m.get("target_q_mean", 0.0)
            td = m.get("td_loss", 0.0)
            self.kpis["q"].setText(f"{qm:.3f} / {tm:.3f} / {td:.4f}")

            xs = list(range(1, len(rows) + 1))
            srs = [float(r.get("rolling_20_success_rate", 0.0)) for r in rows]
            markers = [(i + 1, 1.0 if r.get("success") else 0.0, "#1d8f6a" if r.get("success") else "#d9434e")
                       for i, r in enumerate(rows)]
            self.chart_sr.set_data(
                [{"name": "近20轮成功率", "x": xs, "y": srs, "color": "#1d8f6a", "width": 2.4, "fmt": "{:.0%}"}],
                subtitle=f"绿点=成功(r=1) · 红点=失败(r=0) · 回放池共 {last.get('buffer_transitions', 0)} 条转移",
                markers=markers,
            )

            q_vals = [float(r.get("metrics", {}).get("q_mean", 0.0)) for r in rows]
            tq_vals = [float(r.get("metrics", {}).get("target_q_mean", 0.0)) for r in rows]
            eq_vals = [float(r.get("metrics", {}).get("edit_q", 0.0)) for r in rows]
            self.chart_q.set_data(
                [
                    {"name": "Q均值", "x": xs, "y": q_vals, "color": "#2563eb", "width": 2.3},
                    {"name": "目标Q", "x": xs, "y": tq_vals, "color": "#ea580c", "width": 2.0, "dashed": True},
                    {"name": "编辑Q", "x": xs, "y": eq_vals, "color": "#7c3aed", "width": 2.0},
                ],
                subtitle=f"Critic 步数 {last.get('critic_steps', 0)} · Actor 步数 {last.get('actor_steps', 0)}",
            )

            td_scaled = [float(r.get("metrics", {}).get("td_loss", 0.0)) * 50.0 for r in rows]
            u_vals = [float(r.get("metrics", {}).get("edit_abs_mean", 0.0)) for r in rows]
            alpha_scaled = [float(r.get("metrics", {}).get("alpha", 0.0)) * 20.0 for r in rows]
            self.chart_loss.set_data(
                [
                    {"name": "|u|幅度", "x": xs, "y": u_vals, "color": "#0891b2", "width": 2.3},
                    {"name": "TD×50", "x": xs, "y": td_scaled, "color": "#dc2626", "width": 2.0},
                    {"name": "α×20", "x": xs, "y": alpha_scaled, "color": "#6b7280", "width": 1.8, "dashed": True},
                ],
                subtitle=f"最新 TD={td:.5f} · CQL={m.get('cql_loss', 0.0):.5f} · α={m.get('alpha', 0.0):.4f} · 熵={m.get('entropy', 0.0):.1f}",
            )

            recent = list(reversed(rows[-6:]))
            self.table.setRowCount(len(recent))
            for r_i, r in enumerate(recent):
                ep_num = len(rows) - r_i
                rm = r.get("metrics", {})
                vals = [
                    f"#{ep_num}",
                    str(r.get("episode", ""))[-24:],
                    "成功 (r=1)" if r.get("success") else "失败 (r=0)",
                    f"+{r.get('transitions_added', 0)}",
                    "纯EXPO" if r.get("regime") == "pure_online_expo_ft" else "CQL保守",
                    f"{rm.get('q_mean', 0.0):.3f}",
                    f"{rm.get('target_q_mean', 0.0):.3f}",
                    f"{rm.get('td_loss', 0.0):.5f} / {r.get('update_seconds', 0.0):.1f}s",
                ]
                for c_i, txt in enumerate(vals):
                    item = W.QTableWidgetItem(txt)
                    if c_i == 2:
                        item.setForeground(QtGui.QColor("#176b59" if r.get("success") else "#af343e"))
                    self.table.setItem(r_i, c_i, item)
            self.table.resizeColumnsToContents()
        else:
            self.chart_sr.set_data([], subtitle="完成一次“复位更新 EXPO”后显示")
            self.chart_q.set_data([], subtitle="完成一次“复位更新 EXPO”后显示")
            self.chart_loss.set_data([], subtitle="完成一次“复位更新 EXPO”后显示")

        if live is not None:
            dq = live["q_edit"][-1] - live["q_base"][-1]
            self.kpis["rollout"].setText(f"{live['q_base'][-1]:.3f} → {live['q_edit'][-1]:.3f} ({dq:+.3f})")
            self.chart_live.set_data(
                [
                    {"name": "原策略最高Q", "x": live["steps"], "y": live["q_base"], "color": "#64748b", "width": 2.0, "dashed": True},
                    {"name": "编辑后最高Q", "x": live["steps"], "y": live["q_edit"], "color": "#16a34a", "width": 2.4},
                ],
                subtitle=f"{live['name']} · {live['status']} · 共 {len(live['steps'])} 步（ΔQ={dq:+.3f}）",
            )
        else:
            self.kpis["rollout"].setText("等待真机双臂抓取")
            self.chart_live.set_data([], subtitle="开始真机运行进入 grasp_soda_and_cup 阶段后实时绘制")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    args = parser.parse_args()
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName("X1 EXPO-FT 实时监控")
    win = MonitorWindow(args.log, args.rollouts)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
