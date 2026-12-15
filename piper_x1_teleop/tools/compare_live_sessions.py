"""Summarize existing A/B diagnostics; never connects to a device."""
import argparse
import json
from pathlib import Path
import numpy as np


def distribution(values):
    if not values:
        return None
    return dict(zip(('p50','p95','max'), map(float, np.quantile(values, [.5,.95,1.]))))


def summarize(path):
    count = resyncs = grippers = failed = 0
    faults, steps, rpc_ms, planner_lag, feedback_error, intervals = [], [], [], [], [], []
    previous = last_accepted = None
    info = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            kind = event['event']
            if kind == 'connect_requested':
                info = {key:event.get(key) for key in (
                    'side','backend','trajectory_mode','mapping_mode','gripper_direct_targets',
                    'robot_address','feedback_ssh_host','trajectory_max_speed_rad_s',
                    'trajectory_max_accel_rad_s2','trajectory_max_jerk_rad_s3')}
            elif kind in ('align','follow_requested','pause_requested','fault','close_requested'):
                previous = last_accepted = None
                if kind == 'fault': faults.append(event['reason'])
            elif kind == 'automatic_resync': resyncs += 1
            elif kind == 'gripper_command': grippers += 1
            elif kind == 'command_failed': failed += 1
            elif kind == 'command_attempt' and event.get('mapped_target') is not None:
                delta = np.array(event['mapped_target'])-event['target']
                planner_lag.append(float(np.rad2deg(np.max(np.abs(delta)))))
            elif kind == 'command_accepted':
                q, now = np.array(event['target']), event['monotonic_s']
                count += 1
                if previous is not None:
                    steps.append(float(np.rad2deg(np.max(np.abs(q-previous[1])))))
                    if now > previous[0]: intervals.append(now-previous[0])
                previous, last_accepted = (now,q), q
                if event.get('rpc_duration_s') is not None: rpc_ms.append(event['rpc_duration_s']*1000)
            elif kind == 'feedback' and last_accepted is not None:
                feedback_error.append(float(np.rad2deg(np.max(np.abs(np.array(event['joints'])-last_accepted)))))
    return dict(path=str(path.resolve()), **info, accepted_commands=count,
                active_ack_rate_hz=len(intervals)/sum(intervals) if intervals else None,
                accepted_joint_step_deg=distribution(steps), rpc_ms=distribution(rpc_ms),
                mapped_to_sent_joint_difference_deg=distribution(planner_lag),
                feedback_to_last_acked_command_deg=distribution(feedback_error),
                automatic_resyncs=resyncs, gripper_commands=grippers,
                failed_commands=failed, faults=faults)


def main():
    parser = argparse.ArgumentParser(description='只读汇总真机原模式 / Ruckig 日志')
    parser.add_argument('logs', nargs='*', type=Path, help='指定两份或多份 JSONL 日志')
    parser.add_argument('--side', choices=('left','right'), default='left', help='未指定日志时选取该侧两模式最新日志')
    parser.add_argument('--output', type=Path, help='另存 JSON 汇总')
    args = parser.parse_args()
    paths = args.logs
    if not paths:
        root = Path(__file__).resolve().parents[1]/'logs'
        for mode in ('legacy','ruckig'):
            candidates = sorted((root/f'live-compare-{args.side}-{mode}').glob('teleop-*.jsonl'))
            if candidates: paths.append(candidates[-1])
    if not paths:
        parser.error('没有找到对比日志；请先用 GUI 分别运行两种模式。')
    result = {'sessions':[summarize(path) for path in paths], 'notes':[
        '两次人工输入并非完全相同，统计只供对照，不证明算法优劣。',
        '反馈误差对比的是接收时最近的已确认目标，包含采样与通信延迟。',
        '规划导数和轨迹连续性不等于真机实际运动已平滑。']}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered+'\n', encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    main()
