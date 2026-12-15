"""Compare RTC recovery around a recorded rejection without model or robot connections."""
import argparse
import json
from pathlib import Path

import numpy as np

from .core import (PredictionRejected, defaults, guard_target, inference_motion_limits, limit_target_delta, models,
                   validate_actions, validate_execution_chunk)
from .motion_worker import new_planner
from .rtc import EXECUTION_TTL_MARGIN_S
from piper_x1_teleop.teleop.trajectory import TrajectoryPlanningError


# Historical waypoint behavior for replaying recordings made before direct fallback.
RECOVERY_TOLERANCE_RAD = .04
RECOVERY_PROGRESS_RAD = .005
RECOVERY_NO_PROGRESS_S = .45
RECOVERY_TIMEOUT_S = 3.



class RtcRecoveryStalled(RuntimeError):
    """The RTC waypoint strategy could not recover the rolling timeline."""


class RtcRecovery:
    """Track one fresh waypoint against measured progress, independent of the RTC clock."""

    def __init__(self, now, sides, dimension, max_pending_rad, *, max_step_rad):
        self.started = now
        self.offsets = {side: 7 if dimension == 14 and side == 'right' else 0 for side in sides}
        self.max_pending_rad = max_pending_rad
        self.replan_tolerance = min(max_step_rad, 2 * max_pending_rad, 2 * RECOVERY_TOLERANCE_RAD)
        self.waypoint = None
        self.retargeted = False

    def check_deadline(self, now):
        if now - self.started >= RECOVERY_TIMEOUT_S:
            raise RtcRecoveryStalled('RTC 失步恢复超时：未确认双臂到达新的安全目标')

    def accept(self, stamp, request_id, index, row, now):
        self.waypoint = (stamp, request_id, index, row)
        self.best_error = float('inf')
        self.last_progress = now
        self.initial_errors = None
        self.applied = {}
        self.waiting_for_feedback = False

    def acknowledge(self, applied):
        self.applied = applied
        self.waiting_for_feedback = False

    def decision(self, measured, now):
        row = self.waypoint[3]
        errors = {side: np.abs(row[offset:offset + 6] - measured[offset:offset + 6])
                  for side, offset in self.offsets.items()}
        arm_errors = {side: float(np.max(delta)) for side, delta in errors.items()}
        if self.initial_errors is None:
            self.initial_errors = errors
        side = max(arm_errors, key=arm_errors.get)
        axis = int(np.argmax(errors[side]))
        error = arm_errors[side]
        delivered = False
        if self.applied.keys() >= self.offsets.keys():
            if error <= RECOVERY_TOLERANCE_RAD:
                return 'resume'
            # A recovery row is an intermediate policy sample. Take a new observation
            # once each arm has caught up or halved its error within one bounded step.
            if error <= self.replan_tolerance and all(
                    arm_errors[s] <= max(RECOVERY_TOLERANCE_RAD, float(np.max(self.initial_errors[s])) / 2)
                    and np.max(np.abs(np.asarray(self.applied[s])[:6] - measured[o:o + 6])) <= self.replan_tolerance
                    for s, o in self.offsets.items()):
                return 'replan'
            # An SDK ACK is the limiter output, which can still be en route to
            # the policy row. Only a final ACK makes resending that row redundant.
            delivered = all(np.allclose(self.applied[s][:6], row[o:o + 6], rtol=0, atol=1e-6)
                            for s, o in self.offsets.items())
            if delivered and error <= min(self.max_pending_rad, self.replan_tolerance):
                # Judge the joints that actually had a move to make. An initially
                # aligned joint can retain a small tracking offset under load.
                initial = np.concatenate(list(self.initial_errors.values()))
                current = np.concatenate(list(errors.values()))
                moving = initial > RECOVERY_TOLERANCE_RAD
                if moving.any() and np.all(
                        current[moving] <= np.minimum(initial[moving] - RECOVERY_PROGRESS_RAD,
                                                      np.maximum(RECOVERY_TOLERANCE_RAD, initial[moving] / 2))):
                    return 'replan'
        if error <= self.best_error - RECOVERY_PROGRESS_RAD:
            self.best_error = error
            self.last_progress = now
        pending = {s: float(np.max(np.abs(np.asarray(self.applied[s])[:6] - measured[o:o + 6])))
                   for s, o in self.offsets.items() if s in self.applied}
        blocked = max(pending.values(), default=0.) > self.max_pending_rad
        if now - self.last_progress >= RECOVERY_NO_PROGRESS_S:
            # The pending-command gate may be blocked by one joint even after
            # useful motion elsewhere. Replace the old waypoint once, under
            # the same deadline. A new waypoint must earn its own handoff.
            if (not self.retargeted and blocked and pending.keys() >= self.offsets.keys()
                    and max(error, max(pending.values())) <= self.replan_tolerance
                    and all(arm_errors[s] <= RECOVERY_TOLERANCE_RAD
                            or np.max(self.initial_errors[s] - errors[s]) >= RECOVERY_PROGRESS_RAD
                            for s in self.offsets)):
                self.retargeted = True
                return 'retarget'
            raise RtcRecoveryStalled(f'RTC 恢复未见实测进展：{side} J{axis + 1} 仍距目标 {error:.4f} rad')
        return 'wait' if delivered or blocked else 'send'


def physical_summary(events, start, end):
    first_acks = {}
    previous = {}
    position = {'left': [], 'right': []}
    jumps = {'left': [], 'right': []}
    rejections = streak = max_streak = 0
    for event in events:
        stamp = event['time_ns']
        if stamp >= end:
            break
        if event.get('event') == 'joint_ack':
            side = event['side']
            target = np.asarray(event['target'])
            if stamp >= start:
                position[side].append(event['measured_before_rpc'])
                if side in previous and event.get('context', {}).get('request_id') != first_acks.get(side):
                    jumps[side].append(float(np.max(np.abs(target - previous[side]))))
                streak = 0
            previous[side] = target
            first_acks[side] = event.get('context', {}).get('request_id')
        elif stamp >= start and event['kind'] == 'prediction_rejected':
            rejections += 1
            streak += 1
            max_streak = max(streak, max_streak)
    j6 = [p[5] for p in position['left']]
    return dict(rejections=rejections, max_consecutive_rejections=max_streak,
                left_j6_change_rad=j6[-1] - j6[0] if j6 else None,
                max_first_command_jump_rad={s: max(values, default=None) for s, values in jumps.items()},
                arm_acknowledgements={s: len(values) for s, values in position.items()})


def simulate(settings, config, sides, seed, prior_ack, responses, seconds, *, hold_waypoint, delay_ticks):
    """Same unconditioned recorded outputs and timestamps, same Ruckig, two feedback assumptions."""
    fps = settings['fps']
    dt = 1 / fps
    ttl = settings['observation_ttl_s']
    threshold = config['max_tracking_error_rad']
    arms = models()
    limits = inference_motion_limits(config, settings)
    offsets = {'left': 0, 'right': 7}
    measured = seed.copy()
    history = []
    planners = {}
    previous = {}
    last_ack = {side: np.asarray(value) for side, value in prior_ack.items()}
    last_request = {}
    arm_acks = {side: 0 for side in sides}
    jumps = {side: [] for side in sides}
    after = 0.
    rejections = streak = max_streak = 1  # Both cases start with the recorded failing row.
    pending = min(settings['max_step_rad'], threshold / 2)
    recovery = RtcRecovery(0., sides, 14, pending, max_step_rad=settings['max_step_rad']) if hold_waypoint else None
    chunk = None
    resumed_at = None
    stopped = None
    next_response = iter(responses)
    item = next(next_response, None)

    def reject(now):
        nonlocal after, rejections, streak, max_streak, chunk, recovery
        rejections += 1
        streak += 1
        max_streak = max(streak, max_streak)
        after, chunk = now, None
        planners.clear()
        previous.clear()
        if hold_waypoint:
            recovery = recovery or RtcRecovery(now, sides, 14, pending, max_step_rad=settings['max_step_rad'])
            recovery.waypoint = None

    for tick in range(int(seconds * fps) + 1):
        now = tick * dt
        if delay_ticks is not None and tick >= delay_ticks:
            measured = history[tick - delay_ticks].copy()
        try:
            if recovery is not None:
                recovery.check_deadline(now)
            while item is not None and item['arrival'] <= now:
                packet, item = item, next(next_response, None)
                if packet['stamp'] <= after or (recovery is not None and recovery.waypoint is not None):
                    continue
                first = 0 if recovery is not None else packet['first']
                count = 1 if recovery is not None else settings['execute_steps']
                raw = packet['actions'][first:]
                if not len(raw):
                    continue
                try:
                    actions = validate_actions(raw, 14, arms, execute_steps=count,
                        gripper_tolerance=settings['gripper_tolerance'],
                        joint_limit_tolerance=settings['joint_limit_tolerance'],
                        joint_limit_inset=settings['joint_limit_inset'])
                    validate_execution_chunk(actions[:count], measured, sides, 14, None, arms, settings,
                                             legacy_delta_check=not hold_waypoint)
                except PredictionRejected:
                    reject(now)
                    continue
                if recovery is not None:
                    recovery.accept(packet['stamp'], packet['id'], first, actions[0], now)
                else:
                    chunk = (tick, packet['stamp'], packet['id'], actions[:count])
            action = None
            if recovery is not None and recovery.waypoint is not None:
                stamp, rid, _, goal = recovery.waypoint
                if now - stamp > ttl - EXECUTION_TTL_MARGIN_S:
                    after, recovery.waypoint = now, None
                else:
                    decision = recovery.decision(measured, now)
                    if decision in ('resume', 'replan'):
                        if resumed_at is None:
                            resumed_at = now
                        if decision == 'replan':
                            planners.clear()
                            previous.clear()
                        after, recovery = now, None
                    elif decision == 'retarget':
                        after, recovery.waypoint = now, None
                        planners.clear()
                        previous.clear()
                    elif decision == 'send':
                        action = (rid, goal)
            elif chunk is not None:
                start_tick, stamp, rid, actions = chunk
                index = tick - start_tick
                if index < len(actions) and now - stamp <= ttl - EXECUTION_TTL_MARGIN_S:
                    action = (rid, actions[index])
            if action is not None:
                rid, goal = action
                proposals = {}
                try:
                    for side in sides:
                        offset = offsets[side]
                        q = measured[offset:offset + 6]
                        legacy_delta = None if hold_waypoint else settings['max_target_delta_rad']
                        raw_target = guard_target(goal[offset:offset + 7], q, previous.get(side), arms[side],
                                                  legacy_delta, settings['max_raw_jump_rad'], side=side)
                        target = limit_target_delta(raw_target, q, settings['max_target_delta_rad'])
                        if side not in planners:
                            planners[side] = new_planner(q, limits, arms[side].limits)
                        planner = planners[side]
                        if np.max(np.abs(planner.position - q)) > threshold:
                            raise RuntimeError(f'{side} 超过原实测跟踪误差保护')
                        proposal = planner.propose(target[:6], dt)
                        guard_target(np.r_[proposal.position, target[6]], q, planner.position, arms[side],
                                     settings['max_target_delta_rad'], settings['max_step_rad'], side=side)
                        proposals[side] = (proposal, raw_target[:6])
                except (PredictionRejected, TrajectoryPlanningError):
                    reject(now)
                else:
                    applied = {}
                    for side, (proposal, target) in proposals.items():
                        planners[side].commit(proposal)
                        previous[side] = target
                        applied[side] = proposal.position
                        if side in last_ack and last_request.get(side) != rid:
                            jumps[side].append(float(np.max(np.abs(proposal.position - last_ack[side]))))
                        last_ack[side], last_request[side] = proposal.position, rid
                        arm_acks[side] += 1
                    if recovery is not None:
                        recovery.acknowledge(applied)
                    streak = 0
        except RuntimeError as exc:
            stopped = dict(at_s=now, reason=str(exc))
            break
        command = measured.copy()
        for side, q in last_ack.items():
            offset = offsets[side]
            command[offset:offset + 6] = q
        history.append(command)
    return dict(rejections=rejections, max_consecutive_rejections=max_streak,
                left_j6_feedback_change_rad=float(measured[5] - seed[5]),
                left_j6_command_change_rad=float(last_ack['left'][5] - seed[5]),
                max_first_command_jump_rad={side: max(values, default=None) for side, values in jumps.items()},
                arm_acknowledgements=arm_acks, first_recovery_complete_s=resumed_at, stopped=stopped)


def replay(path, request_id=128, step_index=8, seconds=4.):
    path = Path(path).resolve()
    meta = json.loads((path / 'rollout.json').read_text())
    events = [json.loads(line) for line in (path / 'events.jsonl').open()]
    assert meta['dimension'] == 14 and set(meta['sides']) == {'left', 'right'}
    settings = dict(defaults(), **meta['settings'])
    fault = next(e for e in events if e['kind'] == 'action_response' and e['request_id'] == request_id
                 and e['step_index'] == step_index and e['response'].get('rejected'))
    start = fault['time_ns']
    end = start + int(seconds * 1e9)
    observations = {e['request_id']: e for e in events if e['kind'] == 'policy_observation'}
    switches = {e['request_id']: e['first_row'] for e in events if e['kind'] == 'rtc_switch'}
    seed = np.zeros(14)
    prior_ack = {}
    for side, offset in [('left', 0), ('right', 7)]:
        ack = [e for e in events if e.get('event') == 'joint_ack' and e['side'] == side and e['time_ns'] < start][-1]
        seed[offset:offset + 6] = ack['measured_before_rpc']
        prior_ack[side] = ack['target']
    responses = []
    for event in events:
        if not start <= event['time_ns'] < end or event['kind'] != 'policy_response':
            continue
        result = event['result']
        rid = event['request_id']
        if not result or result.get('rtc', {}).get('applied'):
            continue  # Previously guided outputs are conditioned on the old execution branch.
        stamp = (observations[rid]['observation_stamp_ns'] - start) / 1e9
        arrival = (event['time_ns'] - start) / 1e9
        first = switches.get(rid, max(0, round((arrival - stamp) * settings['fps'])))
        responses.append(dict(id=rid, stamp=stamp, arrival=arrival, first=first,
                              actions=np.asarray(result['actions'], dtype=float)))
    cases = {}
    for feedback, ticks in [('frozen', None), ('three_tick_lag', 3)]:
        cases[feedback] = {name: simulate(settings, meta['robot_config'], meta['sides'], seed, prior_ack,
                                         responses, seconds, hold_waypoint=hold, delay_ticks=ticks)
                           for name, hold in [('old_timeline', False), ('feedback_recovery', True)]}
    return dict(rollout=str(path), request_id=request_id, step_index=step_index, window_s=seconds,
                rejection=fault['response']['reason'], target_guard_rad=settings['max_target_delta_rad'],
                recorded=physical_summary(events, start, end), reused_unguided_responses=len(responses),
                simulation=cases,
                limitations=['Fixed unconditioned predictions and response timing from the recording.',
                             'Both simulations use the recorded Ruckig limits and guard thresholds. The delayed '
                             'feedback case assumes perfect tracking after three ticks. Neither is a hardware prediction.',
                             'The frozen case holds the measured joint state by design. Changes from the plant '
                             'model are not measurements. No gripper or contact dynamics are simulated.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rollout')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    report = replay(args.rollout)
    with args.output.open('x') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
