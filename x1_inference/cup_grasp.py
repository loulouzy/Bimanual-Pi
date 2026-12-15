"""Right cup-grasp assist during dual-arm grasp_soda_and_cup. Called under the stage harness lock."""
import numpy as np

# Six-axis right-arm cup closing poses calibrated across 40 real pouring soda water demos.
POSE_MIN = np.array([-0.19, 1.00, -0.96, -1.07, -0.15, -0.08])
POSE_MAX = np.array([ 0.09, 1.90, -0.22, -0.73,  0.27,  0.06])
STILL_RANGE = .05
MAX_SAMPLE_GAP_S = .25


class CupGrasp:
    def __init__(self):
        self.last_stamp = None
        self.since = None
        self.opened = self.finished = False
        self.low = self.high = None
        self.clear_plans()

    def clear_plans(self):
        self.committed = None
        self.last_id = None
        self.votes = 0
        self.planned = None

    def observe(self, state, stamp):
        if self.last_stamp is not None:
            if stamp == self.last_stamp:
                return []
            if not 0 < (stamp-self.last_stamp)/1e9 <= MAX_SAMPLE_GAP_S:
                self.since = None
                self.clear_plans()
        self.last_stamp = stamp
        q, grip = state[7:13], state[13]
        if not np.isfinite(state[7:14]).all():
            self.since = None
            self.clear_plans()
            return []
        if grip > .8:
            self.opened = True
        if self.opened and grip < .6:
            self.finished = True
        if not self.opened or self.finished:
            return []
        if self.since is not None:
            self.low = np.minimum(q, self.low)
            self.high = np.maximum(q, self.high)
        if self.since is None or np.any(self.high - self.low > STILL_RANGE):
            self.since, self.low, self.high = stamp, q.copy(), q.copy()
            self.clear_plans()
        wait = (stamp-self.since)/1e9
        data = dict(wait_s=round(wait, 3), right_joints=q.tolist(), advisory_only=True)
        alarms = []
        if wait >= 2.5 and np.any((q < POSE_MIN) | (q > POSE_MAX)):
            alarms.append(dict(code='cup_pose', message='右手已停在抓取目标姿态范围外，请检查腕部画面', **data))
        if wait >= 5:
            alarms.append(dict(code='cup_wait', message='右手到位后等待闭合已达 5 秒，请检查杯子对准情况', **data))
        return alarms

    def plan(self, rid, gripper):
        """Vote once per accepted request. Read only the retained future gripper channel."""
        if rid == self.last_id:
            return
        if self.last_id is None or rid != self.last_id + 1:
            self.votes = 0
        self.last_id = rid
        close = np.flatnonzero(gripper < .6)
        self.planned = None
        if len(close) and np.isfinite(gripper).all() and np.all((0 <= gripper) & (gripper <= 1)):
            # The first contiguous close segment excludes later release/regrasp actions.
            first = close[0]
            reopen = np.flatnonzero(gripper[first:] >= .6)
            end = first + reopen[0] if len(reopen) else len(gripper)
            self.planned = float(gripper[first:end].min())
        self.votes = self.votes + 1 if self.planned is not None else 0

    def command(self, rid, target, state, stamp):
        q = state[7:13]
        if (rid != self.last_id or self.since is None or self.last_stamp is None
                or not 0 <= (stamp-self.last_stamp)/1e9 <= MAX_SAMPLE_GAP_S
                or not np.isfinite(state[7:14]).all()
                or np.any((q < POSE_MIN) | (q > POSE_MAX))
                or np.any(np.maximum(self.high, q) - np.minimum(self.low, q) > STILL_RANGE)):
            self.committed = None
            return target, None
        if target < .6:
            if self.committed is not None:
                self.finished = True
            self.committed = None  # the native policy has taken over closure
            return target, None
        event = None
        if self.committed is None:
            wait = (self.last_stamp-self.since)/1e9
            if self.finished or state[13] < .6 or wait < 2.5 or self.votes < 3:
                return target, None
            self.committed = self.planned
            event = dict(request_id=rid, wait_s=round(wait, 3), consecutive_blocks=self.votes,
                         right_joints=q.tolist(), policy_gripper=target, committed_gripper=self.committed)
        return min(target, self.committed), event
