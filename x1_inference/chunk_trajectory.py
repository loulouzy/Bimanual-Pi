"""Condition and join future absolute joint targets on the observation timeline."""
import numpy as np
from scipy.interpolate import BPoly, CubicSpline, make_lsq_spline

from .core import PredictionRejected


def joint_columns(dimension):
    return np.flatnonzero(np.arange(dimension) % 7 != 6)


def condition_chunk(raw, dimension, side, *, free_start=0):
    rows = np.array(raw, dtype=float, copy=True)
    if rows.ndim != 2 or rows.shape[1] != dimension or not 1 <= len(rows) <= 100:
        raise ValueError(f'无效动作块形状 {rows.shape}')
    if not np.isfinite(rows).all():
        raise PredictionRejected('策略动作包含 NaN/Inf')
    columns = joint_columns(dimension)
    free_start = min(len(rows), max(0, free_start))
    if free_start == len(rows):
        return rows, dict(input_rows=len(rows), valid_prefix=len(rows), free_start=free_start,
                          repaired_values=0, max_fit_delta_rad=0.)
    q = rows[free_start:, columns]
    limits = np.full(len(columns), .05)
    if dimension == 14 or side == 'left':
        limits[5] = .1
    cut, repaired = len(q), 0
    if len(q) > 1:
        delta = np.diff(q, axis=0)
        center = np.median(delta, axis=0)
        mad = np.median(np.abs(delta - center), axis=0)
        suspect = (np.abs(delta) > limits) & (np.abs(delta - center) > 4 * 1.4826 * mad)
        suspect |= np.abs(delta) > .1  # demonstrated upper bound even when an entire block is noisy
        for i in np.flatnonzero(suspect.any(axis=1)):
            if i + 1 >= cut:
                break
            for j in np.flatnonzero(suspect[i]):
                if abs(q[i + 1, j] - q[i, j]) <= limits[j]:
                    continue  # return edge of an already repaired spike
                if (i + 2 < len(q) and suspect[i + 1, j]
                        and abs(q[i + 2, j] - q[i, j]) <= limits[j]):
                    q[i + 1, j] = (q[i, j] + q[i + 2, j]) / 2
                    repaired += 1
                else:
                    cut = i + 1
                    break
    rows, q = rows[:free_start + cut], q[:cut]
    y = q
    if cut >= 5:
        x = np.arange(cut, dtype=float)
        knots = np.r_[np.zeros(4), np.arange(6, cut - 1 - 3, 6), np.full(4, cut - 1)]
        weights = np.ones(cut)
        weights[0] = 100  # keep the initial position, especially on a cold start
        fit = make_lsq_spline(x, q, knots, k=3, w=weights)(x)
        # A single gain per joint preserves the smooth correction through peaks.
        correction = fit - q
        gain = .025 / np.maximum(.025, np.max(np.abs(correction), axis=0))
        y = q + gain * correction
        # The deviation budget alone does not bound the difference of two
        # neighbouring corrections. Keep the cleaned axis if a new jump appears.
        invalid = np.any(np.abs(np.diff(y, axis=0)) > .1 + 1e-9, axis=0)
        y[:, invalid] = q[:, invalid]
    rows[free_start:, columns] = y
    return rows, dict(input_rows=len(raw), valid_prefix=len(rows), free_start=free_start, repaired_values=repaired,
                      max_fit_delta_rad=float(np.max(np.abs(y - q))))


def _edge_state(values, index):
    """Local derivatives in policy ticks, estimated within validated rows only."""
    if len(values) == 1:
        return [values[index], np.zeros_like(values[index]), np.zeros_like(values[index])]
    start = max(0, min(index - 1, len(values) - 3))
    sample = values[start:start + 3]
    spline = CubicSpline(np.arange(len(sample)), sample, axis=0)
    return [values[index], spline(index - start, 1), spline(index - start, 2)]


def fuse_rows(old, tick, new, frozen=0, transition=8):
    """Join two validated windows. new[0] targets tick. Gripper values stay discrete."""
    index = tick - old.obs_tick
    if index == old.valid_rows:
        # The previous tick used the last certified row. Include that endpoint
        # when fitting the bridge, then emit only the still-future samples.
        anchor = old.actions[index - 1]
        joined = fuse_rows(old, tick - 1, np.vstack((anchor, new)), transition=transition)
        return joined[1:]
    if not old.first_row <= index < old.valid_rows:
        return new
    out = new.copy()
    previous = old.actions[old.first_row:old.valid_rows]
    index -= old.first_row
    overlap = len(previous) - index
    frozen = min(max(frozen, 0), overlap, len(out))
    out[:frozen] = previous[index:index + frozen]
    if frozen == len(out):
        return out
    cols = joint_columns(out.shape[1])
    # If the old tail ends inside the frozen prefix, start the bridge on its last row.
    start = min(frozen, overlap - 1)
    length = min(transition, len(out) - 1 - start)
    if length < 1:
        out[start, cols] = previous[index + start, cols]
        return out
    sl = slice(start, start + length + 1)
    t = np.linspace(0., 1., length + 1)[:, None]
    if overlap >= start + length + 1:
        w = t**3 * (10 + t * (-15 + 6 * t))
        out[sl, cols] = (1 - w) * previous[index + start:index + start + length + 1, cols] + w * new[sl, cols]
    else:
        curve = BPoly.from_derivatives([0, length], [
            _edge_state(previous[:, cols], index + start), _edge_state(new[:, cols], start + length)])
        out[sl, cols] = curve(np.arange(length + 1))
    return out


def bridge_stage_entry(anchor, new, transition=12):
    """Convex C2 quintic bridge from the last sent joint target into a new stage chunk.

    Guarantees `out[0, joint_cols] == anchor[joint_cols]` (zero 1-tick step jump into Ruckig),
    zero overshoot (strictly convex combination inside certified joint limits), and untouched
    discrete gripper columns. Note: blending from a stationary anchor into an already moving chunk
    peaks at ~1.5-2x the chunk speed; live stage handoffs use `stage_entry_bridge` instead.
    """
    out = np.array(new, dtype=float, copy=True)
    if len(out) < 2:
        return out
    anchor_arr = np.asarray(anchor, dtype=float).reshape(-1)
    if anchor_arr.shape[0] != out.shape[1]:
        return out
    cols = joint_columns(out.shape[1])
    length = min(max(1, int(transition)), len(out) - 1)
    t = np.linspace(0., 1., length + 1)[:, None]
    w = t**3 * (10. + t * (-15. + 6. * t))
    out[:length + 1, cols] = (1. - w) * anchor_arr[None, cols] + w * out[:length + 1, cols]
    return out


def limit_joint_rate(anchor, anchor_velocity, rows, *, v_max, a_max, groups):
    """Velocity/acceleration-limited tracking of `rows` starting from the last sent target.

    Feeds forward the rows' own velocity and closes the remaining lag along a braking curve, so a
    moving chunk is caught up with instead of being chased as if it were a fixed goal. Each joint
    group (e.g. one arm) is scaled by one common factor per step, so the arm keeps its joint-space
    direction (and Cartesian path) and lags along it rather than individual joints racing ahead.
    Gripper columns are untouched. Units are per row.
    """
    target = np.array(rows, dtype=float, copy=True)
    out = target.copy()
    if len(out) == 0:
        return out
    q = np.asarray(anchor, dtype=float).reshape(-1).copy()
    v = np.zeros_like(q) if anchor_velocity is None else np.asarray(anchor_velocity, dtype=float).reshape(-1).copy()
    for k in range(len(out)):
        ref_v = (target[k] - target[k - 1]) if k > 0 else (target[1] - target[0] if len(target) > 1 else 0. * q)
        for cols in groups:
            cols = np.asarray(cols)
            lag = (target[k, cols] - ref_v[cols]) - q[cols]
            mag = np.abs(lag)
            big = mag > 1e-12
            close = min(1.0, float(np.min(np.sqrt(a_max * mag[big]) / mag[big]))) if np.any(big) else 1.0
            v_des = ref_v[cols] + lag * close
            peak = float(np.max(np.abs(v_des)))
            if peak > v_max:
                v_des = v_des * (v_max / peak)
            vp = np.clip(v[cols], -v_max, v_max)
            dv = v_des - vp
            dmag = float(np.max(np.abs(dv)))
            vn = vp + dv * (min(1.0, a_max / dmag) if dmag > 1e-12 else 1.0)
            q[cols] = q[cols] + vn
            v[cols] = vn
            out[k, cols] = q[cols]
    return out


STAGE_BRIDGE_MIN_STEP = .018   # rad/row floor of the bridge speed cap (0.9 rad/s at 50 Hz)
STAGE_BRIDGE_ACCEL = .003      # rad/row^2 floor of the bridge acceleration cap


def stage_entry_bridge(anchor, anchor_velocity, rows, *, groups=None):
    """Join the last sent target (moving at `anchor_velocity` rows^-1) into a new stage's chunk.

    A per-arm coordinated velocity/acceleration-limited tracker that feeds forward the chunk's own
    velocity and closes the entry gap on a braking curve (no overshoot, no fixed-length blend that
    slingshots into a moving chunk). The speed cap scales with the chunk's native speed and the
    entry gap so that the lag is recovered within roughly the bridge window.
    """
    out = np.array(rows, dtype=float, copy=True)
    if len(out) == 0:
        return out
    anchor_arr = np.asarray(anchor, dtype=float).reshape(-1)
    cols = joint_columns(out.shape[1])
    gap = float(np.max(np.abs(out[0, cols] - anchor_arr[cols])))
    native = float(np.max(np.abs(np.diff(out[:, cols], axis=0)))) if len(out) > 1 else 0.
    v_cap = max(STAGE_BRIDGE_MIN_STEP, 1.6 * native, native + gap / 14.)
    a_cap = max(STAGE_BRIDGE_ACCEL, v_cap / 8.)
    if groups is None:
        groups = [cols[:6], cols[6:]] if len(cols) == 12 else [cols]
    return limit_joint_rate(anchor_arr, anchor_velocity, out, v_max=v_cap, a_max=a_cap, groups=groups)


class TrackingReference:
    """Sample joint p/v/a one command period ahead inside the certified row window."""
    def __init__(self, rows, fps):
        self.fps = fps
        self.rows = rows
        self.cols = joint_columns(rows.shape[1])
        self.spline = (CubicSpline(np.arange(len(rows)), rows[:, self.cols], axis=0)
                       if len(rows) > 1 else None)

    def sample(self, index, fraction, send_fps):
        t = min(len(self.rows) - 1, index + fraction + self.fps / send_fps)
        if t == len(self.rows) - 1:
            p = self.rows[-1, self.cols]
            return p, np.zeros_like(p), np.zeros_like(p)
        lo = int(t)
        a, b = self.rows[lo:lo + 2, self.cols]
        p = self.spline(t)
        bounded = np.clip(p, np.minimum(a, b), np.maximum(a, b))
        v, acc = self.spline(t, 1) * self.fps, self.spline(t, 2) * self.fps**2
        v[p != bounded] = acc[p != bounded] = 0.
        return bounded, v, acc

    def command(self, row, index, fraction, send_fps, sides):
        p, v, a = self.sample(index, fraction, send_fps)
        row = row.copy()
        row[self.cols] = p
        tracking = {}
        for side in sides:
            offset = 6 if len(row) == 14 and side == 'right' else 0
            tracking[side] = dict(velocity=v[offset:offset + 6].tolist(),
                                  acceleration=a[offset:offset + 6].tolist())
        return row, tracking
