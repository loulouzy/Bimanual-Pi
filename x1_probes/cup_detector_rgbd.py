"""Color-agnostic 3D cup localizer from Quanta X1 head RGB-D depth maps into `lift_link` frame.

Uses pure 3D geometric tabletop height-band + cylindrical clustering + camera-ray front-surface
center recovery so cup localization is invariant to cup color (clear plastic, red, blue, black,
metallic, glass) and uses the calibrated DaBai DCW2 head RGB-D intrinsics.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics


@dataclass(frozen=True)
class DepthIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 400


@dataclass(frozen=True)
class ColorIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 1280
    height: int = 720
    dist: tuple[float, ...] = (
        -0.017711792141199112,
        0.004496055189520121,
        -0.0003359127149451524,
        0.0001538512296974659,
        0.0,
    )


# Calibrated DaBai DCW2 head depth intrinsics from live /camera_head_front/depth/camera_info (640x400)
DEFAULT_HEAD_DEPTH_INTRINSICS = DepthIntrinsics(
    fx=307.387939453125,
    fy=307.387939453125,
    cx=320.1221923828125,
    cy=198.764892578125,
    width=640,
    height=400,
)

# Calibrated DaBai DCW2 head RGB intrinsics from live /camera_head_front/color/camera_info (1280x720)
DEFAULT_HEAD_COLOR_INTRINSICS = ColorIntrinsics(
    fx=718.0621948242188,
    fy=718.096435546875,
    cx=638.0338134765625,
    cy=357.1998596191406,
    width=1280,
    height=720,
)

# Typical bimanual tabletop downward head pitch fallback (~17 deg) before live TF is read
DEFAULT_HEAD_PITCH_RAD = 0.30


@dataclass(frozen=True)
class CupDetection3D:
    center_lift_m: np.ndarray     # (3,) 3D grasp center in lift_link
    table_z_m: float              # estimated tabletop plane z in lift_link
    point_count: int
    radius_est_m: float
    height_est_m: float
    yolo_conf: float | None = None


def backproject_depth_with_transform(
    depth_mm: np.ndarray,
    t_lift_depth: np.ndarray,
    *,
    intrinsics: DepthIntrinsics = DEFAULT_HEAD_DEPTH_INTRINSICS,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.40,
) -> np.ndarray:
    """Back-project a (H, W) millimeter depth image into [N, 3] 3D points in `lift_link` using `T_{lift <- depth}`."""
    d = np.asarray(depth_mm, dtype=np.float64)[::stride, ::stride] * 1e-3
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride
    v = v * stride
    valid = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    z = d[valid]
    if z.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    x = (u[valid] - intrinsics.cx) * z / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z / intrinsics.fy
    pts_cam = np.stack([x, y, z], axis=-1)  # [N, 3]
    t = np.asarray(t_lift_depth, dtype=np.float64)
    return pts_cam @ t[:3, :3].T + t[:3, 3][None, :]


def backproject_depth_to_lift(
    depth_mm: np.ndarray,
    kin: X1BimanualKinematics,
    *,
    intrinsics: DepthIntrinsics = DEFAULT_HEAD_DEPTH_INTRINSICS,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.40,
) -> np.ndarray:
    """Back-project a (H, W) millimeter depth image into [N, 3] 3D points in `lift_link` via URDF FK."""
    t_lift_cam = kin.head_camera_pose_in_lift(head_yaw=head_yaw, head_pitch=head_pitch, optical='depth')
    return backproject_depth_with_transform(
        depth_mm,
        t_lift_cam,
        intrinsics=intrinsics,
        stride=stride,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )


def mask_robot_arms_from_points(
    pts_lift: np.ndarray,
    state_14: np.ndarray | None,
    kin: X1BimanualKinematics,
    *,
    clear_radius_m: float = 0.115,
    left_clear_radius_m: float | None = None,
    mask_left_module_cylinder: bool = False,
    module_xy_radius_m: float = 0.115,
) -> np.ndarray:
    """Remove 3D points near the robot's own arm/gripper links (and optionally held left module)."""
    if state_14 is None or len(pts_lift) == 0:
        return pts_lift
    q_all = np.asarray(state_14, dtype=np.float64).reshape(-1)
    if len(q_all) < 13 or not np.isfinite(q_all[:13]).all():
        return pts_lift

    arm_spheres: list[tuple[np.ndarray, float]] = []
    left_tcp: np.ndarray | None = None
    from .kinematics_bimanual import _rotvec_matrix
    for side, sl in (('left', slice(0, 6)), ('right', slice(7, 13))):
        q = q_all[sl]
        rad = float(left_clear_radius_m if (side == 'left' and left_clear_radius_m is not None) else clear_radius_m)
        min_link_idx = 1 if (side == 'left' and left_clear_radius_m is not None) else 2
        chain = kin.chains[side]
        t = chain.base_in_lift.copy()
        link_pts: list[np.ndarray] = []
        for idx, (orig, ax, ang) in enumerate(zip(chain.origins, chain.axes, q)):
            t = t @ orig
            t[:3, :3] = t[:3, :3] @ _rotvec_matrix(ax, float(ang))
            if idx >= min_link_idx:
                link_pts.append(t[:3, 3].copy())
        p_tcp = t[:3, 3] + t[:3, :3] @ DEFAULT_TCP_OFFSET
        link_pts.append(p_tcp)
        if side == 'left':
            left_tcp = p_tcp.copy()
        # Sample along arm & gripper segments to mask cylindrical arm volumes cleanly
        for a, b in zip(link_pts[:-1], link_pts[1:]):
            for frac in (0.0, 0.5, 1.0):
                arm_spheres.append(((1.0 - frac) * a + frac * b, rad))

    keep = np.ones(len(pts_lift), dtype=bool)
    for c, rad in arm_spheres:
        d2 = np.sum((pts_lift - c[None, :]) ** 2, axis=-1)
        keep &= d2 > (rad * rad)
    if mask_left_module_cylinder and left_tcp is not None:
        # Mask the full vertical cylinder of the tall stainless module held in the left gripper
        # so its lower hanging half can never masquerade as a cup after top-half sphere masking.
        dxy2 = np.sum((pts_lift[:, :2] - left_tcp[None, :2]) ** 2, axis=-1)
        keep &= dxy2 > (float(module_xy_radius_m) ** 2)
    return pts_lift[keep]


def project_lift_point_to_rgb(
    point_lift_m: np.ndarray,
    t_color_lift: np.ndarray,
    *,
    color_intrinsics: ColorIntrinsics = DEFAULT_HEAD_COLOR_INTRINSICS,
) -> tuple[float, float] | None:
    """Project a 3D point in `lift_link` to head RGB pixel `(u, v)` using Brown-Conrady distortion."""
    p = np.asarray(point_lift_m, dtype=np.float64).reshape(3)
    t = np.asarray(t_color_lift, dtype=np.float64)
    p_cam = t[:3, :3] @ p + t[:3, 3]
    if not np.isfinite(p_cam).all() or p_cam[2] <= 0.05:
        return None
    x = p_cam[0] / p_cam[2]
    y = p_cam[1] / p_cam[2]
    r2 = x * x + y * y
    d = color_intrinsics.dist
    k1 = d[0] if len(d) > 0 else 0.0
    k2 = d[1] if len(d) > 1 else 0.0
    p1 = d[2] if len(d) > 2 else 0.0
    p2 = d[3] if len(d) > 3 else 0.0
    k3 = d[4] if len(d) > 4 else 0.0
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = float(color_intrinsics.fx * xd + color_intrinsics.cx)
    v = float(color_intrinsics.fy * yd + color_intrinsics.cy)
    return (u, v)


def align_depth_to_color(
    depth_mm: np.ndarray,
    depth_intrinsics: DepthIntrinsics,
    color_intrinsics: ColorIntrinsics,
    t_color_depth: np.ndarray,
    *,
    out_width: int = 640,
    out_height: int = 360,
    min_depth_m: float = 0.15,
    max_depth_m: float = 3.0,
) -> tuple[np.ndarray, DepthIntrinsics]:
    """Z-buffered projection of raw sensor depth onto the target RGB pixel plane using `T_{color <- depth}`."""
    d_m = np.asarray(depth_mm, dtype=np.float32) * 1e-3
    sx = float(out_width) / float(color_intrinsics.width)
    sy = float(out_height) / float(color_intrinsics.height)
    fx_c = float(color_intrinsics.fx) * sx
    fy_c = float(color_intrinsics.fy) * sy
    cx_c = float(color_intrinsics.cx) * sx
    cy_c = float(color_intrinsics.cy) * sy
    scaled_intr = DepthIntrinsics(
        fx=fx_c, fy=fy_c, cx=cx_c, cy=cy_c, width=int(out_width), height=int(out_height)
    )

    ys, xs = np.nonzero(np.isfinite(d_m) & (d_m >= min_depth_m) & (d_m <= max_depth_m))
    if ys.size == 0:
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    zs = d_m[ys, xs]
    x_d = (xs.astype(np.float32) - float(depth_intrinsics.cx)) * zs / float(depth_intrinsics.fx)
    y_d = (ys.astype(np.float32) - float(depth_intrinsics.cy)) * zs / float(depth_intrinsics.fy)
    p_d = np.stack([x_d, y_d, zs], axis=-1)
    t = np.asarray(t_color_depth, dtype=np.float32)
    p_c = p_d @ t[:3, :3].T + t[:3, 3][None, :]
    valid_c = p_c[:, 2] >= min_depth_m
    if not np.any(valid_c):
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    p_c = p_c[valid_c]
    u_c = np.round(fx_c * p_c[:, 0] / p_c[:, 2] + cx_c).astype(np.int32)
    v_c = np.round(fy_c * p_c[:, 1] / p_c[:, 2] + cy_c).astype(np.int32)
    in_b = (u_c >= 0) & (u_c < out_width) & (v_c >= 0) & (v_c < out_height)
    if not np.any(in_b):
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    u_c, v_c, z_c = u_c[in_b], v_c[in_b], p_c[in_b, 2]
    aligned = np.full((out_height, out_width), np.inf, dtype=np.float32)
    # Paint farthest pixels first so nearest valid surface always wins the z-buffer.
    order = np.argsort(z_c)[::-1]
    aligned[v_c[order], u_c[order]] = z_c[order]
    aligned[~np.isfinite(aligned)] = 0.0
    return aligned, scaled_intr


def estimate_table_z_from_points(
    pts_lift: np.ndarray,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
) -> tuple[float | None, np.ndarray]:
    """Estimate tabletop height `table_z` in `lift_link` via 1 cm Z-histogram peak, returning `(table_z, ws_pts)`."""
    if len(pts_lift) < 50:
        return None, np.empty((0, 3), dtype=np.float64)
    in_box = (
        (pts_lift[:, 0] >= workspace_x[0]) & (pts_lift[:, 0] <= workspace_x[1])
        & (pts_lift[:, 1] >= workspace_y[0]) & (pts_lift[:, 1] <= workspace_y[1])
        & (pts_lift[:, 2] >= workspace_z[0]) & (pts_lift[:, 2] <= workspace_z[1])
    )
    ws = pts_lift[in_box]
    if len(ws) < 50:
        return None, ws
    z_vals = ws[:, 2]
    hist, edges = np.histogram(z_vals, bins=np.arange(workspace_z[0], workspace_z[1] + 0.01, 0.01))
    peak_idx = int(np.argmax(hist))
    table_z = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
    return table_z, ws


def _fit_cup_candidate(
    c_pts: np.ndarray,
    table_z: float,
    *,
    grasp_height_offset_m: float,
    cam_xy: np.ndarray | None,
    prior_xy: np.ndarray | None,
    max_cup_height_m: float,
    min_ray_radius_m: float,
    front_percentile: float,
    yolo_conf: float | None = None,
) -> tuple[float, CupDetection3D] | None:
    """Fit a front-arc ray-compensated 3D cylinder center and score one cup point cluster."""
    xy_med = np.median(c_pts[:, :2], axis=0)

    if cam_xy is not None:
        # Single-view depth sees only the front cylinder arc: estimate radius from transverse span
        # and offset the center behind the front surface along the camera viewing ray.
        ray = xy_med - cam_xy
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm > 1e-4:
            u_ray = ray / ray_norm
            u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
            rel = c_pts[:, :2] - cam_xy[None, :]
            proj_along = rel @ u_ray
            proj_lat = rel @ u_perp
            rad_lat = 0.5 * float(np.percentile(proj_lat, 95) - np.percentile(proj_lat, 5))
            rad_est = float(np.clip(rad_lat, float(min_ray_radius_m), 0.085))
            d_front = float(np.percentile(proj_along, float(front_percentile)))
            lat_mid = 0.5 * float(np.percentile(proj_lat, 95) + np.percentile(proj_lat, 5))
            xy_center = cam_xy + (d_front + rad_est) * u_ray + lat_mid * u_perp
            rad_p90 = rad_lat
        else:
            xy_center = xy_med
            radii = np.linalg.norm(c_pts[:, :2] - xy_center[None, :], axis=-1)
            rad_p90 = float(np.percentile(radii, 90))
    else:
        xy_center = xy_med
        radii = np.linalg.norm(c_pts[:, :2] - xy_center[None, :], axis=-1)
        rad_p90 = float(np.percentile(radii, 90))

    height = float(np.percentile(c_pts[:, 2], 95) - table_z)
    # Filter to cup-like footprints (radius 1.8-8.5 cm, height 5.5-max_cup_height_m; excludes tall modules/bottles)
    if not (0.018 <= rad_p90 <= 0.085 and 0.055 <= height <= max_cup_height_m):
        return None
    # Sublinear support sqrt(N) + cup radius & height priors prevent tall bottles from outscoring cups
    score = (
        float(np.sqrt(len(c_pts)))
        * float(np.exp(-((rad_p90 - 0.040) / 0.025) ** 2))
        * float(np.exp(-((height - 0.105) / 0.040) ** 2))
    )
    if yolo_conf is not None:
        score *= 0.5 + 0.5 * float(np.clip(yolo_conf, 0.0, 1.0))
    if prior_xy is not None:
        dist_prior = float(np.linalg.norm(xy_center - prior_xy))
        score *= float(np.exp(-0.5 * (dist_prior / 0.22) ** 2))
    center_lift = np.array([xy_center[0], xy_center[1], table_z + grasp_height_offset_m], dtype=np.float64)
    return (
        score,
        CupDetection3D(
            center_lift_m=center_lift,
            table_z_m=table_z,
            point_count=len(c_pts),
            radius_est_m=rad_p90,
            height_est_m=height,
            yolo_conf=round(float(yolo_conf), 3) if yolo_conf is not None else None,
        ),
    )


def list_cup_candidates_from_points(
    pts_lift: np.ndarray,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    cup_height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.065,
    camera_pos_lift: np.ndarray | None = None,
    prior_xy_lift: tuple[float, float] | None = None,
    max_cup_height_m: float = 0.145,
    min_ray_radius_m: float = 0.020,
    front_percentile: float = 15.0,
    min_points: int = 20,
) -> tuple[float | None, list[CupDetection3D]]:
    """Return `(table_z_m, ranked_candidates)` for all cup-sized vertical cylinders on the tabletop."""
    table_z, ws = estimate_table_z_from_points(
        pts_lift,
        workspace_x=workspace_x,
        workspace_y=workspace_y,
        workspace_z=workspace_z,
    )
    if table_z is None:
        return None, []

    above = ws[
        (ws[:, 2] >= table_z + cup_height_above_table_m[0])
        & (ws[:, 2] <= table_z + cup_height_above_table_m[1])
    ]
    if len(above) < 25:
        return table_z, []

    # Simple 2 cm XY voxel grid connected components to isolate cup cluster from arm/tray edges
    cell = 0.02
    keys = np.floor(above[:, :2] / cell).astype(np.int64)
    voxel_map: dict[tuple[int, int], list[int]] = {}
    for idx, k in enumerate(keys):
        voxel_map.setdefault((int(k[0]), int(k[1])), []).append(idx)

    visited: set[tuple[int, int]] = set()
    scored: list[tuple[float, CupDetection3D]] = []
    cam_xy = np.asarray(camera_pos_lift, dtype=np.float64)[:2] if camera_pos_lift is not None else None
    prior_xy = np.asarray(prior_xy_lift, dtype=np.float64)[:2] if prior_xy_lift is not None else None

    for seed in voxel_map:
        if seed in visited:
            continue
        stack = [seed]
        comp_indices: list[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in voxel_map:
                continue
            visited.add(cur)
            comp_indices.extend(voxel_map[cur])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    if nxt in voxel_map and nxt not in visited:
                        stack.append(nxt)
        if len(comp_indices) < max(20, int(min_points)):
            continue
        fitted = _fit_cup_candidate(
            above[comp_indices],
            table_z,
            grasp_height_offset_m=grasp_height_offset_m,
            cam_xy=cam_xy,
            prior_xy=prior_xy,
            max_cup_height_m=max_cup_height_m,
            min_ray_radius_m=min_ray_radius_m,
            front_percentile=front_percentile,
        )
        if fitted is not None:
            scored.append(fitted)

    scored.sort(key=lambda item: item[0], reverse=True)
    return table_z, [det for _, det in scored]


def list_cup_candidates_from_yolo_masks(
    depth_mm: np.ndarray,
    mask_id_map: np.ndarray,
    yolo_cups: list[dict],
    t_lift_cam: np.ndarray,
    intrinsics: DepthIntrinsics,
    table_z: float,
    *,
    state_14: np.ndarray | None = None,
    kin: X1BimanualKinematics | None = None,
    clear_radius_m: float = 0.115,
    left_clear_radius_m: float | None = None,
    mask_left_module_cylinder: bool = False,
    module_xy_radius_m: float = 0.115,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    cup_height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.093,
    camera_pos_lift: np.ndarray | None = None,
    prior_xy_lift: tuple[float, float] | None = None,
    max_cup_height_m: float = 0.145,
    min_ray_radius_m: float = 0.025,
    front_percentile: float = 5.0,
    min_points: int = 80,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.40,
) -> list[CupDetection3D]:
    """Fuse 2D YOLO26s-seg `cup` instance masks with aligned LingBot-Depth to recover 3D cup candidates.

    Each detected 2D `cup` instance is back-projected independently into `lift_link`, filtered to
    the tabletop workspace and foreground ray-depth band (trimming 1-2 px silhouette background
    bleed), optionally arm/module-masked, and fitted with the exact same calibrated cylinder center
    estimator used by pure geometric detection.
    """
    if not yolo_cups or mask_id_map is None or depth_mm is None:
        return []
    dep = np.asarray(depth_mm, dtype=np.float64)[::stride, ::stride] * 1e-3
    mid = np.asarray(mask_id_map, dtype=np.uint8)[::stride, ::stride]
    if dep.shape != mid.shape:
        return []

    t = np.asarray(t_lift_cam, dtype=np.float64)
    cam_pos = np.asarray(camera_pos_lift, dtype=np.float64) if camera_pos_lift is not None else t[:3, 3]
    cam_xy = cam_pos[:2]
    prior_xy = np.asarray(prior_xy_lift, dtype=np.float64)[:2] if prior_xy_lift is not None else None

    h, w = dep.shape
    v_grid, u_grid = np.mgrid[0:h, 0:w]
    u_full = u_grid * stride
    v_full = v_grid * stride
    valid_depth = np.isfinite(dep) & (dep >= min_depth_m) & (dep <= max_depth_m)

    scored: list[tuple[float, CupDetection3D]] = []
    z_lo = float(table_z) + float(cup_height_above_table_m[0])
    z_hi = float(table_z) + float(cup_height_above_table_m[1])

    for meta in yolo_cups:
        inst_id = int(meta.get('id', 0))
        if inst_id <= 0:
            continue
        conf = float(meta.get('conf', 0.0))
        sel = valid_depth & (mid == inst_id)
        if int(sel.sum()) < max(20, int(min_points)):
            continue

        z = dep[sel]
        x = (u_full[sel] - intrinsics.cx) * z / intrinsics.fx
        y = (v_full[sel] - intrinsics.cy) * z / intrinsics.fy
        pts_cam = np.stack([x, y, z], axis=-1)
        pts = pts_cam @ t[:3, :3].T + t[:3, 3][None, :]

        # Keep only points inside the 3D tabletop workspace and cup height band
        in_ws = (
            (pts[:, 0] >= workspace_x[0]) & (pts[:, 0] <= workspace_x[1])
            & (pts[:, 1] >= workspace_y[0]) & (pts[:, 1] <= workspace_y[1])
            & (pts[:, 2] >= max(workspace_z[0], z_lo)) & (pts[:, 2] <= min(workspace_z[1], z_hi))
        )
        pts = pts[in_ws]
        if len(pts) < max(20, int(min_points)):
            continue

        if state_14 is not None and kin is not None:
            pts = mask_robot_arms_from_points(
                pts,
                state_14,
                kin,
                clear_radius_m=clear_radius_m,
                left_clear_radius_m=left_clear_radius_m,
                mask_left_module_cylinder=mask_left_module_cylinder,
                module_xy_radius_m=module_xy_radius_m,
            )
            if len(pts) < max(20, int(min_points)):
                continue

        # Trim 1-2 px mask-boundary background bleed along the camera viewing ray:
        # a real cup diameter is ~8.5 cm, so all front/side cup pixels lie within [-4 cm, +12 cm]
        # of the foreground 20th-percentile radial distance from the head camera.
        d_cam = np.linalg.norm(pts - cam_pos[None, :], axis=-1)
        d_fg = float(np.percentile(d_cam, 20.0))
        pts = pts[(d_cam >= d_fg - 0.04) & (d_cam <= d_fg + 0.12)]
        if len(pts) < max(20, int(min_points)):
            continue

        fitted = _fit_cup_candidate(
            pts,
            table_z,
            grasp_height_offset_m=grasp_height_offset_m,
            cam_xy=cam_xy,
            prior_xy=prior_xy,
            max_cup_height_m=max_cup_height_m,
            min_ray_radius_m=min_ray_radius_m,
            front_percentile=front_percentile,
            yolo_conf=conf,
        )
        if fitted is not None:
            scored.append(fitted)

    scored.sort(key=lambda item: item[0], reverse=True)
    return [det for _, det in scored]


def detect_cup_3d_from_points(
    pts_lift: np.ndarray,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    cup_height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.065,
    camera_pos_lift: np.ndarray | None = None,
    prior_xy_lift: tuple[float, float] | None = None,
) -> CupDetection3D | None:
    """Color-agnostic 3D cup centroid estimator from `lift_link` point cloud."""
    _, candidates = list_cup_candidates_from_points(
        pts_lift,
        workspace_x=workspace_x,
        workspace_y=workspace_y,
        workspace_z=workspace_z,
        cup_height_above_table_m=cup_height_above_table_m,
        grasp_height_offset_m=grasp_height_offset_m,
        camera_pos_lift=camera_pos_lift,
        prior_xy_lift=prior_xy_lift,
    )
    return candidates[0] if candidates else None
