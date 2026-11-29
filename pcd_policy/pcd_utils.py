"""Multi-object 3D Point Cloud (PCD) utilities for SYSMIC 2.0 manipulation policies.

Bridges real `ayushle/sysmic-vla` binary `.pcd` outputs (Grounding DINO + SAM +
Depth Anything V2) and RoboCasa/MuJoCo single-view rendered object PCDs into one
unified, role-tagged `base_link`-frame representation `(N, 4) = [x, y, z, role]`:
  - role = 1.0 : target object to pick
  - role = 2.0 : target destination (receptacle like plate/bowl, or SYSMIC carry tray)
  - role = 0.0 : surrounding clutter / obstacle objects (and optional counter context)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

try:
    import mujoco
except ImportError:
    mujoco = None
import numpy as np
from scipy.spatial import cKDTree

# Fixed default point budgets per role (total = 1024 points -> very fast PointNet)
#   role = 1.0 : primary pick target (or left-arm pick in simultaneous bimanual)
#   role = 3.0 : secondary simultaneous pick target (right-arm pick; -1.0 when single-arm)
#   role = 2.0 : destination receptacle (plate/bowl) or SYSMIC onboard carry tray
#   role = 0.0 : surrounding clutter / obstacle objects (-1.0 when none)
DEFAULT_N_PICK = 256
DEFAULT_N_PICK2 = 256
DEFAULT_N_PLACE = 256
DEFAULT_N_OBSTACLE = 256
DEFAULT_TOTAL_POINTS = DEFAULT_N_PICK + DEFAULT_N_PICK2 + DEFAULT_N_PLACE + DEFAULT_N_OBSTACLE

# Optical frame (+Z forward, +X right, +Y down) -> sensor frame (+X forward, +Y left, +Z up)
_SENSOR_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# MuJoCo camera frame (-Z forward, +X right, +Y up) -> ROS optical (+Z forward, +X right, +Y down)
_MJCAM_FROM_OPTICAL = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


# --------------------------------------------------------------------------- #
# 1. Binary / ASCII PCD I/O (100% compatible with ayushle/sysmic-vla)
# --------------------------------------------------------------------------- #
def load_pcd(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a binary or ASCII `.pcd` file -> (xyz (N, 3) float32, rgb (N, 3) uint8 or None)."""
    path = Path(path)
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii")
            header.append(line.strip())
            if line.startswith("DATA"):
                data_type = line.split()[1].strip()
                break
        raw = f.read()

    fields = next(l.split()[1:] for l in header if l.startswith("FIELDS"))
    n_pts = int(next(l.split()[1] for l in header if l.startswith("POINTS")))
    if data_type == "binary":
        dt = np.dtype([(c, "<f4") for c in fields])
        arr = np.frombuffer(raw, dtype=dt, count=n_pts)
        xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
        rgb = None
        if "rgb" in fields:
            packed = arr["rgb"].view(np.uint32)
            rgb = np.stack(
                [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1
            ).astype(np.uint8)
    elif data_type == "ascii":
        vals = np.loadtxt(raw.decode("ascii").splitlines(), dtype=np.float32)
        vals = np.atleast_2d(vals)
        xyz = vals[:, :3].astype(np.float32)
        rgb = None
    else:
        raise ValueError(f"Unsupported PCD DATA format '{data_type}' in {path}")

    finite = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[finite]
    if rgb is not None:
        rgb = rgb[finite]
    return xyz, rgb


def save_pcd(path: str | Path, xyz: np.ndarray, rgb: np.ndarray | None = None):
    """Save (xyz, optional rgb uint8) as binary PCD v0.7 matching sysmic-vla."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = len(xyz)
    if rgb is None:
        rgb_u8 = np.full((n, 3), 200, dtype=np.uint8)
    else:
        rgb_u8 = np.asarray(rgb, dtype=np.uint8).reshape(n, 3)
    packed = (
        (rgb_u8[:, 0].astype(np.uint32) << 16)
        | (rgb_u8[:, 1].astype(np.uint32) << 8)
        | rgb_u8[:, 2].astype(np.uint32)
    )
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["rgb"] = packed.view(np.float32)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION .7\nFIELDS x y z rgb\nSIZE 4 4 4 4\n"
        "TYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii") + arr.tobytes())


# --------------------------------------------------------------------------- #
# 2. Cleaning & Uniform Downsampling (removes monocular boundary bleed!)
# --------------------------------------------------------------------------- #
def clean_pcd(
    xyz: np.ndarray,
    voxel_size: float = 0.004,
    nb_neighbors: int = 16,
    std_ratio: float = 1.6,
    max_work_pts: int = 8000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Remove flying edge-bleed outliers via voxel pre-grid + KDTree statistical filter."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    if len(xyz) < 8:
        return xyz

    # 1. Fast voxel grid reduction so 132k-point bowls clean in <5 ms
    if voxel_size > 0 and len(xyz) > 256:
        keys = np.floor(xyz / voxel_size).astype(np.int64)
        _, uniq_idx = np.unique(keys, axis=0, return_index=True)
        xyz = xyz[uniq_idx]

    if len(xyz) > max_work_pts:
        rng = rng or np.random.default_rng(0)
        xyz = xyz[rng.choice(len(xyz), max_work_pts, replace=False)]

    if len(xyz) <= nb_neighbors + 2:
        return xyz

    # 2. Statistical outlier removal (strips SAM/DepthAnything boundary ribbons)
    k = min(nb_neighbors + 1, len(xyz))
    dists, _ = cKDTree(xyz).query(xyz, k=k, workers=1)
    mean_d = dists[:, 1:].mean(axis=1)
    med = float(np.median(mean_d))
    mad = float(np.median(np.abs(mean_d - med))) + 1e-6
    sigma = 1.4826 * mad
    keep = mean_d <= (med + std_ratio * sigma)
    if keep.sum() >= max(8, len(xyz) // 4):
        xyz = xyz[keep]
    return xyz.astype(np.float32)


def downsample_fps(
    xyz: np.ndarray,
    n_points: int = 256,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Farthest-Point Sampling (with random pre-cap for speed) -> exact (n_points, 3)."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    if len(xyz) == 0:
        return np.zeros((n_points, 3), dtype=np.float32)
    rng = rng or np.random.default_rng(0)

    if len(xyz) < n_points:
        extra = rng.choice(len(xyz), n_points - len(xyz), replace=True)
        return np.concatenate([xyz, xyz[extra]], axis=0).astype(np.float32)

    # Pre-subsample large clouds before O(N*K) FPS so runtime stays <2 ms
    pool_max = max(n_points * 8, 2048)
    if len(xyz) > pool_max:
        xyz = xyz[rng.choice(len(xyz), pool_max, replace=False)]

    n = len(xyz)
    selected = np.empty(n_points, dtype=np.int64)
    # Deterministic start near centroid-farthest point for stable coverage
    centroid = xyz.mean(axis=0)
    curr = int(np.argmax(np.sum((xyz - centroid) ** 2, axis=1)))
    min_dist2 = np.full(n, np.inf, dtype=np.float32)

    for i in range(n_points):
        selected[i] = curr
        diff = xyz - xyz[curr]
        d2 = np.sum(diff * diff, axis=1)
        np.minimum(min_dist2, d2, out=min_dist2)
        curr = int(np.argmax(min_dist2))
    return xyz[selected].astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. Camera Optical Frame -> SYSMIC base_link Frame Transforms
# --------------------------------------------------------------------------- #
def head_optical_to_base_matrix_fk(
    lift_joint: float = 0.45,
    head_pitch_deg: float = 45.0,
) -> np.ndarray:
    """Analytical 4x4 T_base_opt from SYSMIC URDF + sensors.yaml kinematics.

    Matches:
      - torso_lift_link in base_link: [-0.117, 0.0, 0.64 + lift_joint]
      - head_camera in torso_lift_link: [0.126, 0.0, 0.195], rpy=[0, pitch_deg, 0]
      - color imager offset in head_camera sensor frame: [0.0, -0.015, 0.0]
    """
    p = math.radians(head_pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    R_pitch = np.array(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ],
        dtype=np.float64,
    )
    t_torso = np.array([-0.117, 0.0, 0.64 + float(lift_joint)], dtype=np.float64)
    t_head = np.array([0.126, 0.0, 0.195], dtype=np.float64)
    t_color_off = np.array([0.0, -0.015, 0.0], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_pitch @ _SENSOR_FROM_OPTICAL
    T[:3, 3] = t_torso + t_head + R_pitch @ t_color_off
    return T


def head_optical_to_base_matrix_sim(
    env,
    cam_name: str = "robot0_sysmic_head_camera_color",
) -> np.ndarray:
    """Exact 4x4 T_base_opt read live from MuJoCo sim camera & base_link poses."""
    sim = env.sim
    prefix = env.robots[0].robot_model.naming_prefix
    base_bid = sim.model.body_name2id(f"{prefix}base_link")
    base_pos = sim.data.body_xpos[base_bid]
    base_rot = sim.data.body_xmat[base_bid].reshape(3, 3)

    cam_id = sim.model.camera_name2id(cam_name)
    cam_pos = sim.data.cam_xpos[cam_id]
    cam_rot_mj = sim.data.cam_xmat[cam_id].reshape(3, 3)
    # World pose of ROS optical frame (+Z forward, +X right, +Y down)
    cam_rot_opt = cam_rot_mj @ _MJCAM_FROM_OPTICAL

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = base_rot.T @ cam_rot_opt
    T[:3, 3] = base_rot.T @ (cam_pos - base_pos)
    return T


def transform_pcd(xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4x4 rigid transform T to (N, 3) points."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    out = xyz @ T[:3, :3].T + T[:3, 3]
    return out.astype(np.float32)


def sample_sysmic_tray_pcd(
    n_points: int = DEFAULT_N_PLACE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministic/uniform point cloud on SYSMIC's onboard carry tray in base_link frame.

    Matches tray_floor_col in robot.xml: x in [0.11, 0.24], y in [-0.21, +0.21], z = 0.496.
    """
    rng = rng or np.random.default_rng(0)
    xs = rng.uniform(0.115, 0.235, size=n_points)
    ys = rng.uniform(-0.20, 0.20, size=n_points)
    zs = np.full(n_points, 0.496, dtype=np.float64)
    return np.stack([xs, ys, zs], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 4. Reachability & Base Alignment Check (base_link frame)
# --------------------------------------------------------------------------- #
def check_reachability_base(obj_pts_base: np.ndarray) -> dict:
    """Check whether a base_link-frame object PCD is reachable by SYSMIC's arms.

    Returns dict with centroid, preferred arm ('left'/'right'), reachable bool,
    and suggested base lateral/forward adjustment (dx, dy) in base_link frame if out of reach.
    """
    pts = np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3)
    c = np.median(pts, axis=0)
    # Shoulder xy in base_link: right ~ [-0.005, -0.115], left ~ [-0.005, +0.115]
    arm = "left" if c[1] >= 0.0 else "right"
    sh_xy = np.array([-0.005, 0.115 if arm == "left" else -0.115])
    dist_xy = float(np.linalg.norm(c[:2] - sh_xy))

    in_x = 0.16 <= c[0] <= 0.45
    in_y = abs(c[1]) <= 0.28
    in_z = 0.50 <= c[2] <= 1.25
    reachable = bool(in_x and in_y and in_z and dist_xy <= 0.43)

    # Recommended base shift to center target in front of preferred shoulder (y_target = +-0.10)
    desired_y = 0.10 if arm == "left" else -0.10
    dy_shift = 0.0 if in_y else float(c[1] - desired_y)
    dx_shift = 0.0 if c[0] <= 0.42 else float(c[0] - 0.34)
    return {
        "centroid_base": np.round(c, 4).tolist(),
        "arm": arm,
        "dist_from_shoulder_xy": round(dist_xy, 4),
        "reachable": reachable,
        "recommended_base_shift_xy": [round(dx_shift, 4), round(dy_shift, 4)],
    }


# --------------------------------------------------------------------------- #
# 5. Single-View Sim Multi-Object PCD Extractor (matches sysmic-vla viewpoint!)
# --------------------------------------------------------------------------- #
def _object_geom_ids(env, obj_name: str) -> set[int]:
    """Return all MuJoCo geom IDs belonging to RoboCasa object `obj_name`."""
    m = env.sim.model._model
    obj = env.objects[obj_name]
    body_id = env.sim.model.body_name2id(obj.root_body)
    # Collect root body and all child bodies of this object
    body_ids = {body_id}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if b not in body_ids and int(m.body_parentid[b]) in body_ids:
                body_ids.add(b)
                changed = True
    return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in body_ids}


def extract_sim_multi_object_pcds(
    env,
    obj_names: Sequence[str] | None = None,
    cam_name: str = "robot0_sysmic_head_camera_color",
    width: int = 320,
    height: int = 180,
    in_base_frame: bool = True,
    clean: bool = True,
    renderer: mujoco.Renderer | None = None,
) -> dict[str, np.ndarray]:
    """Render head_camera depth + geom segmentation in MuJoCo and unproject per-object PCDs.

    Produces partial front-surface PCDs identical in viewpoint and occlusion to
    `ayushle/sysmic-vla`, optionally transformed directly into SYSMIC's `base_link` frame.
    """
    model = env.sim.model._model
    data = env.sim.data._data
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        raise KeyError(f"Camera '{cam_name}' not found in MuJoCo model")

    owns_renderer = renderer is None
    if owns_renderer:
        # Disable offscreen MSAA so 24-bit RGB segmentation IDs never blend on edges
        model.vis.quality.offsamples = 0
        renderer = mujoco.Renderer(model, height=height, width=width)

    try:
        # 1. Metric depth (metres along optical +Z)
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_id)
        depth = renderer.render().astype(np.float64)
        renderer.disable_depth_rendering()

        # 2. Geom-ID segmentation (seg[..., 0] = object id, seg[..., 1] = mjtObj type)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=cam_id)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
    finally:
        if owns_renderer:
            renderer.close()

    # Pinhole intrinsics from MuJoCo camera fovy
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * height / math.tan(0.5 * fovy_rad)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    u_grid, v_grid = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    geom_mask_type = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    geom_ids_img = seg[:, :, 0]

    T_base_opt = head_optical_to_base_matrix_sim(env, cam_name=cam_name) if in_base_frame else None

    if obj_names is None:
        obj_names = list(env.objects.keys())

    clouds: dict[str, np.ndarray] = {}
    for name in obj_names:
        if name not in env.objects:
            continue
        gids = _object_geom_ids(env, name)
        mask = geom_mask_type & np.isin(geom_ids_img, list(gids)) & (depth > 0.10) & (depth < 3.0)
        if not np.any(mask):
            clouds[name] = np.zeros((0, 3), dtype=np.float32)
            continue
        z = depth[mask]
        x = (u_grid[mask] - cx) * z / fx
        y = (v_grid[mask] - cy) * z / fy
        pts_opt = np.stack([x, y, z], axis=1).astype(np.float32)
        if clean and len(pts_opt) >= 24:
            pts_opt = clean_pcd(pts_opt, voxel_size=0.003, std_ratio=2.0)
        clouds[name] = transform_pcd(pts_opt, T_base_opt) if T_base_opt is not None else pts_opt
    return clouds


# --------------------------------------------------------------------------- #
# 6. Role-Tagged Scene Tensor + Realistic sysmic-vla Depth Noise Augmentation
# --------------------------------------------------------------------------- #
def build_role_tagged_pcd(
    pick_pts: np.ndarray,
    place_pts: np.ndarray,
    obstacle_pts_list: Sequence[np.ndarray] = (),
    pick2_pts: np.ndarray | None = None,
    n_pick: int = DEFAULT_N_PICK,
    n_pick2: int = DEFAULT_N_PICK2,
    n_place: int = DEFAULT_N_PLACE,
    n_obstacle: int = DEFAULT_N_OBSTACLE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Assemble fixed-shape (1024, 4) float32 tensor [x, y, z, role] in base_link frame.

    Roles: 1.0=pick_1, 3.0=pick_2 (for simultaneous two-hand tasks, -1.0 if single-arm),
           2.0=place/tray, 0.0=obstacles (-1.0 if none).
    """
    rng = rng or np.random.default_rng(0)
    p_pick = downsample_fps(pick_pts, n_pick, rng=rng)
    p_place = downsample_fps(place_pts, n_place, rng=rng)

    has_pick2 = pick2_pts is not None and len(pick2_pts) > 0
    if has_pick2:
        p_pick2 = downsample_fps(pick2_pts, n_pick2, rng=rng)
    else:
        p_pick2 = np.zeros((n_pick2, 3), dtype=np.float32)

    valid_obs = [np.asarray(o, dtype=np.float32).reshape(-1, 3) for o in obstacle_pts_list if len(o) > 0]
    if valid_obs:
        all_obs = np.concatenate(valid_obs, axis=0)
        p_obs = downsample_fps(all_obs, n_obstacle, rng=rng)
    else:
        p_obs = np.zeros((n_obstacle, 3), dtype=np.float32)

    r_pick = np.full((n_pick, 1), 1.0, dtype=np.float32)
    r_pick2 = np.full((n_pick2, 1), 3.0 if has_pick2 else -1.0, dtype=np.float32)
    r_place = np.full((n_place, 1), 2.0, dtype=np.float32)
    r_obs = np.full((n_obstacle, 1), 0.0 if valid_obs else -1.0, dtype=np.float32)

    return np.concatenate(
        [
            np.concatenate([p_pick, r_pick], axis=1),
            np.concatenate([p_pick2, r_pick2], axis=1),
            np.concatenate([p_place, r_place], axis=1),
            np.concatenate([p_obs, r_obs], axis=1),
        ],
        axis=0,
    ).astype(np.float32)


def augment_pcd_noise(
    scene_pcd: np.ndarray,
    xyz_jitter_m: float = 0.004,
    scale_std: float = 0.015,
    shift_std_m: float = 0.004,
    dropout_prob: float = 0.10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate real sysmic-vla monocular depth noise/bias/dropout on base_link PCDs."""
    rng = rng or np.random.default_rng()
    out = scene_pcd.copy()
    roles = out[:, 3]
    active = roles >= 0.0
    if not np.any(active):
        return out

    # Per-role small rigid depth bias + Gaussian point jitter (roles 0=obs, 1=pick1, 2=place, 3=pick2)
    for role_val in (0.0, 1.0, 2.0, 3.0):
        m = roles == role_val
        if not np.any(m):
            continue
        pts = out[m, :3]
        centroid = pts.mean(axis=0, keepdims=True)
        scale = float(1.0 + rng.normal(0.0, scale_std))
        shift = rng.normal(0.0, shift_std_m, size=(1, 3)).astype(np.float32)
        jitter = rng.normal(0.0, xyz_jitter_m, size=pts.shape).astype(np.float32)
        pts_aug = (pts - centroid) * scale + centroid + shift + jitter
        if dropout_prob > 0:
            drop = rng.random(len(pts_aug)) < dropout_prob
            if np.any(drop) and not np.all(drop):
                keep_idx = np.where(~drop)[0]
                pts_aug[drop] = pts_aug[rng.choice(keep_idx, int(drop.sum()), replace=True)]
        out[m, :3] = pts_aug
    return out
