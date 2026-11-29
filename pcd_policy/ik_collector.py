"""Automated 6-DOF (lift + 5-DOF arm) IK demo collector for SYSMIC 2.0 -> LeRobotDataset.

Supports both SYSMIC 2.0 benchmarks:
- `SysmicPickPlaceCounter`: counter object -> counter plate/bowl
- `SysmicCounterToTray`: counter object -> SYSMIC's onboard carry tray

Automatically selects the closest arm (left or right) to the target object (or
uses a specified arm), verifies physical grasp & task success via `env._check_success()`,
and saves verified trajectories into Hugging Face `LeRobotDataset` format with
SYSMIC's 4 real onboard cameras + 13-DOF upper-body state & actions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np
from scipy.optimize import least_squares

from .env import (
    DEFAULT_CAMERA_MAP,
    DEFAULT_CAMERA_SIZES,
    DEFAULT_GRASPABLE_GROUPS,
    DEFAULT_READY_LIFT,
    DEFAULT_TRAIN_LAYOUTS,
    DEFAULT_TRAIN_STYLES,
    READY_ACTION_13DOF,
    STATE_JOINT_NAMES,
    S,
    get_state_13dof,
    make_sysmic_env,
    render_cameras,
    settle_sysmic_ready,
    step_13dof,
)

OPEN_JAW_RAD = 0.60                      # ~95 mm jaw gap for clean approach
RELEASE_JAW_RAD = float(S.GRIPPER_OPEN)  # -0.174533 rad (fully open for clean release)
CLOSE_JAW_RAD = float(S.GRIPPER_CLOSED)  # +1.74533 rad (fully closed)


def _arm_slice(side: str) -> slice:
    """Slice into 13-DOF state/action vector for left (1:6) or right (6:11) arm."""
    return slice(1, 6) if side == "left" else slice(6, 11)


def _grip_idx(side: str) -> int:
    """Index into 13-DOF state/action vector for left (11) or right (12) gripper."""
    return 11 if side == "left" else 12


def _robot_frame(env) -> tuple[np.ndarray, np.ndarray]:
    """Return (base_pos, base_rot 3x3) of SYSMIC's base_link in world coordinates."""
    sim = env.sim
    prefix = env.robots[0].robot_model.naming_prefix
    bid = sim.model.body_name2id(f"{prefix}base_link")
    return sim.data.body_xpos[bid].copy(), sim.data.body_xmat[bid].reshape(3, 3).copy()


def choose_arm_for_point(env, target_xyz: np.ndarray) -> str:
    """Pick 'left' or 'right' arm based on which shoulder is closer to target_xyz."""
    sim = env.sim
    prefix = env.robots[0].robot_model.naming_prefix
    l_sh = sim.data.body_xpos[sim.model.body_name2id(f"{prefix}left_link1")]
    r_sh = sim.data.body_xpos[sim.model.body_name2id(f"{prefix}right_link1")]
    return "left" if np.linalg.norm(target_xyz - l_sh) < np.linalg.norm(target_xyz - r_sh) else "right"


def solve_sysmic_ik(
    env,
    side: str,
    target_xyz: np.ndarray,
    q6_init: np.ndarray,
    desired_dir: np.ndarray | None = None,
    lift_bounds: tuple[float, float] = (0.02, 0.44),
    lift_pref: float | None = None,
    lift_weight: float = 0.04,
    ori_weight: float = 0.06,
    max_nfev: int = 120,
) -> tuple[float, np.ndarray]:
    """Solve 6-DOF bounded IK (lift_joint + 5 arm joints) for `side` grip_site.

    Returns (pos_err_m, q6) where q6 = [lift, pan, shoulder, elbow, wrist_flex, wrist_roll].
    """
    model = env.sim.model._model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = env.sim.data.qpos[:]
    scratch.qvel[:] = 0.0

    prefix = env.robots[0].robot_model.naming_prefix
    sim_jnames = [f"{prefix}torso_lift_joint"] + [f"{prefix}{side}_{j}" for j in S.ARM_JOINTS]
    urdf_jnames = ["lift_joint"] + [f"arm_{side}_{j}" for j in S.URDF_ARM_JOINTS]
    qpos_idx = [env.sim.model.get_joint_qpos_addr(j) for j in sim_jnames]
    site_id = model.site(f"gripper0_{side}_grip_site").id
    jaw_jnt_id = model.joint(f"gripper0_{side}_jaw_joint").id

    lo = np.array([S.JOINT_LIMITS[n][0] for n in urdf_jnames], dtype=np.float64)
    hi = np.array([S.JOINT_LIMITS[n][1] for n in urdf_jnames], dtype=np.float64)
    lo[0] = max(lo[0], float(lift_bounds[0]))
    hi[0] = min(hi[0], float(lift_bounds[1]))
    lo = lo + 1e-4
    hi = hi - 1e-4

    _, rot = _robot_frame(env)
    fwd = rot[:, 0]
    left_vec = rot[:, 1]
    if desired_dir is None:
        desired_dir = 0.60 * fwd + np.array([0.0, 0.0, -0.80])
    desired_dir = np.asarray(desired_dir, dtype=np.float64)
    desired_dir = desired_dir / max(np.linalg.norm(desired_dir), 1e-8)

    if lift_pref is None:
        lift_pref = float(np.clip(q6_init[0], lo[0], hi[0]))

    def residual(q6):
        for idx, val in zip(qpos_idx, q6):
            scratch.qpos[idx] = val
        mujoco.mj_kinematics(model, scratch)
        pos_err = scratch.site_xpos[site_id] - target_xyz
        z_axis = scratch.site_xmat[site_id].reshape(3, 3)[:, 2]
        ori_err = ori_weight * (z_axis - desired_dir)
        # Keep jaw hinge axis orthogonal to robot left/right axis -> fingers pinch
        # HORIZONTALLY side-to-side parallel to the countertop (zero floor collision!)
        jaw_axis = scratch.xaxis[jaw_jnt_id]
        pinch_err = 0.05 * float(np.dot(jaw_axis, left_vec))
        lift_err = lift_weight * (q6[0] - lift_pref)
        return np.concatenate([pos_err, ori_err, [pinch_err, lift_err]])

    # Build strong multi-start seeds spanning retracted, mid-reach, and deep-reach
    q0 = np.clip(q6_init, lo, hi)
    pan_sign = 1.0 if side == "left" else -1.0
    roll_pref = 1.05 if side == "left" else -1.05
    guesses = [
        q0,
        np.array([lift_pref, 0.0, 1.40, -1.40, 0.65, roll_pref]),
        np.array([lift_pref, 0.0, 2.05, -2.00, 0.80, roll_pref]),
        np.array([lift_pref, 0.35 * pan_sign, 1.85, -1.75, 0.75, roll_pref]),
        np.array([lift_pref, -0.35 * pan_sign, 1.85, -1.75, 0.75, -roll_pref]),
        np.array([0.5 * (lo[0] + hi[0]), 0.0, 2.55, -2.45, 0.55, roll_pref]),
    ]

    best_err = float("inf")
    best_q = q0
    for g in guesses:
        res = least_squares(
            residual,
            np.clip(g, lo, hi),
            bounds=(lo, hi),
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
        )
        pos_err = float(np.linalg.norm(res.fun[:3]))
        if pos_err < best_err:
            best_err = pos_err
            best_q = res.x.copy()
        if pos_err < 0.004:
            break
    return best_err, best_q


def _object_z_bounds(env, obj_name: str) -> tuple[float, float, float]:
    obj = env.objects[obj_name]
    pos = env.sim.data.body_xpos[env.obj_body_id[obj_name]]
    zc = float(pos[2])
    return zc, zc + float(obj.bottom_offset[2]), zc + float(obj.top_offset[2])


def solve_bimanual_shared_lift_ik(
    env,
    target_left: np.ndarray,
    target_right: np.ndarray,
    q6_l_init: np.ndarray,
    q6_r_init: np.ndarray,
    lift_candidates: tuple[float, ...],
    desired_dir: np.ndarray,
    ori_weight: float = 0.05,
    max_nfev: int = 100,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Solve synchronized dual-arm IK sharing one exact `lift_joint` value.

    Returns (max_err_m, best_lift, q5_left, q5_right).
    """
    best_err = float("inf")
    best_lift = float(lift_candidates[0])
    best_ql = q6_l_init[1:6].copy()
    best_qr = q6_r_init[1:6].copy()

    for lf in lift_candidates:
        lf_c = float(np.clip(lf, 0.005, 0.440))
        lb = (max(0.001, lf_c - 0.001), min(0.445, lf_c + 0.001))
        ql_seed = q6_l_init.copy()
        qr_seed = q6_r_init.copy()
        ql_seed[0] = lf_c
        qr_seed[0] = lf_c
        el, ql = solve_sysmic_ik(
            env, "left", target_left, ql_seed, desired_dir=desired_dir,
            lift_bounds=lb, lift_pref=lf_c, ori_weight=ori_weight, max_nfev=max_nfev,
        )
        er, qr = solve_sysmic_ik(
            env, "right", target_right, qr_seed, desired_dir=desired_dir,
            lift_bounds=lb, lift_pref=lf_c, ori_weight=ori_weight, max_nfev=max_nfev,
        )
        worst = max(el, er)
        if worst < best_err:
            best_err = worst
            best_lift = float(0.5 * (ql[0] + qr[0]))
            best_ql = ql[1:6].copy()
            best_qr = qr[1:6].copy()
        if worst < 0.005:
            break
    return best_err, best_lift, best_ql, best_qr


def collect_bimanual_episode(
    env,
    max_ik_err_m: float = 0.018,
) -> tuple[bool, str, str, list[dict]]:
    """Run one synchronized two-hand IK episode for `SysmicBimanualDualToTray`."""
    env.reset()
    settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)

    traj: list[dict] = []
    last_cmd = READY_ACTION_13DOF.copy().astype(np.float64)

    def record_and_step(act13: np.ndarray):
        nonlocal last_cmd
        state = get_state_13dof(env)
        act = np.asarray(act13, dtype=np.float32).reshape(13)
        last_cmd = act.astype(np.float64).copy()
        traj.append(
            {
                "state": state,
                "action": act.copy(),
                "qpos": env.sim.data.qpos.copy(),
                "qvel": env.sim.data.qvel.copy(),
            }
        )
        step_13dof(env, act)

    def build_bi_cmd(lift: float, q5_l: np.ndarray, q5_r: np.ndarray, jaw_l: float, jaw_r: float) -> np.ndarray:
        cmd = READY_ACTION_13DOF.copy()
        cmd[0] = float(lift)
        cmd[1:6] = q5_l.astype(np.float32)
        cmd[6:11] = q5_r.astype(np.float32)
        cmd[11] = float(jaw_l)
        cmd[12] = float(jaw_r)
        return cmd

    def move_smooth(target_cmd: np.ndarray, steps: int):
        start_cmd = get_state_13dof(env).astype(np.float64)
        g_start_l, g_start_r = float(last_cmd[11]), float(last_cmd[12])
        tgt = target_cmd.astype(np.float64)
        for i in range(steps):
            alpha = float(i + 1) / float(steps)
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            cmd = start_cmd + s * (tgt - start_cmd)
            cmd[11] = g_start_l + alpha * (tgt[11] - g_start_l)
            cmd[12] = g_start_r + alpha * (tgt[12] - g_start_r)
            record_and_step(cmd)

    for _ in range(2):
        record_and_step(READY_ACTION_13DOF)

    # Identify which object sits on SYSMIC's +y (left) vs -y (right) side
    la = env.obj_in_tray_frame("obj_a")
    lb = env.obj_in_tray_frame("obj_b")
    if la[1] >= lb[1]:
        left_name, right_name = "obj_a", "obj_b"
    else:
        left_name, right_name = "obj_b", "obj_a"

    l_id = env.obj_body_id[left_name]
    r_id = env.obj_body_id[right_name]
    l_pos = env.sim.data.body_xpos[l_id].copy()
    r_pos = env.sim.data.body_xpos[r_id].copy()

    l_cz, l_bz, l_tz = _object_z_bounds(env, left_name)
    r_cz, r_bz, r_tz = _object_z_bounds(env, right_name)
    l_half = max(l_cz - float(l_bz), 0.015)
    r_half = max(r_cz - float(r_bz), 0.015)
    l_top = max(l_tz, float(l_bz) + 2.0 * l_half)
    r_top = max(r_tz, float(r_bz) + 2.0 * r_half)

    base_pos, base_rot = _robot_frame(env)
    fwd = base_rot[:, 0]
    pick_dir = 0.55 * fwd + np.array([0.0, 0.0, -0.835])
    tray_dir = 0.30 * fwd + np.array([0.0, 0.0, -0.954])

    l_grasp_z = max(float(l_bz) + 0.016, l_cz - 0.002)
    r_grasp_z = max(float(r_bz) + 0.016, r_cz - 0.002)
    l_clear_z = max(l_top + 0.085, l_grasp_z + 0.085)
    r_clear_z = max(r_top + 0.085, r_grasp_z + 0.085)
    clear_z = max(l_clear_z, r_clear_z)

    l_above = np.array([l_pos[0], l_pos[1], clear_z])
    r_above = np.array([r_pos[0], r_pos[1], clear_z])
    l_grasp = np.array([l_pos[0], l_pos[1], l_grasp_z])
    r_grasp = np.array([r_pos[0], r_pos[1], r_grasp_z])

    st0 = get_state_13dof(env)
    q6_l0 = np.concatenate([[st0[0]], st0[1:6]]).astype(np.float64)
    q6_r0 = np.concatenate([[st0[0]], st0[6:11]]).astype(np.float64)

    err_ab, lf_ab, ql_ab, qr_ab = solve_bimanual_shared_lift_ik(
        env, l_above, r_above, q6_l0, q6_r0,
        lift_candidates=(0.35, 0.39, 0.30, 0.43), desired_dir=pick_dir, ori_weight=0.04,
    )
    if err_ab > max_ik_err_m * 1.5:
        return False, f"bi_ik_above_{err_ab*1000:.1f}mm", "both", traj

    q6_l_ab = np.concatenate([[lf_ab], ql_ab])
    q6_r_ab = np.concatenate([[lf_ab], qr_ab])
    err_gr, lf_gr, ql_gr, qr_gr = solve_bimanual_shared_lift_ik(
        env, l_grasp, r_grasp, q6_l_ab, q6_r_ab,
        lift_candidates=(0.30, 0.26, 0.34, 0.22, 0.38), desired_dir=pick_dir, ori_weight=0.06,
    )
    if err_gr > max_ik_err_m:
        return False, f"bi_ik_grasp_{err_gr*1000:.1f}mm", "both", traj

    # Synchronized carry-tray waypoints: left half y=+0.115, right half y=-0.115
    l_ht = base_pos + base_rot @ np.array([0.165, 0.115, max(0.98, clear_z - 0.02)])
    r_ht = base_pos + base_rot @ np.array([0.165, -0.115, max(0.98, clear_z - 0.02)])
    l_at = base_pos + base_rot @ np.array([0.165, 0.115, 0.66 + l_half])
    r_at = base_pos + base_rot @ np.array([0.165, -0.115, 0.66 + r_half])
    l_dr = base_pos + base_rot @ np.array([0.165, 0.115, 0.525 + l_half])
    r_dr = base_pos + base_rot @ np.array([0.165, -0.115, 0.525 + r_half])

    err_ht, lf_ht, ql_ht, qr_ht = solve_bimanual_shared_lift_ik(
        env, l_ht, r_ht, q6_l_ab, q6_r_ab,
        lift_candidates=(0.38, 0.34, 0.42), desired_dir=tray_dir, ori_weight=0.03,
    )
    if err_ht > max_ik_err_m * 2.0:
        return False, f"bi_ik_high_tray_{err_ht*1000:.1f}mm", "both", traj

    q6_l_ht = np.concatenate([[lf_ht], ql_ht])
    q6_r_ht = np.concatenate([[lf_ht], qr_ht])
    err_at, lf_at, ql_at, qr_at = solve_bimanual_shared_lift_ik(
        env, l_at, r_at, q6_l_ht, q6_r_ht,
        lift_candidates=(0.14, 0.18, 0.10, 0.22), desired_dir=tray_dir, ori_weight=0.04,
    )
    if err_at > max_ik_err_m * 2.0:
        return False, f"bi_ik_above_tray_{err_at*1000:.1f}mm", "both", traj

    q6_l_at = np.concatenate([[lf_at], ql_at])
    q6_r_at = np.concatenate([[lf_at], qr_at])
    err_dr, lf_dr, ql_dr, qr_dr = solve_bimanual_shared_lift_ik(
        env, l_dr, r_dr, q6_l_at, q6_r_at,
        lift_candidates=(0.02, 0.06, 0.10, 0.14), desired_dir=tray_dir, ori_weight=0.04,
    )
    if err_dr > max_ik_err_m * 2.0:
        return False, f"bi_ik_drop_tray_{err_dr*1000:.1f}mm", "both", traj

    # 1. Simultaneous hover above both objects
    move_smooth(build_bi_cmd(lf_ab, ql_ab, qr_ab, OPEN_JAW_RAD, OPEN_JAW_RAD), steps=18)
    # 2. Simultaneous descend to grasp
    move_smooth(build_bi_cmd(lf_gr, ql_gr, qr_gr, OPEN_JAW_RAD, OPEN_JAW_RAD), steps=16)
    for _ in range(3):
        record_and_step(build_bi_cmd(lf_gr, ql_gr, qr_gr, OPEN_JAW_RAD, OPEN_JAW_RAD))
    # 3. Simultaneous pinch & verify BOTH grasps
    move_smooth(build_bi_cmd(lf_gr, ql_gr, qr_gr, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=12)
    for _ in range(4):
        record_and_step(build_bi_cmd(lf_gr, ql_gr, qr_gr, CLOSE_JAW_RAD, CLOSE_JAW_RAD))

    l_grasped = env._check_grasp(env.robots[0].gripper["left"], env.objects[left_name])
    r_grasped = env._check_grasp(env.robots[0].gripper["right"], env.objects[right_name])
    if not (l_grasped and r_grasped):
        return False, f"bi_grasp_missed_L={l_grasped}_R={r_grasped}", "both", traj

    # 4. Simultaneous lift straight up & verify BOTH lifted
    move_smooth(build_bi_cmd(lf_ab, ql_ab, qr_ab, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=14)
    l_lift = float(env.sim.data.body_xpos[l_id][2]) - float(l_pos[2])
    r_lift = float(env.sim.data.body_xpos[r_id][2]) - float(r_pos[2])
    if min(l_lift, r_lift) < 0.03:
        return False, f"bi_lift_slipped_L={l_lift*1000:.1f}_R={r_lift*1000:.1f}mm", "both", traj

    # 5. Simultaneous transit high over tray -> lower into tray
    move_smooth(build_bi_cmd(lf_ht, ql_ht, qr_ht, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=18)
    move_smooth(build_bi_cmd(lf_at, ql_at, qr_at, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=18)
    l_hold = env._check_grasp(env.robots[0].gripper["left"], env.objects[left_name])
    r_hold = env._check_grasp(env.robots[0].gripper["right"], env.objects[right_name])
    if not (l_hold and r_hold):
        return False, f"bi_dropped_in_transfer_L={l_hold}_R={r_hold}", "both", traj

    # 6. Lower to tray drop height & simultaneous release
    move_smooth(build_bi_cmd(lf_dr, ql_dr, qr_dr, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=14)
    move_smooth(build_bi_cmd(lf_dr, ql_dr, qr_dr, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=10)
    for _ in range(6):
        record_and_step(build_bi_cmd(lf_dr, ql_dr, qr_dr, RELEASE_JAW_RAD, RELEASE_JAW_RAD))

    # 7. Simultaneous retreat back to READY
    move_smooth(build_bi_cmd(lf_at, ql_at, qr_at, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=12)
    move_smooth(build_bi_cmd(lf_ht, ql_ht, qr_ht, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=14)
    move_smooth(READY_ACTION_13DOF, steps=14)
    for _ in range(4):
        record_and_step(READY_ACTION_13DOF)

    if not env._check_success():
        cnt = env.bimanual_tray_count()
        return False, f"bi_tray_check_failed_count={cnt}of2", "both", traj

    return True, "ok", "both", traj


def collect_bimanual_plate_episode(
    env,
    max_ik_err_m: float = 0.018,
) -> tuple[bool, str, str, list[dict]]:
    """Run one cooperative two-hand IK episode for `SysmicBimanualPlateToTray` (plate/bowl)."""
    env.reset()
    settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)

    traj: list[dict] = []
    last_cmd = READY_ACTION_13DOF.copy().astype(np.float64)

    def record_and_step(act13: np.ndarray):
        nonlocal last_cmd
        state = get_state_13dof(env)
        act = np.asarray(act13, dtype=np.float32).reshape(13)
        last_cmd = act.astype(np.float64).copy()
        traj.append(
            {
                "state": state,
                "action": act.copy(),
                "qpos": env.sim.data.qpos.copy(),
                "qvel": env.sim.data.qvel.copy(),
            }
        )
        step_13dof(env, act)

    def build_bi_cmd(lift: float, q5_l: np.ndarray, q5_r: np.ndarray, jaw_l: float, jaw_r: float) -> np.ndarray:
        cmd = READY_ACTION_13DOF.copy()
        cmd[0] = float(lift)
        cmd[1:6] = q5_l.astype(np.float32)
        cmd[6:11] = q5_r.astype(np.float32)
        cmd[11] = float(jaw_l)
        cmd[12] = float(jaw_r)
        return cmd

    def move_smooth(target_cmd: np.ndarray, steps: int):
        start_cmd = get_state_13dof(env).astype(np.float64)
        g_start_l, g_start_r = float(last_cmd[11]), float(last_cmd[12])
        tgt = target_cmd.astype(np.float64)
        for i in range(steps):
            alpha = float(i + 1) / float(steps)
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            cmd = start_cmd + s * (tgt - start_cmd)
            cmd[11] = g_start_l + alpha * (tgt[11] - g_start_l)
            cmd[12] = g_start_r + alpha * (tgt[12] - g_start_r)
            record_and_step(cmd)

    for _ in range(2):
        record_and_step(READY_ACTION_13DOF)

    obj_id = env.obj_body_id["obj"]
    obj_pos = env.sim.data.body_xpos[obj_id].copy()
    cz, bz, tz = _object_z_bounds(env, "obj")
    thick = max(float(tz - bz), 0.010)
    sz = np.asarray(env.objects["obj"].size, dtype=float)
    # Lateral radius along SYSMIC's left/right axis
    rad = float(np.clip(0.5 * max(sz[0], sz[1]), 0.055, 0.125))
    rim_y = max(rad - min(0.012, 0.14 * rad), 0.048)
    # Slight symmetric inward squeeze during lift & carry stabilizes thin ceramic rims
    squeeze_y = max(rim_y - (0.004 if thick < 0.035 else 0.002), 0.045)

    base_pos, base_rot = _robot_frame(env)
    fwd = base_rot[:, 0]
    left_vec = base_rot[:, 1]
    pick_dir = 0.40 * fwd + np.array([0.0, 0.0, -0.916])
    tray_dir = 0.25 * fwd + np.array([0.0, 0.0, -0.968])

    grasp_z = float(bz) + min(0.028, max(0.009, 0.55 * thick))
    clear_z = max(float(tz) + 0.085, grasp_z + 0.085)

    l_above = np.array([obj_pos[0], obj_pos[1], clear_z]) + rim_y * left_vec
    r_above = np.array([obj_pos[0], obj_pos[1], clear_z]) - rim_y * left_vec
    l_grasp = np.array([obj_pos[0], obj_pos[1], grasp_z]) + rim_y * left_vec
    r_grasp = np.array([obj_pos[0], obj_pos[1], grasp_z]) - rim_y * left_vec
    l_lift = np.array([obj_pos[0], obj_pos[1], clear_z]) + squeeze_y * left_vec
    r_lift = np.array([obj_pos[0], obj_pos[1], clear_z]) - squeeze_y * left_vec

    st0 = get_state_13dof(env)
    q6_l0 = np.concatenate([[st0[0]], st0[1:6]]).astype(np.float64)
    q6_r0 = np.concatenate([[st0[0]], st0[6:11]]).astype(np.float64)

    err_ab, lf_ab, ql_ab, qr_ab = solve_bimanual_shared_lift_ik(
        env, l_above, r_above, q6_l0, q6_r0,
        lift_candidates=(0.35, 0.40, 0.30, 0.43), desired_dir=pick_dir, ori_weight=0.04,
    )
    if err_ab > max_ik_err_m * 1.8:
        return False, f"plate_ik_above_{err_ab*1000:.1f}mm", "both", traj

    q6_l_ab = np.concatenate([[lf_ab], ql_ab])
    q6_r_ab = np.concatenate([[lf_ab], qr_ab])
    err_gr, lf_gr, ql_gr, qr_gr = solve_bimanual_shared_lift_ik(
        env, l_grasp, r_grasp, q6_l_ab, q6_r_ab,
        lift_candidates=(0.28, 0.24, 0.32, 0.36, 0.20), desired_dir=pick_dir, ori_weight=0.05,
    )
    if err_gr > max_ik_err_m * 1.3:
        return False, f"plate_ik_grasp_{err_gr*1000:.1f}mm", "both", traj

    err_li, lf_li, ql_li, qr_li = solve_bimanual_shared_lift_ik(
        env, l_lift, r_lift, q6_l_ab, q6_r_ab,
        lift_candidates=(0.38, 0.42, 0.34), desired_dir=pick_dir, ori_weight=0.04,
    )
    if err_li > max_ik_err_m * 1.8:
        return False, f"plate_ik_lift_{err_li*1000:.1f}mm", "both", traj

    # Carry plate/bowl level over center of onboard carry tray [0.155, 0.0, z]
    # Keep squeeze_y all the way to release so jaws never slide off the rim early!
    l_ht = base_pos + base_rot @ np.array([0.158, squeeze_y, max(0.99, clear_z)])
    r_ht = base_pos + base_rot @ np.array([0.158, -squeeze_y, max(0.99, clear_z)])
    drop_base_z = 0.514 + min(0.028, max(0.009, 0.55 * thick))
    l_at = base_pos + base_rot @ np.array([0.158, squeeze_y, drop_base_z + 0.14])
    r_at = base_pos + base_rot @ np.array([0.158, -squeeze_y, drop_base_z + 0.14])
    l_dr = base_pos + base_rot @ np.array([0.158, squeeze_y, drop_base_z])
    r_dr = base_pos + base_rot @ np.array([0.158, -squeeze_y, drop_base_z])

    q6_l_li = np.concatenate([[lf_li], ql_li])
    q6_r_li = np.concatenate([[lf_li], qr_li])
    err_ht, lf_ht, ql_ht, qr_ht = solve_bimanual_shared_lift_ik(
        env, l_ht, r_ht, q6_l_li, q6_r_li,
        lift_candidates=(0.38, 0.34, 0.42), desired_dir=tray_dir, ori_weight=0.04,
    )
    if err_ht > max_ik_err_m * 2.0:
        return False, f"plate_ik_high_tray_{err_ht*1000:.1f}mm", "both", traj

    q6_l_ht = np.concatenate([[lf_ht], ql_ht])
    q6_r_ht = np.concatenate([[lf_ht], qr_ht])
    err_at, lf_at, ql_at, qr_at = solve_bimanual_shared_lift_ik(
        env, l_at, r_at, q6_l_ht, q6_r_ht,
        lift_candidates=(0.14, 0.18, 0.10, 0.22), desired_dir=tray_dir, ori_weight=0.04,
    )
    if err_at > max_ik_err_m * 2.0:
        return False, f"plate_ik_above_tray_{err_at*1000:.1f}mm", "both", traj

    q6_l_at = np.concatenate([[lf_at], ql_at])
    q6_r_at = np.concatenate([[lf_at], qr_at])
    err_dr, lf_dr, ql_dr, qr_dr = solve_bimanual_shared_lift_ik(
        env, l_dr, r_dr, q6_l_at, q6_r_at,
        lift_candidates=(0.02, 0.06, 0.10, 0.14), desired_dir=tray_dir, ori_weight=0.04,
    )
    if err_dr > max_ik_err_m * 2.0:
        return False, f"plate_ik_drop_tray_{err_dr*1000:.1f}mm", "both", traj

    # 1. Hover over opposite rims (jaws open)
    move_smooth(build_bi_cmd(lf_ab, ql_ab, qr_ab, OPEN_JAW_RAD, OPEN_JAW_RAD), steps=18)
    # 2. Descend onto opposite rims
    move_smooth(build_bi_cmd(lf_gr, ql_gr, qr_gr, OPEN_JAW_RAD, OPEN_JAW_RAD), steps=16)
    for _ in range(3):
        record_and_step(build_bi_cmd(lf_gr, ql_gr, qr_gr, OPEN_JAW_RAD, OPEN_JAW_RAD))
    # 3. Simultaneous pinch on opposite rims & verify BOTH hands grasped
    move_smooth(build_bi_cmd(lf_gr, ql_gr, qr_gr, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=12)
    for _ in range(4):
        record_and_step(build_bi_cmd(lf_gr, ql_gr, qr_gr, CLOSE_JAW_RAD, CLOSE_JAW_RAD))

    l_grasped = env._check_grasp(env.robots[0].gripper["left"], env.objects["obj"])
    r_grasped = env._check_grasp(env.robots[0].gripper["right"], env.objects["obj"])
    if not (l_grasped and r_grasped):
        return False, f"plate_grasp_missed_L={l_grasped}_R={r_grasped}", "both", traj

    # 4. Simultaneous level lift
    move_smooth(build_bi_cmd(lf_li, ql_li, qr_li, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=16)
    lift_m = float(env.sim.data.body_xpos[obj_id][2]) - float(obj_pos[2])
    if lift_m < 0.04:
        return False, f"plate_lift_slipped_{lift_m*1000:.1f}mm", "both", traj

    # 5. Carry level back over tray -> lower onto tray
    move_smooth(build_bi_cmd(lf_ht, ql_ht, qr_ht, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=18)
    move_smooth(build_bi_cmd(lf_at, ql_at, qr_at, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=18)
    l_hold = env._check_grasp(env.robots[0].gripper["left"], env.objects["obj"])
    r_hold = env._check_grasp(env.robots[0].gripper["right"], env.objects["obj"])
    if not (l_hold and r_hold):
        return False, f"plate_dropped_in_transfer_L={l_hold}_R={r_hold}", "both", traj

    move_smooth(build_bi_cmd(lf_dr, ql_dr, qr_dr, CLOSE_JAW_RAD, CLOSE_JAW_RAD), steps=14)
    # 6. Simultaneous release & retreat
    move_smooth(build_bi_cmd(lf_dr, ql_dr, qr_dr, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=10)
    for _ in range(6):
        record_and_step(build_bi_cmd(lf_dr, ql_dr, qr_dr, RELEASE_JAW_RAD, RELEASE_JAW_RAD))

    move_smooth(build_bi_cmd(lf_at, ql_at, qr_at, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=12)
    move_smooth(build_bi_cmd(lf_ht, ql_ht, qr_ht, RELEASE_JAW_RAD, RELEASE_JAW_RAD), steps=14)
    move_smooth(READY_ACTION_13DOF, steps=14)
    for _ in range(4):
        record_and_step(READY_ACTION_13DOF)

    if not env._check_success():
        loc = env.obj_in_tray_frame("obj")
        rot = env.sim.data.body_xmat[obj_id].reshape(3, 3)
        return False, f"plate_tray_failed_local={np.round(loc, 3).tolist()}_upz={rot[2,2]:.2f}", "both", traj

    return True, "ok", "both", traj


def collect_single_episode(
    env,
    task: str,
    max_ik_err_m: float = 0.015,
    arm_side: str | None = None,
) -> tuple[bool, str, str, list[dict]]:
    """Run one scripted IK episode for SYSMIC 2.0.

    Returns (success, reason, chosen_side, trajectory).
    """
    if task == "SysmicBimanualDualToTray":
        return collect_bimanual_episode(env, max_ik_err_m=max(max_ik_err_m, 0.018))
    if task == "SysmicBimanualPlateToTray":
        return collect_bimanual_plate_episode(env, max_ik_err_m=max(max_ik_err_m, 0.018))
    env.reset()
    settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)

    traj: list[dict] = []
    last_cmd = READY_ACTION_13DOF.copy().astype(np.float64)

    def record_and_step(act13: np.ndarray):
        nonlocal last_cmd
        state = get_state_13dof(env)
        act = np.asarray(act13, dtype=np.float32).reshape(13)
        last_cmd = act.astype(np.float64).copy()
        traj.append(
            {
                "state": state,
                "action": act.copy(),
                "qpos": env.sim.data.qpos.copy(),
                "qvel": env.sim.data.qvel.copy(),
            }
        )
        step_13dof(env, act)

    def build_cmd(side: str, q6: np.ndarray, jaw_rad: float, base_cmd: np.ndarray | None = None) -> np.ndarray:
        cmd = READY_ACTION_13DOF.copy() if base_cmd is None else base_cmd.copy()
        cmd[0] = float(q6[0])
        cmd[_arm_slice(side)] = q6[1:6].astype(np.float32)
        cmd[_grip_idx(side)] = float(jaw_rad)
        return cmd

    def move_smooth(target_cmd: np.ndarray, steps: int):
        start_cmd = get_state_13dof(env).astype(np.float64)
        # Preserve commanded gripper targets (NOT pinched physical jaw angles!) so
        # holding a grasp maintains 100% clamping force throughout lift & transfer.
        g_start_l, g_start_r = float(last_cmd[11]), float(last_cmd[12])
        tgt = target_cmd.astype(np.float64)
        for i in range(steps):
            alpha = float(i + 1) / float(steps)
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            cmd = start_cmd + s * (tgt - start_cmd)
            cmd[11] = g_start_l + alpha * (tgt[11] - g_start_l)
            cmd[12] = g_start_r + alpha * (tgt[12] - g_start_r)
            record_and_step(cmd)

    # Record 2 initial neutral ready frames
    for _ in range(2):
        record_and_step(READY_ACTION_13DOF)

    obj_id = env.obj_body_id["obj"]
    obj_pos = env.sim.data.body_xpos[obj_id].copy()
    side = arm_side or choose_arm_for_point(env, obj_pos)
    _, base_rot = _robot_frame(env)
    fwd = base_rot[:, 0]

    obj_cz, obj_bz, obj_tz = _object_z_bounds(env, "obj")
    # True resting counter surface height is obj_bz (NOT counter.size[2], which includes backsplash)
    counter_z = float(obj_bz)
    est_half_h = max(obj_cz - counter_z, 0.015)
    est_top_z = max(obj_tz, counter_z + 2.0 * est_half_h)

    # Slanted forward-down grasp direction matches SYSMIC's counter approach
    pick_dir = 0.55 * fwd + np.array([0.0, 0.0, -0.835])

    # Grasp cleanly at the object's equator while keeping fingers slightly above counter_z
    grasp_z = max(counter_z + 0.016, obj_cz - 0.002)
    grasp_xyz = np.array([obj_pos[0], obj_pos[1], grasp_z])
    clear_z = max(est_top_z + 0.085, grasp_z + 0.085)
    above_obj_xyz = np.array([obj_pos[0], obj_pos[1], clear_z])

    st0 = get_state_13dof(env)
    q6_curr = np.concatenate([[st0[0]], st0[_arm_slice(side)]]).astype(np.float64)

    # Solve pick waypoints up front
    err_above, q6_above_obj = solve_sysmic_ik(
        env, side, above_obj_xyz, q6_curr, desired_dir=pick_dir,
        lift_bounds=(0.15, 0.44), lift_pref=0.28, ori_weight=0.04,
    )
    if err_above > max_ik_err_m * 1.5:
        return False, f"ik_above_obj_{err_above*1000:.1f}mm", side, traj

    err_grasp, q6_grasp = solve_sysmic_ik(
        env, side, grasp_xyz, q6_above_obj, desired_dir=pick_dir,
        lift_bounds=(0.12, 0.42), lift_pref=float(q6_above_obj[0]) - 0.05, ori_weight=0.06,
    )
    if err_grasp > max_ik_err_m:
        return False, f"ik_grasp_{err_grasp*1000:.1f}mm", side, traj

    if task == "SysmicPickPlaceCounter":
        cont_id = env.obj_body_id["container"]
        cont_pos = env.sim.data.body_xpos[cont_id].copy()
        _, cont_bz, cont_tz = _object_z_bounds(env, "container")
        place_clear_z = max(clear_z, cont_tz + 0.08)
        above_tgt_xyz = np.array([cont_pos[0], cont_pos[1], place_clear_z])
        drop_z = min(place_clear_z - 0.025, max(cont_tz + 0.020, cont_bz + 0.025 + est_half_h))
        drop_xyz = np.array([cont_pos[0], cont_pos[1], drop_z])

        err_at, q6_above_tgt = solve_sysmic_ik(
            env, side, above_tgt_xyz, q6_above_obj, desired_dir=pick_dir,
            lift_bounds=(0.15, 0.44), lift_pref=0.30, ori_weight=0.04,
        )
        if err_at > max_ik_err_m * 1.5:
            return False, f"ik_above_cont_{err_at*1000:.1f}mm", side, traj

        err_dr, q6_drop = solve_sysmic_ik(
            env, side, drop_xyz, q6_above_tgt, desired_dir=pick_dir,
            lift_bounds=(0.12, 0.42), lift_pref=float(q6_above_tgt[0]) - 0.04, ori_weight=0.05,
        )
        if err_dr > max_ik_err_m * 1.5:
            return False, f"ik_drop_cont_{err_dr*1000:.1f}mm", side, traj

    elif task == "SysmicCounterToTray":
        base_pos, base_rot = _robot_frame(env)
        # Drop cleanly inside the tray [x in 0.105..0.245, y in -0.23..+0.23]
        lat_y = 0.09 if side == "left" else -0.09
        # Step A: pull straight BACK over the tray while STILL ABOVE the counter (z=0.98)
        tray_high_local = np.array([0.165, lat_y, max(0.98, clear_z - 0.02)])
        # Step B: descend straight DOWN into the tray (behind counter front edge x~0.26!)
        tray_above_local = np.array([0.165, lat_y, 0.66 + est_half_h])
        tray_drop_local = np.array([0.165, lat_y, 0.525 + est_half_h])
        high_tray_xyz = base_pos + base_rot @ tray_high_local
        above_tgt_xyz = base_pos + base_rot @ tray_above_local
        drop_xyz = base_pos + base_rot @ tray_drop_local
        tray_dir = 0.30 * fwd + np.array([0.0, 0.0, -0.954])

        err_ht, q6_high_tray = solve_sysmic_ik(
            env, side, high_tray_xyz, q6_above_obj, desired_dir=tray_dir,
            lift_bounds=(0.24, 0.44), lift_pref=0.38, ori_weight=0.03,
        )
        if err_ht > max_ik_err_m * 2.0:
            return False, f"ik_high_tray_{err_ht*1000:.1f}mm", side, traj

        err_at, q6_above_tgt = solve_sysmic_ik(
            env, side, above_tgt_xyz, q6_high_tray, desired_dir=tray_dir,
            lift_bounds=(0.02, 0.28), lift_pref=0.14, ori_weight=0.04,
        )
        if err_at > max_ik_err_m * 2.0:
            return False, f"ik_above_tray_{err_at*1000:.1f}mm", side, traj

        err_dr, q6_drop = solve_sysmic_ik(
            env, side, drop_xyz, q6_above_tgt, desired_dir=tray_dir,
            lift_bounds=(0.00, 0.16), lift_pref=0.02, ori_weight=0.04,
        )
        if err_dr > max_ik_err_m * 2.0:
            return False, f"ik_drop_tray_{err_dr*1000:.1f}mm", side, traj
    else:
        raise ValueError(f"Unknown SYSMIC task: {task}")

    # 1. Approach above object (open jaw)
    move_smooth(build_cmd(side, q6_above_obj, OPEN_JAW_RAD), steps=18)

    # 2. Descend to grasp height and settle briefly before pinching
    move_smooth(build_cmd(side, q6_grasp, OPEN_JAW_RAD), steps=16)
    for _ in range(3):
        record_and_step(build_cmd(side, q6_grasp, OPEN_JAW_RAD))

    # 3. Close jaw & verify physical grasp
    move_smooth(build_cmd(side, q6_grasp, CLOSE_JAW_RAD), steps=12)
    for _ in range(4):
        record_and_step(build_cmd(side, q6_grasp, CLOSE_JAW_RAD))

    if not env._check_grasp(env.robots[0].gripper[side], env.objects["obj"]):
        return False, "grasp_missed", side, traj

    # 4. Lift straight up
    move_smooth(build_cmd(side, q6_above_obj, CLOSE_JAW_RAD), steps=14)
    lifted_z = float(env.sim.data.body_xpos[obj_id][2])
    if lifted_z - obj_pos[2] < 0.03:
        return False, f"lift_slipped_{(lifted_z - obj_pos[2])*1000:.1f}mm", side, traj

    # 5. Transfer above destination (for tray: pull BACK above counter first, then descend!)
    if task == "SysmicCounterToTray":
        move_smooth(build_cmd(side, q6_high_tray, CLOSE_JAW_RAD), steps=18)
        move_smooth(build_cmd(side, q6_above_tgt, CLOSE_JAW_RAD), steps=18)
    else:
        move_smooth(build_cmd(side, q6_above_tgt, CLOSE_JAW_RAD), steps=18)

    if not env._check_grasp(env.robots[0].gripper[side], env.objects["obj"]):
        return False, "dropped_in_transfer", side, traj

    # 6. Lower to release height
    move_smooth(build_cmd(side, q6_drop, CLOSE_JAW_RAD), steps=14)

    # 7. Open jaw fully to release & let object settle cleanly under gravity
    move_smooth(build_cmd(side, q6_drop, RELEASE_JAW_RAD), steps=10)
    for _ in range(6):
        record_and_step(build_cmd(side, q6_drop, RELEASE_JAW_RAD))

    # 8. Retreat above destination and back to ready pose
    move_smooth(build_cmd(side, q6_above_tgt, RELEASE_JAW_RAD), steps=12)
    if task == "SysmicCounterToTray":
        move_smooth(build_cmd(side, q6_high_tray, RELEASE_JAW_RAD), steps=14)
    move_smooth(READY_ACTION_13DOF, steps=14)
    for _ in range(4):
        record_and_step(READY_ACTION_13DOF)

    if not env._check_success():
        if task == "SysmicCounterToTray":
            loc = env.obj_in_tray_frame("obj")
            return False, f"tray_check_failed_local={np.round(loc, 3).tolist()}", side, traj
        return False, "final_check_failed", side, traj

    return True, "ok", side, traj


def render_trajectory_frames(
    env,
    traj: list[dict],
    camera_map: dict[str, str] = DEFAULT_CAMERA_MAP,
    camera_sizes: dict[str, tuple[int, int]] = DEFAULT_CAMERA_SIZES,
) -> list[dict]:
    """Replay buffered qpos/qvel states and render SYSMIC's onboard RGB cameras."""
    rendered = []
    for step in traj:
        env.sim.data.qpos[:] = step["qpos"]
        env.sim.data.qvel[:] = step["qvel"]
        env.sim.forward()
        cams = render_cameras(env, camera_map=camera_map, camera_sizes=camera_sizes)
        frame = {
            "observation.state": step["state"],
            "action": step["action"],
        }
        for short_name, img in cams.items():
            frame[f"observation.images.{short_name}"] = img
        rendered.append(frame)
    return rendered


def save_preview_mp4(frames: list[dict], out_path: Path, fps: int = 20):
    """Save a 2x2 side-by-side preview MP4 of all 4 SYSMIC cameras."""
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_path), fps=fps)
    order = [
        "observation.images.head",
        "observation.images.tray",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    ]
    tile_w, tile_h = 320, 180
    for f in frames:
        canvas = Image.new("RGB", (tile_w * 2, tile_h * 2))
        for idx, k in enumerate(order):
            if k in f:
                im = Image.fromarray(f[k]).resize((tile_w, tile_h))
                canvas.paste(im, ((idx % 2) * tile_w, (idx // 2) * tile_h))
        writer.append_data(np.asarray(canvas))
    writer.close()


def collect_dataset(
    output_dir: Path,
    tasks: tuple[str, ...] = ("SysmicPickPlaceCounter", "SysmicCounterToTray"),
    num_episodes: int = 60,
    max_attempts: int | None = None,
    layout_ids=None,
    style_ids=None,
    obj_groups=None,
    num_distractors: int = 0,
    seed: int = 1000,
    repo_id: str = "local/sysmic_robocasa_vla",
    use_videos: bool = False,
    save_preview_videos: int = 4,
):
    """Collect verified multi-task SYSMIC 2.0 demos into a native LeRobotDataset."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("HF_HOME", "/tmp/sysmic_huggingface")
    os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/sysmic_huggingface/datasets")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory {output_dir} already exists and is non-empty.")

    fps = 20
    img_dtype = "video" if use_videos else "image"
    features = {
        "observation.state": {"dtype": "float32", "shape": (13,), "names": STATE_JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (13,), "names": STATE_JOINT_NAMES},
    }
    for short_name in DEFAULT_CAMERA_MAP:
        w, h = DEFAULT_CAMERA_SIZES[short_name]
        features[f"observation.images.{short_name}"] = {
            "dtype": img_dtype,
            "shape": (h, w, 3),
            "names": ["height", "width", "channel"],
        }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=output_dir,
        robot_type="sysmic_v2",
        features=features,
        use_videos=use_videos,
    )

    if max_attempts is None:
        max_attempts = max(num_episodes * 4, num_episodes + 30)

    # Split quota evenly across tasks and run ONE env at a time so only one EGL
    # context exists at any moment (avoids WSL2 D3D12 multi-context EGL deadlock).
    base_quota = num_episodes // len(tasks)
    rem = num_episodes % len(tasks)
    task_quotas = {t: base_quota + (1 if i < rem else 0) for i, t in enumerate(tasks)}
    per_task_max_attempts = max(1, max_attempts // len(tasks))

    preview_dir = output_dir.parent / f"{output_dir.name}_previews"
    saved = 0
    attempts = 0
    reasons: dict[str, int] = {}
    task_counts: dict[str, int] = {t: 0 for t in tasks}
    arm_counts: dict[str, int] = {"left": 0, "right": 0}
    t0 = perf_counter()

    for idx, task in enumerate(tasks):
        quota = task_quotas[task]
        if quota <= 0:
            continue
        env = make_sysmic_env(
            task=task,
            layout_ids=layout_ids if layout_ids is not None else DEFAULT_TRAIN_LAYOUTS,
            style_ids=style_ids if style_ids is not None else DEFAULT_TRAIN_STYLES,
            obj_groups=obj_groups if obj_groups is not None else DEFAULT_GRASPABLE_GROUPS,
            num_distractors=num_distractors,
            control_freq=fps,
            seed=seed + idx * 5000,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=False,  # render only verified successes!
        )
        t_attempts = 0
        try:
            while task_counts[task] < quota and t_attempts < per_task_max_attempts:
                t_attempts += 1
                attempts += 1
                ep_t0 = perf_counter()

                ok, reason, side, traj = collect_single_episode(env, task=task)
                if not ok:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    print(
                        f"[attempt {attempts:4d} | saved {saved:3d}/{num_episodes}] "
                        f"SKIP {task} ({side}): {reason}",
                        flush=True,
                    )
                    continue

                frames = render_trajectory_frames(env, traj)
                lang = env.get_ep_meta()["lang"]
                for fr in frames:
                    dataset.add_frame(fr, task=lang)
                dataset.save_episode()

                saved += 1
                task_counts[task] += 1
                arm_counts[side] += 1

                if saved <= save_preview_videos:
                    save_preview_mp4(frames, preview_dir / f"ep_{saved-1:03d}_{task}_{side}.mp4", fps=fps)

                print(
                    f"[attempt {attempts:4d} | saved {saved:3d}/{num_episodes}] "
                    f"OK {task} ({side}) frames={len(frames)} ({perf_counter() - ep_t0:.1f}s) | {lang}",
                    flush=True,
                )
        finally:
            env.close()

    summary = {
        "saved_episodes": saved,
        "attempts": attempts,
        "yield_pct": round(100.0 * saved / max(attempts, 1), 1),
        "task_counts": task_counts,
        "arm_counts": arm_counts,
        "skip_reasons": reasons,
        "elapsed_s": round(perf_counter() - t0, 1),
        "dataset_root": str(output_dir),
    }
    summary_path = output_dir.parent / f"{output_dir.name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nCollection complete: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Collect SYSMIC 2.0 RoboCasa IK demos -> LeRobotDataset")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["SysmicPickPlaceCounter", "SysmicCounterToTray"],
        choices=["SysmicPickPlaceCounter", "SysmicCounterToTray"],
    )
    ap.add_argument("--num-episodes", type=int, default=60)
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--layouts", type=int, nargs="+", default=None)
    ap.add_argument("--styles", type=int, nargs="+", default=None)
    ap.add_argument("--obj-groups", nargs="+", default=None)
    ap.add_argument("--num-distractors", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--repo-id", default="local/sysmic_robocasa_vla")
    ap.add_argument("--use-videos", action="store_true")
    ap.add_argument("--save-previews", type=int, default=4)
    args = ap.parse_args()

    collect_dataset(
        output_dir=args.output_dir,
        tasks=tuple(args.tasks),
        num_episodes=args.num_episodes,
        max_attempts=args.max_attempts,
        layout_ids=args.layouts,
        style_ids=args.styles,
        obj_groups=args.obj_groups,
        num_distractors=args.num_distractors,
        seed=args.seed,
        repo_id=args.repo_id,
        use_videos=args.use_videos,
        save_preview_videos=args.save_previews,
    )


if __name__ == "__main__":
    main()
