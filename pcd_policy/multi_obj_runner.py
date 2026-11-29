"""Multi-Object PCD Task Sequencer & Real `sysmic-vla` `.pcd` Bridge for SYSMIC 2.0.

Demonstrates the complete decoupled 3D PCD -> Learned Policy stack (ZERO IK at test time):
  1. `--mode sim`: Spawns a cluttered multi-object RoboCasa counter (`obj` + `distr_0`, ...),
     reads ONLY single-view `head_camera` segmented PCDs, automatically aligns SYSMIC's mobile
     base if an object is laterally offset or out of arm reach, and executes `SysmicPCDPolicy`
     sequentially to clear multiple objects onto SYSMIC's onboard carry tray.
  2. `--mode real-pcd`: Loads a folder of real `ayushle/sysmic-vla` `.pcd` files
     (e.g. `/mnt/c/Users/Raj Rajeshwar/Desktop/PCD`), cleans monocular outliers, transforms
     optical -> `base_link`, checks graspability & reachability, computes exact mobile-base
     docking offsets `(dx, dy)`, and verifies full 30-step policy action chunks for each task.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np
from PIL import Image

from .env import (
    DEFAULT_CAMERA_MAP,
    DEFAULT_GRASPABLE_GROUPS,
    DEFAULT_READY_LIFT,
    DEFAULT_TRAIN_LAYOUTS,
    DEFAULT_TRAIN_STYLES,
    READY_ACTION_13DOF,
    S,
    get_state_13dof,
    make_sysmic_env,
    settle_sysmic_ready,
    step_13dof,
)
from .pcd_policy import SysmicPCDPolicy, load_pcd_checkpoint
from .pcd_utils import (
    augment_pcd_noise,
    build_role_tagged_pcd,
    check_reachability_base,
    clean_pcd,
    extract_sim_multi_object_pcds,
    head_optical_to_base_matrix_fk,
    load_pcd,
    sample_sysmic_tray_pcd,
    transform_pcd,
)


def _step_with_planar_base(env, action_13dof: np.ndarray, base_xy_yaw: tuple[float, float, float]):
    """Step SYSMIC with 13-DOF upper-body targets + planar (fwd, left, yaw) base velocity."""
    robot = env.robots[0]
    arr = np.asarray(action_13dof, dtype=np.float64).reshape(13)
    parts = {
        "torso": np.array([arr[0]], dtype=np.float64),
        "left": arr[1:6],
        "right": arr[6:11],
        "left_gripper": np.array([S.gripper_action(arr[11])], dtype=np.float64),
        "right_gripper": np.array([S.gripper_action(arr[12])], dtype=np.float64),
        "base": np.asarray(base_xy_yaw, dtype=np.float64),
    }
    act = robot.create_action_vector(parts)
    return env.step(act)


def _render_quad_frame(env, renderer: mujoco.Renderer, tile_w: int = 320, tile_h: int = 180) -> np.ndarray:
    cam_order = ["head", "tray", "left_wrist", "right_wrist"]
    canvas = Image.new("RGB", (tile_w * 2, tile_h * 2))
    for idx, cname in enumerate(cam_order):
        cid = mujoco.mj_name2id(
            env.sim.model._model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            DEFAULT_CAMERA_MAP[cname],
        )
        renderer.update_scene(env.sim.data._data, camera=cid)
        img = renderer.render()
        canvas.paste(Image.fromarray(img), ((idx % 2) * tile_w, (idx // 2) * tile_h))
    return np.asarray(canvas)


def _return_to_ready(
    env,
    renderer: mujoco.Renderer | None = None,
    frames: list[np.ndarray] | None = None,
    steps: int = 30,
):
    """Smoothly interpolate arms & lift back to READY_ACTION_13DOF with open jaws."""
    start = get_state_13dof(env)
    target = READY_ACTION_13DOF.copy()
    target[0] = DEFAULT_READY_LIFT
    for k in range(1, steps + 1):
        alpha = k / float(steps)
        cmd = (1.0 - alpha) * start + alpha * target
        cmd[11] = READY_ACTION_13DOF[11]
        cmd[12] = READY_ACTION_13DOF[12]
        if renderer is not None and frames is not None and (k % 2 == 0):
            frames.append(_render_quad_frame(env, renderer))
        step_13dof(env, cmd)


def _dock_base_to_object_pcd(
    env,
    target_name: str,
    renderer: mujoco.Renderer,
    frames: list[np.ndarray] | None = None,
    max_dock_steps: int = 40,
) -> tuple[bool, dict]:
    """Use ONLY head_camera PCD centroid feedback to laterally align SYSMIC with `target_name`."""
    for step in range(max_dock_steps):
        clouds = extract_sim_multi_object_pcds(
            env,
            obj_names=[target_name],
            in_base_frame=True,
            clean=True,
            renderer=renderer,
        )
        pts = clouds.get(target_name, np.zeros((0, 3), dtype=np.float32))
        if len(pts) < 12:
            return False, {"error": "object_not_visible_in_head_camera"}

        c = np.median(pts, axis=0)
        # Desired lateral position: +-0.06 m in front of closer shoulder so arm picks cleanly
        desired_y = 0.06 if c[1] >= 0.0 else -0.06
        err_y = float(c[1] - desired_y)
        # Desired forward distance: 0.34 m (only creep slightly if too far >0.40 m or too close <0.27 m)
        err_x = 0.0
        if c[0] > 0.40:
            err_x = float(c[0] - 0.35)
        elif c[0] < 0.27:
            err_x = float(c[0] - 0.31)

        if abs(err_y) <= 0.035 and abs(err_x) <= 0.025:
            return True, {"dock_steps": step, "final_centroid_base": np.round(c, 4).tolist()}

        vx = float(np.clip(2.2 * err_x, -0.35, 0.35))
        vy = float(np.clip(2.8 * err_y, -0.50, 0.50))
        if frames is not None and (step % 2 == 0):
            frames.append(_render_quad_frame(env, renderer))
        _step_with_planar_base(env, READY_ACTION_13DOF, (vx, vy, 0.0))

    clouds = extract_sim_multi_object_pcds(
        env, obj_names=[target_name], in_base_frame=True, clean=True, renderer=renderer
    )
    pts = clouds.get(target_name, np.zeros((0, 3), dtype=np.float32))
    c = np.median(pts, axis=0) if len(pts) > 0 else np.zeros(3)
    return len(pts) >= 12, {"dock_steps": max_dock_steps, "final_centroid_base": np.round(c, 4).tolist()}


def _is_obj_on_tray(env, obj_name: str) -> bool:
    """Check whether `obj_name` is resting inside SYSMIC's onboard carry tray."""
    local = env.obj_in_tray_frame(obj_name)
    in_xy = (0.085 <= local[0] <= 0.260) and (-0.240 <= local[1] <= 0.240)
    in_z = 0.480 <= local[2] <= 0.640
    if not (in_xy and in_z):
        return False
    robot = env.robots[0]
    obj = env.objects[obj_name]
    obj_pos = env.sim.data.body_xpos[env.obj_body_id[obj_name]]
    for side in ("left", "right"):
        if env._check_grasp(robot.gripper[side], obj):
            return False
        sid = env.sim.model.site_name2id(f"gripper0_{side}_grip_site")
        if float(np.linalg.norm(env.sim.data.site_xpos[sid] - obj_pos)) < 0.075:
            return False
    return True


def run_multi_object_sim(
    checkpoint: Path,
    output_dir: Path,
    episodes: int = 5,
    num_objects: int = 2,
    max_steps_per_obj: int = 220,
    inject_vla_noise: bool = True,
    temporal_ensemble_coeff: float | None = 0.25,
    seed: int = 9500,
    save_videos: int = 3,
    device: str = "cuda",
) -> dict:
    """Run closed-loop sequential multi-object counter-to-tray clearing using ONLY PCDs + Policy."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = output_dir / "videos"
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    policy: SysmicPCDPolicy = load_pcd_checkpoint(checkpoint, device=device)
    env = make_sysmic_env(
        task="SysmicCounterToTray",
        layout_ids=DEFAULT_TRAIN_LAYOUTS,
        style_ids=DEFAULT_TRAIN_STYLES,
        obj_groups=DEFAULT_GRASPABLE_GROUPS,
        num_distractors=max(1, num_objects - 1),
        control_freq=20,
        seed=seed,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )

    rng = np.random.default_rng(seed)
    ep_reports = []
    t0 = perf_counter()

    try:
        for ep in range(episodes):
            env.reset()
            settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)
            all_obj_names = ["obj"] + [f"distr_{i}" for i in range(max(1, num_objects - 1))]
            target_queue = [n for n in all_obj_names if n in env.objects][:num_objects]

            env.sim.model._model.vis.quality.offsamples = 0
            renderer = mujoco.Renderer(env.sim.model._model, height=180, width=320)
            frames: list[np.ndarray] | None = [] if ep < save_videos else None
            per_obj_results = []

            try:
                for q_idx, obj_name in enumerate(target_queue):
                    if q_idx > 0:
                        _return_to_ready(env, renderer=renderer, frames=frames, steps=30)

                    dock_ok, dock_info = _dock_base_to_object_pcd(
                        env,
                        target_name=obj_name,
                        renderer=renderer,
                        frames=frames,
                    )

                    clouds = extract_sim_multi_object_pcds(
                        env,
                        obj_names=list(env.objects.keys()),
                        in_base_frame=True,
                        clean=True,
                        renderer=renderer,
                    )
                    pick_pts = clouds.get(obj_name, np.zeros((0, 3), dtype=np.float32))
                    if not dock_ok or len(pick_pts) < 12:
                        per_obj_results.append(
                            {
                                "object": obj_name,
                                "dock_info": dock_info,
                                "pcd_ok": False,
                                "grasped": False,
                                "on_tray": False,
                            }
                        )
                        continue

                    place_pts = sample_sysmic_tray_pcd(rng=rng)
                    obs_list = [v for k, v in clouds.items() if k != obj_name and len(v) > 0]
                    scene_pcd = build_role_tagged_pcd(pick_pts, place_pts, obs_list, rng=rng)
                    if inject_vla_noise:
                        scene_pcd = augment_pcd_noise(scene_pcd, rng=rng)

                    policy.reset_queue()
                    grasped = False
                    on_tray = False
                    steps_used = 0
                    for step in range(max_steps_per_obj):
                        state = get_state_13dof(env)
                        action = policy.select_action(
                            scene_pcd,
                            state,
                            temporal_ensemble_coeff=temporal_ensemble_coeff,
                        )
                        if frames is not None:
                            frames.append(_render_quad_frame(env, renderer))
                        base_cmd = policy.compute_base_clearance(scene_pcd, action)
                        step_13dof(env, action, base=base_cmd)
                        steps_used = step + 1

                        for side in ("left", "right"):
                            if env._check_grasp(env.robots[0].gripper[side], env.objects[obj_name]):
                                grasped = True
                        if _is_obj_on_tray(env, obj_name):
                            on_tray = True
                            break

                    per_obj_results.append(
                        {
                            "object": obj_name,
                            "dock_info": dock_info,
                            "pcd_ok": True,
                            "grasped": grasped,
                            "on_tray": on_tray,
                            "steps": steps_used,
                        }
                    )
            finally:
                renderer.close()

            cleared = sum(1 for r in per_obj_results if r["on_tray"])
            if frames:
                out_mp4 = video_dir / f"multi_ep_{ep:02d}_cleared_{cleared}of{len(target_queue)}.mp4"
                imageio.mimsave(str(out_mp4), frames, fps=10)

            rec = {
                "episode": ep,
                "layout_id": int(env.layout_id),
                "style_id": int(env.style_id),
                "num_targets": len(target_queue),
                "cleared_count": cleared,
                "all_cleared": cleared == len(target_queue),
                "objects": per_obj_results,
            }
            ep_reports.append(rec)
            print(
                f"[multi-obj ep {ep+1:2d}/{episodes}] cleared {cleared}/{len(target_queue)} | "
                f"per-obj={[ (r['object'], r['on_tray']) for r in per_obj_results ]}",
                flush=True,
            )
    finally:
        env.close()

    total_targets = sum(r["num_targets"] for r in ep_reports)
    total_cleared = sum(r["cleared_count"] for r in ep_reports)
    full_clear_eps = sum(1 for r in ep_reports if r["all_cleared"])
    summary = {
        "mode": "sim",
        "checkpoint": str(checkpoint),
        "episodes": episodes,
        "num_objects_per_ep": num_objects,
        "inject_vla_noise": inject_vla_noise,
        "total_targets": total_targets,
        "total_cleared": total_cleared,
        "object_clear_rate": round(100.0 * total_cleared / max(total_targets, 1), 1),
        "full_episode_clear_rate": round(100.0 * full_clear_eps / max(episodes, 1), 1),
        "elapsed_s": round(perf_counter() - t0, 1),
        "episodes_detail": ep_reports,
    }
    report_path = output_dir / "multi_obj_sim_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(
        f"\nMulti-Object Sim Summary: cleared {total_cleared}/{total_targets} objects "
        f"({summary['object_clear_rate']}%), full episodes cleared: {full_clear_eps}/{episodes} "
        f"-> {report_path}",
        flush=True,
    )
    return summary


def run_real_pcd_plan(
    checkpoint: Path,
    pcd_folder: Path,
    output_dir: Path,
    lift_joint: float = 0.45,
    head_pitch_deg: float = 45.0,
    tasks: list[str] | None = None,
    device: str = "cuda",
) -> dict:
    """Audit all real `sysmic-vla` `.pcd` files, plan base docking, and verify policy chunks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    T = head_optical_to_base_matrix_fk(lift_joint=lift_joint, head_pitch_deg=head_pitch_deg)
    clouds_base: dict[str, np.ndarray] = {}
    objects_audit = {}
    for p in sorted(glob.glob(str(Path(pcd_folder) / "*.pcd"))):
        name = Path(p).stem
        xyz_raw, _ = load_pcd(p)
        xyz_clean = clean_pcd(xyz_raw)
        xyz_base = transform_pcd(xyz_clean, T)
        clouds_base[name] = xyz_base
        bbox_size = (xyz_base.max(axis=0) - xyz_base.min(axis=0)).astype(float)
        reach = check_reachability_base(xyz_base)
        # SO-101 jaw width max ~9.5 cm; items >13 cm wide are receptacles (plates/bowls)
        min_horiz_dim = float(min(bbox_size[0], bbox_size[1]))
        graspable = bool(min_horiz_dim <= 0.125 and bbox_size[2] >= 0.012)
        objects_audit[name] = {
            "raw_points": int(len(xyz_raw)),
            "clean_points": int(len(xyz_clean)),
            "bbox_size_m": np.round(bbox_size, 4).tolist(),
            "graspable_by_so101": graspable,
            "role_suggestion": "graspable_item" if graspable else "receptacle_or_flat_cutlery",
            **reach,
        }

    policy = load_pcd_checkpoint(checkpoint, device=device)

    # Default multi-step task queue if not explicitly specified
    if not tasks:
        tasks = []
        if "mug" in clouds_base:
            tasks.append("mug->tray")
            if "plate" in clouds_base:
                tasks.append("mug->plate")
            elif "bowl" in clouds_base:
                tasks.append("mug->bowl")
        else:
            first_obj = sorted(clouds_base)[0]
            tasks.append(f"{first_obj}->tray")

    plan_results = []
    for spec in tasks:
        pick_name, place_name = [s.strip() for s in spec.split("->")]
        if pick_name not in clouds_base:
            raise KeyError(f"Pick object '{pick_name}' missing from {sorted(clouds_base)}")

        pick_raw = clouds_base[pick_name]
        reach_before = check_reachability_base(pick_raw)
        # Wide receptacles (plate/bowl > 13 cm wide) use cooperative two-hand rim grasp centered at y=0
        bbox_sz = pick_raw.max(axis=0) - pick_raw.min(axis=0)
        is_two_hand = bool(min(bbox_sz[0], bbox_sz[1]) > 0.125)
        if is_two_hand:
            c_med = np.median(pick_raw, axis=0)
            dx = float(c_med[0] - 0.34) if c_med[0] > 0.40 else 0.0
            dy = float(c_med[1])  # center wide plate/bowl directly at y=0 between both shoulders!
        else:
            dx, dy = reach_before["recommended_base_shift_xy"]
        # Simulate mobile-base docking shift (objects move by (-dx, -dy) in base_link frame)
        dock_shift = np.array([-dx, -dy, 0.0], dtype=np.float32)

        pick_docked = pick_raw + dock_shift
        if place_name == "tray":
            place_docked = sample_sysmic_tray_pcd()
            obs_docked = [v + dock_shift for k, v in clouds_base.items() if k != pick_name]
        else:
            if place_name not in clouds_base:
                raise KeyError(f"Place object '{place_name}' missing from {sorted(clouds_base)}")
            place_docked = clouds_base[place_name] + dock_shift
            obs_docked = [
                v + dock_shift for k, v in clouds_base.items() if k not in (pick_name, place_name)
            ]

        reach_after = check_reachability_base(pick_docked)
        if is_two_hand:
            y_med = float(np.median(pick_docked[:, 1]))
            pick1_pts = pick_docked[pick_docked[:, 1] >= y_med]
            pick2_pts = pick_docked[pick_docked[:, 1] < y_med]
            scene_pcd = build_role_tagged_pcd(pick1_pts, place_docked, obs_docked, pick2_pts=pick2_pts)
        else:
            scene_pcd = build_role_tagged_pcd(pick_docked, place_docked, obs_docked)
        policy.reset_queue()
        hist = np.tile(READY_ACTION_13DOF[None, :], (policy.history_len, 1))
        chunk = policy.predict_chunk(scene_pcd, hist)  # (chunk_size, 13)

        # Measure which arm(s) the learned policy activates (max L1 deviation from ARM_READY)
        left_delta = float(np.max(np.abs(chunk[:, 1:6] - READY_ACTION_13DOF[1:6])))
        right_delta = float(np.max(np.abs(chunk[:, 6:11] - READY_ACTION_13DOF[6:11])))
        if left_delta > 0.35 and right_delta > 0.35:
            active_arm = "both"
        else:
            active_arm = "left" if left_delta >= right_delta else "right"

        plan_results.append(
            {
                "task": spec,
                "reachability_before_dock": reach_before,
                "applied_base_dock_xy_m": [dx, dy],
                "reachability_after_dock": reach_after,
                "policy_selected_arm": active_arm,
                "left_arm_max_delta_rad": round(left_delta, 4),
                "right_arm_max_delta_rad": round(right_delta, 4),
                "chunk_lift_range_m": [round(float(chunk[:, 0].min()), 4), round(float(chunk[:, 0].max()), 4)],
                "first_action_13dof": np.round(chunk[0], 4).tolist(),
                "step15_action_13dof": np.round(chunk[min(14, len(chunk) - 1)], 4).tolist(),
            }
        )

    report = {
        "mode": "real-pcd",
        "pcd_folder": str(pcd_folder),
        "checkpoint": str(checkpoint),
        "fk_params": {"lift_joint": lift_joint, "head_pitch_deg": head_pitch_deg},
        "objects_audit": objects_audit,
        "planned_tasks": plan_results,
    }
    report_path = output_dir / "real_pcd_plan_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description="SYSMIC 2.0 Multi-Object PCD Task Sequencer")
    ap.add_argument("--mode", choices=["sim", "real-pcd"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--num-objects", type=int, default=2)
    ap.add_argument("--max-steps-per-obj", type=int, default=220)
    ap.add_argument("--no-vla-noise", action="store_true")
    ap.add_argument("--temporal-ensemble", type=float, default=0.25)
    ap.add_argument("--no-temporal-ensemble", action="store_true")
    ap.add_argument("--seed", type=int, default=9500)
    ap.add_argument("--save-videos", type=int, default=3)
    ap.add_argument("--pcd-folder", type=Path, default=None)
    ap.add_argument("--tasks", nargs="+", default=None, help="Real-PCD tasks like mug->tray mug->plate")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.mode == "sim":
        run_multi_object_sim(
            checkpoint=args.checkpoint,
            output_dir=args.output_dir,
            episodes=args.episodes,
            num_objects=args.num_objects,
            max_steps_per_obj=args.max_steps_per_obj,
            inject_vla_noise=not args.no_vla_noise,
            temporal_ensemble_coeff=None if args.no_temporal_ensemble else args.temporal_ensemble,
            seed=args.seed,
            save_videos=args.save_videos,
            device=args.device,
        )
    else:
        if args.pcd_folder is None:
            raise ValueError("--pcd-folder is required for --mode real-pcd")
        run_real_pcd_plan(
            checkpoint=args.checkpoint,
            pcd_folder=args.pcd_folder,
            output_dir=args.output_dir,
            tasks=args.tasks,
            device=args.device,
        )


if __name__ == "__main__":
    main()
