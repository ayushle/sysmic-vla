"""Closed-loop evaluation for SYSMIC 2.0 Multi-Object 3D PCD Policy (NO IK at test time).

Evaluates a trained `SysmicPCDPolicy` purely from:
  - Single-view `head_camera` multi-object PCD (with optional synthetic `sysmic-vla` depth noise)
  - Live 13-DOF joint state

Also supports running inference directly on a folder of real `ayushle/sysmic-vla` `.pcd` files!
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
    get_state_13dof,
    make_sysmic_env,
    settle_sysmic_ready,
    step_13dof,
)
from .pcd_collector import capture_episode_role_pcd
from .pcd_policy import load_pcd_checkpoint
from .pcd_utils import (
    augment_pcd_noise,
    build_role_tagged_pcd,
    check_reachability_base,
    clean_pcd,
    head_optical_to_base_matrix_fk,
    load_pcd,
    sample_sysmic_tray_pcd,
    transform_pcd,
)


def evaluate_pcd_policy(
    checkpoint: Path,
    output_dir: Path,
    task: str = "SysmicCounterToTray",
    episodes: int = 20,
    max_steps: int = 240,
    layout_ids=None,
    style_ids=None,
    obj_groups=None,
    num_distractors: int = 1,
    inject_vla_noise: bool = True,
    temporal_ensemble_coeff: float | None = 0.01,
    seed: int = 9000,
    save_videos: int = 4,
    device: str = "cuda",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = output_dir / "videos"
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    policy = load_pcd_checkpoint(checkpoint, device=device)
    env = make_sysmic_env(
        task=task,
        layout_ids=layout_ids if layout_ids is not None else DEFAULT_TRAIN_LAYOUTS,
        style_ids=style_ids if style_ids is not None else DEFAULT_TRAIN_STYLES,
        obj_groups=obj_groups if obj_groups is not None else DEFAULT_GRASPABLE_GROUPS,
        num_distractors=num_distractors,
        control_freq=20,
        seed=seed,
        has_renderer=False,
        has_offscreen_renderer=False,  # use single mujoco.Renderer to avoid dual-EGL conflicts
        use_camera_obs=False,
    )

    rng = np.random.default_rng(seed)
    results = []
    t0 = perf_counter()
    tile_w, tile_h = 320, 180
    cam_order = ["head", "tray", "left_wrist", "right_wrist"]

    try:
        for ep in range(episodes):
            env.reset()
            settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)
            policy.reset_queue()
            lang = env.get_ep_meta()["lang"]
            obj_id = env.obj_body_id["obj"]
            init_obj_z = float(env.sim.data.body_xpos[obj_id][2])

            env.sim.model._model.vis.quality.offsamples = 0
            renderer = mujoco.Renderer(env.sim.model._model, height=tile_h, width=tile_w)
            try:
                pcd_ok, scene_pcd = capture_episode_role_pcd(
                    env,
                    task=task,
                    init_qpos=env.sim.data.qpos.copy(),
                    init_qvel=env.sim.data.qvel.copy(),
                    rng=rng,
                    renderer=renderer,
                )
                if pcd_ok and inject_vla_noise:
                    scene_pcd = augment_pcd_noise(scene_pcd, rng=rng)

                grasped_ever = False
                max_lift_m = 0.0
                succeeded = False
                success_step = -1
                frames = []

                if pcd_ok:
                    for step in range(max_steps):
                        state = get_state_13dof(env)
                        action = policy.select_action(
                            scene_pcd,
                            state,
                            temporal_ensemble_coeff=temporal_ensemble_coeff,
                        )

                        if ep < save_videos and (step % 2 == 0):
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
                            frames.append(np.asarray(canvas))

                        step_13dof(env, action)

                        for side in ("left", "right"):
                            if env._check_grasp(env.robots[0].gripper[side], env.objects["obj"]):
                                grasped_ever = True
                        curr_z = float(env.sim.data.body_xpos[obj_id][2])
                        max_lift_m = max(max_lift_m, curr_z - init_obj_z)

                        if env._check_success():
                            succeeded = True
                            success_step = step + 1
                            break
            finally:
                renderer.close()

            if ep < save_videos and frames:
                tag = "PASS" if succeeded else "FAIL"
                imageio.mimsave(str(video_dir / f"ep_{ep:03d}_{task}_{tag}.mp4"), frames, fps=10)

            rec = {
                "episode": ep,
                "task": task,
                "pcd_ok": pcd_ok,
                "layout_id": int(env.layout_id),
                "style_id": int(env.style_id),
                "lang": lang,
                "grasped": grasped_ever,
                "max_lift_mm": round(max_lift_m * 1000.0, 1),
                "success": succeeded,
                "success_step": success_step,
            }
            results.append(rec)
            print(
                f"[pcd-eval {ep+1:2d}/{episodes}] {'PASS' if succeeded else 'FAIL'} | "
                f"pcd={pcd_ok} grasp={grasped_ever} lift={rec['max_lift_mm']:5.1f}mm | {lang}",
                flush=True,
            )
    finally:
        env.close()

    n_ok = sum(r["success"] for r in results)
    n_grasp = sum(r["grasped"] for r in results)
    summary = {
        "checkpoint": str(checkpoint),
        "task": task,
        "inject_vla_noise": inject_vla_noise,
        "episodes": episodes,
        "success_count": n_ok,
        "success_rate": round(100.0 * n_ok / max(episodes, 1), 1),
        "grasp_rate": round(100.0 * n_grasp / max(episodes, 1), 1),
        "elapsed_s": round(perf_counter() - t0, 1),
        "results": results,
    }
    report_path = output_dir / f"pcd_eval_{task}_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(
        f"\nSYSMIC PCD Eval ({task}): {n_ok}/{episodes} ({summary['success_rate']}%) | "
        f"grasp={summary['grasp_rate']}% | report={report_path}",
        flush=True,
    )
    return summary


def inspect_real_pcd_folder(
    checkpoint: Path,
    pcd_folder: Path,
    pick_name: str = "mug",
    place_name: str = "tray",
    lift_joint: float = 0.45,
    head_pitch_deg: float = 45.0,
    device: str = "cuda",
) -> dict:
    """Load real `sysmic-vla` `.pcd` files, check reachability, and run 1 forward chunk prediction."""
    T = head_optical_to_base_matrix_fk(lift_joint=lift_joint, head_pitch_deg=head_pitch_deg)
    clouds = {}
    for p in sorted(glob.glob(str(Path(pcd_folder) / "*.pcd"))):
        name = Path(p).stem
        xyz, _ = load_pcd(p)
        clouds[name] = transform_pcd(clean_pcd(xyz), T)

    if pick_name not in clouds:
        raise KeyError(f"'{pick_name}.pcd' not found in {pcd_folder}. Available: {sorted(clouds)}")

    pick_pts = clouds[pick_name]
    reach = check_reachability_base(pick_pts)
    if place_name == "tray":
        place_pts = sample_sysmic_tray_pcd()
        obs_list = [v for k, v in clouds.items() if k != pick_name]
    else:
        place_pts = clouds[place_name]
        obs_list = [v for k, v in clouds.items() if k not in (pick_name, place_name)]

    scene_pcd = build_role_tagged_pcd(pick_pts, place_pts, obs_list)
    policy = load_pcd_checkpoint(checkpoint, device=device)
    policy.reset_queue()
    act = policy.select_action(scene_pcd, READY_ACTION_13DOF)
    out = {
        "pick": pick_name,
        "place": place_name,
        "reachability": reach,
        "predicted_first_action_13dof": np.round(act, 4).tolist(),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate SYSMIC 2.0 3D PCD policy closed-loop")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/sysmic_pcd_eval"))
    ap.add_argument(
        "--task",
        default="SysmicCounterToTray",
        choices=["SysmicCounterToTray", "SysmicPickPlaceCounter"],
    )
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--layouts", type=int, nargs="+", default=None)
    ap.add_argument("--styles", type=int, nargs="+", default=None)
    ap.add_argument("--obj-groups", nargs="+", default=None)
    ap.add_argument("--num-distractors", type=int, default=1)
    ap.add_argument("--no-vla-noise", action="store_true")
    ap.add_argument("--temporal-ensemble", type=float, default=0.01)
    ap.add_argument("--no-temporal-ensemble", action="store_true")
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--save-videos", type=int, default=4)
    ap.add_argument("--real-pcd-folder", type=Path, default=None)
    ap.add_argument("--pick-name", default="mug")
    ap.add_argument("--place-name", default="tray")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.real_pcd_folder is not None:
        inspect_real_pcd_folder(
            checkpoint=args.checkpoint,
            pcd_folder=args.real_pcd_folder,
            pick_name=args.pick_name,
            place_name=args.place_name,
            device=args.device,
        )
        return

    evaluate_pcd_policy(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        task=args.task,
        episodes=args.episodes,
        max_steps=args.max_steps,
        layout_ids=args.layouts,
        style_ids=args.styles,
        obj_groups=args.obj_groups,
        num_distractors=args.num_distractors,
        inject_vla_noise=not args.no_vla_noise,
        temporal_ensemble_coeff=None if args.no_temporal_ensemble else args.temporal_ensemble,
        seed=args.seed,
        save_videos=args.save_videos,
        device=args.device,
    )


if __name__ == "__main__":
    main()
