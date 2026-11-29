"""Interactive 3D MuJoCo viewer for the trained zero-IK SYSMIC 3D PCD Policy.

Watch `SysmicPCDPolicy` execute `SysmicCounterToTray` or `SysmicPickPlaceCounter`
live in full interactive 3D (orbit, zoom, pan) with ZERO IK solver!

Usage (from the root of `sysmic-vla`, inside `conda activate robocasa`):
    python -m pcd_policy.view_pcd_policy
    python -m pcd_policy.view_pcd_policy --task SysmicPickPlaceCounter --episodes 5
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

# Force interactive GLFW window instead of headless EGL
os.environ["MUJOCO_GL"] = "glfw"

import mujoco
import numpy as np

from .env import (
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
from .pcd_collector import capture_episode_role_pcd
from .pcd_policy import load_pcd_checkpoint
from .pcd_utils import augment_pcd_noise


def run_live_pcd_viewer(
    checkpoint: Path,
    task: str = "SysmicCounterToTray",
    episodes: int = 5,
    max_steps: int = 240,
    num_distractors: int = 1,
    inject_vla_noise: bool = True,
    temporal_ensemble_coeff: float | None = 0.25,
    seed: int = 9000,
    realtime: bool = True,
    device: str = "cuda",
):
    policy = load_pcd_checkpoint(checkpoint, device=device)
    env = make_sysmic_env(
        task=task,
        layout_ids=DEFAULT_TRAIN_LAYOUTS,
        style_ids=DEFAULT_TRAIN_STYLES,
        obj_groups=("plate", "bowl") if task == "SysmicBimanualPlateToTray" else DEFAULT_GRASPABLE_GROUPS,
        num_distractors=num_distractors,
        control_freq=20,
        seed=seed,
        has_renderer=True,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        renderer="mjviewer",
        render_camera=None,
    )
    dt = 1.0 / float(env.control_freq)
    rng = np.random.default_rng(seed)

    try:
        for ep in range(episodes):
            env.reset()
            settle_sysmic_ready(env, lift=DEFAULT_READY_LIFT)
            policy.reset_queue()
            lang = env.get_ep_meta()["lang"]
            print(f"\n=== Episode {ep + 1}/{episodes} ({task}) | {lang} ===", flush=True)

            # Capture single-view head_camera multi-object PCD once before stepping live
            env.sim.model._model.vis.quality.offsamples = 0
            offscreen = mujoco.Renderer(env.sim.model._model, height=180, width=320)
            try:
                pcd_ok, scene_pcd = capture_episode_role_pcd(
                    env,
                    task=task,
                    init_qpos=env.sim.data.qpos.copy(),
                    init_qvel=env.sim.data.qvel.copy(),
                    rng=rng,
                    renderer=offscreen,
                )
            finally:
                offscreen.close()

            if not pcd_ok:
                print("  [SKIP] target occluded in head_camera, moving to next episode.", flush=True)
                continue
            if inject_vla_noise:
                scene_pcd = augment_pcd_noise(scene_pcd, rng=rng)

            S.aim_viewer_at_robot(env)
            succeeded = False
            for step in range(max_steps):
                t0 = time.perf_counter()
                state = get_state_13dof(env)
                action = policy.select_action(
                    scene_pcd,
                    state,
                    temporal_ensemble_coeff=temporal_ensemble_coeff,
                )
                base_cmd = policy.compute_base_clearance(scene_pcd, action)
                step_13dof(env, action, base=base_cmd)
                env.render()
                if S.viewer_closed(env):
                    return
                if realtime:
                    rem = dt - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                if env._check_success():
                    succeeded = True
                    print(f"  -> PASS at step {step + 1}!", flush=True)
                    # Hold 1.5s so you can admire the completed placement
                    for _ in range(30):
                        t1 = time.perf_counter()
                        step_13dof(env, action)
                        env.render()
                        if S.viewer_closed(env):
                            return
                        if realtime:
                            rem = dt - (time.perf_counter() - t1)
                            if rem > 0:
                                time.sleep(rem)
                    break
            if not succeeded:
                print("  -> FAIL (timeout)", flush=True)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="Live 3D MuJoCo viewer for SYSMIC 3D PCD Policy")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pcd_policy/checkpoints/sysmic_pcd_v3.pt"),
    )
    ap.add_argument(
        "--task",
        default="SysmicBimanualPlateToTray",
        choices=[
            "SysmicCounterToTray",
            "SysmicPickPlaceCounter",
            "SysmicBimanualDualToTray",
            "SysmicBimanualPlateToTray",
        ],
    )
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--num-distractors", type=int, default=1)
    ap.add_argument("--no-vla-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--fast", action="store_true", help="Run as fast as possible (no 20 Hz pacing)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run_live_pcd_viewer(
        checkpoint=args.checkpoint,
        task=args.task,
        episodes=args.episodes,
        max_steps=args.max_steps,
        num_distractors=args.num_distractors,
        inject_vla_noise=not args.no_vla_noise,
        seed=args.seed,
        realtime=not args.fast,
        device=args.device,
    )


if __name__ == "__main__":
    main()
