"""Fast Multi-Object 3D PCD Demo Collector for SYSMIC 2.0 (RoboCasa).

Collects verified IK demonstrations across:
  - `SysmicPickPlaceCounter` (counter obj -> counter plate/bowl, with clutter obstacles)
  - `SysmicCounterToTray`    (counter obj -> SYSMIC's onboard carry tray, with clutter)

For every verified episode, captures a SINGLE initial `head_camera` depth+segmentation
render (matching `ayushle/sysmic-vla`'s single-view camera geometry!), transforms all
visible object PCDs into SYSMIC's `base_link` frame, tags each point with its role
(`1=pick, 2=place/tray, 0=obstacles`), and saves a compact `.npz` dataset (~5x faster
than full-trajectory RGB collection).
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
from PIL import Image

from .env import (
    DEFAULT_CAMERA_MAP,
    DEFAULT_GRASPABLE_GROUPS,
    DEFAULT_TRAIN_LAYOUTS,
    DEFAULT_TRAIN_STYLES,
    make_sysmic_env,
)
from .ik_collector import collect_single_episode
from .pcd_utils import (
    build_role_tagged_pcd,
    extract_sim_multi_object_pcds,
    sample_sysmic_tray_pcd,
)


def _render_preview_mp4_single_egl(
    env,
    traj: list[dict],
    renderer: mujoco.Renderer,
    out_path: Path,
    fps: int = 20,
    tile_w: int = 320,
    tile_h: int = 180,
):
    """Render 2x2 4-camera trajectory preview using an existing mujoco.Renderer (single-EGL safe)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam_order = ["head", "tray", "left_wrist", "right_wrist"]
    cam_ids = [
        mujoco.mj_name2id(env.sim.model._model, mujoco.mjtObj.mjOBJ_CAMERA, DEFAULT_CAMERA_MAP[c])
        for c in cam_order
    ]
    frames = []
    for step_data in traj:
        env.sim.data.qpos[:] = step_data["qpos"]
        env.sim.data.qvel[:] = step_data["qvel"]
        env.sim.forward()
        canvas = Image.new("RGB", (tile_w * 2, tile_h * 2))
        for idx, cid in enumerate(cam_ids):
            renderer.update_scene(env.sim.data._data, camera=cid)
            img = renderer.render()
            canvas.paste(Image.fromarray(img), ((idx % 2) * tile_w, (idx // 2) * tile_h))
        frames.append(np.asarray(canvas))
    imageio.mimsave(str(out_path), frames, fps=fps)


def capture_episode_role_pcd(
    env,
    task: str,
    init_qpos: np.ndarray,
    init_qvel: np.ndarray,
    rng: np.random.Generator,
    renderer: mujoco.Renderer | None = None,
) -> tuple[bool, np.ndarray]:
    """Rewind env to initial settled state and extract role-tagged (768, 4) PCD in base_link."""
    env.sim.data.qpos[:] = init_qpos
    env.sim.data.qvel[:] = init_qvel
    env.sim.forward()

    clouds = extract_sim_multi_object_pcds(
        env,
        obj_names=list(env.objects.keys()),
        in_base_frame=True,
        clean=True,
        renderer=renderer,
    )
    pick2_pts = None
    if task == "SysmicBimanualDualToTray":
        pa = clouds.get("obj_a", np.zeros((0, 3), dtype=np.float32))
        pb = clouds.get("obj_b", np.zeros((0, 3), dtype=np.float32))
        if len(pa) < 12 or len(pb) < 12:
            return False, np.zeros((0, 4), dtype=np.float32)
        # Canonical ordering: left-side (+y) -> role=1 (pick_1), right-side (-y) -> role=3 (pick_2)
        if float(np.median(pa[:, 1])) >= float(np.median(pb[:, 1])):
            pick_pts, pick2_pts = pa, pb
        else:
            pick_pts, pick2_pts = pb, pa
        place_pts = sample_sysmic_tray_pcd(rng=rng)
        obs_list = [v for k, v in clouds.items() if k not in ("obj_a", "obj_b") and len(v) > 0]
    elif task == "SysmicBimanualPlateToTray":
        plate_pts = clouds.get("obj", np.zeros((0, 3), dtype=np.float32))
        if len(plate_pts) < 24:
            return False, np.zeros((0, 4), dtype=np.float32)
        # Split single plate/bowl cloud at y median: left rim (+y) -> role=1, right rim (-y) -> role=3
        y_med = float(np.median(plate_pts[:, 1]))
        pick_pts = plate_pts[plate_pts[:, 1] >= y_med]
        pick2_pts = plate_pts[plate_pts[:, 1] < y_med]
        if len(pick_pts) < 8 or len(pick2_pts) < 8:
            return False, np.zeros((0, 4), dtype=np.float32)
        place_pts = sample_sysmic_tray_pcd(rng=rng)
        obs_list = [v for k, v in clouds.items() if k != "obj" and len(v) > 0]
    else:
        pick_pts = clouds.get("obj", np.zeros((0, 3), dtype=np.float32))
        if len(pick_pts) < 12:
            return False, np.zeros((0, 4), dtype=np.float32)

        if task == "SysmicPickPlaceCounter":
            place_pts = clouds.get("container", np.zeros((0, 3), dtype=np.float32))
            if len(place_pts) < 12:
                return False, np.zeros((0, 4), dtype=np.float32)
            obs_list = [v for k, v in clouds.items() if k not in ("obj", "container") and len(v) > 0]
        elif task == "SysmicCounterToTray":
            place_pts = sample_sysmic_tray_pcd(rng=rng)
            obs_list = [v for k, v in clouds.items() if k != "obj" and len(v) > 0]
        else:
            raise ValueError(f"Unsupported task: {task}")

    scene_pcd = build_role_tagged_pcd(
        pick_pts=pick_pts,
        place_pts=place_pts,
        obstacle_pts_list=obs_list,
        pick2_pts=pick2_pts,
        rng=rng,
    )
    return True, scene_pcd


def collect_pcd_dataset(
    output_path: Path,
    tasks: tuple[str, ...] = ("SysmicPickPlaceCounter", "SysmicCounterToTray"),
    num_episodes: int = 80,
    max_attempts: int | None = None,
    layout_ids=None,
    style_ids=None,
    obj_groups=None,
    num_distractors: int = 1,
    seed: int = 2000,
    save_previews: int = 2,
) -> dict:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if max_attempts is None:
        max_attempts = max(num_episodes * 4, num_episodes + 30)

    base_quota = num_episodes // len(tasks)
    rem = num_episodes % len(tasks)
    task_quotas = {t: base_quota + (1 if i < rem else 0) for i, t in enumerate(tasks)}
    per_task_max = max(1, max_attempts // len(tasks))

    scene_pcds: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    ep_starts: list[int] = []
    ep_ends: list[int] = []
    ep_meta_list: list[dict] = []

    saved = 0
    attempts = 0
    cursor = 0
    reasons: dict[str, int] = {}
    task_counts = {t: 0 for t in tasks}
    arm_counts = {"left": 0, "right": 0, "both": 0}
    rng = np.random.default_rng(seed)
    preview_dir = output_path.parent / f"{output_path.stem}_previews"
    t0 = perf_counter()

    for idx, task in enumerate(tasks):
        quota = task_quotas[task]
        if quota <= 0:
            continue
        env = make_sysmic_env(
            task=task,
            layout_ids=layout_ids if layout_ids is not None else DEFAULT_TRAIN_LAYOUTS,
            style_ids=style_ids if style_ids is not None else DEFAULT_TRAIN_STYLES,
            obj_groups=(
                obj_groups
                if obj_groups is not None
                else (("plate", "bowl") if task == "SysmicBimanualPlateToTray" else DEFAULT_GRASPABLE_GROUPS)
            ),
            num_distractors=num_distractors,
            control_freq=20,
            seed=seed + idx * 5000,
            has_renderer=False,
            has_offscreen_renderer=False,  # single mujoco.Renderer avoids dual-EGL deadlock
            use_camera_obs=False,
        )
        t_attempts = 0
        try:
            while task_counts[task] < quota and t_attempts < per_task_max:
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

                # Extract single-view head_camera multi-object PCD (and optional preview) via 1 renderer
                env.sim.model._model.vis.quality.offsamples = 0
                renderer = mujoco.Renderer(env.sim.model._model, height=180, width=320)
                try:
                    pcd_ok, scene_pcd = capture_episode_role_pcd(
                        env,
                        task=task,
                        init_qpos=traj[0]["qpos"],
                        init_qvel=traj[0]["qvel"],
                        rng=rng,
                        renderer=renderer,
                    )
                    if not pcd_ok:
                        reasons["pcd_occluded_or_empty"] = reasons.get("pcd_occluded_or_empty", 0) + 1
                        print(
                            f"[attempt {attempts:4d} | saved {saved:3d}/{num_episodes}] "
                            f"SKIP {task} ({side}): pcd_occluded_or_empty",
                            flush=True,
                        )
                        continue

                    if saved < save_previews:
                        _render_preview_mp4_single_egl(
                            env,
                            traj,
                            renderer=renderer,
                            out_path=preview_dir / f"ep_{saved:03d}_{task}_{side}.mp4",
                            fps=20,
                        )
                finally:
                    renderer.close()

                states = np.stack([s["state"] for s in traj], axis=0).astype(np.float32)
                actions = np.stack([s["action"] for s in traj], axis=0).astype(np.float32)
                scene_pcds.append(scene_pcd)
                all_states.append(states)
                all_actions.append(actions)
                ep_starts.append(cursor)
                cursor += len(states)
                ep_ends.append(cursor)

                lang = env.get_ep_meta()["lang"]
                ep_meta_list.append(
                    {
                        "episode": saved,
                        "task": task,
                        "arm": side,
                        "layout_id": int(env.layout_id),
                        "style_id": int(env.style_id),
                        "frames": len(states),
                        "lang": lang,
                    }
                )

                saved += 1
                task_counts[task] += 1
                arm_counts[side] += 1

                if saved % 40 == 0:
                    np.savez_compressed(
                        output_path,
                        scene_pcds=np.stack(scene_pcds, axis=0),
                        states=np.concatenate(all_states, axis=0),
                        actions=np.concatenate(all_actions, axis=0),
                        ep_starts=np.asarray(ep_starts, dtype=np.int64),
                        ep_ends=np.asarray(ep_ends, dtype=np.int64),
                    )

                print(
                    f"[attempt {attempts:4d} | saved {saved:3d}/{num_episodes}] "
                    f"OK {task} ({side}) frames={len(states)} ({perf_counter()-ep_t0:.1f}s) | {lang}",
                    flush=True,
                )
        finally:
            env.close()

    if saved == 0:
        raise RuntimeError(f"Zero episodes collected! Skip reasons: {reasons}")

    np.savez_compressed(
        output_path,
        scene_pcds=np.stack(scene_pcds, axis=0),
        states=np.concatenate(all_states, axis=0),
        actions=np.concatenate(all_actions, axis=0),
        ep_starts=np.asarray(ep_starts, dtype=np.int64),
        ep_ends=np.asarray(ep_ends, dtype=np.int64),
    )

    summary = {
        "dataset_path": str(output_path),
        "saved_episodes": saved,
        "total_frames": cursor,
        "attempts": attempts,
        "yield_pct": round(100.0 * saved / max(attempts, 1), 1),
        "task_counts": task_counts,
        "arm_counts": arm_counts,
        "skip_reasons": reasons,
        "elapsed_s": round(perf_counter() - t0, 1),
        "episodes": ep_meta_list,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved PCD dataset ({saved} eps, {cursor} frames) -> {output_path}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Collect SYSMIC 2.0 multi-object 3D PCD demos")
    ap.add_argument("--output", type=Path, required=True, help="Output .npz file path")
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["SysmicPickPlaceCounter", "SysmicCounterToTray"],
        choices=[
            "SysmicPickPlaceCounter",
            "SysmicCounterToTray",
            "SysmicBimanualDualToTray",
            "SysmicBimanualPlateToTray",
        ],
    )
    ap.add_argument("--num-episodes", type=int, default=80)
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--layouts", type=int, nargs="+", default=None)
    ap.add_argument("--styles", type=int, nargs="+", default=None)
    ap.add_argument("--obj-groups", nargs="+", default=None)
    ap.add_argument("--num-distractors", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--save-previews", type=int, default=2)
    args = ap.parse_args()

    collect_pcd_dataset(
        output_path=args.output,
        tasks=tuple(args.tasks),
        num_episodes=args.num_episodes,
        max_attempts=args.max_attempts,
        layout_ids=args.layouts,
        style_ids=args.styles,
        obj_groups=args.obj_groups,
        num_distractors=args.num_distractors,
        seed=args.seed,
        save_previews=args.save_previews,
    )


if __name__ == "__main__":
    main()
