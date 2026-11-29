# SYSMIC 2.0 — Multi-Object 3D PCD Manipulation Policy (No-IK)

A lightweight, **zero-IK** closed-loop 3D manipulation policy for **SYSMIC 2.0** that plugs directly into the `.pcd` outputs from [`vla/`](../vla/README.md) (Grounding DINO + SAM + Depth Anything V2) and runs inside **RoboCasa** kitchens ([`src/sysmic_v2_sim/sysmic_v2_robocasa`](../src/sysmic_v2_sim/sysmic_v2_robocasa)).

Instead of solving inverse kinematics at runtime or installing heavy end-to-end VLAs, the perception pipeline produces per-object 3D point clouds and this **4.71M-parameter (`~19 MB`)** policy maps `(multi-object PCD, 13-DOF joint state)` directly to smooth 20 Hz 13-DOF upper-body trajectories (`lift + left arm + right arm + dual grippers`).

---

## Architecture

- **Input 1 — Role-Tagged Multi-Object PCD `(1024, 4)` in SYSMIC `base_link` frame (`[x, y, z, role]`):**
  - `role = 1.0` (`256` pts): primary pick target (single-arm target, **or** left-arm pick target in simultaneous two-hand mode)
  - `role = 3.0` (`256` pts): secondary simultaneous pick target (right-arm pick in simultaneous two-hand mode; `-1.0` when single-arm)
  - `role = 2.0` (`256` pts): destination receptacle (counter plate/bowl) **or** SYSMIC's onboard carry tray (`x ∈ [0.115, 0.235], y ∈ [-0.20, +0.20], z = 0.496 m`)
  - `role = 0.0` (`256` pts): surrounding clutter / obstacle objects (`-1.0` if none)
- **Input 2 — Proprioceptive Joint History `(8, 13)`:** last 8 frames (0.4 s @ 20 Hz) of SYSMIC's 13-DOF upper-body URDF joints:
  `[lift_joint, arm_left_{pan,shoulder,elbow,wrist_flex,wrist_roll}, arm_right_{pan,shoulder,elbow,wrist_flex,wrist_roll}, arm_left_gripper_joint, arm_right_gripper_joint]`
- **Model:** Single-pass Role-Aware PointNet encoder + pairwise dual-pick→place geometry token + Action-Chunking Transformer (`chunk_size=30`) with ACT temporal ensembling (`k=0.01`).
- **Pretrained Checkpoints Included:**
  - **[`checkpoints/sysmic_pcd_v3.pt`](checkpoints/sysmic_pcd_v3.pt) (Recommended, `~27 MB`, `6.82M` params, 6-layer):** Unified **4-task** policy (**cooperative 2-hand single plate/bowl** + **simultaneous 2-hand 2-object** + **single-arm Counter→Tray** + **single-arm Counter→Plate/Bowl**) trained 36,000 steps on 317 verified demos (`temporal_ensemble_coeff=0.25`).
  - **[`checkpoints/sysmic_pcd_v2.pt`](checkpoints/sysmic_pcd_v2.pt) (`~27 MB`, 6-layer):** 3-task unified policy (240 demos).
  - **[`checkpoints/sysmic_pcd_v1.pt`](checkpoints/sysmic_pcd_v1.pt) (`~19 MB`, 4-layer):** Single-arm left/right policy (160 demos).

### Verified Closed-Loop Benchmarks (Zero IK, Single-View `head_camera` PCD + Synthetic `sysmic-vla` Depth Noise)

> Full per-episode tables, training curves, failure analysis, and real `.pcd` audit: **[BENCHMARK.md](BENCHMARK.md)**.

| Checkpoint | Benchmark (20 held-out eps each) | Closed-Loop Success | Grasp Rate | Per-Object Rate |
|---|---|---:|---:|---:|
| **`sysmic_pcd_v3.pt`** (Unified 4-Task) | **`SysmicBimanualPlateToTray`** (2-Hand Single Plate/Bowl → Tray) | **19 / 20 (95.0%)** (`10` plates + `9` bowls) | **85.0%** dual-rim | **95.0%** (zero counter clip!) |
| **`sysmic_pcd_v3.pt`** (Unified 4-Task) | **`SysmicBimanualDualToTray`** (2-Hand 2-Object → Tray) | **16 / 20 (80.0%) BOTH** | **85.0%** (both) | **34 / 40 (85.0%)** |
| **`sysmic_pcd_v3.pt`** (Unified 4-Task) | `SysmicCounterToTray` (Single-Arm L/R → Tray) | **16 / 20 (80.0%)** | **85.0%** | 80.0% |
| **`sysmic_pcd_v3.pt`** (Unified 4-Task) | `SysmicPickPlaceCounter` (Single-Arm L/R → Plate/Bowl) | **15 / 20 (75.0%)** | **80.0%** | 75.0% |
| `sysmic_pcd_v1.pt` (Single-Arm) | Sequential Multi-Object Clearing (5 eps × 2 objs) | **3 / 5 (60.0%) full** | — | **8 / 10 (80.0%)** |

---

## Files

```
pcd_policy/
├── README.md                    This guide
├── BENCHMARK.md                 Full benchmark report, training curve & per-episode tables
├── requirements.txt             Minimal Python deps (torch, numpy, scipy, pillow, imageio)
├── checkpoints/
│   └── sysmic_pcd_v1.pt         Pretrained unified 3D PCD policy (~19 MB)
├── pcd_utils.py                 Binary/ASCII .pcd I/O, outlier cleaning, optical->base_link FK, reachability, sim PCD extractor
├── pcd_policy.py                SysmicPCDPolicy model + training script
├── env.py                       SysmicCounterToTray & SysmicPickPlaceCounter RoboCasa tasks (auto-finds sysmic_v2_robocasa)
├── ik_collector.py              Automated 6-DOF IK demo generator (used only for dataset collection, never at test time)
├── pcd_collector.py             Fast multi-object 3D PCD dataset collector (~13 s/ep)
├── eval_pcd_policy.py           Closed-loop no-IK RoboCasa evaluator + single real-.pcd folder test
├── view_pcd_policy.py           Live interactive 3D MuJoCo viewer (watch policy run in real time!)
└── multi_obj_runner.py          Multi-object sequential counter clearing (sim) & real-.pcd multi-task planner
```

---

## Prerequisites & Setup

### Option A — With Existing RoboCasa Simulation Environment (Recommended for Sim Eval / Training)

If you already followed the root [README.md](../README.md#install) to create the `robocasa` conda environment (Python 3.11 + `robosuite` + `robocasa` + `mujoco`):

```bash
conda activate robocasa
cd /path/to/sysmic-vla
pip install -r pcd_policy/requirements.txt
```

> **Note on SYSMIC Physics Assets:** This branch includes calibrated MuJoCo XMLs in `src/sysmic_v2_sim/sysmic_v2_robocasa/assets/` (`robot.xml`, `base.xml`, `left_gripper.xml`, `right_gripper.xml`) with real SO-101 arm masses (`~0.64 kg/arm`), physical onboard carry tray rim collisions (`z = 0.496 m`), centered gripper `eef` sites, and rigid jaw contacts. No extra XML setup is required.

> **Headless / WSL2 Note:** `pcd_policy/__init__.py` sets `MUJOCO_GL=egl` automatically. On WSL2 D3D12, run only one MuJoCo EGL process at a time.

### Option B — Standalone Real `.pcd` Inference Only (No RoboCasa / No MuJoCo Needed)

If you only want to run inference inside your `vla/` perception venv or a ROS 2 node:

```bash
pip install torch numpy scipy
```

---

## Quickstart: Run the Pretrained Policy Right Away

All commands below are run from the **root of the `sysmic-vla` repository**.

### 1. Evaluate Closed-Loop in RoboCasa (Zero IK, Single-View PCDs + Depth Noise)

**Cooperative Two-Hand Single Plate / Bowl (`SysmicBimanualPlateToTray` — both hands pinch opposite rims!):**
```bash
python -m pcd_policy.eval_pcd_policy \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v3.pt \
  --output-dir pcd_policy/evals/plate_eval \
  --task SysmicBimanualPlateToTray \
  --episodes 20 \
  --num-distractors 1 \
  --save-videos 2 \
  --seed 9300
```

**Simultaneous Two-Hand Clearing (`SysmicBimanualDualToTray` — both arms pick 2 objects at once!):**
```bash
python -m pcd_policy.eval_pcd_policy \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v3.pt \
  --output-dir pcd_policy/evals/bimanual_eval \
  --task SysmicBimanualDualToTray \
  --episodes 20 \
  --num-distractors 1 \
  --save-videos 2 \
  --seed 9200
```

**Watch Live in Interactive 3D MuJoCo Viewer (zero IK):**
```bash
python -m pcd_policy.view_pcd_policy --task SysmicBimanualPlateToTray --episodes 5
python -m pcd_policy.view_pcd_policy --task SysmicBimanualDualToTray --episodes 5
```

**Counter → Onboard Carry Tray (`SysmicCounterToTray`):**
```bash
python -m pcd_policy.eval_pcd_policy \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v3.pt \
  --output-dir pcd_policy/evals/tray_eval \
  --task SysmicCounterToTray \
  --episodes 20 \
  --num-distractors 1 \
  --save-videos 3 \
  --seed 9000
```

**Counter → Plate / Bowl (`SysmicPickPlaceCounter`):**
```bash
python -m pcd_policy.eval_pcd_policy \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v3.pt \
  --output-dir pcd_policy/evals/pnp_eval \
  --task SysmicPickPlaceCounter \
  --episodes 20 \
  --num-distractors 1 \
  --save-videos 3 \
  --seed 9100
```

Pass `--no-vla-noise` to disable synthetic monocular depth noise, or `--device cpu` if running without an NVIDIA GPU. 4-camera MP4 rollouts (`head`, `tray`, `left_wrist`, `right_wrist`) and JSON reports are saved to `--output-dir`.

### 2. Multi-Object Sequential Counter Clearing (Sim)

Clears multiple cluttered counter objects sequentially onto SYSMIC's carry tray using **only** `head_camera` PCDs, automatic PCD-driven mobile-base docking, and `SysmicPCDPolicy` (zero IK):

```bash
python -m pcd_policy.multi_obj_runner \
  --mode sim \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v1.pt \
  --output-dir pcd_policy/evals/multi_obj \
  --episodes 5 \
  --num-objects 2 \
  --save-videos 2
```

### 3. Run Directly on Real `vla/` `.pcd` Outputs

Point `--pcd-folder` at any directory of binary/ASCII `.pcd` files produced by `vla/vla-pipeline-v2.py` (e.g., `mug.pcd`, `bowl.pcd`, `plate.pcd`, `fork.pcd`, `spoon.pcd`):

```bash
python -m pcd_policy.multi_obj_runner \
  --mode real-pcd \
  --checkpoint pcd_policy/checkpoints/sysmic_pcd_v1.pt \
  --output-dir pcd_policy/evals/real_pcd \
  --pcd-folder /path/to/your/PCD_folder \
  --tasks "mug->tray" "mug->plate" "mug->bowl"
```

This will:
1. Clean monocular mask-edge flying outliers (`clean_pcd`).
2. Transform each `.pcd` from `head_camera` optical frame into SYSMIC's `base_link` frame (`head_optical_to_base_matrix_fk`).
3. Report 3D bounding boxes, SO-101 graspability flags, arm reachability, and exact mobile-base docking offsets `(dx, dy)`.
4. Predict the 30-step opening joint trajectory from `SysmicPCDPolicy` and save `real_pcd_plan_report.json`.

### 4. Standalone Python API (For ROS 2 / Real `vla/` Integration — No RoboCasa Needed)

```python
import numpy as np
from pcd_policy.pcd_policy import load_pcd_checkpoint
from pcd_policy.pcd_utils import (
    build_role_tagged_pcd,
    check_reachability_base,
    clean_pcd,
    head_optical_to_base_matrix_fk,
    load_pcd,
    sample_sysmic_tray_pcd,
    transform_pcd,
)

# 1. Load & transform sysmic-vla .pcd files into SYSMIC base_link frame
T_base_opt = head_optical_to_base_matrix_fk(lift_joint=0.35, head_pitch_deg=45.0)
pick_pts = transform_pcd(clean_pcd(load_pcd("mug.pcd")[0]), T_base_opt)
obs_pts  = [transform_pcd(clean_pcd(load_pcd("plate.pcd")[0]), T_base_opt)]
place_pts = sample_sysmic_tray_pcd()  # or transformed plate/bowl PCD

# 2. Verify reachability before arm execution (dock mobile base by recommended_base_shift_xy if False)
reach = check_reachability_base(pick_pts)
assert reach["reachable"], f"Dock mobile base first: {reach['recommended_base_shift_xy']}"

# 3. Run 20 Hz closed-loop policy (pure PyTorch, zero IK)
scene_pcd = build_role_tagged_pcd(pick_pts, place_pts, obs_pts)  # (768, 4)
policy = load_pcd_checkpoint("pcd_policy/checkpoints/sysmic_pcd_v1.pt", device="cuda")
policy.reset_queue()

# In your 20 Hz control loop:
# state_13dof = [lift, left_5_joints, right_5_joints, left_grip, right_grip]
# action_13dof = policy.select_action(scene_pcd, state_13dof, temporal_ensemble_coeff=0.01)
```

---

## Collect New Demos & Retrain From Scratch

### 1. Collect Multi-Object PCD Demonstrations (~13 s/episode)

```bash
# Shard 1: 80 Counter-to-Tray episodes
python -m pcd_policy.pcd_collector \
  --output pcd_policy/datasets/sysmic_pcd_tray.npz \
  --tasks SysmicCounterToTray \
  --num-episodes 80 --num-distractors 1 --save-previews 0 --seed 2000

# Shard 2: 80 Counter Pick-and-Place episodes
python -m pcd_policy.pcd_collector \
  --output pcd_policy/datasets/sysmic_pcd_pnp.npz \
  --tasks SysmicPickPlaceCounter \
  --num-episodes 80 --num-distractors 1 --save-previews 0 --seed 7000
```

### 2. Train Unified `SysmicPCDPolicy` (~14 min on an 8 GB NVIDIA GPU)

`pcd_policy.py` accepts one or multiple `.npz` shards directly, automatically performs a 90/10 episode-level train/val split, applies realistic monocular depth-noise augmentation during training, and saves the best validation checkpoint to `pcd_policy.pt`:

```bash
python -m pcd_policy.pcd_policy \
  --dataset pcd_policy/datasets/sysmic_pcd_tray.npz pcd_policy/datasets/sysmic_pcd_pnp.npz \
  --output-dir pcd_policy/runs/my_run \
  --steps 16000 --batch-size 64 --lr 3e-4 --history-len 8 --chunk-size 30
```
