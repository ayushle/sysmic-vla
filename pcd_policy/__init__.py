"""SYSMIC 2.0 Multi-Object 3D Point Cloud (PCD) Manipulation Policy (No-IK).

Lightweight, zero-IK closed-loop policy compatible with `vla/` binary `.pcd`
outputs and RoboCasa simulation (`src/sysmic_v2_sim/sysmic_v2_robocasa`).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
