"""SYSMIC 2.0 RoboCasa manipulation benchmarks: Counter PnP + Counter-to-Tray."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np
import robosuite

_DEFAULT_SYSMIC_ROBOCASA_DIR = str(
    Path(__file__).resolve().parent.parent
    / "src"
    / "sysmic_v2_sim"
    / "sysmic_v2_robocasa"
)
SYSMIC_ROBOCASA_DIR = os.environ.get(
    "SYSMIC_ROBOCASA_DIR",
    _DEFAULT_SYSMIC_ROBOCASA_DIR,
)
if SYSMIC_ROBOCASA_DIR not in sys.path:
    sys.path.insert(0, SYSMIC_ROBOCASA_DIR)

import sysmic_robocasa as S  # noqa: E402  (registers "Sysmic" robot + grippers)
import robocasa.utils.object_utils as OU  # noqa: E402
from robocasa.environments.kitchen.kitchen import Kitchen  # noqa: E402
from robocasa.models.fixtures import FixtureType  # noqa: E402

# 13-DOF upper-body state/action order (exact SYSMIC URDF joint names)
STATE_JOINT_NAMES: list[str] = list(S.JOINT_NAMES)

# Real onboard SYSMIC 2.0 cameras mounted by sysmic_sensors.py
DEFAULT_CAMERA_MAP: dict[str, str] = {
    "head": "robot0_sysmic_head_camera_color",
    "tray": "robot0_sysmic_tray_camera",
    "left_wrist": "gripper0_left_sysmic_left_gripper_camera",
    "right_wrist": "gripper0_right_sysmic_right_gripper_camera",
}

# Uniform 16:9 (320x180) across all 4 cameras: preserves RealSense D435i's full
# 69 deg HFOV on head_camera AND avoids EGL framebuffer reallocations in sim.render().
DEFAULT_CAMERA_SIZES: dict[str, tuple[int, int]] = {
    "head": (320, 180),        # (width, height)
    "tray": (320, 180),
    "left_wrist": (320, 180),
    "right_wrist": (320, 180),
}

DEFAULT_TRAIN_LAYOUTS = [1, 2, 3, 5, 6, 7, 8, 9, 10]
DEFAULT_TRAIN_STYLES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Compact graspable kitchen objects that fit SYSMIC's SO-101 grippers
DEFAULT_GRASPABLE_GROUPS = [
    "apple",
    "avocado",
    "banana",
    "bar",
    "bell_pepper",
    "can",
    "canned_food",
    "carrot",
    "cheese",
    "condiment_bottle",
    "corn",
    "cup",
    "cupcake",
    "egg",
    "garlic",
    "jam",
    "kiwi",
    "lemon",
    "lime",
    "mango",
    "mug",
    "onion",
    "orange",
    "peach",
    "pear",
    "potato",
    "tomato",
    "yogurt",
]

# At lift=0.35 m, sysmic-vla's 45-deg pitched head_camera centers cleanly on the counter
# workspace (x_base ~ 0.26..0.42 m) while tray_camera sees the entire onboard carry tray.
DEFAULT_READY_LIFT = 0.35

READY_JOINTS: dict[str, float] = {
    "lift_joint": DEFAULT_READY_LIFT,
    **{
        f"arm_{side}_{j}": float(val)
        for side in ("left", "right")
        for j, val in zip(S.URDF_ARM_JOINTS, S.ARM_READY)
    },
    "arm_left_gripper_joint": float(S.GRIPPER_OPEN),
    "arm_right_gripper_joint": float(S.GRIPPER_OPEN),
}

READY_ACTION_13DOF = np.array(
    [READY_JOINTS[name] for name in STATE_JOINT_NAMES], dtype=np.float32
)


def get_state_13dof(env) -> np.ndarray:
    """Read SYSMIC's 13-DOF upper-body joint state (lift + L/R arms + L/R grippers)."""
    joints = S.get_joints(env)
    return np.array([joints[n] for n in STATE_JOINT_NAMES], dtype=np.float32)


def action_13dof_to_env(
    env,
    action_13dof: Sequence[float] | np.ndarray,
    base: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Convert 13-DOF URDF joint targets + (forward, turn) base cmd into 16-DOF robosuite action."""
    arr = np.asarray(action_13dof, dtype=np.float64).reshape(13)
    targets = {name: float(val) for name, val in zip(STATE_JOINT_NAMES, arr)}
    return S.joint_action(env, targets, base=base)


def step_13dof(
    env,
    action_13dof: Sequence[float] | np.ndarray,
    base: tuple[float, float] = (0.0, 0.0),
):
    """Step a SYSMIC RoboCasa env with a 13-DOF upper-body joint target vector."""
    return env.step(action_13dof_to_env(env, action_13dof, base=base))


def settle_sysmic_ready(
    env,
    lift: float = DEFAULT_READY_LIFT,
    steps: int | None = None,
) -> dict:
    """Raise SYSMIC's lift and bring both arms to ARM_READY with open jaws after reset()."""
    if steps is None:
        steps = max(30, int(round(2.0 * env.control_freq)))
    cmd = READY_ACTION_13DOF.copy()
    cmd[0] = float(lift)
    obs = None
    for _ in range(steps):
        obs, _, _, _ = step_13dof(env, cmd)
    return obs


def render_cameras(
    env,
    camera_map: Mapping[str, str] = DEFAULT_CAMERA_MAP,
    camera_sizes: Mapping[str, tuple[int, int]] = DEFAULT_CAMERA_SIZES,
) -> dict[str, np.ndarray]:
    """Render RGB (H, W, 3) uint8 images for SYSMIC's onboard cameras via sim.render."""
    out: dict[str, np.ndarray] = {}
    for short_name, sim_cam in camera_map.items():
        w, h = camera_sizes.get(short_name, (240, 180))
        img = env.sim.render(width=w, height=h, camera_name=sim_cam)
        # robosuite/mujoco sim.render returns upside-down images
        out[short_name] = np.ascontiguousarray(img[::-1])
    return out


def _recenter_sysmic_laterally(env, target_xy: np.ndarray, back_clearance_m: float = 0.015):
    """Shift SYSMIC's mobile base anchor laterally along the counter front to align with target_xy."""
    yaw = float(env.init_robot_base_ori_anchor[2])
    fwd_vec = np.array([np.cos(yaw), np.sin(yaw)])
    right_vec = np.array([np.sin(yaw), -np.cos(yaw)])
    base_xy = env.init_robot_base_pos_anchor[:2]
    lat_err = float(np.dot(target_xy - base_xy, right_vec))
    new_base = env.init_robot_base_pos_anchor.copy()
    new_base[:2] = base_xy + lat_err * right_vec - back_clearance_m * fwd_vec
    env.init_robot_base_pos_anchor = new_base


def _both_grippers_far(env, obj_name: str, th: float = 0.075) -> bool:
    obj_pos = env.sim.data.body_xpos[env.obj_body_id[obj_name]]
    for side in ("left", "right"):
        sid = env.sim.model.site_name2id(f"gripper0_{side}_grip_site")
        eef_pos = env.sim.data.site_xpos[sid]
        if float(np.linalg.norm(eef_pos - obj_pos)) < th:
            return False
    return True


def _neither_gripper_grasping(env, obj_name: str) -> bool:
    obj = env.objects[obj_name]
    robot = env.robots[0]
    for side in ("left", "right"):
        if env._check_grasp(robot.gripper[side], obj):
            return False
    return True


class SysmicPickPlaceCounter(Kitchen):
    """
    Countertop multi-object pick-and-place task sized for SYSMIC 2.0's dual SO-101 arms.

    Spawns a randomized graspable kitchen object (`obj`) and a visible receptacle
    (`container`, e.g. plate/bowl) in the front reachable counter zone across
    diverse RoboCasa kitchen layouts and visual styles.
    """

    def __init__(
        self,
        obj_groups=None,
        exclude_obj_groups=None,
        container_groups=("plate", "bowl"),
        num_distractors: int = 0,
        *args,
        **kwargs,
    ):
        self.obj_groups = (
            DEFAULT_GRASPABLE_GROUPS if obj_groups is None else obj_groups
        )
        self.exclude_obj_groups = exclude_obj_groups
        self.container_groups = container_groups
        self.num_distractors = int(num_distractors)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.counter = self.register_fixture_ref(
            "counter",
            dict(
                id=FixtureType.COUNTER_NON_CORNER,
                size=(0.75, 0.50),
                full_depth_region=True,
            ),
        )
        self.init_robot_base_ref = self.counter

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        obj_lang = self.get_obj_lang("obj")
        cont_lang, prep = self.get_obj_lang("container", get_preposition=True)
        ep_meta["lang"] = (
            f"Pick up the {obj_lang} and place it {prep} the {cont_lang}."
        )
        return ep_meta

    def _get_obj_cfgs(self):
        # Place container at center-front (dead center of SYSMIC's head_camera and between
        # both shoulders) and target obj on the left or right side directly in front of
        # the left/right shoulder so the same arm reaches both obj and container cleanly.
        self._side = int(self.rng.choice([-1, 1]))
        lat_shift = 0.105 * self._side

        cfgs = [
            dict(
                name="container",
                obj_groups=self.container_groups,
                object_scale=0.72,
                init_robot_here=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        top_size=(0.75, 0.50),
                        full_depth_region=True,
                    ),
                    size=(0.04, 0.03),
                    pos=(0.0, -1.0),
                    offset=(0.0, 0.06),
                    ensure_object_boundary_in_range=False,
                ),
            ),
            dict(
                name="obj",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                graspable=True,
                max_size=(0.095, 0.095, 0.15),
                object_scale=0.75,
                placement=dict(
                    fixture=self.counter,
                    reuse_region_from="container",
                    size=(0.04, 0.03),
                    pos=(0.0, -1.0),
                    offset=(lat_shift, 0.06),
                    ensure_object_boundary_in_range=False,
                ),
            ),
        ]

        for i in range(self.num_distractors):
            cfgs.append(
                dict(
                    name=f"distr_{i}",
                    obj_groups=self.obj_groups,
                    exclude_obj_groups=self.exclude_obj_groups,
                    graspable=True,
                    max_size=(0.095, 0.095, 0.15),
                    object_scale=0.75,
                    placement=dict(
                        fixture=self.counter,
                        reuse_region_from="container",
                        size=(0.10, 0.06),
                        pos=(0.0, -1.0),
                        offset=(0.0, 0.15),
                        ensure_object_boundary_in_range=False,
                    ),
                )
            )
        return cfgs

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if hasattr(self, "object_placements") and "container" in self.object_placements:
            cont_pos = np.asarray(self.object_placements["container"][0], dtype=float)
            _recenter_sysmic_laterally(self, cont_pos[:2])

    def _check_success(self):
        recep = self.objects["container"]
        obj_in_container = OU.check_obj_in_receptacle(
            self, "obj", "container", th=max(0.075, recep.horizontal_radius * 0.85)
        )
        return bool(
            obj_in_container
            and _both_grippers_far(self, "obj", th=0.075)
            and _neither_gripper_grasping(self, "obj")
        )


class SysmicCounterToTray(Kitchen):
    """
    Hospitality counter-to-tray pickup task for SYSMIC 2.0.

    Spawns a randomized graspable kitchen item in the front reachable counter zone;
    SYSMIC grasps it (with left or right arm depending on side), lowers its lift,
    and places it onto its own onboard carry tray (`z = 0.496 m`, `x in [0.105, 0.245]`).
    """

    def __init__(
        self,
        obj_groups=None,
        exclude_obj_groups=None,
        num_distractors: int = 0,
        *args,
        **kwargs,
    ):
        self.obj_groups = (
            DEFAULT_GRASPABLE_GROUPS if obj_groups is None else obj_groups
        )
        self.exclude_obj_groups = exclude_obj_groups
        self.num_distractors = int(num_distractors)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.counter = self.register_fixture_ref(
            "counter",
            dict(
                id=FixtureType.COUNTER_NON_CORNER,
                size=(0.75, 0.50),
                full_depth_region=True,
            ),
        )
        self.init_robot_base_ref = self.counter

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        obj_lang = self.get_obj_lang("obj")
        ep_meta["lang"] = (
            f"Pick up the {obj_lang} from the counter and place it on the robot tray."
        )
        return ep_meta

    def _get_obj_cfgs(self):
        # Randomly spawn on left or right arm side, clearly visible in head_camera
        self._side = int(self.rng.choice([-1, 1]))
        cfgs = [
            dict(
                name="obj",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                graspable=True,
                max_size=(0.095, 0.095, 0.15),
                object_scale=0.75,
                init_robot_here=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        top_size=(0.75, 0.50),
                        full_depth_region=True,
                    ),
                    size=(0.06, 0.03),
                    pos=(0.0, -1.0),
                    offset=(0.0, 0.09),
                    ensure_object_boundary_in_range=False,
                ),
            )
        ]

        for i in range(self.num_distractors):
            cfgs.append(
                dict(
                    name=f"distr_{i}",
                    obj_groups=self.obj_groups,
                    exclude_obj_groups=self.exclude_obj_groups,
                    graspable=True,
                    max_size=(0.095, 0.095, 0.15),
                    object_scale=0.75,
                    placement=dict(
                        fixture=self.counter,
                        reuse_region_from="obj",
                        size=(0.08, 0.06),
                        pos=(0.0, -1.0),
                        offset=(-0.18 * self._side, 0.12),
                        ensure_object_boundary_in_range=False,
                    ),
                )
            )
        return cfgs

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if hasattr(self, "object_placements") and "obj" in self.object_placements:
            obj_pos = np.asarray(self.object_placements["obj"][0], dtype=float)
            yaw = float(self.init_robot_base_ori_anchor[2])
            right_vec = np.array([np.sin(yaw), -np.cos(yaw)])
            # Offset robot laterally by +-0.06 m so obj stays centered inside head_camera
            # while still naturally selecting left or right arm
            target_base_xy = obj_pos[:2] - (0.06 * self._side) * right_vec
            _recenter_sysmic_laterally(self, target_base_xy)

    def obj_in_tray_frame(self, obj_name: str = "obj") -> np.ndarray:
        """Return `obj_name` world center transformed into SYSMIC's `base_link` frame."""
        sim = self.sim
        prefix = self.robots[0].robot_model.naming_prefix
        base_bid = sim.model.body_name2id(f"{prefix}base_link")
        base_pos = sim.data.body_xpos[base_bid]
        base_rot = sim.data.body_xmat[base_bid].reshape(3, 3)
        obj_pos = sim.data.body_xpos[self.obj_body_id[obj_name]]
        return base_rot.T @ (obj_pos - base_pos)

    def _check_success(self):
        local = self.obj_in_tray_frame("obj")
        in_tray_xy = (0.09 <= local[0] <= 0.255) and (-0.235 <= local[1] <= 0.235)
        in_tray_z = 0.485 <= local[2] <= 0.630
        return bool(
            in_tray_xy
            and in_tray_z
            and _both_grippers_far(self, "obj", th=0.075)
            and _neither_gripper_grasping(self, "obj")
        )


class SysmicBimanualDualToTray(Kitchen):
    """
    Simultaneous two-hand hospitality counter-to-tray clearing task for SYSMIC 2.0.

    Spawns two randomized graspable kitchen items (`obj_a`, `obj_b`) laterally
    aligned in front of SYSMIC's left and right shoulders (~21 cm apart). Both
    SO-101 arms simultaneously grasp their respective items, coordinate the shared
    torso lift, and place both items onto SYSMIC's onboard carry tray together.
    """

    def __init__(
        self,
        obj_groups=None,
        exclude_obj_groups=None,
        num_distractors: int = 0,
        *args,
        **kwargs,
    ):
        self.obj_groups = (
            DEFAULT_GRASPABLE_GROUPS if obj_groups is None else obj_groups
        )
        self.exclude_obj_groups = exclude_obj_groups
        self.num_distractors = int(num_distractors)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.counter = self.register_fixture_ref(
            "counter",
            dict(
                id=FixtureType.COUNTER_NON_CORNER,
                size=(0.75, 0.50),
                full_depth_region=True,
            ),
        )
        self.init_robot_base_ref = self.counter

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        a_lang = self.get_obj_lang("obj_a")
        b_lang = self.get_obj_lang("obj_b")
        ep_meta["lang"] = (
            f"Simultaneously pick up the {a_lang} and the {b_lang} with both arms "
            f"and place them on the robot tray."
        )
        return ep_meta

    def _get_obj_cfgs(self):
        cfgs = [
            dict(
                name="obj_a",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                graspable=True,
                max_size=(0.092, 0.092, 0.145),
                object_scale=0.75,
                init_robot_here=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        top_size=(0.75, 0.50),
                        full_depth_region=True,
                    ),
                    size=(0.035, 0.025),
                    pos=(0.0, -1.0),
                    offset=(-0.105, 0.08),
                    ensure_object_boundary_in_range=False,
                ),
            ),
            dict(
                name="obj_b",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                graspable=True,
                max_size=(0.092, 0.092, 0.145),
                object_scale=0.75,
                placement=dict(
                    fixture=self.counter,
                    reuse_region_from="obj_a",
                    size=(0.035, 0.025),
                    pos=(0.0, -1.0),
                    offset=(0.105, 0.08),
                    ensure_object_boundary_in_range=False,
                ),
            ),
        ]

        for i in range(self.num_distractors):
            cfgs.append(
                dict(
                    name=f"distr_{i}",
                    obj_groups=self.obj_groups,
                    exclude_obj_groups=self.exclude_obj_groups,
                    graspable=True,
                    max_size=(0.092, 0.092, 0.145),
                    object_scale=0.75,
                    placement=dict(
                        fixture=self.counter,
                        reuse_region_from="obj_a",
                        size=(0.08, 0.05),
                        pos=(0.0, -1.0),
                        offset=(0.0, 0.19),
                        ensure_object_boundary_in_range=False,
                    ),
                )
            )
        return cfgs

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if (
            hasattr(self, "object_placements")
            and "obj_a" in self.object_placements
            and "obj_b" in self.object_placements
        ):
            pa = np.asarray(self.object_placements["obj_a"][0], dtype=float)
            pb = np.asarray(self.object_placements["obj_b"][0], dtype=float)
            mid_xy = 0.5 * (pa[:2] + pb[:2])
            _recenter_sysmic_laterally(self, mid_xy)

    def obj_in_tray_frame(self, obj_name: str) -> np.ndarray:
        sim = self.sim
        prefix = self.robots[0].robot_model.naming_prefix
        base_bid = sim.model.body_name2id(f"{prefix}base_link")
        base_pos = sim.data.body_xpos[base_bid]
        base_rot = sim.data.body_xmat[base_bid].reshape(3, 3)
        obj_pos = sim.data.body_xpos[self.obj_body_id[obj_name]]
        return base_rot.T @ (obj_pos - base_pos)

    def check_obj_on_tray(self, obj_name: str) -> bool:
        local = self.obj_in_tray_frame(obj_name)
        in_tray_xy = (0.085 <= local[0] <= 0.260) and (-0.240 <= local[1] <= 0.240)
        in_tray_z = 0.480 <= local[2] <= 0.640
        return bool(
            in_tray_xy
            and in_tray_z
            and _both_grippers_far(self, obj_name, th=0.075)
            and _neither_gripper_grasping(self, obj_name)
        )

    def bimanual_tray_count(self) -> int:
        return int(self.check_obj_on_tray("obj_a")) + int(self.check_obj_on_tray("obj_b"))

    def _check_success(self):
        return bool(self.check_obj_on_tray("obj_a") and self.check_obj_on_tray("obj_b"))


class SysmicBimanualPlateToTray(Kitchen):
    """
    Cooperative two-hand single-plate/bowl clearing task for SYSMIC 2.0.

    Spawns a single wide kitchen plate or bowl (`obj`, ~17-21 cm wide) centered
    between SYSMIC's left and right shoulders. Both SO-101 arms cooperate to
    pinch opposite rims (`+y` left rim and `-y` right rim), lift it level using
    the shared torso lift, and place it stably onto SYSMIC's onboard carry tray.
    """

    def __init__(
        self,
        obj_groups=("plate", "bowl"),
        exclude_obj_groups=None,
        num_distractors: int = 0,
        *args,
        **kwargs,
    ):
        self.obj_groups = obj_groups if obj_groups is not None else ("plate", "bowl")
        self.exclude_obj_groups = exclude_obj_groups
        self.num_distractors = int(num_distractors)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.counter = self.register_fixture_ref(
            "counter",
            dict(
                id=FixtureType.COUNTER_NON_CORNER,
                size=(0.75, 0.50),
                full_depth_region=True,
            ),
        )
        self.init_robot_base_ref = self.counter

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        obj_lang = self.get_obj_lang("obj")
        ep_meta["lang"] = (
            f"Pick up the {obj_lang} with both hands and place it on the robot tray."
        )
        return ep_meta

    def _get_obj_cfgs(self):
        cfgs = [
            dict(
                name="obj",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                object_scale=0.64,
                init_robot_here=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        top_size=(0.75, 0.50),
                        full_depth_region=True,
                    ),
                    size=(0.04, 0.03),
                    pos=(0.0, -1.0),
                    offset=(0.0, 0.08),
                    ensure_object_boundary_in_range=False,
                ),
            )
        ]

        for i in range(self.num_distractors):
            cfgs.append(
                dict(
                    name=f"distr_{i}",
                    obj_groups=DEFAULT_GRASPABLE_GROUPS,
                    graspable=True,
                    max_size=(0.09, 0.09, 0.14),
                    object_scale=0.75,
                    placement=dict(
                        fixture=self.counter,
                        reuse_region_from="obj",
                        size=(0.12, 0.05),
                        pos=(0.0, -1.0),
                        offset=(0.0, 0.21),
                        ensure_object_boundary_in_range=False,
                    ),
                )
            )
        return cfgs

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if hasattr(self, "object_placements") and "obj" in self.object_placements:
            obj_pos = np.asarray(self.object_placements["obj"][0], dtype=float)
            _recenter_sysmic_laterally(self, obj_pos[:2])

    def obj_in_tray_frame(self, obj_name: str = "obj") -> np.ndarray:
        sim = self.sim
        prefix = self.robots[0].robot_model.naming_prefix
        base_bid = sim.model.body_name2id(f"{prefix}base_link")
        base_pos = sim.data.body_xpos[base_bid]
        base_rot = sim.data.body_xmat[base_bid].reshape(3, 3)
        obj_pos = sim.data.body_xpos[self.obj_body_id[obj_name]]
        return base_rot.T @ (obj_pos - base_pos)

    def _check_success(self):
        local = self.obj_in_tray_frame("obj")
        in_tray_xy = (0.075 <= local[0] <= 0.275) and (-0.19 <= local[1] <= 0.19)
        in_tray_z = 0.485 <= local[2] <= 0.640
        obj_rot = self.sim.data.body_xmat[self.obj_body_id["obj"]].reshape(3, 3)
        upright = float(obj_rot[2, 2]) >= 0.78
        return bool(
            in_tray_xy
            and in_tray_z
            and upright
            and _both_grippers_far(self, "obj", th=0.075)
            and _neither_gripper_grasping(self, "obj")
        )


def make_sysmic_env(
    task: str = "SysmicPickPlaceCounter",
    camera_map: Mapping[str, str] = DEFAULT_CAMERA_MAP,
    camera_sizes: Mapping[str, tuple[int, int]] | None = None,
    layout_ids=None,
    style_ids=None,
    obj_groups=None,
    exclude_obj_groups=None,
    container_groups=("plate", "bowl"),
    num_distractors: int = 0,
    control_freq: int = 20,
    horizon: int = 500,
    seed: int | None = None,
    has_renderer: bool = False,
    has_offscreen_renderer: bool | None = None,
    use_camera_obs: bool = True,
    **extra_kwargs,
):
    """Create a SYSMIC 2.0 RoboCasa manipulation env with 4 onboard cameras."""
    S.sysmic_sensors.set_active()

    if layout_ids is None:
        layout_ids = DEFAULT_TRAIN_LAYOUTS
    if style_ids is None:
        style_ids = DEFAULT_TRAIN_STYLES
    if has_offscreen_renderer is None:
        has_offscreen_renderer = use_camera_obs
    if camera_sizes is None:
        camera_sizes = DEFAULT_CAMERA_SIZES

    cam_keys = list(camera_map.keys())
    cam_names = [camera_map[k] for k in cam_keys]
    cam_widths = [camera_sizes.get(k, (240, 180))[0] for k in cam_keys]
    cam_heights = [camera_sizes.get(k, (240, 180))[1] for k in cam_keys]

    kwargs = dict(
        env_name=task,
        robots="Sysmic",
        controller_configs=S.controller_config(),
        camera_names=cam_names,
        camera_widths=cam_widths,
        camera_heights=cam_heights,
        layout_ids=layout_ids,
        style_ids=style_ids,
        obj_groups=obj_groups,
        exclude_obj_groups=exclude_obj_groups,
        num_distractors=num_distractors,
        control_freq=control_freq,
        horizon=horizon,
        seed=seed,
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
        use_camera_obs=use_camera_obs,
        use_object_obs=True,
        ignore_done=True,
        reward_shaping=False,
        clutter_mode=0,
    )
    if task == "SysmicPickPlaceCounter":
        kwargs["container_groups"] = container_groups
    kwargs.update(extra_kwargs)
    return robosuite.make(**kwargs)
