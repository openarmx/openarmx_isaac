"""Scene and control helpers for the OpenArmX drag-target demo (6-DoF pose IK).

The left draggable target is a small sphere at ``/World/Target`` (Move + Rotate → left TCP IK goal).
In **auto** mode the sphere is snapped each step to the scripted left goal unless the user drags it off that pose
(see :data:`LEFT_TARGET_SCRIPTED_BREAKOUT_*`), then IK follows the sphere like the purple right marker.

The right teaching marker is a single purple **Sphere** at ``/World/RightArmDragTarget``; IK tracks its world pose.
Edit it in Stage/Properties, or call :func:`set_right_drag_target_world_pose_usd` from the Isaac Sim **Script Editor**
while the demo runs. No scripted right-arm trajectories—only IK toward that marker.

Scene geometry matches the sorting-task layout: left/right white platforms, green grasp
and place zone planes (no collision), and a yellow parcel with a **single white label on the
top face** (case 1: label already facing up). The parcel spawns with independent random edge
lengths in [4.0 cm, 7.4 cm], random yaw about **world +Z**, XY uniform in the grasp zone footprint,
and Z resting on the left platform top. After reset, use :func:`apply_elbow_up_pregrasp_pose`
before IK so motion starts from a fixed elbow-up posture.
"""

from __future__ import annotations

import math
import os
import random
import re

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import schemas
from isaaclab.sim.views import XformPrimView
from isaaclab.utils.math import (
    matrix_from_euler,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_from_matrix,
    quat_inv,
    quat_mul,
    subtract_frame_transforms,
)

from openarmx_draglab.assets.openarmx import OPENARMX_BI_HIGH_PD_CFG
from openarmx_draglab.utils.workspace import clamp_positions

LEFT_ARM_JOINT_NAME_CANDIDATES = (
    [f"openarmx_left_joint{i}" for i in range(1, 8)],
    [f"openarm_left_joint{i}" for i in range(1, 8)],
)
RIGHT_ARM_JOINT_NAME_CANDIDATES = (
    [f"openarmx_right_joint{i}" for i in range(1, 8)],
    [f"openarm_right_joint{i}" for i in range(1, 8)],
)
LEFT_EE_BODY_NAME_CANDIDATES = (
    "openarmx_left_hand",
    "openarm_left_hand",
    "openarmx_left_hand_tcp",
    "openarm_left_hand_tcp",
)
RIGHT_EE_BODY_NAME_CANDIDATES = (
    "openarmx_right_hand",
    "openarm_right_hand",
    "openarmx_right_hand_tcp",
    "openarm_right_hand_tcp",
)
TARGET_PRIM_PATH = "/World/Target"
# Default prim for single-parcel helpers; multi-parcel scene uses ``/World/Parcel_{i}`` (see :data:`DELIVERY_SCENE_PARCEL_COUNT`).
PARCEL_PRIM_PATH = "/World/Parcel_0"
# How many yellow parcels are spawned in the left grasp zone (paths ``/World/Parcel_0`` …).
DELIVERY_SCENE_PARCEL_COUNT = 3


def parcel_prim_path_for_index(index: int) -> str:
    """Rigid parcel root used by :class:`~isaaclab.prims.XformPrimView` (e.g. ``/World/Parcel_0``)."""
    if index < 0 or index >= DELIVERY_SCENE_PARCEL_COUNT:
        raise IndexError(f"parcel index {index} invalid for DELIVERY_SCENE_PARCEL_COUNT={DELIVERY_SCENE_PARCEL_COUNT}")
    return f"/World/Parcel_{index}"


# Single purple sphere prim; right-arm IK reads this path (world position + orientation).
RIGHT_DRAG_TARGET_PATH = "/World/RightArmDragTarget"
# Alias kept for older prints / imports (same prim; no separate Xform/visual hierarchy).
RIGHT_DRAG_TARGET_XFORM_PATH = RIGHT_DRAG_TARGET_PATH
RIGHT_PREGRASP_MARKER_PATH = RIGHT_DRAG_TARGET_PATH
# Gray `/World/Target` and purple right IK sphere use the same visual radius (m).
DRAG_IK_TARGET_SPHERE_RADIUS_M = 0.018

# Align with openarmx_draglab_env_cfg.OpenarmxDraglabSceneCfg (single-env demo).
GRASP_ZONE_CENTER = (0.25241, 0.22193, 0.17)
PLACE_ZONE_CENTER = (0.33, -0.21, 0.17)
# When placing multiple parcels, later TCP hover XY must stay at least this far (m) from earlier recorded centers.
PLACE_ZONE_CENTER_XY_EXCLUSION_RADIUS_M = 0.055
# Grasp vs place footprints (Cuboid ``size`` uses XY + :data:`ZONE_PLANE_THICKNESS` for green markers).
GRASP_ZONE_SIZE = (0.27, 0.14, 0.03)
PLACE_ZONE_SIZE = (0.35, 0.18, 0.03)
ZONE_PLANE_THICKNESS = 0.001
GRASP_ZONE_YAW_DEG = 180.0
PLACE_ZONE_YAW_DEG = -114.898

PARCEL_DIM_MIN_M = 0.040
PARCEL_DIM_MAX_M = 0.072
# Random yaw about world +Z at spawn (rad), full rotation by default.
PARCEL_SPAWN_YAW_MAX_RAD = math.pi
# Multi-parcel scene: any two parcel centers must be at least this far apart (3D Euclidean, meters).
PARCEL_SPAWN_MIN_INTER_CENTER_DISTANCE_M = 0.095

# Auto pick: left TCP at parcel centroid XY; Z = centroid_z + parcel vertical half-extent hz + this (above top face).
GRASP_TCP_Z_ABOVE_PARCEL_TOP_M = 0.03
# Hover: TCP on centroid XY, this far **above the top face** along +world Z (meters).
GRASP_HOVER_HEIGHT_ABOVE_TOP_FACE_M = 0.115
# Legacy name (m); auto demo no longer stacks this on hover — kept for other scripts / tuning reference.
GRASP_APPROACH_Z_CLEARANCE_ABOVE_GRASP_M = 0.07
# If False (default), do **not** advance approach/descend when stagnation heuristics fire — wait for real convergence.
GRASP_AUTO_FORCE_PHASE_ON_STAGNATION = False
# Grasp yaw (top grasp, roll=-pi, pitch=0): sample this many yaws on [0, 2π) and pick lowest IK cost (see below).
GRASP_YAW_IK_COST_NUM_SAMPLES = 36
# Added to score when differential IK joint targets violate soft limits (per meter-equivalent sum of violations).
GRASP_YAW_IK_LIMIT_PENALTY = 50.0
# How to score one IK joint increment when comparing grasp yaws: "l1" ≈ sum |Δq| (motor travel proxy), "l2" = ||Δq||₂.
GRASP_YAW_IK_JOINT_METRIC = "l1"
# Descend pose contributes this fraction vs hover when scoring (hover = first-step grasp approach).
GRASP_YAW_IK_DESCEND_STEP_WEIGHT = 0.25
# If True, pick the lowest-cost candidate among those with **no** soft-limit violation on hover+descend IK;
# if every candidate violates, fall back to lowest penalized cost.
GRASP_YAW_IK_PREFER_FEASIBLE_LIMITS = True
# After grasp, for this many steps the handover IK goal Z is clamped to max(goal_z, current_ee_z) so the
# commanded pose never asks to move down in world Z (soft anti-scrape). Clears after the window.
POST_GRASP_Z_NO_DESCEND_STEPS = 100
# After grasp settles: move left TCP along +world Z by this delta (m) before commanding the fixed handover pose.
LEFT_POST_GRASP_PRE_HANDOVER_LIFT_DELTA_Z_M = 0.05
LEFT_POST_GRASP_PRE_HANDOVER_LIFT_POS_TOL_M = 0.012
LEFT_POST_GRASP_PRE_HANDOVER_LIFT_STABLE_STEPS = 8
# Physical grasp: mass + μ. Compliant contact applies to **every** pair (desk + gripper); stiff desk spring + max μ
# caused violent pre-grasp jitter — keep compliant off (0) until per-contact materials exist.
PARCEL_MASS_KG = 0.1
PARCEL_STATIC_FRICTION = 1.85
PARCEL_DYNAMIC_FRICTION = 1.65
PARCEL_RESTITUTION = 0.0
PARCEL_COMPLIANT_CONTACT_STIFFNESS = 0.0
PARCEL_COMPLIANT_CONTACT_DAMPING = 0.0
# Desk / static supports: low μ + average combine so resting parcel does not stick-slip against the platform.
DESK_STATIC_FRICTION = 0.55
DESK_DYNAMIC_FRICTION = 0.48
# Damp spurious micro-motion while sitting on the desk.
PARCEL_LINEAR_DAMPING = 2.5
PARCEL_ANGULAR_DAMPING = 0.65
PARCEL_SLEEP_THRESHOLD = 0.005
# Wider contact generation band vs finger meshes (reduces visual interpenetration).
PARCEL_CONTACT_OFFSET_M = 0.004
PARCEL_COLLISION_REST_OFFSET_M = 0.0
# After close, hold EE before lift so PhysX contacts settle (stricter → later handover start).
GRASP_PHYSICAL_CLOSE_SETTLE_STEPS = 68
# After ``GRASP_PHYSICAL_CLOSE_SETTLE_STEPS`` elapses: require parcel COM nearly stationary this many steps before
# entering ``handover`` (avoids left moving to handover pose while the box is still sliding on the pads).
GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M = 0.001
GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS = 15
# Hybrid: PhysX squeeze first; if TCP–parcel geometry looks like a good top grasp, kinematic latch for handover.
# Misaligned grasps stay dynamic → parcel can slide off (matches “夹歪带不起来”).
GRASP_KINEMATIC_CARRY_ON_QUALITY_OK = True
# Opposing handover: wider bands reduce false “no kinematic carry” when the grasp is visually valid.
GRASP_QUALITY_MAX_XY_OFFSET_M = 0.045
GRASP_QUALITY_MIN_TCP_Z_OVER_PARCEL_COM_SCALE = 0.28
GRASP_QUALITY_MIN_TCP_Z_OVER_PARCEL_COM_BIAS = 0.008
GRASP_QUALITY_MAX_TCP_Z_OVER_PARCEL_COM_SCALE = 2.55
GRASP_QUALITY_MAX_TCP_Z_OVER_PARCEL_COM_BIAS = 0.14

# Auto IK stagnation: if EE moves less than drift threshold over this interval while error stays high, advance any way.
AUTO_IK_STAGNATION_TIME_S = 2.0
AUTO_IK_STAGNATION_MAX_EE_DRIFT_M = 0.004

# Auto sequence: consecutive steps with pose error below threshold before phase advance (dt≈0.01 → ~N×10 ms).
# Hover phase used to gate on ``||ee - p_hover||`` only. When XY was almost aligned, **Z alone could still be
# ~AUTO_APPROACH_POS_ERR_M** below/above the true hover height and the state machine switched to descend → early
# top contact. Gate hover with **separate XY / Z caps** (strict Z) plus more stable steps.
# AUTO_APPROACH_POS_ERR_M: legacy combined error (m), still used for stagnation heuristics vs hover target.
AUTO_APPROACH_POS_ERR_M = 0.055
AUTO_APPROACH_MAX_XY_ERR_M = 0.032
AUTO_APPROACH_MAX_Z_ERR_M = 0.014
AUTO_APPROACH_STABLE_STEPS = 10
AUTO_DESCEND_POS_ERR_M = 0.048
AUTO_DESCEND_STABLE_STEPS = 3

# Parallel gripper inner jaw gap mapping (approximate linear map joint limits ↔ gap).
OPENARMX_GRIPPER_MAX_INNER_GAP_M = 0.088
GRASP_GRIPPER_GAP_MARGIN_M = 0.003
GRASP_GRIPPER_GAP_MIN_M = 0.012

# Fixed "elbow-up / forearm forward" seed pose for intuitive top-down reaching (rad). Same for both arms.
PREGRASP_ARM_JOINT_POS = (0.0, -0.20, 0.20, 1.57, 0.0, 0.0, 0.0)

# Left TCP at handover — **translation** (robot base / world when base aligned), **per** right grasp strategy.
# Orientation :data:`HANDOVER_LEFT_TCP_EULER_XYZ_DEG` is **shared** by all modes (intrinsic XYZ, deg).
HANDOVER_LEFT_TCP_POS_M_OPPOSING = (0.30, 0.11, 0.40)
HANDOVER_LEFT_TCP_POS_M_PERP_CHEST = (0.32, 0.09, 0.46)
HANDOVER_LEFT_TCP_POS_M_Z_MINUS = (0.32, 0.09, 0.35)
# Intrinsic Euler XYZ (deg): roll=X, pitch=Y, yaw=Z. Yaw is typically tuned in [-90°, 90°]; default 0°.
HANDOVER_LEFT_TCP_EULER_XYZ_DEG = (90.0, 0.0, 0.0)
# Legacy alias (= opposing); prefer :func:`handover_left_tcp_position_m` for mode-specific pose.
HANDOVER_LEFT_TCP_POS_M = HANDOVER_LEFT_TCP_POS_M_OPPOSING

# Initial world position for the right-arm teaching marker (Xform root); user drives full 6-DoF thereafter.
RIGHT_DRAG_TARGET_DEFAULT_POS_M = (0.26, 0.10, 0.48)

# Scripted right TCP wp1/wp2: ``parcel_com - distance * z_tool`` (world); same quaternion for both stages.
RIGHT_AUTONOMY_STAGE1_APPROACH_DISTANCE_M = 0.16
RIGHT_AUTONOMY_STAGE2_APPROACH_DISTANCE_M = 0.06
# World axis (chest → outward) used as seed for ``perp_chest`` right approach, projected onto ⊥ left approach.
RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD = (1.0, 0.0, 0.0)

# Right grasp relative to left TCP at handover (see :func:`right_tcp_quat_w_from_left_handover`).
RIGHT_GRASP_MODE_OPPOSING_LEFT = "opposing"
RIGHT_GRASP_MODE_PERPENDICULAR_CHEST = "perp_chest"
# Bottom-up grasp: +Z_tool ∥ −world Z; inner-jaw normal ∥ ±world X only (side planes ⊥ X; ±Y normal omitted—left clash).
RIGHT_GRASP_MODE_Z_MINUS_WORLD = "z_minus"

# One scripted right-hand grasp strategy per auto-relay leg (keep length in sync with :data:`DELIVERY_SCENE_PARCEL_COUNT`).
AUTO_RELAY_RIGHT_GRASP_MODES: tuple[str, ...] = (
    RIGHT_GRASP_MODE_OPPOSING_LEFT,
    RIGHT_GRASP_MODE_PERPENDICULAR_CHEST,
    RIGHT_GRASP_MODE_Z_MINUS_WORLD,
)


def _normalize_right_grasp_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m in (RIGHT_GRASP_MODE_OPPOSING_LEFT, "y_plus", "yp", "y+"):
        return RIGHT_GRASP_MODE_OPPOSING_LEFT
    if m in (RIGHT_GRASP_MODE_PERPENDICULAR_CHEST, "x_plus", "xp", "x+"):
        return RIGHT_GRASP_MODE_PERPENDICULAR_CHEST
    if m in (RIGHT_GRASP_MODE_Z_MINUS_WORLD, "z-", "zm", "bottom_grasp", "bottom"):
        return RIGHT_GRASP_MODE_Z_MINUS_WORLD
    raise ValueError(
        f"grasp_mode must be {RIGHT_GRASP_MODE_OPPOSING_LEFT!r}, {RIGHT_GRASP_MODE_PERPENDICULAR_CHEST!r}, "
        f"or {RIGHT_GRASP_MODE_Z_MINUS_WORLD!r} (aliases z-, bottom_grasp), got {mode!r}"
    )


def auto_relay_right_grasp_mode(relay_index: int) -> str:
    """Right-hand autonomy grasp mode for auto parcel relay ``relay_index`` (0-based)."""
    if relay_index < 0 or relay_index >= DELIVERY_SCENE_PARCEL_COUNT:
        raise IndexError(f"relay_index {relay_index} invalid for DELIVERY_SCENE_PARCEL_COUNT={DELIVERY_SCENE_PARCEL_COUNT}.")
    modes = AUTO_RELAY_RIGHT_GRASP_MODES
    if len(modes) != DELIVERY_SCENE_PARCEL_COUNT:
        raise RuntimeError(
            f"AUTO_RELAY_RIGHT_GRASP_MODES length {len(modes)} != DELIVERY_SCENE_PARCEL_COUNT ({DELIVERY_SCENE_PARCEL_COUNT})."
        )
    return _normalize_right_grasp_mode(modes[relay_index])


def handover_left_tcp_position_m(grasp_mode: str) -> tuple[float, float, float]:
    """Left TCP translation (m) at handover for ``grasp_mode`` (same convention as :data:`HANDOVER_LEFT_TCP_POS_M_*`)."""
    m = _normalize_right_grasp_mode(grasp_mode)
    if m == RIGHT_GRASP_MODE_Z_MINUS_WORLD:
        return HANDOVER_LEFT_TCP_POS_M_Z_MINUS
    if m == RIGHT_GRASP_MODE_PERPENDICULAR_CHEST:
        return HANDOVER_LEFT_TCP_POS_M_PERP_CHEST
    return HANDOVER_LEFT_TCP_POS_M_OPPOSING


def right_tcp_quat_w_from_left_handover(
    left_tcp_quat_w: torch.Tensor,
    grasp_mode: str,
    *,
    chest_outward_world: tuple[float, float, float] = RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD,
) -> torch.Tensor:
    """World quaternion (wxyz) for scripted right TCP from **left TCP** pose at handover.

    Rotation columns are ``+X_tool``, ``+Y_tool``, ``+Z_tool`` in world frame (``matrix_from_quat`` convention).
    ``+Z_tool`` = grip approach; ``+Y_tool`` = inner-jaw-plane normal.

    **opposing** (alias ``y_plus``): right approach opposite left (:math:`z_r=-z_\\ell`); inner normals orthogonal
    (:math:`y_r \\propto z_r \\times y_\\ell`).

    **perp_chest** (alias ``x_plus``): right approach ⊥ left, biased toward ``chest_outward_world`` projected onto
    :math:`\\perp z_\\ell`; then same inner-normal construction.

    **z_minus** (aliases ``z-``, ``bottom``): :math:`z_r = -\\hat{z}_{world}` (approach along world −Z). Inner-jaw
    normal is restricted to **∥ ±world X** (planes ⊥ world X; ±Y normal omitted—left clash). Sign vs :math:`y_\\ell`
    picks between +X and −X.
    """
    device, dtype = left_tcp_quat_w.device, left_tcp_quat_w.dtype
    mode = _normalize_right_grasp_mode(grasp_mode)
    Rl = matrix_from_quat(left_tcp_quat_w)[0]
    yl = Rl[:, 1]
    xl = Rl[:, 0]
    zl = Rl[:, 2]
    if mode == RIGHT_GRASP_MODE_Z_MINUS_WORLD:
        zr = torch.tensor((0.0, 0.0, -1.0), device=device, dtype=dtype)
        ex_w = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=dtype)
        # +Y_tool ∥ +world X or −X only (not ∥ ±Y): inner planes vertical to world X.
        yr = ex_w.clone() if float(torch.dot(ex_w, yl).item()) < 0.0 else -ex_w
        xr = torch.linalg.cross(yr, zr)
        xn = torch.linalg.norm(xr)
        if float(xn) < 1e-8:
            raise ValueError("z_minus: degenerate right frame (x_r = y_r × z_r ≈ 0).")
        xr = xr / xn
        yr = torch.linalg.cross(zr, xr)
        yr = yr / torch.linalg.norm(yr)
        Rr = torch.stack((xr, yr, zr), dim=-1).unsqueeze(0)
        return quat_from_matrix(Rr)

    if mode == RIGHT_GRASP_MODE_OPPOSING_LEFT:
        zr = -zl
    else:
        co = torch.tensor(chest_outward_world, device=device, dtype=dtype)
        dot = torch.dot(co, zl)
        zr = co - dot * zl
        zn = torch.linalg.norm(zr)
        if float(zn) < 1e-8:
            co2 = torch.tensor((0.0, 1.0, 0.0), device=device, dtype=dtype)
            zr = co2 - torch.dot(co2, zl) * zl
            zn = torch.linalg.norm(zr)
        if float(zn) < 1e-8:
            raise ValueError(
                "perp_chest: cannot resolve right approach ⊥ left approach (degenerate vs chest_outward_world)."
            )
        zr = zr / zn
    cp = torch.linalg.cross(zr, yl)
    cn = torch.linalg.norm(cp)
    if float(cn) < 1e-8:
        cp = torch.linalg.cross(zr, xl)
        cn = torch.linalg.norm(cp)
    if float(cn) < 1e-8:
        ex = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=dtype)
        cp = torch.linalg.cross(zr, ex)
        cn = torch.linalg.norm(cp)
    if float(cn) < 1e-8:
        raise ValueError("right grasp: z_r × y_l ≈ 0 (cannot orthogonally mate inner jaw normals).")
    yr = cp / cn
    xr = torch.linalg.cross(yr, zr)
    Rr = torch.stack((xr, yr, zr), dim=-1).unsqueeze(0)
    return quat_from_matrix(Rr)


def compute_right_autonomy_scripted_goals_from_parcel_and_left(
    com_xyz_m: tuple[float, float, float],
    left_tcp_quat_w: torch.Tensor,
    grasp_mode: str,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    stage1_distance_m: float | None = None,
    stage2_distance_m: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return right scripted wp1 / wp2 (world, m) and shared right TCP quaternion from parcel COM + left TCP.

    Waypoints are **on the approach line** ``COM - t * z_tool`` (TCP sits ``d`` m back from COM along −z_tool).
    So e.g. ``wp_x = com_x - d * z_tool_x``; **wp_x equals com_x only if** ``z_tool`` has no world-X component.
    For **opposing**, ``z_tool = -z_left``, so any left-approach tilt in X (typical after handover Euler) shifts wp in X
    vs COM—that is expected, not a wrong COM.
    """
    d1 = float(stage1_distance_m if stage1_distance_m is not None else RIGHT_AUTONOMY_STAGE1_APPROACH_DISTANCE_M)
    d2 = float(stage2_distance_m if stage2_distance_m is not None else RIGHT_AUTONOMY_STAGE2_APPROACH_DISTANCE_M)
    q_r = right_tcp_quat_w_from_left_handover(left_tcp_quat_w, grasp_mode)
    Rr = matrix_from_quat(q_r)[0]
    zr = Rr[:, 2]
    cx, cy, cz = (float(v) for v in com_xyz_m)
    com = torch.tensor([[cx, cy, cz]], device=device, dtype=dtype)
    wp1 = com - d1 * zr
    wp2 = com - d2 * zr
    return wp1, wp2, q_r


def parcel_com_plausible_for_right_autonomy_com(
    com_xyz: tuple[float, float, float],
    grasp_center: tuple[float, float, float],
) -> bool:
    """Reject garbage COM reads for right wp1/wp2 (wrong prim / Fabric glitch)."""
    gx, gy, gz = grasp_center
    x, y, z = com_xyz
    if z < gz - 0.12 or z > gz + 0.45:
        return False
    if math.hypot(x - gx, y - gy) > 0.52:
        return False
    return True


def compute_right_autonomy_scripted_goals_measured_left_tcp(
    robot: Articulation,
    left_ee_body_idx: int,
    parcel_view: XformPrimView,
    grasp_mode: str,
    *,
    grasp_zone_center: tuple[float, float, float],
    device: str | torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Right wp1/wp2 from live parcel COM and left TCP orientation.

    **perp_chest** / **z_minus** use **measured** :func:`robot.data.body_quat_w` at ``left_ee_body_idx`` so
    :math:`z_{\\text{right}}` matches the actual left approach.

    **opposing** uses :func:`handover_left_tcp_quat_w` (nominal handover Euler) instead of the measured quaternion:
    :math:`z_r=-z_\\ell` is extremely sensitive to a few degrees of left IK residual during ``wp1_prep`` / handover;
    that drift shifts the COM-based approach line and often lands wp1 outside a comfortable right-arm IK basin
    (regression vs older builds that implicitly tracked the commanded handover frame).
    """
    mode = _normalize_right_grasp_mode(grasp_mode)
    if mode == RIGHT_GRASP_MODE_OPPOSING_LEFT:
        left_q_w = handover_left_tcp_quat_w(device=device, dtype=dtype)
    else:
        left_q_w = robot.data.body_quat_w[:, left_ee_body_idx].clone()
    pq, _ = parcel_view.get_world_poses()
    com_l = (float(pq[0, 0].item()), float(pq[0, 1].item()), float(pq[0, 2].item()))
    if not parcel_com_plausible_for_right_autonomy_com(com_l, grasp_zone_center):
        return None
    return compute_right_autonomy_scripted_goals_from_parcel_and_left(
        com_l, left_q_w, grasp_mode, device=device, dtype=dtype
    )


RIGHT_AUTONOMY_POS_ERR_M = 0.016
RIGHT_AUTONOMY_STABLE_STEPS = 4
# Looser cap on quaternion angular error (rad) for wp1→wp2 / wp2→grip; still requires angle, not position-only.
RIGHT_AUTONOMY_ORIENT_ERR_RAD = math.radians(16.0)
# After left reaches handover: wait this long (sim time) while refreshing parcel COM **before** snapping purple to wp1.
RIGHT_AUTONOMY_WP1_MARKER_ARM_DELAY_S = 0.35
# wp1→wp2 only: slightly tighter than generic wp2/grip (:data:`RIGHT_AUTONOMY_*`); tuned vs IK noise on relay legs.
RIGHT_AUTONOMY_WP1_TO_WP2_STABLE_STEPS = 6
RIGHT_AUTONOMY_WP1_TO_WP2_POS_ERR_M = 0.015
RIGHT_AUTONOMY_WP1_TO_WP2_ORIENT_ERR_RAD = math.radians(13.0)
# Right scripted grasp: ≥2 finger links vs /World/Parcel with ||F|| ≥ min, for this many *consecutive* steps
# (in the demo, bilateral_ok also requires TCP still at wp2; tune min / steps if latch is early or late).
RIGHT_AUTONOMY_BILATERAL_PARCEL_FORCE_MIN_N = 0.2
RIGHT_AUTONOMY_BILATERAL_STABLE_STEPS = 3
# Single-finger early contact gate (unilateral): once any right finger reaches this force, handover can switch from
# left latch to that contacted right finger body while closing continues.
# Higher threshold + tighter COM gate: avoid early left detach to a single finger while squeeze is still building.
RIGHT_AUTONOMY_SINGLE_FINGER_PARCEL_FORCE_MIN_N = 0.12
# Multi-parcel relay: contact sensor matches every ``/World/Parcel_*``. Require the right TCP near the **active**
# parcel COM before contact can trigger partial latch — avoids latching a dropped box on the place desk.
RIGHT_AUTONOMY_CONTACT_PARTIAL_LATCH_MAX_EE_COM_DIST_M = 0.11
# Time-based grasp gate: after entering right grip-settle, proceed after this hold duration.
RIGHT_AUTONOMY_GRASP_HOLD_S = 1.15
# After right TCP kinematic carry locks: wait this long, then snap the purple marker to place-hover and drive the
# right arm there (while the left still opens / shifts clear).
RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S = 1.0
# Max sim steps in right ``grip_settle`` before timeout fallback (opens left; latch uses geometry heuristic if needed).
RIGHT_AUTONOMY_GRASP_CONTACT_MAX_STEPS = 500

# After right grasp + **left** open: translate **left** TCP +world Y (m) before the right arm goes to place zone.
LEFT_POST_OPEN_WORLD_Y_SHIFT_M = 0.10
# Advance to place / split when left TCP is within this **position** radius of the +Y goal (m); orientation still uses
# :data:`RIGHT_AUTONOMY_ORIENT_ERR_RAD` (same as ``right_autonomy_tcp_goal_satisfied`` but looser XY/Z translation).
LEFT_POST_Y_SHIFT_GOAL_POS_TOL_M = 0.04
# Multi-relay: ``right_wait_left_handover`` + split pick handover use this position tolerance vs nominal handover (m).
MULTI_RELAY_HANDOVER_MERGE_POS_TOL_M = 0.04
# After split arms: hold left at post-Y-shift pose this many **sim seconds** before ``to_initial`` (≈0.5 s typical).
LEFT_SPLIT_HOLD_AT_CLEAR_POSE_S = 0.5
# Right place: TCP hover height above ``PLACE_ZONE_CENTER[2]`` (green place marker plane, m). Parcel is released
# here (no separate descend phase); ``RIGHT_PLACE_DESCEND_DZ_ABOVE_ZONE_M`` is kept for legacy configs only.
RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M = 0.11
RIGHT_PLACE_DESCEND_DZ_ABOVE_ZONE_M = 0.05
# Hover orientation: inner jaw plane (+Y_tool normal) vs world horizontal — acute dihedral in [min, 90°]
# (90° = inner face vertical). Prefer 90°; if IK is infeasible, relax in steps down to min.
RIGHT_PLACE_HOVER_INNER_PLANE_MIN_TILT_DEG = 70.0
RIGHT_PLACE_HOVER_INNER_PLANE_IDEAL_DIHEDRAL_DEG = 90.0
RIGHT_PLACE_HOVER_INNER_PLANE_RELAX_STEP_DEG = 2.0
RIGHT_PLACE_HOVER_IK_YAW_SAMPLES = 36
# In :func:`pick_right_place_hover_and_descend_goals`, add ``weight * quat_error(candidate, ref_tcp_quat_w)`` to the
# one-step IK motion cost. Grasp modes like *opposing* end with tool +Z not aligned with world −Z; the place family
# forces +Z≈−world Z, so many yaws are IK-feasible with similar joint motion but very different wrist twist. Without
# this term the solver can pick an arbitrary yaw → sudden pitch/roll when the purple marker switches to the place goal.
RIGHT_PLACE_HOVER_IK_REF_QUAT_WEIGHT = 3.0
# XY search offsets (m) around ``PLACE_ZONE_CENTER`` for reachable hover (IK cost pick).
RIGHT_PLACE_HOVER_XY_OFFSETS_M: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.03, 0.0),
    (0.03, 0.0),
    (0.0, -0.02),
    (0.0, 0.02),
    (-0.06, 0.0),
    (0.06, 0.0),
    (-0.03, -0.02),
    (0.03, 0.02),
)
RIGHT_PLACE_HOVER_IK_DESCEND_STEP_WEIGHT = 0.3
# Sim steps to keep arms after opening gripper at place pose before switching to manual right-marker mode.
RIGHT_PLACE_RELEASE_SETTLE_STEPS = 30
# After release settle: right TCP goal moves +world Z by this offset before homing (then :func:`scripted_right_drag_marker_goal_for_auto_phase` home phase).
RIGHT_PLACE_POST_RELEASE_LIFT_DELTA_Z_M = 0.10
# Gate ``right_place_post_release_lift`` → ``right_go_home``: position-only vs lift marker. Kept loose so the arm
# need not fully settle on the +Z lift goal — once TCP is “roughly” at the lifted pose, advance to homing.
RIGHT_PLACE_POST_RELEASE_LIFT_POS_ERR_M = 0.06
RIGHT_PLACE_POST_RELEASE_LIFT_STABLE_STEPS = 2
# Place hover/descend: looser than :data:`RIGHT_AUTONOMY_POS_ERR_M` because pose IK was replaced by position-only IK.
RIGHT_PLACE_POS_ERR_M = 0.08
RIGHT_PLACE_POS_STABLE_STEPS = 2
# Hover: when right TCP is within this distance of the **purple marker** world position (post-sync = IK goal) for
# this many consecutive sim steps, open gripper and unbind parcel (no orientation gate).
# Slightly looser than before: easier / sooner open after place hover (TCP vs purple IK goal).
RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_POS_M = 0.009
RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_CONSEC_STEPS = 3
# If still not triggered, force open after this many hover steps when TCP is within ``..._FALLBACK_POS_M`` of marker.
RIGHT_PLACE_HOVER_RELEASE_FALLBACK_AFTER_STEPS = 320
RIGHT_PLACE_HOVER_RELEASE_FALLBACK_POS_M = 0.055

# Auto mode: scripted phases call :func:`sync_right_pregrasp_marker` each step. If the purple marker is moved
# (Stage Move / Properties / Script Editor) away from that scripted pose for this many consecutive steps, stop
# syncing so :func:`step_right_arm_follow_drag_target` follows the user — right TCP goal is full 6-DoF from the sphere.
# ``script_phase_age`` must be ≥2 before we evaluate (avoids a false trigger on the first step after a phase change).
RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_POS_M = 0.018
RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_ROT_RAD = math.radians(18.0)
RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_HOLD_STEPS = 3

# Auto mode: gray ``/World/Target`` is synced to the scripted left IK goal each step. If the user drags it off that
# pose (same idea as :data:`RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_*`), stop syncing; left arm tracks the sphere via IK.
LEFT_TARGET_SCRIPTED_BREAKOUT_POS_M = 0.018
LEFT_TARGET_SCRIPTED_BREAKOUT_ROT_RAD = math.radians(18.0)
LEFT_TARGET_SCRIPTED_BREAKOUT_HOLD_STEPS = 3


def tcp_quat_w_from_intrinsic_xyz_euler_deg(
    euler_xyz_deg: tuple[float, float, float],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """World quaternion (wxyz) from intrinsic **XYZ** Euler angles in degrees (roll=X, pitch=Y, yaw=Z).

    Uses :func:`quat_from_euler_xyz` (body-fixed / Tait–Bryan style). For **world-fixed** X→Y→Z use
    :func:`tcp_quat_w_from_world_fixed_axes_xyz_deg` instead.
    """
    rx, ry, rz = (math.radians(v) for v in euler_xyz_deg)
    roll = torch.tensor([rx], device=device, dtype=dtype)
    pitch = torch.tensor([ry], device=device, dtype=dtype)
    yaw = torch.tensor([rz], device=device, dtype=dtype)
    return quat_from_euler_xyz(roll, pitch, yaw)


def tcp_quat_w_from_world_fixed_axes_xyz_deg(
    rx_deg: float,
    ry_deg: float,
    rz_deg: float,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """World quaternion (wxyz): rotations about **fixed world +X, +Y, +Z**, applied in order X → Y → Z.

    Equivalent rotation matrix ``R = Rz(rz) @ Ry(ry) @ Rx(rx)`` on column vectors.
    """
    rx = torch.tensor([math.radians(rx_deg)], device=device, dtype=dtype)
    ry = torch.tensor([math.radians(ry_deg)], device=device, dtype=dtype)
    rz = torch.tensor([math.radians(rz_deg)], device=device, dtype=dtype)
    # Intrinsic ZYX with angles (z, y, x) yields Rz @ Ry @ Rx (see :func:`matrix_from_euler` docstring).
    euler_zyx = torch.cat([rz, ry, rx], dim=-1).unsqueeze(0)
    rot = matrix_from_euler(euler_zyx, "ZYX")
    return quat_from_matrix(rot)


def handover_left_tcp_quat_w(*, device: str | torch.device, dtype: torch.dtype) -> torch.Tensor:
    """World quaternion (wxyz) for :data:`HANDOVER_LEFT_TCP_EULER_XYZ_DEG` (intrinsic XYZ)."""
    return tcp_quat_w_from_intrinsic_xyz_euler_deg(HANDOVER_LEFT_TCP_EULER_XYZ_DEG, device=device, dtype=dtype)


def _rot_x_matrix(beta_rad: float, *, device: str | torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Right-handed rotation about +X by ``beta_rad``; shape ``(3, 3)`` (columns = image of world basis)."""
    cb = math.cos(beta_rad)
    sb = math.sin(beta_rad)
    z = torch.zeros((), device=device, dtype=dtype)
    o = torch.ones((), device=device, dtype=dtype)
    col_x = torch.stack((o, z, z))
    col_y = torch.stack((z, torch.tensor(cb, device=device, dtype=dtype), torch.tensor(sb, device=device, dtype=dtype)))
    col_z = torch.stack((z, torch.tensor(-sb, device=device, dtype=dtype), torch.tensor(cb, device=device, dtype=dtype)))
    return torch.stack((col_x, col_y, col_z), dim=-1)


def right_tcp_quat_w_place_hover_inner_plane_dihedral(
    yaw_xy_rad: float,
    inner_plane_vs_horizontal_dihedral_deg: float,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """World quat (wxyz): ``+Z_tool ≈ -world Z`` (down); inner-jaw plane tilt vs horizontal = ``dihedral_deg``.

    At ``dihedral_deg = 90`` (default ideal), ``+Y_tool`` lies in world XY (jaw plane vertical). Tilting is implemented
    as ``R_ideal(yaw) @ Rx(beta)`` with ``beta = 90° - dihedral`` so larger dihedral ⇒ smaller tilt from vertical.
    ``yaw_xy_rad`` spins the nominal heading in XY for IK cost search.
    """
    c = math.cos(yaw_xy_rad)
    s = math.sin(yaw_xy_rad)
    xr = torch.tensor([[-s, c, 0.0]], device=device, dtype=dtype).squeeze(0)
    yr = torch.tensor([[c, s, 0.0]], device=device, dtype=dtype).squeeze(0)
    zr = torch.tensor([[0.0, 0.0, -1.0]], device=device, dtype=dtype).squeeze(0)
    R_ideal = torch.stack((xr, yr, zr), dim=-1)
    beta = math.radians(90.0 - float(inner_plane_vs_horizontal_dihedral_deg))
    R_rx = _rot_x_matrix(beta, device=device, dtype=dtype)
    R = R_ideal @ R_rx
    return quat_from_matrix(R.unsqueeze(0))


def right_tcp_quat_w_place_hover_vertical_inner_plane(
    yaw_xy_rad: float,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Same as :func:`right_tcp_quat_w_place_hover_inner_plane_dihedral` at ``90°`` (inner face vertical)."""
    return right_tcp_quat_w_place_hover_inner_plane_dihedral(
        yaw_xy_rad,
        RIGHT_PLACE_HOVER_INNER_PLANE_IDEAL_DIHEDRAL_DEG,
        device=device,
        dtype=dtype,
    )


def place_hover_inner_plane_vs_horizontal_dihedral_deg(quat_w: torch.Tensor) -> float:
    """Acute angle (deg) between inner-jaw plane (+Y_tool) and world horizontal (normal +Z)."""
    R = matrix_from_quat(quat_w)[0]
    y_axis_w = R[:, 1]
    ez = torch.tensor([0.0, 0.0, 1.0], device=y_axis_w.device, dtype=y_axis_w.dtype)
    dot = float(torch.abs(torch.dot(y_axis_w, ez)).item())
    dot = max(0.0, min(1.0, dot))
    return float(math.degrees(math.acos(dot)))


def _clamp_xy_to_place_footprint(px: float, py: float) -> tuple[float, float]:
    cx, cy, _ = PLACE_ZONE_CENTER
    half_x = float(PLACE_ZONE_SIZE[0]) * 0.45
    half_y = float(PLACE_ZONE_SIZE[1]) * 0.45
    return max(cx - half_x, min(cx + half_x, px)), max(cy - half_y, min(cy + half_y, py))


def _place_xy_inside_exclusion_disk(
    px: float, py: float, exclude_xy_centers: list[tuple[float, float]], radius_m: float
) -> bool:
    """True if ``(px,py)`` lies within ``radius_m`` of any prior placement center (XY only)."""
    if radius_m <= 0.0 or not exclude_xy_centers:
        return False
    r2 = float(radius_m) ** 2
    for ax, ay in exclude_xy_centers:
        dx = px - ax
        dy = py - ay
        if dx * dx + dy * dy < r2:
            return True
    return False


def _extended_right_place_hover_xy_offsets_m(*, use_extra_random: bool) -> list[tuple[float, float]]:
    """Grid + optional random offsets in the place footprint (for IK search / exclusion sampling)."""
    out: list[tuple[float, float]] = list(RIGHT_PLACE_HOVER_XY_OFFSETS_M)
    if not use_extra_random:
        return out
    half_x = float(PLACE_ZONE_SIZE[0]) * 0.42
    half_y = float(PLACE_ZONE_SIZE[1]) * 0.42
    for _ in range(72):
        out.append((random.uniform(-half_x, half_x), random.uniform(-half_y, half_y)))
    return out


def pick_right_place_hover_and_descend_goals(
    robot: Articulation,
    ik_controller_right: DifferentialIKController,
    right_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    *,
    ref_tcp_quat_w: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
    place_xy_exclude_centers: list[tuple[float, float]] | None = None,
    place_xy_exclude_radius_m: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-frame TCP goal above the place zone (XY clamped + optional offsets).

    Picks orientation so the inner-jaw plane (+Y_tool vs horizontal) has dihedral angle in
    ``[RIGHT_PLACE_HOVER_INNER_PLANE_MIN_TILT_DEG, 90°]``, preferring **90°** and relaxing in
    :data:`RIGHT_PLACE_HOVER_INNER_PLANE_RELAX_STEP_DEG` steps only if no soft-limit-feasible IK target is found at a
    tighter angle. Yaw (spin about nominal down axis) and XY samples minimize one-step differential IK joint motion
    plus :data:`RIGHT_PLACE_HOVER_IK_REF_QUAT_WEIGHT` times quaternion distance to ``ref_tcp_quat_w`` (same metric /
    limit penalty as grasp yaw search).

    Returns ``(hover, hover, quat)``; the second tensor duplicates ``hover`` for legacy ``hover, descend, quat`` unpack.
    """
    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, right_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, right_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    lower = robot.data.soft_joint_pos_limits[:, right_joint_ids, 0]
    upper = robot.data.soft_joint_pos_limits[:, right_joint_ids, 1]
    metric = str(GRASP_YAW_IK_JOINT_METRIC).lower()
    lim_pen = float(GRASP_YAW_IK_LIMIT_PENALTY)

    def _joint_motion(delta: torch.Tensor) -> float:
        if metric == "l1":
            return float(torch.sum(torch.abs(delta)).item())
        return float(torch.norm(delta).item())

    def _one_pose_breakdown(
        target_pos_w: torch.Tensor, target_quat_w: torch.Tensor
    ) -> tuple[float, float, float]:
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            target_pos_w,
            target_quat_w,
        )
        pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
        ik_controller_right.set_command(pose_command_b)
        joint_des = ik_controller_right.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
        delta = joint_des - joint_pos
        motion = _joint_motion(delta)
        viol = torch.relu(joint_des - upper) + torch.relu(lower - joint_des)
        viol_sum = float(viol.sum().item())
        penalized = motion + lim_pen * viol_sum
        return penalized, viol_sum, motion

    cx, cy, cz = PLACE_ZONE_CENTER
    hover_z = cz + float(RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M)
    n_yaw = max(4, int(RIGHT_PLACE_HOVER_IK_YAW_SAMPLES))
    excl = place_xy_exclude_centers or []
    excl_r = float(place_xy_exclude_radius_m)
    use_excl = excl_r > 0.0 and len(excl) > 0
    xy_offsets = _extended_right_place_hover_xy_offsets_m(use_extra_random=use_excl)

    def _xy_candidate_ok(px: float, py: float) -> bool:
        return not _place_xy_inside_exclusion_disk(px, py, excl, excl_r)

    d_hi = float(RIGHT_PLACE_HOVER_INNER_PLANE_IDEAL_DIHEDRAL_DEG)
    d_lo = float(RIGHT_PLACE_HOVER_INNER_PLANE_MIN_TILT_DEG)
    d_step = max(0.5, float(RIGHT_PLACE_HOVER_INNER_PLANE_RELAX_STEP_DEG))
    dihedral_levels: list[float] = []
    d = d_hi
    while d > d_lo + 1e-6:
        dihedral_levels.append(d)
        d -= d_step
    if not dihedral_levels or dihedral_levels[-1] > d_lo + 1e-6:
        dihedral_levels.append(d_lo)

    w_ref = float(RIGHT_PLACE_HOVER_IK_REF_QUAT_WEIGHT)

    def _ori_dist_rad(q_w: torch.Tensor) -> float:
        return float(quat_error_magnitude(q_w, ref_tcp_quat_w).reshape(-1)[0].item())

    best_hover: torch.Tensor | None = None
    best_quat: torch.Tensor | None = None
    best_d_used: float | None = None
    best_motion: float | None = None

    for d_deg in dihedral_levels:
        best_score_here = float("inf")
        best_motion_here = float("inf")
        best_h: torch.Tensor | None = None
        best_q: torch.Tensor | None = None
        for dx, dy in xy_offsets:
            px, py = _clamp_xy_to_place_footprint(cx + float(dx), cy + float(dy))
            if use_excl and not _xy_candidate_ok(px, py):
                continue
            hover = torch.tensor([[px, py, hover_z]], device=device, dtype=dtype)
            for k in range(n_yaw):
                yaw = (k / float(n_yaw)) * (2.0 * math.pi)
                q_w = right_tcp_quat_w_place_hover_inner_plane_dihedral(
                    yaw, d_deg, device=device, dtype=dtype
                )
                _pen, viol_sum, motion = _one_pose_breakdown(hover, q_w)
                if viol_sum < 1e-9:
                    score = float(motion) + w_ref * _ori_dist_rad(q_w)
                    if score < best_score_here:
                        best_score_here = score
                        best_motion_here = float(motion)
                        best_h = hover.clone()
                        best_q = q_w.clone()
        if best_h is not None and best_q is not None:
            best_hover, best_quat = best_h, best_q
            best_d_used = d_deg
            best_motion = best_motion_here
            break

    if best_hover is None or best_quat is None:
        best_cand: tuple[float, float, torch.Tensor, torch.Tensor] | None = None
        for d_deg in dihedral_levels:
            for dx, dy in xy_offsets:
                px, py = _clamp_xy_to_place_footprint(cx + float(dx), cy + float(dy))
                if use_excl and not _xy_candidate_ok(px, py):
                    continue
                hover = torch.tensor([[px, py, hover_z]], device=device, dtype=dtype)
                for k in range(n_yaw):
                    yaw = (k / float(n_yaw)) * (2.0 * math.pi)
                    q_w = right_tcp_quat_w_place_hover_inner_plane_dihedral(
                        yaw, d_deg, device=device, dtype=dtype
                    )
                    pen, _viol_sum, _m = _one_pose_breakdown(hover, q_w)
                    pen = float(pen) + w_ref * _ori_dist_rad(q_w)
                    cand = (pen, -float(d_deg), hover.clone(), q_w.clone())
                    if best_cand is None or cand[0:2] < best_cand[0:2]:
                        best_cand = cand
        if best_cand is None and use_excl:
            print(
                "[WARN] Right place hover: no XY sample satisfied placement exclusion — "
                "retrying search without XY exclusion (may crowd prior parcels)."
            )
            for d_deg in dihedral_levels:
                for dx, dy in _extended_right_place_hover_xy_offsets_m(use_extra_random=True):
                    px, py = _clamp_xy_to_place_footprint(cx + float(dx), cy + float(dy))
                    hover = torch.tensor([[px, py, hover_z]], device=device, dtype=dtype)
                    for k in range(n_yaw):
                        yaw = (k / float(n_yaw)) * (2.0 * math.pi)
                        q_w = right_tcp_quat_w_place_hover_inner_plane_dihedral(
                            yaw, d_deg, device=device, dtype=dtype
                        )
                        pen, _viol_sum, _m = _one_pose_breakdown(hover, q_w)
                        pen = float(pen) + w_ref * _ori_dist_rad(q_w)
                        cand = (pen, -float(d_deg), hover.clone(), q_w.clone())
                        if best_cand is None or cand[0:2] < best_cand[0:2]:
                            best_cand = cand
        if best_cand is None:
            px, py = _clamp_xy_to_place_footprint(cx, cy)
            best_hover = torch.tensor([[px, py, hover_z]], device=device, dtype=dtype)
            best_quat = ref_tcp_quat_w.clone()
            best_d_used = float("nan")
            best_motion = None
            print(
                "[WARN] Right place hover: empty search grid — using reference TCP orientation; "
                "inner-plane tilt not optimized."
            )
        else:
            _pen, neg_d, best_hover, best_quat = best_cand
            best_d_used = -neg_d
            best_motion = None
            print(
                "[WARN] Right place hover: no IK target inside soft joint limits at any dihedral/yaw/XY sample; "
                f"using lowest-penalty pose (dihedral target ≈ {best_d_used:.1f}°). Gripper tilt may be suboptimal."
            )

    assert best_hover is not None and best_quat is not None
    meas_deg = place_hover_inner_plane_vs_horizontal_dihedral_deg(best_quat)
    px, py = float(best_hover[0, 0].item()), float(best_hover[0, 1].item())
    feas = best_motion is not None
    d_sched = "n/a" if best_d_used is None or math.isnan(float(best_d_used)) else f"{float(best_d_used):.1f}"
    motion_s = f"{best_motion:.4f}" if best_motion is not None else "n/a"
    print(
        f"[INFO] Right place goal (hover + release height): xy=({px:.3f},{py:.3f}) m, z={hover_z:.3f} m "
        f"(Δz above zone center = {RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M:.2f} m). "
        f"Inner-jaw vs horizontal dihedral: scheduled={d_sched}°, measured≈{meas_deg:.1f}° "
        f"(IK={'feasible' if feas else 'penalized_fallback'}, motion={motion_s})."
    )
    return best_hover, best_hover.clone(), best_quat


def right_autonomy_tcp_goal_satisfied(
    ee_pos_w: torch.Tensor,
    ee_quat_w: torch.Tensor,
    goal_pos_w: torch.Tensor,
    goal_quat_w: torch.Tensor,
) -> bool:
    """True when right TCP is within :data:`RIGHT_AUTONOMY_POS_ERR_M` and :data:`RIGHT_AUTONOMY_ORIENT_ERR_RAD`."""
    if torch.norm(ee_pos_w - goal_pos_w).item() >= RIGHT_AUTONOMY_POS_ERR_M:
        return False
    d_rot = float(quat_error_magnitude(ee_quat_w, goal_quat_w).reshape(-1)[0].item())
    return d_rot < RIGHT_AUTONOMY_ORIENT_ERR_RAD


def right_autonomy_tcp_goal_satisfied_tol(
    ee_pos_w: torch.Tensor,
    ee_quat_w: torch.Tensor,
    goal_pos_w: torch.Tensor,
    goal_quat_w: torch.Tensor,
    *,
    pos_tol_m: float,
    orient_tol_rad: float,
) -> bool:
    """Like :func:`right_autonomy_tcp_goal_satisfied` but with explicit translational / rotational caps."""
    if torch.norm(ee_pos_w - goal_pos_w).item() >= float(pos_tol_m):
        return False
    d_rot = float(quat_error_magnitude(ee_quat_w, goal_quat_w).reshape(-1)[0].item())
    return d_rot < float(orient_tol_rad)


def left_post_y_shift_goal_satisfied(
    ee_pos_w: torch.Tensor,
    ee_quat_w: torch.Tensor,
    goal_pos_w: torch.Tensor,
    goal_quat_w: torch.Tensor,
) -> bool:
    """+world Y clearance: position within :data:`LEFT_POST_Y_SHIFT_GOAL_POS_TOL_M`, orientation autonomy cap."""
    if torch.norm(ee_pos_w - goal_pos_w).item() >= float(LEFT_POST_Y_SHIFT_GOAL_POS_TOL_M):
        return False
    d_rot = float(quat_error_magnitude(ee_quat_w, goal_quat_w).reshape(-1)[0].item())
    return d_rot < RIGHT_AUTONOMY_ORIENT_ERR_RAD


def right_autonomy_tcp_position_goal_satisfied(ee_pos_w: torch.Tensor, goal_pos_w: torch.Tensor) -> bool:
    """True when TCP world position is within :data:`RIGHT_AUTONOMY_POS_ERR_M` (orientation ignored)."""
    return torch.norm(ee_pos_w - goal_pos_w).item() < RIGHT_AUTONOMY_POS_ERR_M


def right_place_tcp_position_goal_satisfied(ee_pos_w: torch.Tensor, goal_pos_w: torch.Tensor) -> bool:
    """True when TCP world position is within :data:`RIGHT_PLACE_POS_ERR_M` (legacy place checks)."""
    return torch.norm(ee_pos_w - goal_pos_w).item() < RIGHT_PLACE_POS_ERR_M


def right_place_post_release_lift_tcp_goal_satisfied(ee_pos_w: torch.Tensor, goal_pos_w: torch.Tensor) -> bool:
    """True when right TCP world position reached the post-release lift marker (orientation ignored)."""
    return torch.norm(ee_pos_w - goal_pos_w).item() < float(RIGHT_PLACE_POST_RELEASE_LIFT_POS_ERR_M)


# Populated in :func:`_spawn_sorting_scene_props` (path → half extents). Active path selects :func:`get_demo_parcel_half_extents`.
_DEMO_PARCEL_HALF_EXTENTS_BY_PATH: dict[str, tuple[float, float, float]] = {}
_ACTIVE_DEMO_PARCEL_PRIM_PATH: str = PARCEL_PRIM_PATH


def set_active_demo_parcel_prim_path(prim_path: str) -> None:
    """Select which spawned parcel :func:`get_demo_parcel_half_extents` refers to (multi-parcel runs)."""
    global _ACTIVE_DEMO_PARCEL_PRIM_PATH
    if prim_path not in _DEMO_PARCEL_HALF_EXTENTS_BY_PATH:
        raise KeyError(f"No spawned parcel registered at {prim_path!r}.")
    _ACTIVE_DEMO_PARCEL_PRIM_PATH = prim_path


# Left white desk (must match translation/size used in _spawn_sorting_scene_props) for resting height.
LEFT_PLATFORM_TRANSLATION = (0.33, 0.41, 0.085)
LEFT_PLATFORM_SIZE = (0.62, 0.62, 0.16)


def _quat_z_yaw_deg(yaw_deg: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for rotation about +Z by yaw (degrees)."""
    half = math.radians(yaw_deg) * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _quat_z_yaw_rad(yaw_rad: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for rotation about +Z by yaw (radians)."""
    half = yaw_rad * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _left_platform_top_surface_z() -> float:
    """World Z of the top face of the left (grasp) platform cuboid."""
    cz = LEFT_PLATFORM_TRANSLATION[2]
    hz = LEFT_PLATFORM_SIZE[2] * 0.5
    return cz + hz


def _random_parcel_dimensions_m() -> tuple[float, float, float]:
    """Independent uniform edge lengths in [PARCEL_DIM_MIN_M, PARCEL_DIM_MAX_M]."""
    lo, hi = PARCEL_DIM_MIN_M, PARCEL_DIM_MAX_M
    return (random.uniform(lo, hi), random.uniform(lo, hi), random.uniform(lo, hi))


def _sample_parcel_translation_in_grasp_zone(parcel_half_height: float) -> tuple[float, float, float]:
    """Uniform XY in grasp rectangle; Z so parcel bottom rests on left platform top."""
    cx, cy, _ = GRASP_ZONE_CENTER
    sx, sy = GRASP_ZONE_SIZE[0], GRASP_ZONE_SIZE[1]
    yaw_rad = math.radians(GRASP_ZONE_YAW_DEG)
    ox = (random.random() - 0.5) * sx
    oy = (random.random() - 0.5) * sy
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = cx + c * ox - s * oy
    wy = cy + s * ox + c * oy
    z_center = _left_platform_top_surface_z() + parcel_half_height
    return (wx, wy, z_center)


def _horizontal_footprint_radius_m(hx: float, hy: float) -> float:
    """Conservative XY clearance radius from cuboid center (yaw about +Z, half-extents ``hx,hy``)."""
    return float(math.hypot(hx, hy))


def _resolve_parcel_vertical_stack_z_center(
    wx: float,
    wy: float,
    hx: float,
    hy: float,
    hz: float,
    z_center: float,
    placed: list[dict[str, float]],
    *,
    margin_m: float = 0.004,
) -> float:
    """Raise COM Z so this parcel does not overlap existing ones in XY (stack on top when columns collide)."""
    r_xy = _horizontal_footprint_radius_m(hx, hy)
    z_c = z_center
    for _ in range(32):
        z_lo = z_c - hz
        z_hi = z_c + hz
        max_top: float | None = None
        for e in placed:
            dxy = math.hypot(wx - e["cx"], wy - e["cy"])
            if dxy >= r_xy + e["r_xy"] + margin_m:
                continue
            if z_hi <= e["z_lo"] - margin_m or z_lo >= e["z_hi"] + margin_m:
                continue
            top_e = e["z_hi"]
            max_top = top_e if max_top is None else max(max_top, top_e)
        if max_top is None:
            return z_c
        z_c = max_top + margin_m + hz
    return z_c


def _parcel_feasible_vs_placed(
    wx: float,
    wy: float,
    z_c: float,
    hx: float,
    hy: float,
    hz: float,
    placed: list[dict[str, float]],
    *,
    margin_m: float = 0.004,
) -> bool:
    """False if axis-aligned Z slabs overlap in world while XY footprints are closer than conservative radii."""
    r_xy = _horizontal_footprint_radius_m(hx, hy)
    z_lo, z_hi = z_c - hz, z_c + hz
    for e in placed:
        dxy = math.hypot(wx - e["cx"], wy - e["cy"])
        if dxy >= r_xy + e["r_xy"] + margin_m:
            continue
        if z_hi <= e["z_lo"] - margin_m or z_lo >= e["z_hi"] + margin_m:
            continue
        return False
    return True


def _parcel_spawn_min_inter_center_distance_ok(
    wx: float,
    wy: float,
    wz: float,
    placed: list[dict[str, float]],
    *,
    min_dist_m: float,
) -> bool:
    """True if candidate center is at least ``min_dist_m`` from every already-placed parcel center (3D)."""
    min_d2 = float(min_dist_m) ** 2
    for e in placed:
        cz = 0.5 * (e["z_lo"] + e["z_hi"])
        dx = wx - e["cx"]
        dy = wy - e["cy"]
        dz = wz - cz
        if dx * dx + dy * dy + dz * dz < min_d2:
            return False
    return True


def _resolve_arm_joint_names(
    candidates: tuple[list[str], ...], robot: Articulation
) -> list[str]:
    for candidate_names in candidates:
        if all(name in robot.joint_names for name in candidate_names):
            return list(candidate_names)
    raise ValueError(f"Failed to resolve arm joint names. Available: {robot.joint_names}")


def _finger_joint_ids(robot: Articulation, side: str) -> list[int]:
    patterns = (
        re.compile(rf"openarmx_{side}_finger_joint.*"),
        re.compile(rf"openarm_{side}_finger_joint.*"),
    )
    for pattern in patterns:
        ids = [i for i, n in enumerate(robot.joint_names) if pattern.fullmatch(n)]
        if ids:
            return ids
    return []


def apply_elbow_up_pregrasp_pose(robot: Articulation) -> None:
    """Hard-coded dual-arm posture before IK: elbows forward/up for top-down workspace; grippers open."""
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(robot.data.default_joint_vel)

    left_names = _resolve_arm_joint_names(LEFT_ARM_JOINT_NAME_CANDIDATES, robot)
    right_names = _resolve_arm_joint_names(RIGHT_ARM_JOINT_NAME_CANDIDATES, robot)
    for i in range(7):
        li = robot.joint_names.index(left_names[i])
        ri = robot.joint_names.index(right_names[i])
        joint_pos[:, li] = float(PREGRASP_ARM_JOINT_POS[i])
        joint_pos[:, ri] = float(PREGRASP_ARM_JOINT_POS[i])

    for side in ("left", "right"):
        ids = _finger_joint_ids(robot, side)
        if ids:
            joint_pos[:, ids] = robot.data.soft_joint_pos_limits[:, ids, 1].clone()

    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)


def _spawn_sorting_scene_props() -> None:
    """Platforms, zone markers, parcel (rigid body), white label decal on the top (+local Z) face."""
    # White platforms under grasp / place areas (static collision).
    desk_mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=DESK_STATIC_FRICTION,
        dynamic_friction=DESK_DYNAMIC_FRICTION,
        restitution=0.0,
        friction_combine_mode="average",
    )
    left_platform_cfg = sim_utils.CuboidCfg(
        size=LEFT_PLATFORM_SIZE,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=desk_mat,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.84, 0.84, 0.86)),
    )
    left_platform_cfg.func("/World/LeftPlatform", left_platform_cfg, translation=LEFT_PLATFORM_TRANSLATION)

    right_platform_cfg = sim_utils.CuboidCfg(
        size=(0.62, 0.62, 0.16),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=desk_mat,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.84, 0.84, 0.86)),
    )
    right_platform_cfg.func("/World/RightPlatform", right_platform_cfg, translation=(0.462, -0.34, 0.085))

    # Green thin planes (visual only, no collision).
    grasp_vis_cfg = sim_utils.CuboidCfg(
        size=(GRASP_ZONE_SIZE[0], GRASP_ZONE_SIZE[1], ZONE_PLANE_THICKNESS),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), opacity=1.0),
    )
    grasp_vis_cfg.func(
        "/World/GraspRegion",
        grasp_vis_cfg,
        translation=GRASP_ZONE_CENTER,
        orientation=_quat_z_yaw_deg(GRASP_ZONE_YAW_DEG),
    )

    place_vis_cfg = sim_utils.CuboidCfg(
        size=(PLACE_ZONE_SIZE[0], PLACE_ZONE_SIZE[1], ZONE_PLANE_THICKNESS),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), opacity=1.0),
    )
    place_vis_cfg.func(
        "/World/PlaceRegion",
        place_vis_cfg,
        translation=PLACE_ZONE_CENTER,
        orientation=_quat_z_yaw_deg(PLACE_ZONE_YAW_DEG),
    )

    # Yellow parcels with physics: random size / yaw / XY; XY collision → stack higher (no interpenetration).
    global _DEMO_PARCEL_HALF_EXTENTS_BY_PATH
    _DEMO_PARCEL_HALF_EXTENTS_BY_PATH = {}
    placed: list[dict[str, float]] = []
    label_mat_cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), opacity=1.0)
    label_mat_cfg.func("/World/Looks/ParcelLabel", label_mat_cfg)
    for parcel_index in range(DELIVERY_SCENE_PARCEL_COUNT):
        prim_path = parcel_prim_path_for_index(parcel_index)
        spawned = False
        for _attempt in range(400):
            parcel_dx, parcel_dy, parcel_dz = _random_parcel_dimensions_m()
            hx, hy, hz = parcel_dx * 0.5, parcel_dy * 0.5, parcel_dz * 0.5
            wx, wy, wz0 = _sample_parcel_translation_in_grasp_zone(hz)
            wz = _resolve_parcel_vertical_stack_z_center(wx, wy, hx, hy, hz, wz0, placed)
            if not _parcel_feasible_vs_placed(wx, wy, wz, hx, hy, hz, placed):
                continue
            if not _parcel_spawn_min_inter_center_distance_ok(
                wx, wy, wz, placed, min_dist_m=PARCEL_SPAWN_MIN_INTER_CENTER_DISTANCE_M
            ):
                continue
            parcel_yaw = random.uniform(-PARCEL_SPAWN_YAW_MAX_RAD, PARCEL_SPAWN_YAW_MAX_RAD)
            parcel_orient = _quat_z_yaw_rad(parcel_yaw)
            parcel_cfg = sim_utils.CuboidCfg(
                activate_contact_sensors=True,
                size=(parcel_dx, parcel_dy, parcel_dz),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=32,
                    solver_velocity_iteration_count=8,
                    max_angular_velocity=250.0,
                    max_linear_velocity=50.0,
                    max_depenetration_velocity=6.0,
                    disable_gravity=False,
                    linear_damping=PARCEL_LINEAR_DAMPING,
                    angular_damping=PARCEL_ANGULAR_DAMPING,
                    sleep_threshold=PARCEL_SLEEP_THRESHOLD,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=PARCEL_MASS_KG),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=PARCEL_CONTACT_OFFSET_M,
                    rest_offset=PARCEL_COLLISION_REST_OFFSET_M,
                ),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=PARCEL_STATIC_FRICTION,
                    dynamic_friction=PARCEL_DYNAMIC_FRICTION,
                    restitution=PARCEL_RESTITUTION,
                    friction_combine_mode="average",
                    compliant_contact_stiffness=PARCEL_COMPLIANT_CONTACT_STIFFNESS,
                    compliant_contact_damping=PARCEL_COMPLIANT_CONTACT_DAMPING,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.52, 0.06), opacity=1.0),
            )
            parcel_xyz = (wx, wy, wz)
            parcel_cfg.func(prim_path, parcel_cfg, translation=parcel_xyz, orientation=parcel_orient)
            _DEMO_PARCEL_HALF_EXTENTS_BY_PATH[prim_path] = (hx, hy, hz)
            half_z = parcel_dz * 0.5
            thin = 0.001
            decal_path = f"{prim_path}/geometry/label_decal"
            sim_utils.create_prim(
                decal_path,
                "Cube",
                translation=(0.0, 0.0, half_z + thin * 0.5),
                scale=(parcel_dx, parcel_dy, thin),
                attributes={"size": 1.0},
            )
            schemas.define_collision_properties(
                decal_path,
                schemas.CollisionPropertiesCfg(collision_enabled=False),
            )
            sim_utils.bind_visual_material(decal_path, "/World/Looks/ParcelLabel")
            z_lo, z_hi = wz - hz, wz + hz
            placed.append(
                {
                    "cx": wx,
                    "cy": wy,
                    "z_lo": z_lo,
                    "z_hi": z_hi,
                    "r_xy": _horizontal_footprint_radius_m(hx, hy),
                }
            )
            spawned = True
            break
        if not spawned:
            raise RuntimeError(
                f"Failed to spawn non-overlapping parcel {parcel_index} after many attempts "
                f"(need pairwise center separation ≥ {PARCEL_SPAWN_MIN_INTER_CENTER_DISTANCE_M:.3f} m); "
                "enlarge grasp zone, relax PARCEL_SPAWN_MIN_INTER_CENTER_DISTANCE_M, or reduce DELIVERY_SCENE_PARCEL_COUNT."
            )


def enable_parcel_kinematic_carry(prim_path: str = PARCEL_PRIM_PATH) -> None:
    """Switch parcel rigid body(s) to kinematic so scripted poses match PhysX (no dynamic drift vs gripper)."""
    schemas.modify_rigid_body_properties(
        prim_path,
        sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    )


def disable_parcel_kinematic_carry(prim_path: str = PARCEL_PRIM_PATH) -> None:
    """Switch parcel rigid body(s) back to dynamic mode."""
    schemas.modify_rigid_body_properties(
        prim_path,
        sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
    )


def spawn_right_pregrasp_marker_sphere() -> None:
    """Purple sphere for right-arm IK (one prim under ``/World``, world pose = TCP goal)."""
    for legacy_path in ("/World/RightPregraspMarker", "/World/RightArmDragTarget/visual", RIGHT_DRAG_TARGET_PATH):
        sim_utils.delete_prim(legacy_path)
    sx, sy, sz = RIGHT_DRAG_TARGET_DEFAULT_POS_M
    sim_utils.create_prim(
        RIGHT_DRAG_TARGET_PATH,
        "Sphere",
        translation=(sx, sy, sz),
        attributes={"radius": float(DRAG_IK_TARGET_SPHERE_RADIUS_M)},
    )
    schemas.define_collision_properties(
        RIGHT_DRAG_TARGET_PATH,
        schemas.CollisionPropertiesCfg(collision_enabled=False),
    )
    mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.18, 0.96), opacity=1.0)
    mat.func("/World/Looks/RightPregraspMarker", mat)
    sim_utils.bind_visual_material(RIGHT_DRAG_TARGET_PATH, "/World/Looks/RightPregraspMarker")


def get_demo_parcel_half_extents() -> tuple[float, float, float]:
    """Half-sizes (hx, hy, hz) of the active spawned parcel cuboid (meters); see :func:`set_active_demo_parcel_prim_path`."""
    return _DEMO_PARCEL_HALF_EXTENTS_BY_PATH[_ACTIVE_DEMO_PARCEL_PRIM_PATH]


def _spawn_procedural_ground_plane_fallback() -> None:
    """Large static floor without Isaac Nucleus ``default_environment.usd`` (offline / blocked S3 safe).

    Default :class:`~isaaclab.sim.GroundPlaneCfg` resolves to a cloud URL; when that cannot be opened,
    use the same static-cuboid pattern as ``/World/LeftPlatform`` so the demo still has a world collision slab.
    """
    thick = 0.02
    span = 80.0
    desk_mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=DESK_STATIC_FRICTION,
        dynamic_friction=DESK_DYNAMIC_FRICTION,
        restitution=0.0,
        friction_combine_mode="average",
    )
    slab = sim_utils.CuboidCfg(
        size=(span, span, thick),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=desk_mat,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.14)),
    )
    slab.func("/World/defaultGroundPlane", slab, translation=(0.0, 0.0, -thick * 0.5))


def design_scene(*, spawn_ik_target_sphere: bool = True) -> Articulation:
    """Create the base scene, sorting props, robot, optional ``/World/Target`` sphere, right IK marker."""
    ground_cfg = sim_utils.GroundPlaneCfg()
    try:
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    except FileNotFoundError:
        print(
            "[WARN] Isaac grid ground USD not reachable (offline or blocked). "
            "Spawning procedural static floor at /World/defaultGroundPlane."
        )
        # create_prim() defines /World/defaultGroundPlane before add_usd_reference(); on failure the empty prim
        # remains and would make CuboidCfg spawn raise "prim already exists".
        sim_utils.delete_prim("/World/defaultGroundPlane")
        _spawn_procedural_ground_plane_fallback()

    light_cfg = sim_utils.DomeLightCfg(intensity=2600.0, color=(0.92, 0.92, 0.92))
    light_cfg.func("/World/Light", light_cfg)

    _spawn_sorting_scene_props()
    set_active_demo_parcel_prim_path(parcel_prim_path_for_index(0))
    spawn_right_pregrasp_marker_sphere()

    robot = Articulation(OPENARMX_BI_HIGH_PD_CFG.replace(prim_path="/World/Robot"))

    if spawn_ik_target_sphere:
        sim_utils.create_prim(
            TARGET_PRIM_PATH,
            "Sphere",
            translation=(0.3, 0.2, 0.95),
            attributes={"radius": float(DRAG_IK_TARGET_SPHERE_RADIUS_M)},
        )
    return robot


def resolve_left_arm_control_indices(robot: Articulation) -> tuple[list[int], int, int, list[str], str]:
    """Resolve left-arm joint ids and Jacobian index."""
    joint_names = None
    for candidate_names in LEFT_ARM_JOINT_NAME_CANDIDATES:
        if all(name in robot.joint_names for name in candidate_names):
            joint_names = candidate_names
            break
    if joint_names is None:
        raise ValueError(
            "Failed to resolve left-arm joint names from the loaded articulation. "
            f"Available joint names: {robot.joint_names}"
        )

    ee_body_name = next((name for name in LEFT_EE_BODY_NAME_CANDIDATES if name in robot.body_names), None)
    if ee_body_name is None:
        raise ValueError(
            "Failed to resolve the left end-effector body from the loaded articulation. "
            f"Available body names: {robot.body_names}"
        )

    joint_ids = [robot.joint_names.index(name) for name in joint_names]
    ee_body_idx = robot.body_names.index(ee_body_name)
    ee_jacobi_idx = ee_body_idx - 1 if robot.is_fixed_base else ee_body_idx
    return joint_ids, ee_body_idx, ee_jacobi_idx, list(joint_names), ee_body_name


def resolve_right_arm_control_indices(robot: Articulation) -> tuple[list[int], int, int, list[str], str]:
    """Resolve right-arm joint ids and Jacobian index."""
    joint_names = None
    for candidate_names in RIGHT_ARM_JOINT_NAME_CANDIDATES:
        if all(name in robot.joint_names for name in candidate_names):
            joint_names = candidate_names
            break
    if joint_names is None:
        raise ValueError(
            "Failed to resolve right-arm joint names from the loaded articulation. "
            f"Available joint names: {robot.joint_names}"
        )

    ee_body_name = next((name for name in RIGHT_EE_BODY_NAME_CANDIDATES if name in robot.body_names), None)
    if ee_body_name is None:
        raise ValueError(
            "Failed to resolve the right end-effector body from the loaded articulation. "
            f"Available body names: {robot.body_names}"
        )

    joint_ids = [robot.joint_names.index(name) for name in joint_names]
    ee_body_idx = robot.body_names.index(ee_body_name)
    ee_jacobi_idx = ee_body_idx - 1 if robot.is_fixed_base else ee_body_idx
    return joint_ids, ee_body_idx, ee_jacobi_idx, list(joint_names), ee_body_name


def reset_robot(robot: Articulation) -> None:
    """Reset the robot to its configured initial state."""
    robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7].clone())
    robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:].clone())
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos.clone(),
        robot.data.default_joint_vel.clone(),
    )
    robot.reset()


def create_target_view(device: str) -> XformPrimView:
    """Create a transform view over the draggable target prim."""
    return XformPrimView(TARGET_PRIM_PATH, device=device, validate_xform_ops=False)


def create_right_pregrasp_marker_view(device: str) -> XformPrimView:
    """Create a transform view over the purple right-drag sphere (``RIGHT_DRAG_TARGET_PATH``)."""
    return XformPrimView(RIGHT_PREGRASP_MARKER_PATH, device=device, validate_xform_ops=False)


def set_right_drag_target_world_pose_usd(
    position_m: tuple[float, float, float],
    orientation_wxyz: tuple[float, float, float, float] | None = None,
    *,
    prim_path: str | None = None,
    device: str | torch.device | None = None,
) -> None:
    """Set the purple right-drag marker world pose (for Isaac Sim **Script Editor**).

    Uses :class:`~isaaclab.sim.views.XformPrimView` like the running demo. If ``device`` is omitted, uses
    ``"cuda:0"`` when CUDA is available, else ``"cpu"``.

    Example::

        from openarmx_draglab.apps.drag_target_demo import set_right_drag_target_world_pose_usd
        set_right_drag_target_world_pose_usd((0.35, -0.10, 0.50))
        set_right_drag_target_world_pose_usd((0.35, -0.10, 0.50), (1.0, 0.0, 0.0, 0.0))
    """
    path = prim_path or RIGHT_DRAG_TARGET_PATH
    dev: str | torch.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    px, py, pz = (float(v) for v in position_m)
    pos = torch.tensor([[px, py, pz]], device=dev, dtype=torch.float32)
    if orientation_wxyz is None:
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
    else:
        w, x, y, z = (float(v) for v in orientation_wxyz)
        quat = torch.tensor([[w, x, y, z]], device=dev, dtype=torch.float32)
    v = XformPrimView(path, device=dev, validate_xform_ops=False)
    v.set_world_poses(pos, quat)


def sync_right_pregrasp_marker(
    marker_view: XformPrimView,
    marker_pos_w: torch.Tensor,
    marker_quat_w: torch.Tensor | None = None,
) -> None:
    """Set the purple marker world pose (same path as :func:`move_right_drag_target_to_right_ee`)."""
    if marker_quat_w is None:
        ident = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=marker_pos_w.device, dtype=marker_pos_w.dtype)
        marker_view.set_world_poses(marker_pos_w, ident)
    else:
        marker_view.set_world_poses(marker_pos_w, marker_quat_w)


def scripted_right_drag_marker_goal_for_auto_phase(
    phase: str,
    *,
    right_auto_p1: torch.Tensor,
    right_auto_p2: torch.Tensor,
    right_auto_q: torch.Tensor,
    place_hover_pos_w: torch.Tensor,
    place_tcp_quat_w: torch.Tensor,
    place_post_release_lift_pos_w: torch.Tensor | None = None,
    initial_right_tcp_pos_w: torch.Tensor,
    initial_right_tcp_quat_w: torch.Tensor,
    right_tcp_quat_place_live_w: torch.Tensor | None = None,
    place_marker_armed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the scripted purple-marker (pos, quat) for *auto* phases that overwrite it, else ``None``."""
    q_place = right_tcp_quat_place_live_w if right_tcp_quat_place_live_w is not None else place_tcp_quat_w
    if phase == "right_autonomy_wp1":
        return right_auto_p1, right_auto_q
    if phase in ("right_autonomy_wp2", "right_autonomy_grip_settle"):
        return right_auto_p2, right_auto_q
    if place_marker_armed and phase in ("right_autonomy_open_left", "left_post_open_y_shift"):
        return place_hover_pos_w, q_place
    if phase in ("right_autonomy_open_left", "left_post_open_y_shift"):
        return right_auto_p2, right_auto_q
    if phase in ("right_place_hover", "right_place_release"):
        # Fixed scripted orientation so right-arm pose IK can hold inner-jaw plane vs horizontal at place hover.
        return place_hover_pos_w, place_tcp_quat_w
    if phase == "right_place_post_release_lift":
        if place_post_release_lift_pos_w is None:
            return None
        return place_post_release_lift_pos_w, place_tcp_quat_w
    if phase in ("right_go_home", "right_wait_left_handover"):
        return initial_right_tcp_pos_w, initial_right_tcp_quat_w
    if phase == "both_arms_home_pregrasp":
        return initial_right_tcp_pos_w, initial_right_tcp_quat_w
    return None


def marker_exceeds_scripted_right_drag_goal(
    marker_view: XformPrimView,
    scripted_pos_w: torch.Tensor,
    scripted_quat_w: torch.Tensor,
    *,
    pos_thresh_m: float,
    rot_thresh_rad: float,
) -> bool:
    """True if the marker pose differs from the scripted goal beyond (pos_thresh_m, rot_thresh_rad)."""
    mp, mq = marker_view.get_world_poses()
    if float(torch.norm(mp - scripted_pos_w).item()) > float(pos_thresh_m):
        return True
    return float(quat_error_magnitude(mq, scripted_quat_w).item()) > float(rot_thresh_rad)


def marker_exceeds_scripted_left_target_goal(
    target_view: XformPrimView,
    scripted_pos_w: torch.Tensor,
    scripted_quat_w: torch.Tensor,
    *,
    pos_thresh_m: float,
    rot_thresh_rad: float,
) -> bool:
    """True if ``/World/Target`` differs from the scripted left IK goal beyond (pos_thresh_m, rot_thresh_rad)."""
    return marker_exceeds_scripted_right_drag_goal(
        target_view,
        scripted_pos_w,
        scripted_quat_w,
        pos_thresh_m=pos_thresh_m,
        rot_thresh_rad=rot_thresh_rad,
    )


def refresh_left_drag_workspace_bounds_from_marker(
    target_view: XformPrimView,
    *,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IK position clamp bounds around the current gray target pose (after user breakout); wide margin for teaching."""
    pos_w, _ = target_view.get_world_poses()
    workspace_margin = torch.tensor([[2.0, 2.0, 1.5]], device=device)
    lower = pos_w - workspace_margin
    upper = pos_w + workspace_margin
    return lower, upper


def sync_target_sphere_to_left_ee(
    robot: Articulation,
    ee_body_idx: int,
    target_view: XformPrimView,
) -> None:
    """Set ``/World/Target`` to the current left TCP world pose (position + orientation)."""
    ee_pos = robot.data.body_pos_w[:, ee_body_idx].clone()
    ee_quat = robot.data.body_quat_w[:, ee_body_idx].clone()
    target_view.set_world_poses(ee_pos, ee_quat)


def move_target_to_left_ee(
    robot: Articulation,
    ee_body_idx: int,
    target_view: XformPrimView,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place the target at the current left end-effector pose and return workspace bounds."""
    ee_pos_w = robot.data.body_pos_w[:, ee_body_idx].clone()
    ee_quat_w = robot.data.body_quat_w[:, ee_body_idx].clone()
    target_view.set_world_poses(ee_pos_w, ee_quat_w)

    workspace_margin = torch.tensor([[0.25, 0.25, 0.20]], device=robot.device)
    lower = ee_pos_w - workspace_margin
    upper = ee_pos_w + workspace_margin
    return lower, upper


def move_right_drag_target_to_right_ee(
    robot: Articulation,
    ee_body_idx: int,
    drag_target_view: XformPrimView,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place the right teaching marker at the current right TCP pose; return IK workspace bounds (position clamp)."""
    ee_pos_w = robot.data.body_pos_w[:, ee_body_idx].clone()
    ee_quat_w = robot.data.body_quat_w[:, ee_body_idx].clone()
    drag_target_view.set_world_poses(ee_pos_w, ee_quat_w)

    # Large margin so marker goals stay un-clamped while the arm explores the workspace from the start pose.
    workspace_margin = torch.tensor([[4.0, 4.0, 3.5]], device=robot.device)
    lower = ee_pos_w - workspace_margin
    upper = ee_pos_w + workspace_margin
    return lower, upper


def refresh_right_drag_workspace_bounds_from_marker(
    drag_target_view: XformPrimView,
    *,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IK clamp bounds around the **current** purple marker pose without moving the marker."""
    pos_w, _ = drag_target_view.get_world_poses()
    workspace_margin = torch.tensor([[4.0, 4.0, 3.5]], device=device)
    lower = pos_w - workspace_margin
    upper = pos_w + workspace_margin
    return lower, upper


def create_left_arm_controller(device: str) -> DifferentialIKController:
    """Create a full-pose differential IK controller (position + quaternion) for the left arm."""
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": 0.05},
    )
    return DifferentialIKController(ik_cfg, num_envs=1, device=device)


def create_right_arm_controller(device: str) -> DifferentialIKController:
    """Create a full-pose differential IK controller (position + quaternion) for the right arm."""
    return create_left_arm_controller(device)


def create_right_arm_position_ik_controller(device: str) -> DifferentialIKController:
    """Differential IK that tracks **world position** only (orientation free in null space)."""
    ik_cfg = DifferentialIKControllerCfg(
        command_type="position",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": 0.05},
    )
    return DifferentialIKController(ik_cfg, num_envs=1, device=device)


def step_left_arm_follow_target(
    robot: Articulation,
    target_view: XformPrimView,
    ik_controller: DifferentialIKController,
    left_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    workspace_lower: torch.Tensor,
    workspace_upper: torch.Tensor,
    debug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Read the target pose and drive the left arm toward it."""
    target_pos_w, target_quat_w = target_view.get_world_poses()
    clamped_target_pos_w = clamp_positions(target_pos_w, workspace_lower, workspace_upper)
    target_was_clamped = not torch.allclose(clamped_target_pos_w, target_pos_w)
    if target_was_clamped:
        target_view.set_world_poses(clamped_target_pos_w, target_quat_w)
        target_pos_w = clamped_target_pos_w

    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, left_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, left_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        target_pos_w,
        target_quat_w,
    )

    pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
    ik_controller.set_command(pose_command_b)
    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
    robot.set_joint_position_target(joint_pos_des, joint_ids=left_joint_ids)
    if debug:
        return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped
    return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped


def step_right_arm_follow_drag_target(
    robot: Articulation,
    drag_target_view: XformPrimView,
    ik_controller: DifferentialIKController,
    right_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    workspace_lower: torch.Tensor,
    workspace_upper: torch.Tensor,
    debug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Read the right drag-marker pose and drive the right arm toward it (full 6-DoF pose IK)."""
    target_pos_w, target_quat_w = drag_target_view.get_world_poses()
    clamped_target_pos_w = clamp_positions(target_pos_w, workspace_lower, workspace_upper)
    target_was_clamped = not torch.allclose(clamped_target_pos_w, target_pos_w)
    if target_was_clamped:
        drag_target_view.set_world_poses(clamped_target_pos_w, target_quat_w)
        target_pos_w = clamped_target_pos_w

    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, right_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, right_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        target_pos_w,
        target_quat_w,
    )

    pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
    ik_controller.set_command(pose_command_b)
    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
    robot.set_joint_position_target(joint_pos_des, joint_ids=right_joint_ids)
    if debug:
        return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped
    return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped


def step_right_arm_follow_drag_target_position_only(
    robot: Articulation,
    drag_target_view: XformPrimView,
    ik_controller: DifferentialIKController,
    right_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    workspace_lower: torch.Tensor,
    workspace_upper: torch.Tensor,
    debug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Like :func:`step_right_arm_follow_drag_target` but uses a **position** differential IK command (no rot task)."""
    target_pos_w, target_quat_w = drag_target_view.get_world_poses()
    clamped_target_pos_w = clamp_positions(target_pos_w, workspace_lower, workspace_upper)
    target_was_clamped = not torch.allclose(clamped_target_pos_w, target_pos_w)
    if target_was_clamped:
        drag_target_view.set_world_poses(clamped_target_pos_w, target_quat_w)
        target_pos_w = clamped_target_pos_w

    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, right_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, right_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    target_pos_b, _target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        target_pos_w,
        target_quat_w,
    )
    ik_controller.set_command(target_pos_b, ee_quat=ee_quat_b)
    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
    robot.set_joint_position_target(joint_pos_des, joint_ids=right_joint_ids)
    if debug:
        return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped
    return target_pos_w, ee_pose_w[:, 0:3], joint_pos_des, joint_pos, target_was_clamped


def create_parcel_view(device: str, prim_path: str | None = None) -> XformPrimView:
    """World pose view for the rigid parcel root (label mesh is a child; moves with this Xform)."""
    path = PARCEL_PRIM_PATH if prim_path is None else prim_path
    return XformPrimView(path, device=device, validate_xform_ops=False)


def world_top_down_ee_quat_w(robot: Articulation) -> torch.Tensor:
    """World-frame quaternion (wxyz): EE +Z axis aligns with world -Z (reach from above)."""
    dtype = robot.data.root_pose_w.dtype
    device = robot.device
    z_axis = torch.tensor([[0.0, 0.0, -1.0]], device=device, dtype=dtype)
    x_ref = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=dtype)
    y_axis = torch.cross(z_axis, x_ref, dim=-1)
    y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True).clamp(min=1e-8)
    x_axis = torch.cross(y_axis, z_axis, dim=-1)
    x_axis = x_axis / torch.norm(x_axis, dim=-1, keepdim=True).clamp(min=1e-8)
    rot = torch.stack([x_axis[0], y_axis[0], z_axis[0]], dim=-1).unsqueeze(0)
    return quat_from_matrix(rot)


def grasp_orientation_quat_w_from_yaw(yaw_rad: torch.Tensor) -> torch.Tensor:
    """World-frame EE quaternion (wxyz): intrinsic Euler **XYZ** with roll = -π, pitch = 0, yaw free.

    Matches the requested convention: only Z (yaw) varies; X and Y Euler angles are fixed.
    """
    roll = torch.full_like(yaw_rad, -math.pi)
    pitch = torch.zeros_like(yaw_rad)
    return quat_from_euler_xyz(roll, pitch, yaw_rad)


def _compute_grasp_yaw_align_finger_opening_to_target2_xy(
    parcel_quat_w: torch.Tensor, target2_xy: torch.Tensor
) -> torch.Tensor:
    """Best yaw (roll=-π, pitch=0) so an EE local X/Y axis in world XY aligns with ``target2_xy`` (unit 2D)."""
    device, dtype = parcel_quat_w.device, parcel_quat_w.dtype
    roll = torch.tensor([-math.pi], device=device, dtype=dtype)
    pitch = torch.tensor([0.0], device=device, dtype=dtype)
    t2 = target2_xy.to(device=device, dtype=dtype).clone()
    t2 = t2 / torch.norm(t2).clamp(min=1e-6)
    best_yaw = 0.0
    best_score = -1.0
    for col in (0, 1):
        for i in range(288):
            yaw = (i / 288.0) * (2.0 * math.pi)
            yaw_t = torch.tensor([yaw], device=device, dtype=dtype)
            q = quat_from_euler_xyz(roll, pitch, yaw_t)
            g = matrix_from_quat(q)[0, :2, col]
            g = g / torch.norm(g).clamp(min=1e-6)
            s = float(torch.abs(torch.dot(g, t2)).item())
            if s > best_score:
                best_score = s
                best_yaw = yaw
    return torch.tensor([best_yaw], device=device, dtype=dtype)


def compute_grasp_yaw_opening_along_parcel_horizontal_edge(
    parcel_quat_w: torch.Tensor, hx: float, hy: float, *, open_along_longer_extent: bool
) -> torch.Tensor:
    """Yaw so finger opening in world XY lies along the chosen parcel horizontal edge.

    If ``open_along_longer_extent`` is True, opening follows the longer half-axis (pads on the
    **narrow** vertical face pair). If False, opening follows the shorter half-axis (pads on the
    **wide** vertical face pair).
    """
    Rp = matrix_from_quat(parcel_quat_w)[0]
    ex = Rp[:2, 0].clone()
    ey = Rp[:2, 1].clone()
    ex = ex / torch.norm(ex).clamp(min=1e-6)
    ey = ey / torch.norm(ey).clamp(min=1e-6)
    if open_along_longer_extent:
        target2 = ey if hx <= hy else ex
    else:
        target2 = ex if hx <= hy else ey
    return _compute_grasp_yaw_align_finger_opening_to_target2_xy(parcel_quat_w, target2)


def pick_top_grasp_yaw_by_ik_motion_cost(
    robot: Articulation,
    ik_controller: DifferentialIKController,
    left_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    hover_pos_w: torch.Tensor,
    descend_pos_w: torch.Tensor,
    num_yaw_samples: int | None = None,
    candidate_yaws: list[float] | None = None,
) -> torch.Tensor:
    """Pick grasp yaw by differential-IK joint-increment cost (6-DoF pose includes parallel orientation).

    Uses ``GRASP_YAW_IK_JOINT_METRIC`` (L1 ≈ total joint travel proxy). Among at most four parallel
    face-pair yaws, prefers limit-feasible IK targets when ``GRASP_YAW_IK_PREFER_FEASIBLE_LIMITS``.
    """
    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, left_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, left_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    lower = robot.data.soft_joint_pos_limits[:, left_joint_ids, 0]
    upper = robot.data.soft_joint_pos_limits[:, left_joint_ids, 1]
    device, dtype = joint_pos.device, joint_pos.dtype
    metric = str(GRASP_YAW_IK_JOINT_METRIC).lower()
    w_desc = float(GRASP_YAW_IK_DESCEND_STEP_WEIGHT)

    def _joint_motion(delta: torch.Tensor) -> float:
        if metric == "l1":
            return float(torch.sum(torch.abs(delta)).item())
        return float(torch.norm(delta).item())

    def _one_pose_breakdown(target_pos_w: torch.Tensor, target_quat_w: torch.Tensor) -> tuple[float, float]:
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            target_pos_w,
            target_quat_w,
        )
        pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
        ik_controller.set_command(pose_command_b)
        joint_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
        delta = joint_des - joint_pos
        motion = _joint_motion(delta)
        viol = torch.relu(joint_des - upper) + torch.relu(lower - joint_des)
        viol_sum = float(viol.sum().item())
        penalized = motion + float(GRASP_YAW_IK_LIMIT_PENALTY) * viol_sum
        return penalized, viol_sum

    if candidate_yaws is not None:
        yaws_to_try = list(candidate_yaws)
        label = f"{len(yaws_to_try)} parallel face-pair yaws"
    else:
        n = max(4, int(GRASP_YAW_IK_COST_NUM_SAMPLES if num_yaw_samples is None else num_yaw_samples))
        yaws_to_try = [(k / float(n)) * (2.0 * math.pi) for k in range(n)]
        label = f"{n} full-circle samples"

    best_yaw_any = 0.0
    best_penalized = float("inf")
    best_yaw_feas = 0.0
    best_motion_feas = float("inf")
    found_feas = False

    for yaw in yaws_to_try:
        yaw_t = torch.tensor([yaw], device=device, dtype=dtype)
        q_w = grasp_orientation_quat_w_from_yaw(yaw_t)
        c_h, v_h = _one_pose_breakdown(hover_pos_w, q_w)
        c_d, v_d = _one_pose_breakdown(descend_pos_w, q_w)
        # Unweighted motion parts for feasible set (same metric as inside penalized, split approx):
        m_h = max(0.0, c_h - float(GRASP_YAW_IK_LIMIT_PENALTY) * v_h)
        m_d = max(0.0, c_d - float(GRASP_YAW_IK_LIMIT_PENALTY) * v_d)
        motion_total = m_h + w_desc * m_d
        viol_total = v_h + v_d
        penalized_total = c_h + w_desc * c_d

        if penalized_total < best_penalized:
            best_penalized = penalized_total
            best_yaw_any = float(yaw)

        if viol_total < 1e-9:
            found_feas = True
            if motion_total < best_motion_feas:
                best_motion_feas = motion_total
                best_yaw_feas = float(yaw)

    if GRASP_YAW_IK_PREFER_FEASIBLE_LIMITS and found_feas:
        best_yaw = best_yaw_feas
        best_cost = best_motion_feas
        feas_note = "feasible_limits"
    else:
        best_yaw = best_yaw_any
        best_cost = best_penalized
        feas_note = "penalized_fallback"

    print(
        f"[INFO] Grasp yaw from IK ({label}, metric={metric}, descend_w={w_desc}, {feas_note}): "
        f"yaw_deg={math.degrees(best_yaw):.1f} score={best_cost:.4f}"
    )
    return torch.tensor([best_yaw], device=device, dtype=dtype)


def pick_grasp_yaw_two_parallel_face_pairs_by_ik(
    robot: Articulation,
    ik_controller: DifferentialIKController,
    left_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    hover_pos_w: torch.Tensor,
    descend_pos_w: torch.Tensor,
    parcel_quat_w: torch.Tensor,
    hx: float,
    hy: float,
) -> torch.Tensor:
    """Up to four top grasps: narrow vs wide face pair × yaw flip π; pick shortest joint motion.

    Each candidate keeps pads parallel to the corresponding vertical sides. Selection prefers IK joint
    targets inside soft limits, then minimizes L1 joint increment (hover weighted over descend); see
    ``pick_top_grasp_yaw_by_ik_motion_cost`` and ``GRASP_YAW_IK_*`` constants.
    """
    y_long = float(
        compute_grasp_yaw_opening_along_parcel_horizontal_edge(
            parcel_quat_w, hx, hy, open_along_longer_extent=True
        )[0].item()
    )
    y_short = float(
        compute_grasp_yaw_opening_along_parcel_horizontal_edge(
            parcel_quat_w, hx, hy, open_along_longer_extent=False
        )[0].item()
    )
    tau = 2.0 * math.pi
    cand: list[float] = []
    for base in (y_long, y_short):
        for off in (0.0, math.pi):
            a = base + off
            a = a - math.floor(a / tau) * tau
            if not any(abs(a - b) < 1e-3 for b in cand):
                cand.append(a)
    return pick_top_grasp_yaw_by_ik_motion_cost(
        robot,
        ik_controller,
        left_joint_ids,
        ee_body_idx,
        ee_jacobi_idx,
        hover_pos_w,
        descend_pos_w,
        candidate_yaws=cand,
    )


def top_grasp_hover_target_w(parcel_pos_w: torch.Tensor, hz: float) -> torch.Tensor:
    """World TCP goal: parcel centroid XY; Z = top face + ``GRASP_HOVER_HEIGHT_ABOVE_TOP_FACE_M`` (+world Z).

    Auto grasp uses this as the **first** commanded pose (with ``q_grasp``): directly above the box top
    at the configured clearance; orientation includes pads parallel to the chosen vertical face pair.
    """
    out = parcel_pos_w.clone()
    out[:, 2] = parcel_pos_w[:, 2] + hz + float(GRASP_HOVER_HEIGHT_ABOVE_TOP_FACE_M)
    return out


def top_grasp_descend_target_w(parcel_pos_w: torch.Tensor, hz: float, grasp_top_m: float) -> torch.Tensor:
    """World TCP goal: same XY as parcel centroid; Z = top face + ``grasp_top_m`` (final pre-close height)."""
    out = parcel_pos_w.clone()
    out[:, 2] = parcel_pos_w[:, 2] + hz + float(grasp_top_m)
    return out


def step_left_arm_toward_world_pose(
    robot: Articulation,
    ik_controller: DifferentialIKController,
    left_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
) -> None:
    """Single-step differential IK toward a world-frame pose (left arm only)."""
    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, left_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, left_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        target_pos_w,
        target_quat_w,
    )

    pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
    ik_controller.set_command(pose_command_b)
    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
    robot.set_joint_position_target(joint_pos_des, joint_ids=left_joint_ids)


def step_right_arm_toward_world_pose(
    robot: Articulation,
    ik_controller: DifferentialIKController,
    right_joint_ids: list[int],
    ee_body_idx: int,
    ee_jacobi_idx: int,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
) -> None:
    """Single-step differential IK toward a world-frame pose (right arm only)."""
    root_pose_w = robot.data.root_pose_w
    ee_pose_w = robot.data.body_pose_w[:, ee_body_idx]
    joint_pos = robot.data.joint_pos[:, right_joint_ids]
    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, right_joint_ids]

    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3],
        ee_pose_w[:, 3:7],
    )
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3],
        root_pose_w[:, 3:7],
        target_pos_w,
        target_quat_w,
    )

    pose_command_b = torch.cat([target_pos_b, target_quat_b], dim=-1)
    ik_controller.set_command(pose_command_b)
    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian[:, 0:6, :], joint_pos)
    robot.set_joint_position_target(joint_pos_des, joint_ids=right_joint_ids)


def set_side_gripper_open(robot: Articulation, side: str) -> None:
    ids = _finger_joint_ids(robot, side)
    if ids:
        robot.set_joint_position_target(robot.data.soft_joint_pos_limits[:, ids, 1].clone(), joint_ids=ids)


def set_side_gripper_full_close(robot: Articulation, side: str) -> None:
    """Command finger joints to soft lower limits (fully closed); implicit PD pushes against rigid parcel."""
    ids = _finger_joint_ids(robot, side)
    if ids:
        robot.set_joint_position_target(robot.data.soft_joint_pos_limits[:, ids, 0].clone(), joint_ids=ids)


def set_side_gripper_hold(robot: Articulation, side: str, ratio: float = 0.5) -> None:
    ids = _finger_joint_ids(robot, side)
    if not ids:
        return
    lower = robot.data.soft_joint_pos_limits[:, ids, 0]
    upper = robot.data.soft_joint_pos_limits[:, ids, 1]
    r = max(0.0, min(1.0, ratio))
    robot.set_joint_position_target(lower + r * (upper - lower), joint_ids=ids)


def set_side_gripper_inner_gap_m(robot: Articulation, side: str, inner_gap_m: float) -> None:
    """Command finger joints so nominal inner jaw gap ≈ inner_gap_m (linear map vs OPENARMX_GRIPPER_MAX_INNER_GAP_M)."""
    ids = _finger_joint_ids(robot, side)
    if not ids:
        return
    lower = robot.data.soft_joint_pos_limits[:, ids, 0]
    upper = robot.data.soft_joint_pos_limits[:, ids, 1]
    max_gap = OPENARMX_GRIPPER_MAX_INNER_GAP_M
    g = max(0.0, min(float(inner_gap_m), max_gap))
    t_open = (g / max_gap) if max_gap > 1e-9 else 1.0
    t_open = max(0.0, min(1.0, t_open))
    robot.set_joint_position_target(lower + t_open * (upper - lower), joint_ids=ids)


def set_side_gripper_for_demo_parcel(robot: Articulation, side: str) -> None:
    """Close toward the demo parcel's smaller XY extent minus margin (contact-friendly gap)."""
    hx, hy, _hz = get_demo_parcel_half_extents()
    span_xy = min(2.0 * hx, 2.0 * hy)
    inner_gap_m = max(span_xy - GRASP_GRIPPER_GAP_MARGIN_M, GRASP_GRIPPER_GAP_MIN_M)
    inner_gap_m = min(inner_gap_m, OPENARMX_GRIPPER_MAX_INNER_GAP_M)
    set_side_gripper_inner_gap_m(robot, side, inner_gap_m)


def freeze_right_gripper_finger_targets(robot: Articulation) -> None:
    """Hold right finger joints at current pose (freeze squeeze; PhysX-style bilateral latch)."""
    ids = _finger_joint_ids(robot, "right")
    if ids:
        robot.set_joint_position_target(robot.data.joint_pos[:, ids].clone(), joint_ids=ids)


def right_parcel_any_filtered_contact_body_local_idx(sensor: ContactSensor, force_norm_min: float) -> int | None:
    """Return contacted sensor-body local index (max filtered ||F||), or None if no finger exceeds threshold."""
    if not sensor.is_initialized:
        return None
    d = sensor.data
    if d is None or d.force_matrix_w is None:
        return None
    fm = d.force_matrix_w
    if fm.numel() == 0:
        return None
    f = fm[0]  # (num_bodies, num_filters, 3)
    n_b = int(f.shape[0])
    n_f = int(f.shape[1])
    best_idx: int | None = None
    best_n = 0.0
    for bi in range(n_b):
        max_n = 0.0
        for fi in range(n_f):
            t = f[bi, fi]
            n = float(torch.linalg.norm(torch.nan_to_num(t, nan=0.0)).item())
            if n > max_n:
                max_n = n
        if max_n >= float(force_norm_min) and max_n > best_n:
            best_n = max_n
            best_idx = bi
    return best_idx


def try_create_right_hand_parcel_contact_sensor(robot: Articulation) -> ContactSensor | None:
    """ContactSensor on right finger links vs parcel prims ``/World/Parcel_*`` (contact sensors on parcels + robot)."""
    bodies = [n for n in robot.body_names if "right" in n.lower() and "finger" in n.lower()]
    if len(bodies) < 2:
        bodies = [
            n
            for n in robot.body_names
            if "right" in n.lower() and ("pad" in n.lower() or "jaw" in n.lower() or "finger" in n.lower())
        ]
    if len(bodies) < 2:
        print(
            "[WARN] Could not resolve two right-hand finger/pad link names for parcel contact; bilateral gate disabled."
        )
        return None
    bodies = bodies[:8]
    leaf = "(" + "|".join(re.escape(b) for b in bodies) + ")"
    prim_path_expr = f"/World/Robot/{leaf}"
    cfg = ContactSensorCfg(
        prim_path=prim_path_expr,
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=["/World/Parcel_[0-9]+"],
        max_contact_data_count_per_prim=32,
    )
    try:
        sensor = ContactSensor(cfg)
        if not sensor.is_initialized:
            sensor._initialize_callback(None)
        if not sensor.is_initialized:
            return None
        return sensor
    except Exception as e:
        print(f"[WARN] Right-hand parcel contact sensor not available: {e}")
        return None


def hold_side_arm_pregrasp_targets(robot: Articulation, side: str) -> None:
    """Keep the selected arm fixed at the elbow-up seed pose (each control step)."""
    if side == "left":
        names = _resolve_arm_joint_names(LEFT_ARM_JOINT_NAME_CANDIDATES, robot)
    elif side == "right":
        names = _resolve_arm_joint_names(RIGHT_ARM_JOINT_NAME_CANDIDATES, robot)
    else:
        raise ValueError(f"Unsupported side: {side}")
    joint_ids = [robot.joint_names.index(n) for n in names]
    pos_des = robot.data.joint_pos[:, joint_ids].clone()
    for i in range(7):
        pos_des[:, i] = float(PREGRASP_ARM_JOINT_POS[i])
    robot.set_joint_position_target(pos_des, joint_ids=joint_ids)
    set_side_gripper_open(robot, side)


def parcel_top_grasp_quality_ok_for_carry(
    parcel_pos_w: torch.Tensor,
    ee_pos_w: torch.Tensor,
    hz: float,
) -> bool:
    """Rough check that TCP sits over parcel COM with plausible top-grasp vertical separation.

    Not full contact sensing; tuned so “reasonable” sim grasps latch while gross XY / height misses do not.
    """
    dxy = float(torch.norm(parcel_pos_w[:, :2] - ee_pos_w[:, :2]).item())
    if dxy > float(GRASP_QUALITY_MAX_XY_OFFSET_M):
        return False
    gap = float((ee_pos_w[:, 2] - parcel_pos_w[:, 2]).item())
    hz_f = float(hz)
    lo = GRASP_QUALITY_MIN_TCP_Z_OVER_PARCEL_COM_SCALE * hz_f + GRASP_QUALITY_MIN_TCP_Z_OVER_PARCEL_COM_BIAS
    hi = GRASP_QUALITY_MAX_TCP_Z_OVER_PARCEL_COM_SCALE * hz_f + GRASP_QUALITY_MAX_TCP_Z_OVER_PARCEL_COM_BIAS
    return lo <= gap <= hi


# Right autonomy fallback after hold: ``perp_chest`` / ``z_minus`` TCP is often beside/below COM, not “over” it.
RIGHT_AUTONOMY_SIDE_MODE_CARRY_MAX_EE_COM_DIST_M = 0.20


def parcel_carry_quality_ok_for_right_kinematic(
    grasp_mode: str,
    parcel_pos_w: torch.Tensor,
    ee_pos_w: torch.Tensor,
    hz: float,
) -> bool:
    """Gate kinematic carry on the right TCP after scripted wp2 hold.

    :func:`parcel_top_grasp_quality_ok_for_carry` matches *opposing* (rough top grasp). *perp_chest* approaches ⊥ left
    from the chest side; *z_minus* from below — TCP–COM geometry often fails the over-COM Z band, so relay leg 2+
    would print “no kinematic carry” even with a closed gripper.
    """
    m = _normalize_right_grasp_mode(grasp_mode)
    if m == RIGHT_GRASP_MODE_OPPOSING_LEFT:
        return parcel_top_grasp_quality_ok_for_carry(parcel_pos_w, ee_pos_w, hz)
    dist = float(torch.norm(parcel_pos_w[0] - ee_pos_w[0]).item())
    return dist <= float(RIGHT_AUTONOMY_SIDE_MODE_CARRY_MAX_EE_COM_DIST_M)


def compute_parcel_latch_relative_to_left_ee(
    parcel_view: XformPrimView,
    robot: Articulation,
    ee_body_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative pose of parcel root in left EE frame (bottle-demo kinematic attach)."""
    return compute_parcel_latch_relative_to_ee(parcel_view, robot, ee_body_idx)


def compute_parcel_latch_relative_to_ee(
    parcel_view: XformPrimView,
    robot: Articulation,
    ee_body_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative pose of parcel root in the selected EE frame."""
    ee_pos = robot.data.body_pos_w[:, ee_body_idx].clone()
    ee_quat = robot.data.body_quat_w[:, ee_body_idx].clone()
    parcel_pos_w, parcel_quat_w = parcel_view.get_world_poses()
    attach_rel_pos = quat_apply_inverse(ee_quat, parcel_pos_w - ee_pos)
    attach_rel_quat = quat_mul(quat_inv(ee_quat), parcel_quat_w)
    return attach_rel_pos, attach_rel_quat


def sync_parcel_with_left_ee(
    parcel_view: XformPrimView,
    robot: Articulation,
    ee_body_idx: int,
    attach_rel_pos: torch.Tensor,
    attach_rel_quat: torch.Tensor,
) -> None:
    """Drive parcel root Xform so label + body stay rigidly aligned with the EE (visual co-move)."""
    sync_parcel_with_ee(parcel_view, robot, ee_body_idx, attach_rel_pos, attach_rel_quat)


def sync_parcel_with_ee(
    parcel_view: XformPrimView,
    robot: Articulation,
    ee_body_idx: int,
    attach_rel_pos: torch.Tensor,
    attach_rel_quat: torch.Tensor,
) -> None:
    """Drive parcel root Xform so label + body stay rigidly aligned with the selected EE."""
    ee_pos = robot.data.body_pos_w[:, ee_body_idx].clone()
    ee_quat = robot.data.body_quat_w[:, ee_body_idx].clone()
    parcel_pos_w = ee_pos + quat_apply(ee_quat, attach_rel_pos)
    parcel_quat_w = quat_mul(ee_quat, attach_rel_quat)
    parcel_view.set_world_poses(parcel_pos_w, parcel_quat_w)


def pause_simulation_timeline() -> None:
    """Pause Omniverse timeline (editor pause button equivalent)."""
    import omni.timeline

    omni.timeline.get_timeline_interface().pause()
