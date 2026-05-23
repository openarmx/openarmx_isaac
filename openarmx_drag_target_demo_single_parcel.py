"""Standalone OpenArmX drag-target demo (6-DoF pose IK).

Default mode: automated **left-hand** pick — **PhysX squeeze**, then optional kinematic latch to the left TCP for
lift/handover to a **mode-specific** left TCP position (``handover_left_tcp_position_m``) and shared Euler
``HANDOVER_LEFT_TCP_EULER_XYZ_DEG``. The **right** arm **always** tracks the purple sphere
``/World/RightArmDragTarget`` (6-DoF goal). Scripted phases **move that marker** each step unless you pull the
sphere off the scripted pose for a few consecutive steps—then marker sync pauses and the sphere fully drives the
right TCP for the rest of the run. The **gray** sphere ``/World/Target`` is the left IK goal the same way: scripted
poses snap it each step until you drag it off-script—then the left arm follows your sphere (while right auto continues).
Before ``right_autonomy_wp1``, the purple marker is not synced. Homing phases force the gray target back to the
scripted initial pose (like the right arm during ``both_arms_home_pregrasp``).
Sequence after right grasp:
left opens, **left** TCP shifts +world Y by ``LEFT_POST_OPEN_WORLD_Y_SHIFT_M``, right (via marker) moves to ~11 cm
above the green place zone, opens gripper and unbinds the parcel (PhysX drop), settles, lifts the TCP goal +10 cm world Z, then both arms return to elbow-up.
Use ``--pure-physics-no-carry`` to never latch (full friction carry only).

Interactive mode (--interactive): ``/World/Target`` drives the left arm; the same purple sphere drives the right arm.

Run from Isaac Lab (**one** parcel; main ``openarmx_drag_target_demo.py`` is the 3-leg multi-parcel relay):

    cd /path/to/IsaacLab
    ./isaaclab.sh -p "/path/to/openarmx_draglab/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp opposing
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="OpenArmX dual-arm IK demo: left auto or /World/Target; right always follows /World/RightArmDragTarget."
)
parser.add_argument(
    "--physics-device",
    type=str,
    default="cpu",
    help="Physics device for the simulation context. Use cpu first for bring-up.",
)
parser.add_argument(
    "--interactive",
    action="store_true",
    default=False,
    help="If set, only the draggable IK sphere drives the left arm (no auto grasp/handover).",
)
parser.add_argument(
    "--debug-ik",
    action="store_true",
    default=False,
    help="Print target pose and IK joint targets periodically for debugging.",
)
parser.add_argument(
    "--pure-physics-no-carry",
    action="store_true",
    default=False,
    help="Never kinematic-latch the parcel after grasp; rely only on contact friction for lift (often fails in sim).",
)
parser.add_argument(
    "--right-autonomy-grasp",
    type=str,
    choices=("opposing", "perp_chest", "y_plus", "x_plus", "z_minus", "z-", "bottom_grasp", "bottom"),
    default="opposing",
    help=(
        "After left reaches handover, scripted right TCP from left TCP + parcel COM: opposing (y_plus), "
        "perp_chest (x_plus), or z_minus (−Z approach; inner jaw ⊥ world X only). See drag_target_demo.right_tcp_quat_w_from_left_handover."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import ContactSensor

from openarmx_draglab.apps.drag_target_demo import (
    AUTO_APPROACH_MAX_XY_ERR_M,
    AUTO_APPROACH_MAX_Z_ERR_M,
    AUTO_APPROACH_POS_ERR_M,
    AUTO_APPROACH_STABLE_STEPS,
    AUTO_DESCEND_POS_ERR_M,
    AUTO_DESCEND_STABLE_STEPS,
    AUTO_IK_STAGNATION_MAX_EE_DRIFT_M,
    AUTO_IK_STAGNATION_TIME_S,
    GRASP_AUTO_FORCE_PHASE_ON_STAGNATION,
    GRASP_HOVER_HEIGHT_ABOVE_TOP_FACE_M,
    GRASP_TCP_Z_ABOVE_PARCEL_TOP_M,
    top_grasp_descend_target_w,
    top_grasp_hover_target_w,
    handover_left_tcp_position_m,
    RIGHT_AUTONOMY_STABLE_STEPS,
    RIGHT_AUTONOMY_WP1_TO_WP2_ORIENT_ERR_RAD,
    RIGHT_AUTONOMY_WP1_TO_WP2_POS_ERR_M,
    RIGHT_AUTONOMY_WP1_TO_WP2_STABLE_STEPS,
    RIGHT_AUTONOMY_SINGLE_FINGER_PARCEL_FORCE_MIN_N,
    RIGHT_AUTONOMY_GRASP_HOLD_S,
    LEFT_POST_OPEN_WORLD_Y_SHIFT_M,
    RIGHT_DRAG_TARGET_XFORM_PATH,
    RIGHT_PLACE_RELEASE_SETTLE_STEPS,
    RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_HOLD_STEPS,
    RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_POS_M,
    RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_ROT_RAD,
    PLACE_ZONE_CENTER,
    RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M,
    RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_CONSEC_STEPS,
    RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_POS_M,
    RIGHT_PLACE_HOVER_RELEASE_FALLBACK_AFTER_STEPS,
    RIGHT_PLACE_HOVER_RELEASE_FALLBACK_POS_M,
    RIGHT_PLACE_POST_RELEASE_LIFT_DELTA_Z_M,
    RIGHT_PLACE_POST_RELEASE_LIFT_STABLE_STEPS,
    RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S,
    compute_right_autonomy_scripted_goals_from_parcel_and_left,
    compute_right_autonomy_scripted_goals_measured_left_tcp,
    GRASP_ZONE_CENTER,
    pick_right_place_hover_and_descend_goals,
    refresh_right_drag_workspace_bounds_from_marker,
    freeze_right_gripper_finger_targets,
    right_autonomy_tcp_goal_satisfied,
    right_autonomy_tcp_goal_satisfied_tol,
    right_place_tcp_position_goal_satisfied,
    right_place_post_release_lift_tcp_goal_satisfied,
    right_parcel_any_filtered_contact_body_local_idx,
    compute_parcel_latch_relative_to_ee,
    handover_left_tcp_quat_w,
    apply_elbow_up_pregrasp_pose,
    GRASP_KINEMATIC_CARRY_ON_QUALITY_OK,
    compute_parcel_latch_relative_to_left_ee,
    create_left_arm_controller,
    create_right_arm_controller,
    create_parcel_view,
    create_right_pregrasp_marker_view,
    create_target_view,
    design_scene,
    disable_parcel_kinematic_carry,
    enable_parcel_kinematic_carry,
    GRASP_PHYSICAL_CLOSE_SETTLE_STEPS,
    GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M,
    GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS,
    get_demo_parcel_half_extents,
    grasp_orientation_quat_w_from_yaw,
    move_right_drag_target_to_right_ee,
    parcel_top_grasp_quality_ok_for_carry,
    parcel_carry_quality_ok_for_right_kinematic,
    pick_grasp_yaw_two_parallel_face_pairs_by_ik,
    move_target_to_left_ee,
    reset_robot,
    resolve_left_arm_control_indices,
    resolve_right_arm_control_indices,
    set_side_gripper_for_demo_parcel,
    set_side_gripper_open,
    POST_GRASP_Z_NO_DESCEND_STEPS,
    LEFT_POST_GRASP_PRE_HANDOVER_LIFT_DELTA_Z_M,
    LEFT_POST_GRASP_PRE_HANDOVER_LIFT_POS_TOL_M,
    LEFT_POST_GRASP_PRE_HANDOVER_LIFT_STABLE_STEPS,
    LEFT_TARGET_SCRIPTED_BREAKOUT_HOLD_STEPS,
    LEFT_TARGET_SCRIPTED_BREAKOUT_POS_M,
    LEFT_TARGET_SCRIPTED_BREAKOUT_ROT_RAD,
    marker_exceeds_scripted_left_target_goal,
    refresh_left_drag_workspace_bounds_from_marker,
    step_left_arm_follow_target,
    step_right_arm_follow_drag_target,
    sync_right_pregrasp_marker,
    sync_parcel_with_ee,
    try_create_right_hand_parcel_contact_sensor,
    marker_exceeds_scripted_right_drag_goal,
    scripted_right_drag_marker_goal_for_auto_phase,
)
from openarmx_draglab.assets.openarmx import validate_openarmx_usd_path

import openarmx_draglab.apps.drag_target_demo as _drag_demo_app

# Shared library now defaults to three parcels for the multi-relay main script; this copy is single-parcel only.
_drag_demo_app.DELIVERY_SCENE_PARCEL_COUNT = 1
_drag_demo_app.AUTO_RELAY_RIGHT_GRASP_MODES = (_drag_demo_app.AUTO_RELAY_RIGHT_GRASP_MODES[0],)


def _run_interactive_loop(
    sim,
    robot,
    target_view,
    right_drag_target_view,
    ik_controller_left,
    ik_controller_right,
    left_joint_ids,
    left_ee_body_idx,
    left_ee_jacobi_idx,
    right_joint_ids,
    right_ee_body_idx,
    right_ee_jacobi_idx,
) -> None:
    workspace_lower, workspace_upper = move_target_to_left_ee(robot, left_ee_body_idx, target_view)
    right_workspace_lower, right_workspace_upper = move_right_drag_target_to_right_ee(
        robot, right_ee_body_idx, right_drag_target_view
    )
    print(
        "[INFO] Interactive: left arm ← /World/Target (Move + Rotate); "
        f"right arm ← purple sphere `{RIGHT_DRAG_TARGET_XFORM_PATH}` (Properties / Move tool, or Script Editor)."
    )
    print(
        "[INFO] Script Editor (same app): "
        "from openarmx_draglab.apps.drag_target_demo import set_right_drag_target_world_pose_usd; "
        "set_right_drag_target_world_pose_usd((0.35, -0.10, 0.48))  # world m; add quat (w,x,y,z) as 2nd arg for 6-DoF"
    )
    step_count = 0
    while simulation_app.is_running():
        target_pos_w, ee_pos_w, joint_pos_des, joint_pos, target_was_clamped = step_left_arm_follow_target(
            robot=robot,
            target_view=target_view,
            ik_controller=ik_controller_left,
            left_joint_ids=left_joint_ids,
            ee_body_idx=left_ee_body_idx,
            ee_jacobi_idx=left_ee_jacobi_idx,
            workspace_lower=workspace_lower,
            workspace_upper=workspace_upper,
            debug=args_cli.debug_ik,
        )
        step_right_arm_follow_drag_target(
            robot=robot,
            drag_target_view=right_drag_target_view,
            ik_controller=ik_controller_right,
            right_joint_ids=right_joint_ids,
            ee_body_idx=right_ee_body_idx,
            ee_jacobi_idx=right_ee_jacobi_idx,
            workspace_lower=right_workspace_lower,
            workspace_upper=right_workspace_upper,
            debug=args_cli.debug_ik,
        )
        if args_cli.debug_ik and step_count % 30 == 0:
            target_xyz = [round(float(v), 4) for v in target_pos_w[0].tolist()]
            ee_xyz = [round(float(v), 4) for v in ee_pos_w[0].tolist()]
            joint_actual = [round(float(v), 4) for v in joint_pos[0].tolist()]
            joint_targets = [round(float(v), 4) for v in joint_pos_des[0].tolist()]
            joint_delta = [round(float(v), 4) for v in (joint_pos_des[0] - joint_pos[0]).tolist()]
            target_q = [round(float(v), 4) for v in target_view.get_world_poses()[1][0].tolist()]
            print(f"[IK DEBUG] step={step_count} target_w={target_xyz} target_quat_w={target_q} ee_w={ee_xyz}")
            print(
                f"[IK DEBUG] target_clamped={target_was_clamped} "
                f"joint_pos={joint_actual} joint_pos_des={joint_targets}"
            )
            print(f"[IK DEBUG] joint_delta={joint_delta}")
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        step_count += 1


def _run_auto_handover_sequence(
    sim,
    robot,
    parcel_view,
    target_view,
    right_drag_target_view,
    ik_controller_left,
    ik_controller_right,
    left_joint_ids,
    left_ee_body_idx,
    left_ee_jacobi_idx,
    right_joint_ids,
    right_ee_body_idx,
    right_ee_jacobi_idx,
    *,
    pure_physics_no_carry: bool = False,
    right_parcel_contact_sensor: ContactSensor | None = None,
    initial_left_tcp_pos_w: torch.Tensor,
    initial_left_tcp_quat_w: torch.Tensor,
    initial_right_tcp_pos_w: torch.Tensor,
    initial_right_tcp_quat_w: torch.Tensor,
    right_autonomy_grasp_mode: str = "opposing",
) -> None:
    grasp_top_m = GRASP_TCP_Z_ABOVE_PARCEL_TOP_M
    dtype = robot.data.root_pose_w.dtype
    device = robot.device
    parcel_pos_w0, parcel_quat_w0 = parcel_view.get_world_poses()
    hx0, hy0, hz0 = get_demo_parcel_half_extents()
    hover_w0 = top_grasp_hover_target_w(parcel_pos_w0, hz0)
    descend_w0 = top_grasp_descend_target_w(parcel_pos_w0, hz0, grasp_top_m)
    grasp_yaw = pick_grasp_yaw_two_parallel_face_pairs_by_ik(
        robot,
        ik_controller_left,
        left_joint_ids,
        left_ee_body_idx,
        left_ee_jacobi_idx,
        hover_w0,
        descend_w0,
        parcel_quat_w0,
        hx0,
        hy0,
    )
    q_grasp = grasp_orientation_quat_w_from_yaw(grasp_yaw)
    handover_cmd_pos_w = torch.tensor(
        [list(handover_left_tcp_position_m(right_autonomy_grasp_mode))], device=device, dtype=dtype
    )
    handover_cmd_quat_w = handover_left_tcp_quat_w(device=device, dtype=dtype)
    com0 = tuple(float(parcel_pos_w0[0, i].item()) for i in range(3))
    right_auto_p1, right_auto_p2, right_auto_q = compute_right_autonomy_scripted_goals_from_parcel_and_left(
        com0, handover_cmd_quat_w, right_autonomy_grasp_mode, device=device, dtype=dtype
    )
    pcx, pcy, pcz = PLACE_ZONE_CENTER
    place_hover_pos_w = torch.tensor(
        [[pcx, pcy, pcz + float(RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M)]], device=device, dtype=dtype
    )
    place_tcp_quat_w = initial_right_tcp_quat_w.clone()
    place_goals_refined = False
    place_post_release_lift_pos_w: torch.Tensor | None = None

    physics_dt = float(sim.get_physics_dt())
    right_grip_hold_steps = max(1, int(round(RIGHT_AUTONOMY_GRASP_HOLD_S / physics_dt)))
    stagnation_window_steps = max(1, int(round(AUTO_IK_STAGNATION_TIME_S / physics_dt)))

    phase = "approach_hover"
    stable_ctr = 0
    approach_stag_steps = 0
    descend_stag_steps = 0
    approach_anchor_ee: torch.Tensor | None = None
    descend_anchor_ee: torch.Tensor | None = None
    post_grasp_z_guard = 0
    handover_converged_printed = False
    settle_steps_left = 0
    latched = False
    latched_side = "left"
    attach_rel_pos: torch.Tensor | None = None
    attach_rel_quat: torch.Tensor | None = None
    handover_ticks = 0
    left_pre_handover_lift_goal_w: torch.Tensor | None = None
    right_drag_workspace_lower: torch.Tensor | None = None
    right_drag_workspace_upper: torch.Tensor | None = None
    right_drag_workspace_inited = False
    right_grip_settle_steps = 0
    right_partial_attach_body_idx: int | None = None
    right_sensor_body_to_robot_body_idx: list[int] | None = None
    right_auto_open_left_ticks = 0
    right_post_autonomy_workspace_refreshed = False
    left_y_anchor_pos: torch.Tensor | None = None
    left_y_anchor_quat: torch.Tensor | None = None
    left_y_shift_goal_pos: torch.Tensor | None = None
    left_after_shift_pos_w: torch.Tensor | None = None
    left_after_shift_quat_w: torch.Tensor | None = None
    right_place_settle_steps = 0
    # User can "break out" of scripted purple-marker snaps; see RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_* in drag_target_demo.
    right_marker_script_suspend = False
    marker_script_breakout_consec = 0
    scripted_phase_track: str | None = None
    scripted_phase_age = 0
    right_marker_suspend_printed = False
    left_target_script_suspend = False
    left_target_breakout_consec = 0
    left_scripted_phase_track: str | None = None
    left_scripted_phase_age = 0
    left_target_suspend_printed = False
    # After right TCP carry locks: countdown → then snap purple marker to place hover (6-DoF pose IK for right).
    right_tcp_place_countdown: int | None = None
    place_marker_armed = False
    # Dedicated counter for TCP-vs-marker release gate (do not reuse ``stable_ctr`` used by left arm / grasp).
    right_place_tcp_goal_hit_ctr = 0
    right_place_hover_frame_ctr = 0
    grip_settle_parcel_anchor: torch.Tensor | None = None
    grip_settle_tail_ctr = 0

    hover_cm = GRASP_HOVER_HEIGHT_ABOVE_TOP_FACE_M * 100.0
    latch_mode = (
        "pure PhysX (no latch)"
        if pure_physics_no_carry or not GRASP_KINEMATIC_CARRY_ON_QUALITY_OK
        else "PhysX + kinematic carry if grasp quality OK"
    )
    print(
        f"[INFO] Auto: reach hover {hover_cm:.1f} cm with pads parallel to chosen side pair (narrow vs wide), "
        "then same-orientation straight vertical descend (fixed XY, only Z), squeeze, settle. "
        f"Handover: {latch_mode}. "
        f"{GRASP_PHYSICAL_CLOSE_SETTLE_STEPS} settle steps. "
        "Yaw from IK among parallel-safe modes. "
        "Stagnation phase skip off by default (GRASP_AUTO_FORCE_PHASE_ON_STAGNATION)."
    )
    step_count = 0

    def _commit_left_grasp_to_handover() -> None:
        nonlocal phase, stable_ctr, post_grasp_z_guard, settle_steps_left
        nonlocal grip_settle_parcel_anchor, grip_settle_tail_ctr
        # Parcel-sized gap (not hard joint stop): stable normal force, much less PD vs contact fighting.
        set_side_gripper_for_demo_parcel(robot, "left")
        phase = "grip_settle"
        stable_ctr = 0
        settle_steps_left = GRASP_PHYSICAL_CLOSE_SETTLE_STEPS
        post_grasp_z_guard = POST_GRASP_Z_NO_DESCEND_STEPS
        grip_settle_parcel_anchor = None
        grip_settle_tail_ctr = 0

    if right_parcel_contact_sensor is not None and right_parcel_contact_sensor.is_initialized:
        right_sensor_body_to_robot_body_idx = []
        for body_name in right_parcel_contact_sensor.body_names:
            right_sensor_body_to_robot_body_idx.append(robot.body_names.index(body_name) if body_name in robot.body_names else -1)

    def _attempt_place_tcp_release_when_marker_converged() -> bool:
        """While ``place_marker_armed``: if right TCP tracks purple marker within tolerance long enough, open + unbind.

        Runs during ``right_autonomy_open_left`` / ``left_post_open_y_shift`` / ``right_place_hover`` so release is not
        blocked waiting for the left arm Y-shift gate (which may never satisfy in sim). Not used in later place phases.
        """
        nonlocal phase, latched, right_partial_attach_body_idx, attach_rel_pos, attach_rel_quat
        nonlocal left_after_shift_pos_w, left_after_shift_quat_w, right_place_tcp_goal_hit_ctr
        nonlocal right_place_hover_frame_ctr, stable_ctr, right_place_settle_steps
        if not place_marker_armed:
            return False
        if phase not in ("right_autonomy_open_left", "left_post_open_y_shift", "right_place_hover"):
            return False
        prev_phase = phase
        if not right_marker_script_suspend:
            mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
            sync_right_pregrasp_marker(right_drag_target_view, place_hover_pos_w, mq)
        if latched and latched_side == "right":
            freeze_right_gripper_finger_targets(robot)
        right_place_hover_frame_ctr += 1
        ik_marker_pos_w, _ = right_drag_target_view.get_world_poses()
        ee_track_w = robot.data.body_pos_w[:, right_ee_body_idx]
        pos_err_to_goal = float(torch.norm(ee_track_w - ik_marker_pos_w).item())
        ok_ph = pos_err_to_goal < float(RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_POS_M)
        ok_fallback = (
            right_place_hover_frame_ctr >= int(RIGHT_PLACE_HOVER_RELEASE_FALLBACK_AFTER_STEPS)
            and pos_err_to_goal < float(RIGHT_PLACE_HOVER_RELEASE_FALLBACK_POS_M)
        )
        right_place_tcp_goal_hit_ctr = right_place_tcp_goal_hit_ctr + 1 if (ok_ph or ok_fallback) else 0
        if right_place_tcp_goal_hit_ctr < RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_CONSEC_STEPS:
            return False
        if left_after_shift_pos_w is None or left_after_shift_quat_w is None:
            if left_y_shift_goal_pos is not None and left_y_anchor_quat is not None:
                left_after_shift_pos_w = left_y_shift_goal_pos.clone()
                left_after_shift_quat_w = left_y_anchor_quat.clone()
            else:
                left_after_shift_pos_w = left_ee_pos_w.clone()
                left_after_shift_quat_w = robot.data.body_quat_w[:, left_ee_body_idx].clone()
        if latched and latched_side in ("right", "right_finger"):
            disable_parcel_kinematic_carry()
            latched = False
            right_partial_attach_body_idx = None
            attach_rel_pos = None
            attach_rel_quat = None
        set_side_gripper_open(robot, "right")
        print(
            f"[INFO] Right TCP within IK goal (marker) for {RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_CONSEC_STEPS} "
            f"steps (last err={pos_err_to_goal * 1000:.1f} mm vs sphere; fallback={ok_fallback}; "
            f"from_phase={prev_phase!r}) — opened gripper; parcel no longer kinematically bound to the right hand."
        )
        phase = "right_place_release"
        stable_ctr = 0
        right_place_tcp_goal_hit_ctr = 0
        right_place_hover_frame_ctr = 0
        right_place_settle_steps = int(RIGHT_PLACE_RELEASE_SETTLE_STEPS)
        return True

    left_drag_workspace_lower, left_drag_workspace_upper = move_target_to_left_ee(
        robot, left_ee_body_idx, target_view
    )

    while simulation_app.is_running():
        if right_parcel_contact_sensor is not None:
            right_parcel_contact_sensor.update(physics_dt, force_recompute=True)

        parcel_pos_w, parcel_quat_w = parcel_view.get_world_poses()
        left_ee_pos_w = robot.data.body_pos_w[:, left_ee_body_idx]
        right_ee_pos_w = robot.data.body_pos_w[:, right_ee_body_idx]
        right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
        _, _, hz = get_demo_parcel_half_extents()
        left_scripted_pos_w = None
        left_scripted_quat_w = None

        if right_tcp_place_countdown is not None:
            right_tcp_place_countdown -= 1
            if right_tcp_place_countdown <= 0:
                if not place_goals_refined:
                    place_hover_pos_w, _, place_tcp_quat_w = pick_right_place_hover_and_descend_goals(
                        robot,
                        ik_controller_right,
                        right_joint_ids,
                        right_ee_body_idx,
                        right_ee_jacobi_idx,
                        ref_tcp_quat_w=right_auto_q.clone(),
                        device=device,
                        dtype=dtype,
                    )
                    place_goals_refined = True
                place_marker_armed = True
                right_tcp_place_countdown = None
                right_place_tcp_goal_hit_ctr = 0
                print(
                    "[INFO] Post right-TCP-latch delay elapsed — purple marker at place hover; "
                    "right arm tracks with full pose IK (place orientation includes inner-jaw vs horizontal)."
                )

        scripted_goal = scripted_right_drag_marker_goal_for_auto_phase(
            phase,
            right_auto_p1=right_auto_p1,
            right_auto_p2=right_auto_p2,
            right_auto_q=right_auto_q,
            place_hover_pos_w=place_hover_pos_w,
            place_tcp_quat_w=place_tcp_quat_w,
            place_post_release_lift_pos_w=place_post_release_lift_pos_w,
            initial_right_tcp_pos_w=initial_right_tcp_pos_w,
            initial_right_tcp_quat_w=initial_right_tcp_quat_w,
            right_tcp_quat_place_live_w=(
                right_ee_quat_w.clone()
                if phase in ("right_place_hover", "right_place_release")
                or (place_marker_armed and phase in ("right_autonomy_open_left", "left_post_open_y_shift"))
                else None
            ),
            place_marker_armed=place_marker_armed,
        )
        if scripted_goal is None:
            scripted_phase_track = None
            scripted_phase_age = 0
            marker_script_breakout_consec = 0
        else:
            if phase != scripted_phase_track:
                scripted_phase_track = phase
                scripted_phase_age = 0
                marker_script_breakout_consec = 0
            scripted_phase_age += 1
            if (
                not right_marker_script_suspend
                and scripted_phase_age >= 2
                and marker_exceeds_scripted_right_drag_goal(
                    right_drag_target_view,
                    scripted_goal[0],
                    scripted_goal[1],
                    pos_thresh_m=RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_POS_M,
                    rot_thresh_rad=RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_ROT_RAD,
                )
            ):
                marker_script_breakout_consec += 1
            elif not right_marker_script_suspend:
                marker_script_breakout_consec = 0
            if (
                not right_marker_script_suspend
                and marker_script_breakout_consec >= RIGHT_DRAG_MARKER_SCRIPTED_BREAKOUT_HOLD_STEPS
            ):
                right_marker_script_suspend = True
                marker_script_breakout_consec = 0
                right_drag_workspace_lower, right_drag_workspace_upper = refresh_right_drag_workspace_bounds_from_marker(
                    right_drag_target_view, device=robot.device
                )
                if not right_marker_suspend_printed:
                    right_marker_suspend_printed = True
                    print(
                        "[INFO] Purple marker off scripted pose → scripted marker sync paused; "
                        "right arm IK follows the sphere (6-DoF). Left auto continues. "
                        "Restart the demo to resume scripted right path."
                    )

        if phase == "approach_hover":
            approach_stag_steps += 1
            if approach_stag_steps == 1:
                approach_anchor_ee = left_ee_pos_w.clone()
            target_p = top_grasp_hover_target_w(parcel_pos_w, hz)
            ik_p, ik_q = target_p, q_grasp
            left_scripted_pos_w = ik_p.clone()
            left_scripted_quat_w = ik_q.clone()
            set_side_gripper_open(robot, "left")
            err = torch.norm(left_ee_pos_w - ik_p).item()
            d_xy = torch.norm((left_ee_pos_w - ik_p)[:, 0:2], dim=-1).item()
            d_z = (left_ee_pos_w - ik_p).abs()[:, 2].item()
            hover_ok = d_xy < AUTO_APPROACH_MAX_XY_ERR_M and d_z < AUTO_APPROACH_MAX_Z_ERR_M
            stable_ctr = stable_ctr + 1 if hover_ok else 0
            forced_descend = False
            if GRASP_AUTO_FORCE_PHASE_ON_STAGNATION and approach_stag_steps >= stagnation_window_steps:
                assert approach_anchor_ee is not None
                drift = torch.norm(left_ee_pos_w - approach_anchor_ee).item()
                if drift < AUTO_IK_STAGNATION_MAX_EE_DRIFT_M and err > AUTO_APPROACH_POS_ERR_M:
                    print("[INFO] Auto: approach stagnation — switching to descend.")
                    forced_descend = True
                approach_stag_steps = 0

            if stable_ctr >= AUTO_APPROACH_STABLE_STEPS or forced_descend:
                phase = "descend"
                stable_ctr = 0
                approach_stag_steps = 0
                descend_stag_steps = 0

        elif phase == "descend":
            descend_stag_steps += 1
            if descend_stag_steps == 1:
                descend_anchor_ee = left_ee_pos_w.clone()
            target_p = top_grasp_descend_target_w(parcel_pos_w, hz, grasp_top_m)
            ik_p, ik_q = target_p, q_grasp
            left_scripted_pos_w = ik_p.clone()
            left_scripted_quat_w = ik_q.clone()
            set_side_gripper_open(robot, "left")
            err = torch.norm(left_ee_pos_w - ik_p).item()
            stable_ctr = stable_ctr + 1 if err < AUTO_DESCEND_POS_ERR_M else 0
            stagnation_grasp = False
            if GRASP_AUTO_FORCE_PHASE_ON_STAGNATION and descend_stag_steps >= stagnation_window_steps:
                assert descend_anchor_ee is not None
                drift = torch.norm(left_ee_pos_w - descend_anchor_ee).item()
                if drift < AUTO_IK_STAGNATION_MAX_EE_DRIFT_M and err > AUTO_DESCEND_POS_ERR_M:
                    print("[INFO] Auto: descend stagnation — closing gripper to parcel width.")
                    stagnation_grasp = True
                descend_stag_steps = 0

            if stable_ctr >= AUTO_DESCEND_STABLE_STEPS:
                _commit_left_grasp_to_handover()
                descend_stag_steps = 0
            elif stagnation_grasp:
                _commit_left_grasp_to_handover()

        elif phase == "grip_settle":
            target_p = left_ee_pos_w.clone()
            ik_p, ik_q = target_p, q_grasp
            left_scripted_pos_w = ik_p.clone()
            left_scripted_quat_w = ik_q.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            parcel_rest_ok = False
            if settle_steps_left > 0:
                grip_settle_parcel_anchor = None
                grip_settle_tail_ctr = 0
                settle_steps_left -= 1
            else:
                if grip_settle_parcel_anchor is None:
                    grip_settle_parcel_anchor = parcel_pos_w.clone()
                drift_m = float(torch.norm(parcel_pos_w - grip_settle_parcel_anchor).item())
                if drift_m > float(GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M):
                    grip_settle_parcel_anchor = parcel_pos_w.clone()
                    grip_settle_tail_ctr = 0
                else:
                    grip_settle_tail_ctr += 1
                parcel_rest_ok = grip_settle_tail_ctr >= int(GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS)

            if settle_steps_left <= 0 and parcel_rest_ok:
                grip_settle_parcel_anchor = None
                grip_settle_tail_ctr = 0
                if (
                    not pure_physics_no_carry
                    and GRASP_KINEMATIC_CARRY_ON_QUALITY_OK
                    and parcel_top_grasp_quality_ok_for_carry(parcel_pos_w, left_ee_pos_w, hz)
                ):
                    attach_rel_pos, attach_rel_quat = compute_parcel_latch_relative_to_left_ee(
                        parcel_view, robot, left_ee_body_idx
                    )
                    enable_parcel_kinematic_carry()
                    latched = True
                    latched_side = "left"
                    print("[INFO] Grasp quality OK → kinematic carry for handover (aligned top grasp).")
                else:
                    if not pure_physics_no_carry and GRASP_KINEMATIC_CARRY_ON_QUALITY_OK:
                        print(
                            "[INFO] Grasp quality weak or disabled → parcel stays dynamic "
                            "(may slip when arm lifts)."
                        )
                    latched = False
                left_pre_handover_lift_goal_w = left_ee_pos_w.clone()
                left_pre_handover_lift_goal_w[:, 2] += float(LEFT_POST_GRASP_PRE_HANDOVER_LIFT_DELTA_Z_M)
                phase = "left_pre_handover_lift"
                stable_ctr = 0
                print(
                    "[INFO] Left post-grasp: lifting +world Z by "
                    f"{LEFT_POST_GRASP_PRE_HANDOVER_LIFT_DELTA_Z_M * 100:.0f} cm before handover pose."
                )

        elif phase == "left_pre_handover_lift":
            assert left_pre_handover_lift_goal_w is not None
            ik_p = left_pre_handover_lift_goal_w.clone()
            ik_q = q_grasp
            left_scripted_pos_w = ik_p.clone()
            left_scripted_quat_w = ik_q.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            err = torch.norm(left_ee_pos_w - ik_p).item()
            stable_ctr = (
                stable_ctr + 1
                if err < float(LEFT_POST_GRASP_PRE_HANDOVER_LIFT_POS_TOL_M)
                else 0
            )
            if stable_ctr >= int(LEFT_POST_GRASP_PRE_HANDOVER_LIFT_STABLE_STEPS):
                phase = "handover"
                stable_ctr = 0
                handover_ticks = 0
                handover_converged_printed = False
                post_grasp_z_guard = 0

        elif phase == "handover":
            handover_ticks += 1
            ik_p = handover_cmd_pos_w.clone()
            ik_q = handover_cmd_quat_w
            if post_grasp_z_guard > 0:
                ik_p[:, 2] = torch.maximum(ik_p[:, 2], left_ee_pos_w[:, 2])
                post_grasp_z_guard -= 1
            left_scripted_pos_w = ik_p.clone()
            left_scripted_quat_w = ik_q.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            err = torch.norm(left_ee_pos_w - ik_p).item()
            stable_ctr = stable_ctr + 1 if err < 0.02 else 0
            if (stable_ctr > 25 or handover_ticks > max(1, int(round(2.0 / physics_dt)))) and not handover_converged_printed:
                handover_converged_printed = True
                parcel_pos_w, _ = parcel_view.get_world_poses()
                com = (
                    float(parcel_pos_w[0, 0].item()),
                    float(parcel_pos_w[0, 1].item()),
                    float(parcel_pos_w[0, 2].item()),
                )
                upd_wp = compute_right_autonomy_scripted_goals_measured_left_tcp(
                    robot,
                    left_ee_body_idx,
                    parcel_view,
                    right_autonomy_grasp_mode,
                    grasp_zone_center=GRASP_ZONE_CENTER,
                    device=device,
                    dtype=dtype,
                )
                if upd_wp is not None:
                    right_auto_p1, right_auto_p2, right_auto_q = upd_wp
                else:
                    right_auto_p1, right_auto_p2, right_auto_q = compute_right_autonomy_scripted_goals_from_parcel_and_left(
                        com, handover_cmd_quat_w, right_autonomy_grasp_mode, device=device, dtype=dtype
                    )
                wp1 = tuple(float(right_auto_p1[0, i].item()) for i in range(3))
                wp2 = tuple(float(right_auto_p2[0, i].item()) for i in range(3))
                print(
                    "[INFO] Left at interaction / handover pose. Scripted right arm from parcel COM "
                    f"{[round(v, 4) for v in com]} m, mode={right_autonomy_grasp_mode!r} (measured left TCP quat + geometry) → "
                    f"wp1 {[round(v, 4) for v in wp1]} m, "
                    f"wp2 {[round(v, 4) for v in wp2]} m; place phase uses same orientation."
                )
                phase = "right_autonomy_wp1"
                stable_ctr = 0

        elif phase == "right_autonomy_wp1":
            left_scripted_pos_w = handover_cmd_pos_w.clone()
            left_scripted_quat_w = handover_cmd_quat_w.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            set_side_gripper_open(robot, "right")
            if not right_marker_script_suspend:
                sync_right_pregrasp_marker(right_drag_target_view, right_auto_p1, right_auto_q)
            right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
            ok_wp1 = right_autonomy_tcp_goal_satisfied_tol(
                right_ee_pos_w,
                right_ee_quat_w,
                right_auto_p1,
                right_auto_q,
                pos_tol_m=float(RIGHT_AUTONOMY_WP1_TO_WP2_POS_ERR_M),
                orient_tol_rad=float(RIGHT_AUTONOMY_WP1_TO_WP2_ORIENT_ERR_RAD),
            )
            if right_marker_script_suspend:
                stable_ctr = 0
            else:
                stable_ctr = stable_ctr + 1 if ok_wp1 else 0
            if stable_ctr >= int(RIGHT_AUTONOMY_WP1_TO_WP2_STABLE_STEPS):
                phase = "right_autonomy_wp2"
                stable_ctr = 0

        elif phase == "right_autonomy_wp2":
            upd_wp = compute_right_autonomy_scripted_goals_measured_left_tcp(
                robot,
                left_ee_body_idx,
                parcel_view,
                right_autonomy_grasp_mode,
                grasp_zone_center=GRASP_ZONE_CENTER,
                device=device,
                dtype=dtype,
            )
            if upd_wp is not None:
                right_auto_p1, right_auto_p2, right_auto_q = upd_wp
            left_scripted_pos_w = handover_cmd_pos_w.clone()
            left_scripted_quat_w = handover_cmd_quat_w.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            set_side_gripper_open(robot, "right")
            if not right_marker_script_suspend:
                sync_right_pregrasp_marker(right_drag_target_view, right_auto_p2, right_auto_q)
            right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
            ok_wp2 = right_autonomy_tcp_goal_satisfied(right_ee_pos_w, right_ee_quat_w, right_auto_p2, right_auto_q)
            if right_marker_script_suspend:
                stable_ctr = 0
            else:
                stable_ctr = stable_ctr + 1 if ok_wp2 else 0
            if stable_ctr >= RIGHT_AUTONOMY_STABLE_STEPS:
                phase = "right_autonomy_grip_settle"
                stable_ctr = 0
                right_grip_settle_steps = 0

        elif phase == "right_autonomy_grip_settle":
            upd_wp = compute_right_autonomy_scripted_goals_measured_left_tcp(
                robot,
                left_ee_body_idx,
                parcel_view,
                right_autonomy_grasp_mode,
                grasp_zone_center=GRASP_ZONE_CENTER,
                device=device,
                dtype=dtype,
            )
            if upd_wp is not None:
                right_auto_p1, right_auto_p2, right_auto_q = upd_wp
            left_scripted_pos_w = handover_cmd_pos_w.clone()
            left_scripted_quat_w = handover_cmd_quat_w.clone()
            set_side_gripper_for_demo_parcel(robot, "left")
            if not right_marker_script_suspend:
                sync_right_pregrasp_marker(right_drag_target_view, right_auto_p2, right_auto_q)

            # Bilateral latch only when contacts hold *and* TCP is still at the wp2 goal (same gate as entering
            # this phase), so incidental touches while the arm is short of pose do not commit early.
            right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
            if right_marker_script_suspend:
                mp_g, mq_g = right_drag_target_view.get_world_poses()
                grasp_tcp_at_wp2 = right_autonomy_tcp_goal_satisfied(
                    right_ee_pos_w, right_ee_quat_w, mp_g, mq_g
                )
            else:
                grasp_tcp_at_wp2 = right_autonomy_tcp_goal_satisfied(
                    right_ee_pos_w, right_ee_quat_w, right_auto_p2, right_auto_q
                )
            single_local_idx = (
                right_parcel_any_filtered_contact_body_local_idx(
                    right_parcel_contact_sensor, RIGHT_AUTONOMY_SINGLE_FINGER_PARCEL_FORCE_MIN_N
                )
                if right_parcel_contact_sensor is not None and grasp_tcp_at_wp2
                else None
            )
            if (
                single_local_idx is not None
                and not pure_physics_no_carry
                and GRASP_KINEMATIC_CARRY_ON_QUALITY_OK
                and right_partial_attach_body_idx is None
                and right_sensor_body_to_robot_body_idx is not None
                and single_local_idx < len(right_sensor_body_to_robot_body_idx)
            ):
                partial_body_idx = right_sensor_body_to_robot_body_idx[single_local_idx]
                if partial_body_idx >= 0:
                    if latched and latched_side == "left":
                        disable_parcel_kinematic_carry()
                    attach_rel_pos, attach_rel_quat = compute_parcel_latch_relative_to_ee(
                        parcel_view, robot, partial_body_idx
                    )
                    enable_parcel_kinematic_carry()
                    latched = True
                    latched_side = "right_finger"
                    right_partial_attach_body_idx = partial_body_idx
                    print(
                        "[INFO] Right single-finger contact detected → detach from left, attach parcel to contacted "
                        "right finger while continuing close."
                    )
            right_grip_settle_steps += 1
            hold_done = right_grip_settle_steps >= right_grip_hold_steps

            if hold_done:
                freeze_right_gripper_finger_targets(robot)
                if latched and latched_side == "left":
                    disable_parcel_kinematic_carry()
                    latched = False
                    attach_rel_pos = None
                    attach_rel_quat = None
                carry_ok = latched and latched_side == "right_finger"
                if not pure_physics_no_carry and GRASP_KINEMATIC_CARRY_ON_QUALITY_OK:
                    if not carry_ok:
                        carry_ok = parcel_carry_quality_ok_for_right_kinematic(
                            right_autonomy_grasp_mode, parcel_pos_w, right_ee_pos_w, hz
                        )
                if carry_ok:
                    attach_rel_pos, attach_rel_quat = compute_parcel_latch_relative_to_ee(
                        parcel_view, robot, right_ee_body_idx
                    )
                    enable_parcel_kinematic_carry()
                    latched = True
                    latched_side = "right"
                    right_partial_attach_body_idx = None
                    print(
                        f"[INFO] Right grasp hold {RIGHT_AUTONOMY_GRASP_HOLD_S:.2f}s done → freeze fingers, "
                        "kinematic carry on right TCP; opening left."
                    )
                else:
                    if latched and latched_side == "right_finger":
                        disable_parcel_kinematic_carry()
                        latched = False
                        right_partial_attach_body_idx = None
                        attach_rel_pos = None
                        attach_rel_quat = None
                    print(
                        f"[INFO] Right grasp hold {RIGHT_AUTONOMY_GRASP_HOLD_S:.2f}s done: "
                        "no kinematic carry (heuristic failed or latch disabled)."
                    )
                phase = "right_autonomy_open_left"
                right_auto_open_left_ticks = max(1, int(round(0.35 / physics_dt)))
                if latched and latched_side == "right":
                    right_tcp_place_countdown = max(
                        1, int(round(RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S / physics_dt))
                    )
                    print(
                        f"[INFO] Right TCP carry locked — purple marker moves to place hover after "
                        f"{RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S:.1f} s; right arm then follows."
                    )
                else:
                    right_tcp_place_countdown = None
            else:
                set_side_gripper_for_demo_parcel(robot, "right")

        elif phase == "right_autonomy_open_left":
            left_scripted_pos_w = handover_cmd_pos_w.clone()
            left_scripted_quat_w = handover_cmd_quat_w.clone()
            set_side_gripper_open(robot, "left")
            if not right_marker_script_suspend:
                if place_marker_armed:
                    mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
                    sync_right_pregrasp_marker(right_drag_target_view, place_hover_pos_w, mq)
                else:
                    sync_right_pregrasp_marker(right_drag_target_view, right_auto_p2, right_auto_q)
            if latched and latched_side == "right":
                freeze_right_gripper_finger_targets(robot)
            else:
                set_side_gripper_for_demo_parcel(robot, "right")
            if place_marker_armed and _attempt_place_tcp_release_when_marker_converged():
                pass
            else:
                right_auto_open_left_ticks -= 1
                if right_auto_open_left_ticks <= 0:
                    print(
                        "[INFO] Left opened → left TCP +world Y clearance; right continues toward place zone if armed, "
                        "then both arms return to initial elbow-up TCP."
                    )
                    phase = "left_post_open_y_shift"
                    stable_ctr = 0
                    left_y_anchor_pos = None
                    left_y_anchor_quat = None
                    left_y_shift_goal_pos = None

        elif phase == "left_post_open_y_shift":
            if left_y_anchor_pos is None:
                left_y_anchor_pos = left_ee_pos_w.clone()
                left_y_anchor_quat = robot.data.body_quat_w[:, left_ee_body_idx].clone()
                left_y_shift_goal_pos = left_y_anchor_pos.clone()
                left_y_shift_goal_pos[:, 1] += float(LEFT_POST_OPEN_WORLD_Y_SHIFT_M)
                print(
                    f"[INFO] Left clearance: TCP +{LEFT_POST_OPEN_WORLD_Y_SHIFT_M * 100:.0f} cm world Y "
                    "(orientation unchanged)."
                )
            assert left_y_shift_goal_pos is not None and left_y_anchor_quat is not None
            left_scripted_pos_w = left_y_shift_goal_pos.clone()
            left_scripted_quat_w = left_y_anchor_quat.clone()
            set_side_gripper_open(robot, "left")
            if not right_marker_script_suspend:
                if place_marker_armed:
                    mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
                    sync_right_pregrasp_marker(right_drag_target_view, place_hover_pos_w, mq)
                else:
                    sync_right_pregrasp_marker(right_drag_target_view, right_auto_p2, right_auto_q)
            if latched and latched_side == "right":
                freeze_right_gripper_finger_targets(robot)
            else:
                set_side_gripper_for_demo_parcel(robot, "right")
            if place_marker_armed and _attempt_place_tcp_release_when_marker_converged():
                pass
            else:
                left_ee_quat_w = robot.data.body_quat_w[:, left_ee_body_idx]
                ok_ly = right_autonomy_tcp_goal_satisfied(
                    left_ee_pos_w, left_ee_quat_w, left_y_shift_goal_pos, left_y_anchor_quat
                )
                stable_ctr = stable_ctr + 1 if ok_ly else 0
                if stable_ctr >= RIGHT_AUTONOMY_STABLE_STEPS:
                    left_after_shift_pos_w = left_y_shift_goal_pos.clone()
                    left_after_shift_quat_w = left_y_anchor_quat.clone()
                    phase = "right_place_hover"
                    stable_ctr = 0
                    # Keep ``right_place_tcp_goal_hit_ctr`` / frame counter so TCP convergence during left_post still counts.
                    print("[INFO] Left shift done → right arm (marker) to place zone hover.")

        elif phase == "right_place_hover":
            if not place_goals_refined:
                place_hover_pos_w, _, place_tcp_quat_w = pick_right_place_hover_and_descend_goals(
                    robot,
                    ik_controller_right,
                    right_joint_ids,
                    right_ee_body_idx,
                    right_ee_jacobi_idx,
                    ref_tcp_quat_w=right_ee_quat_w.clone(),
                    device=device,
                    dtype=dtype,
                )
                place_goals_refined = True
            assert left_after_shift_pos_w is not None and left_after_shift_quat_w is not None
            left_scripted_pos_w = left_after_shift_pos_w.clone()
            left_scripted_quat_w = left_after_shift_quat_w.clone()
            set_side_gripper_open(robot, "left")
            if not right_marker_script_suspend:
                mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
                sync_right_pregrasp_marker(right_drag_target_view, place_hover_pos_w, mq)
            if latched and latched_side == "right":
                freeze_right_gripper_finger_targets(robot)
            else:
                set_side_gripper_for_demo_parcel(robot, "right")
            _attempt_place_tcp_release_when_marker_converged()

        elif phase == "right_place_release":
            if not place_goals_refined:
                place_hover_pos_w, _, place_tcp_quat_w = pick_right_place_hover_and_descend_goals(
                    robot,
                    ik_controller_right,
                    right_joint_ids,
                    right_ee_body_idx,
                    right_ee_jacobi_idx,
                    ref_tcp_quat_w=right_ee_quat_w.clone(),
                    device=device,
                    dtype=dtype,
                )
                place_goals_refined = True
            if latched and latched_side in ("right", "right_finger"):
                disable_parcel_kinematic_carry()
                latched = False
                right_partial_attach_body_idx = None
                attach_rel_pos = None
                attach_rel_quat = None
            set_side_gripper_open(robot, "right")
            assert left_after_shift_pos_w is not None and left_after_shift_quat_w is not None
            left_scripted_pos_w = left_after_shift_pos_w.clone()
            left_scripted_quat_w = left_after_shift_quat_w.clone()
            mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
            sync_right_pregrasp_marker(right_drag_target_view, place_hover_pos_w, mq)
            right_place_settle_steps -= 1
            if right_place_settle_steps <= 0:
                place_post_release_lift_pos_w = place_hover_pos_w.clone()
                place_post_release_lift_pos_w[:, 2] += float(RIGHT_PLACE_POST_RELEASE_LIFT_DELTA_Z_M)
                print(
                    "[INFO] Place release settle done → right TCP goal +"
                    f"{RIGHT_PLACE_POST_RELEASE_LIFT_DELTA_Z_M * 100:.0f} cm world Z (then homing after lift gate)."
                )
                phase = "right_place_post_release_lift"
                stable_ctr = 0

        elif phase == "right_place_post_release_lift":
            assert place_post_release_lift_pos_w is not None
            assert left_after_shift_pos_w is not None and left_after_shift_quat_w is not None
            left_scripted_pos_w = left_after_shift_pos_w.clone()
            left_scripted_quat_w = left_after_shift_quat_w.clone()
            set_side_gripper_open(robot, "left")
            set_side_gripper_open(robot, "right")
            mq = place_tcp_quat_w if place_goals_refined else right_ee_quat_w
            sync_right_pregrasp_marker(right_drag_target_view, place_post_release_lift_pos_w, mq)
            ok_lift = right_place_post_release_lift_tcp_goal_satisfied(
                right_ee_pos_w, place_post_release_lift_pos_w
            )
            stable_ctr = stable_ctr + 1 if ok_lift else 0
            if stable_ctr >= int(RIGHT_PLACE_POST_RELEASE_LIFT_STABLE_STEPS):
                print(
                    "[INFO] Post-release lift converged → right TCP to initial elbow-up; "
                    "then synchronized dual-arm home."
                )
                phase = "right_go_home"
                stable_ctr = 0

        elif phase == "right_go_home":
            assert left_after_shift_pos_w is not None and left_after_shift_quat_w is not None
            left_scripted_pos_w = left_after_shift_pos_w.clone()
            left_scripted_quat_w = left_after_shift_quat_w.clone()
            set_side_gripper_open(robot, "left")
            set_side_gripper_open(robot, "right")
            sync_right_pregrasp_marker(right_drag_target_view, initial_right_tcp_pos_w, initial_right_tcp_quat_w)
            right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
            ok_rh = right_autonomy_tcp_goal_satisfied(
                right_ee_pos_w, right_ee_quat_w, initial_right_tcp_pos_w, initial_right_tcp_quat_w
            )
            stable_ctr = stable_ctr + 1 if ok_rh else 0
            if stable_ctr >= RIGHT_AUTONOMY_STABLE_STEPS:
                print("[INFO] Right at initial elbow-up — synchronized dual-arm home.")
                phase = "both_arms_home_pregrasp"
                stable_ctr = 0

        elif phase == "both_arms_home_pregrasp":
            left_scripted_pos_w = initial_left_tcp_pos_w.clone()
            left_scripted_quat_w = initial_left_tcp_quat_w.clone()
            set_side_gripper_open(robot, "left")
            if not right_marker_script_suspend:
                sync_right_pregrasp_marker(right_drag_target_view, initial_right_tcp_pos_w, initial_right_tcp_quat_w)
            set_side_gripper_open(robot, "right")
            left_ee_quat_w = robot.data.body_quat_w[:, left_ee_body_idx]
            right_ee_quat_w = robot.data.body_quat_w[:, right_ee_body_idx]
            ok_l = right_autonomy_tcp_goal_satisfied(
                left_ee_pos_w, left_ee_quat_w, initial_left_tcp_pos_w, initial_left_tcp_quat_w
            )
            if right_marker_script_suspend:
                mp_r, mq_r = right_drag_target_view.get_world_poses()
                ok_r = right_autonomy_tcp_goal_satisfied(right_ee_pos_w, right_ee_quat_w, mp_r, mq_r)
            else:
                ok_r = right_autonomy_tcp_goal_satisfied(
                    right_ee_pos_w, right_ee_quat_w, initial_right_tcp_pos_w, initial_right_tcp_quat_w
                )
            stable_ctr = stable_ctr + 1 if (ok_l and ok_r and not right_marker_script_suspend) else 0
            if stable_ctr >= RIGHT_AUTONOMY_STABLE_STEPS:
                print(
                    "[INFO] Auto sequence complete: both arms at initial pose; "
                    "gray `/World/Target` and purple marker drive left/right IK goals."
                )
                phase = "done"
                stable_ctr = 0

        elif phase == "done":
            left_scripted_pos_w = initial_left_tcp_pos_w.clone()
            left_scripted_quat_w = initial_left_tcp_quat_w.clone()
            set_side_gripper_open(robot, "left")
            if not right_post_autonomy_workspace_refreshed:
                right_drag_workspace_lower, right_drag_workspace_upper = refresh_right_drag_workspace_bounds_from_marker(
                    right_drag_target_view, device=robot.device
                )
                right_post_autonomy_workspace_refreshed = True
                print(
                    "[INFO] Post-autonomy: right arm follows the purple marker only (marker not snapped to TCP). "
                    f"`{RIGHT_DRAG_TARGET_XFORM_PATH}` or set_right_drag_target_world_pose_usd(...)."
                )

        assert left_scripted_pos_w is not None and left_scripted_quat_w is not None
        left_phases_force_script_snap = phase in ("both_arms_home_pregrasp", "done", "left_pre_handover_lift")

        if not left_phases_force_script_snap:
            if phase != left_scripted_phase_track:
                left_scripted_phase_track = phase
                left_scripted_phase_age = 0
                left_target_breakout_consec = 0
            else:
                left_scripted_phase_age += 1

            if (
                not left_target_script_suspend
                and left_scripted_phase_age >= 2
                and marker_exceeds_scripted_left_target_goal(
                    target_view,
                    left_scripted_pos_w,
                    left_scripted_quat_w,
                    pos_thresh_m=LEFT_TARGET_SCRIPTED_BREAKOUT_POS_M,
                    rot_thresh_rad=LEFT_TARGET_SCRIPTED_BREAKOUT_ROT_RAD,
                )
            ):
                left_target_breakout_consec += 1
            elif not left_target_script_suspend:
                left_target_breakout_consec = 0

            if (
                not left_target_script_suspend
                and left_target_breakout_consec >= LEFT_TARGET_SCRIPTED_BREAKOUT_HOLD_STEPS
            ):
                left_target_script_suspend = True
                left_target_breakout_consec = 0
                left_drag_workspace_lower, left_drag_workspace_upper = refresh_left_drag_workspace_bounds_from_marker(
                    target_view, device=robot.device
                )
                if not left_target_suspend_printed:
                    left_target_suspend_printed = True
                    print(
                        "[INFO] Gray /World/Target off scripted pose → scripted left-target sync paused; "
                        "left arm IK follows the sphere (6-DoF). Right auto continues. "
                        "Restart the demo to resume scripted left-target snaps."
                    )

        if (not left_target_script_suspend) or left_phases_force_script_snap:
            target_view.set_world_poses(left_scripted_pos_w, left_scripted_quat_w)

        step_left_arm_follow_target(
            robot=robot,
            target_view=target_view,
            ik_controller=ik_controller_left,
            left_joint_ids=left_joint_ids,
            ee_body_idx=left_ee_body_idx,
            ee_jacobi_idx=left_ee_jacobi_idx,
            workspace_lower=left_drag_workspace_lower,
            workspace_upper=left_drag_workspace_upper,
            debug=args_cli.debug_ik,
        )

        if not right_drag_workspace_inited:
            right_drag_workspace_lower, right_drag_workspace_upper = move_right_drag_target_to_right_ee(
                robot, right_ee_body_idx, right_drag_target_view
            )
            right_drag_workspace_inited = True
            print(
                "[INFO] Right arm tracks purple sphere every step; scripted moves update the marker pose. "
                f"`{RIGHT_DRAG_TARGET_XFORM_PATH}`"
            )
        assert right_drag_workspace_lower is not None and right_drag_workspace_upper is not None
        # Full 6-DoF vs purple marker (including place hover orientation: inner jaw vs horizontal).
        step_right_arm_follow_drag_target(
            robot=robot,
            drag_target_view=right_drag_target_view,
            ik_controller=ik_controller_right,
            right_joint_ids=right_joint_ids,
            ee_body_idx=right_ee_body_idx,
            ee_jacobi_idx=right_ee_jacobi_idx,
            workspace_lower=right_drag_workspace_lower,
            workspace_upper=right_drag_workspace_upper,
            debug=args_cli.debug_ik,
        )

        if args_cli.debug_ik and step_count % 30 == 0:
            pq = parcel_pos_w[0].tolist()
            print(
                f"[AUTO DEBUG] phase={phase} "
                f"parcel_w={[round(v, 4) for v in pq]} "
                f"left_ee_w={[round(float(v), 4) for v in left_ee_pos_w[0].tolist()]} "
                f"right_ee_w={[round(float(v), 4) for v in right_ee_pos_w[0].tolist()]}"
            )

        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        if latched and attach_rel_pos is not None and attach_rel_quat is not None:
            if latched_side == "left":
                sync_idx = left_ee_body_idx
            elif latched_side == "right_finger" and right_partial_attach_body_idx is not None:
                sync_idx = right_partial_attach_body_idx
            else:
                sync_idx = right_ee_body_idx
            sync_parcel_with_ee(parcel_view, robot, sync_idx, attach_rel_pos, attach_rel_quat)
        step_count += 1


def main() -> None:
    usd_path = validate_openarmx_usd_path()
    print(f"[INFO] Using OpenArmX USD: {usd_path}")

    sim_cfg = sim_utils.SimulationCfg(
        dt=0.01,
        device=args_cli.physics_device,
        physx=sim_utils.PhysxCfg(
            solve_articulation_contact_last=True,
            enable_ccd=True,
            min_position_iteration_count=4,
            min_velocity_iteration_count=2,
        ),
        # OpenArmX finger meshes often rely on default material; raise scene default + max combine vs parcel.
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="max",
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.0, -1.8, 1.6], target=[0.1, 0.2, 0.85])

    robot = design_scene(spawn_ik_target_sphere=True)
    sim.reset()

    left_joint_ids, left_ee_body_idx, left_ee_jacobi_idx, left_joint_names, left_ee_body_name = (
        resolve_left_arm_control_indices(robot)
    )
    right_joint_ids, right_ee_body_idx, right_ee_jacobi_idx, right_joint_names, right_ee_body_name = (
        resolve_right_arm_control_indices(robot)
    )
    ik_controller_left = create_left_arm_controller(device=sim.device)
    ik_controller_right = create_right_arm_controller(device=sim.device)

    print(f"[INFO] Left arm joints: {left_joint_names}")
    print(f"[INFO] Left end-effector body: {left_ee_body_name}")
    print(f"[INFO] Right arm joints: {right_joint_names}")
    print(f"[INFO] Right end-effector body: {right_ee_body_name}")

    reset_robot(robot)
    apply_elbow_up_pregrasp_pose(robot)

    for _ in range(90):
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())

    right_pc_sensor = try_create_right_hand_parcel_contact_sensor(robot)
    if right_pc_sensor is not None:
        print("[INFO] Right-hand vs parcel ContactSensor active (bilateral grasp gate).")
    else:
        print("[INFO] Right-hand parcel contact sensor unavailable → right grasp uses timeout + geometry heuristic.")

    if args_cli.interactive:
        target_view = create_target_view(device=sim.device)
        right_drag_target_view = create_right_pregrasp_marker_view(device=sim.device)
        _run_interactive_loop(
            sim,
            robot,
            target_view,
            right_drag_target_view,
            ik_controller_left,
            ik_controller_right,
            left_joint_ids,
            left_ee_body_idx,
            left_ee_jacobi_idx,
            right_joint_ids,
            right_ee_body_idx,
            right_ee_jacobi_idx,
        )
    else:
        parcel_view = create_parcel_view(device=sim.device)
        target_view = create_target_view(device=sim.device)
        right_drag_target_view = create_right_pregrasp_marker_view(device=sim.device)
        print(
            "[INFO] Auto: gray `/World/Target` follows the scripted left IK goal each step; "
            "drag it off that pose to take manual control (same breakout idea as the purple sphere)."
        )
        robot.update(sim.get_physics_dt())
        initial_left_tcp_pos_w = robot.data.body_pos_w[:, left_ee_body_idx].clone()
        initial_left_tcp_quat_w = robot.data.body_quat_w[:, left_ee_body_idx].clone()
        initial_right_tcp_pos_w = robot.data.body_pos_w[:, right_ee_body_idx].clone()
        initial_right_tcp_quat_w = robot.data.body_quat_w[:, right_ee_body_idx].clone()
        _run_auto_handover_sequence(
            sim,
            robot,
            parcel_view,
            target_view,
            right_drag_target_view,
            ik_controller_left,
            ik_controller_right,
            left_joint_ids,
            left_ee_body_idx,
            left_ee_jacobi_idx,
            right_joint_ids,
            right_ee_body_idx,
            right_ee_jacobi_idx,
            pure_physics_no_carry=args_cli.pure_physics_no_carry,
            right_parcel_contact_sensor=right_pc_sensor,
            initial_left_tcp_pos_w=initial_left_tcp_pos_w,
            initial_left_tcp_quat_w=initial_left_tcp_quat_w,
            initial_right_tcp_pos_w=initial_right_tcp_pos_w,
            initial_right_tcp_quat_w=initial_right_tcp_quat_w,
            right_autonomy_grasp_mode=args_cli.right_autonomy_grasp,
        )


if __name__ == "__main__":
    main()
    simulation_app.close()
