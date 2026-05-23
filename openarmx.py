"""OpenArmX asset configuration for the external DragLab project."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

DEFAULT_OPENARMX_USD_DIR = "/home/i4090/openarmx_ws/src/openarmx_assert/usd"
DEFAULT_OPENARMX_USD_NAME = "openarmx_bimanual.usd"


def get_openarmx_usd_dir() -> str:
    """Return the configured external OpenArmX USD directory."""
    return os.environ.get("OPENARMX_USD_DIR", DEFAULT_OPENARMX_USD_DIR)


def get_openarmx_usd_path() -> str:
    """Return the configured OpenArmX bimanual USD path."""
    return os.path.join(get_openarmx_usd_dir(), DEFAULT_OPENARMX_USD_NAME)


def validate_openarmx_usd_path() -> str:
    """Validate the configured OpenArmX USD path."""
    usd_path = get_openarmx_usd_path()
    if not os.path.isfile(usd_path):
        raise FileNotFoundError(
            "OpenArmX USD not found. "
            f"Expected at: {usd_path}. "
            "Set OPENARMX_USD_DIR to the directory containing openarmx_bimanual.usd."
        )
    return usd_path


OPENARMX_BI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=get_openarmx_usd_path(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarmx_left_joint1": 0.0,
            "openarmx_left_joint2": 0.0,
            "openarmx_left_joint3": 0.0,
            "openarmx_left_joint4": 0.8,
            "openarmx_left_joint5": 0.0,
            "openarmx_left_joint6": 0.0,
            "openarmx_left_joint7": 0.0,
            "openarmx_right_joint1": 0.0,
            "openarmx_right_joint2": 0.0,
            "openarmx_right_joint3": 0.0,
            "openarmx_right_joint4": 0.8,
            "openarmx_right_joint5": 0.0,
            "openarmx_right_joint6": 0.0,
            "openarmx_right_joint7": 0.0,
            "openarmx_left_finger_joint.*": 0.0,
            "openarmx_right_finger_joint.*": 0.0,
        },
    ),
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "openarmx_left_joint[1-7]",
                "openarmx_right_joint[1-7]",
            ],
            velocity_limit_sim={
                "openarmx_left_joint[1-2]": 2.175,
                "openarmx_right_joint[1-2]": 2.175,
                "openarmx_left_joint[3-4]": 2.175,
                "openarmx_right_joint[3-4]": 2.175,
                "openarmx_left_joint[5-7]": 2.61,
                "openarmx_right_joint[5-7]": 2.61,
            },
            effort_limit_sim={
                "openarmx_left_joint[1-2]": 40.0,
                "openarmx_right_joint[1-2]": 40.0,
                "openarmx_left_joint[3-4]": 27.0,
                "openarmx_right_joint[3-4]": 27.0,
                "openarmx_left_joint[5-7]": 7.0,
                "openarmx_right_joint[5-7]": 7.0,
            },
            stiffness=120.0,
            damping=12.0,
        ),
        "openarm_gripper": ImplicitActuatorCfg(
            joint_names_expr=[
                "openarmx_left_finger_joint.*",
                "openarmx_right_finger_joint.*",
            ],
            # Softer finger PD vs rigid parcel: very high K fights contact constraints → jitter; use effort cap for squeeze.
            velocity_limit_sim=0.15,
            effort_limit_sim=900.0,
            stiffness=5.0e3,
            damping=4.8e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

OPENARMX_BI_HIGH_PD_CFG = OPENARMX_BI_CFG.copy()
OPENARMX_BI_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
OPENARMX_BI_HIGH_PD_CFG.spawn.activate_contact_sensors = True
OPENARMX_BI_HIGH_PD_CFG.actuators["openarm_arm"].stiffness = 400.0
OPENARMX_BI_HIGH_PD_CFG.actuators["openarm_arm"].damping = 80.0
