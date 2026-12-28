"""RB-Y1M (fixed base) with a Wuji Hand 1 on the right arm, as an IsaacLab-Arena embodiment for DexBench scenes.

The USD comes from ``scripts/rby1_isaac_asset.py`` (the original DexBench RB-Y1M + Wuji2 URDF, right Wuji2 replaced by
the Wuji1 of ``tpg.robot.xarm6_wuji`` at the mount of ``outputs/rby1/model_notes.md``; left arm, left hand, head and
wheels welded at ``retail_ready``) converted by ``dexbench/rby1_convert.sh``. Articulated: torso_0..5, right_arm_0..6,
right_finger{1..5}_joint{1..4} (33). Torso joints not active in ``TPG_ROBOT`` (rb7: none, rb8: torso_5, rb13: all)
are held at ``retail_ready`` by their drives.

For TPG_RB_DUAL=1 the matching dual USD adds 20 driven left fingers and two
neck joints. These hold the inspection pose outside the RB13 action vector.

Import after the simulation app has started; ``register()`` puts the base at the plain Gondola anchor of the RB-Y1M
(1.53, 0.70, 0), facing -x (yaw pi), as ``tpg.robot.rby1_wuji.RobotSpec.base_world``. The xArm embodiment
(``embodiment.py``) is unchanged.
"""

from __future__ import annotations

import json
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.pose import Pose

from tpg_arena.embodiment import (
  ACTUATORS_JSON,
  HAND_OPEN_LO,
  TpgActionCfg,
  TpgEventCfg,
  TpgObservationCfg,
  _NoCameras,
)

BASE_MODEL = "tpg_rby1m_wuji1"
USD_PATH = os.environ.get("TPG_RB_USD", "/workspaces/tpg_robot/usd/rby1m_wuji1.usd/rby1m_wuji1/rby1m_wuji1.usda")
DUAL = os.getenv("TPG_RB_DUAL") == "1"
GONDOLA_XYZ = (1.53, 0.70, 0.0)  # DexBench RBY1M override; yaw pi comes from the anchor's facing target

TORSO = tuple(f"torso_{i}" for i in range(6))
RIGHT_ARM = tuple(f"right_arm_{i}" for i in range(7))
HAND = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
READY = {
  **dict(zip(TORSO, (0.0, 0.5236, -1.0472, 0.5236, 0.0, 0.0), strict=True)),
  **dict(zip(RIGHT_ARM, (0.45, -0.425, 0.0, -2.01, 0.0, -0.175, -0.3), strict=True)),
}
# Torso joints the controller drives, per TPG_ROBOT (CONTRACT.md); the others stay at READY.
ACTIVE = {"rb7": RIGHT_ARM, "rb8": RIGHT_ARM + TORSO[-1:], "rb13": RIGHT_ARM + TORSO}


def active_joints(mode: str | None = None) -> tuple[str, ...]:
  return ACTIVE[mode or os.environ.get("TPG_ROBOT", "rb7")]


def ready_joint_pos() -> dict[str, float]:
  q = dict(READY)
  if DUAL:
    q.update(head_0=-.04, head_1=.82, left_finger1_joint1=.06)
  q.update({n: max(0.0, lo) for n, lo in zip(HAND, HAND_OPEN_LO, strict=True)})
  if os.environ.get("TPG_INIT_Q"):  # active arm joints (TPG_ROBOT order) then 20 hand values
    q.update(zip([*active_joints(), *HAND], json.loads(os.environ["TPG_INIT_Q"]), strict=False))
  return q


DRIVES = os.environ.get("TPG_RB_DRIVES", "default").lower()
# Arm and torso drive sets (TPG_RB_DRIVES); the hand is the same in all of them.
#   default    kp 4000 / kd 400, as the MuJoCo RB model
#   extraction DexBench DexBenchRby1Wuji2JointEmbodiment.extraction_actuator_overrides (rby1_wuji2.py l.479)
#   inertia    default gains plus armature (arm 0.10, torso 10)
#   mjcf       default gains plus the MuJoCo RB model's joint armature 10 on arm and torso (rby1.xml <default><joint
#              armature="10" damping="50">). Its passive joint damping 50 is NOT added (separate question).
_DRIVE_SETS = {
  "default": {
    "torso": dict(stiffness=4000.0, damping=400.0),
    "right_arm": dict(stiffness=4000.0, damping=400.0),
  },
  "extraction": {
    "torso": dict(stiffness=800.0, damping=200.0, armature=10.0, effort_limit_sim=1000.0, velocity_limit_sim=1e6),
    "right_arm": dict(stiffness=3000.0, damping=100.0, armature=0.01, effort_limit_sim=100.0, velocity_limit_sim=1e6),
  },
  "inertia": {
    "torso": dict(stiffness=4000.0, damping=400.0, armature=10.0),
    "right_arm": dict(stiffness=4000.0, damping=400.0, armature=0.10),
  },
  "mjcf": {
    "torso": dict(stiffness=4000.0, damping=400.0, armature=10.0),
    "right_arm": dict(stiffness=4000.0, damping=400.0, armature=10.0),
  },
}
if DRIVES not in _DRIVE_SETS:
  raise ValueError(f"TPG_RB_DRIVES must be one of {sorted(_DRIVE_SETS)}, not {DRIVES!r}")


def _actuators() -> dict:
  """Torso and arm per ``TPG_RB_DRIVES`` (default: as in the MuJoCo RB model, kp 4000, kd 400); hand from the
  calibrated Wuji1 table in every case."""
  drives = _DRIVE_SETS[DRIVES]
  print(f"[tpg] RB drives {DRIVES}: {drives}", flush=True)
  out = {
    "torso": ImplicitActuatorCfg(joint_names_expr=["torso_[0-5]"], **drives["torso"]),
    "right_arm": ImplicitActuatorCfg(joint_names_expr=["right_arm_[0-6]"], **drives["right_arm"]),
  }
  if DUAL:
    out["neck"] = ImplicitActuatorCfg(joint_names_expr=["head_[01]"], stiffness=300., damping=20., armature=.1)
    out["left_hand"] = ImplicitActuatorCfg(joint_names_expr=["left_finger.*"], stiffness=8., damping=.25, armature=.0005)
  if not os.path.exists(ACTUATORS_JSON):
    out["hand"] = ImplicitActuatorCfg(joint_names_expr=["right_finger.*"], stiffness=20.0, damping=1.0)
    return out
  table = json.load(open(ACTUATORS_JSON))
  out["hand"] = ImplicitActuatorCfg(
    joint_names_expr=["right_finger.*"],
    stiffness={n: table[n]["stiffness"] for n in HAND},
    damping={n: table[n]["damping"] for n in HAND},
    effort_limit_sim={n: table[n]["effort"] for n in HAND},
    velocity_limit_sim=100.0,
    armature={n: table[n]["armature"] for n in HAND},
    friction={n: table[n]["friction"] for n in HAND},
  )
  return out


ROBOT_CFG = ArticulationCfg(
  prim_path="{ENV_REGEX_NS}/Robot",
  spawn=sim_utils.UsdFileCfg(
    usd_path=USD_PATH,
    activate_contact_sensors=os.environ.get("TPG_CONTACT_SENSORS", "0") == "1",
    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
      enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
    ),
  ),
  init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=ready_joint_pos()),
  actuators=_actuators(),
)


@configclass
class TpgRbSceneCfg:
  robot: ArticulationCfg = ROBOT_CFG


@register_asset
class TpgRby1mWuji1Embodiment(EmbodimentBase):
  """RB-Y1M fixed base + Wuji Hand 1 (right); absolute joint-position actions for all 33 joints."""

  name = "tpg_rby1m_wuji1"
  base_model = BASE_MODEL
  default_arm_mode = ArmMode.SINGLE_ARM

  def __init__(self, enable_cameras: bool = False, initial_pose: Pose | None = None, arm_mode: ArmMode | None = None, **_):
    super().__init__(enable_cameras, initial_pose, True, ArmMode.SINGLE_ARM)
    self.scene_config = TpgRbSceneCfg()
    self.action_config = TpgActionCfg()
    self.observation_config = TpgObservationCfg()
    self.event_config = TpgEventCfg()
    self.camera_config = _NoCameras()

  held_object_contact_body_exprs = {
    "right": "(?:.*/)?(?:link_right_arm_[56]|right_[^/]*)",
    "left": "(?:.*/)?link_left_arm_0",
  }

  def get_ee_frame_name(self, arm_mode: ArmMode) -> str:
    return "link_right_arm_6"


def register() -> None:
  """Use the benchmark RB-Y1M stations for Fruit and Fridge as well as Gondola."""
  from dexbench_arena.embodiments.rby1m.constants import RBY1M_BASE_MODEL
  from dexbench_arena.layouts import e1_retail_fc_layout as fc

  if os.getenv("TPG_TASK") == "r1":
    # DB-R1 checks release against both hands, including the welded left Wuji2.
    from dexbench_arena.embodiments.rby1_wuji2.constants import (
      RBY1_WUJI2_HELD_OBJECT_CONTACT_BODY_EXPRS,
    )

    TpgRby1mWuji1Embodiment.held_object_contact_body_exprs = {
      side: f"(?:.*/)?(?:{expr})" for side, expr in RBY1_WUJI2_HELD_OBJECT_CONTACT_BODY_EXPRS.items()
    }
  for spec in (v for v in vars(fc).values() if isinstance(v, fc.RetailE1LayoutSpec)):
    stations = spec.anchor_overrides_by_base.get(RBY1M_BASE_MODEL, {})
    spec.anchor_overrides_by_base[BASE_MODEL] = {**stations, "Gondola": GONDOLA_XYZ}
