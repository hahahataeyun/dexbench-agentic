"""xArm6 + Wuji Hand 1 (right) on a box pedestal, as an IsaacLab-Arena embodiment for DexBench scenes.

The USD comes from ``scripts/export_urdf.py`` (calibrated kinematics of ``tpg.robot.xarm6_wuji``) converted with
IsaacLab's ``convert_urdf.py``. Actions are absolute joint positions about the start pose (zero action holds it).
Import this module after the simulation app has started; ``register()`` also adds the base's station position to
the retail layout so ``--embodiment tpg_xarm6_wuji1 --anchor Gondola`` puts the pedestal there.
"""

from __future__ import annotations

import json
import os

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.pose import Pose

BASE_MODEL = "tpg_xarm6_pedestal"
USD_PATH = os.environ.get(
  "TPG_ROBOT_USD", "/workspaces/tpg_robot/usd/xarm6_wuji1_ped075.usd/xarm6_wuji1_ped075/xarm6_wuji1_ped075.usda"
)
# Pedestal footprint centre in the retail room frame (Gondola station; the RBY1 stands at (1.53, 0.70)).
BASE_XYZ = tuple(float(v) for v in os.environ.get("TPG_BASE_XYZ", "1.40,0.90,0.0").split(","))
# DB-R1 (Fruit anchor, facing +x toward the produce display) and DB-R2 (Fridge anchor, facing +y into the fridge).
FRUIT_XYZ = tuple(float(v) for v in os.environ.get("TPG_BASE_FRUIT", "2.55,0.80,0.0").split(","))
FRIDGE_XYZ = tuple(float(v) for v in os.environ.get("TPG_BASE_FRIDGE", "2.63,1.90,0.0").split(","))

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
# Hand above the shelf front, palm down; hand open at each joint's zero clipped into its range.
READY_ARM = (0.0, -0.3, -1.2, 0.0, 1.5, 0.0)
HAND_OPEN_LO = (0.14, -0.04, -0.36, -0.37, -0.07, -0.34, -0.36, -0.36, -0.06, -0.31, -0.38, -0.37,
                -0.08, -0.32, -0.37, -0.37, -0.11, -0.32, -0.39, -0.37)


def ready_joint_pos() -> dict[str, float]:
  q = dict(zip(ARM_JOINTS, READY_ARM))
  names = [f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
  q.update({n: max(0.0, lo) for n, lo in zip(names, HAND_OPEN_LO)})
  if os.environ.get("TPG_INIT_Q"):  # 26 values, arm then hand (scene shots of a planned pose)
    q.update(zip([*ARM_JOINTS, *names], json.loads(os.environ["TPG_INIT_Q"])))
  return q


ACTUATORS_JSON = os.environ.get("TPG_ACTUATORS", "/workspaces/tpg_robot/actuators.json")


def _actuators() -> dict:
  """Calibrated per-joint PD gains, limits, armature and friction (scripts/export_actuators.py), as in the
  MuJoCo model the grasp policy was trained on; the old flat gains when the file is missing."""
  if not os.path.exists(ACTUATORS_JSON):
    return {
      "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], stiffness=3000.0, damping=150.0),
      "hand": ImplicitActuatorCfg(joint_names_expr=["right_finger.*"], stiffness=20.0, damping=1.0),
    }
  table = json.load(open(ACTUATORS_JSON))
  out = {}
  for group, expr in (("arm", "joint[1-6]"), ("hand", "right_finger.*")):
    names = [n for n in table if (n.startswith("joint") if group == "arm" else n.startswith("right_finger"))]
    out[group] = ImplicitActuatorCfg(
      joint_names_expr=[expr],
      stiffness={n: table[n]["stiffness"] for n in names},
      damping={n: table[n]["damping"] for n in names},
      effort_limit_sim={n: table[n]["effort"] for n in names},
      velocity_limit_sim=100.0,
      armature={n: table[n]["armature"] for n in names},
      friction={n: table[n]["friction"] for n in names},
    )
  return out


ROBOT_CFG = ArticulationCfg(
  prim_path="{ENV_REGEX_NS}/Robot",
  spawn=sim_utils.UsdFileCfg(
    usd_path=USD_PATH,
    # DB-R1 judges release by contact force between the hand and the fruit (TPG_CONTACT_SENSORS=1 there).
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
class TpgSceneCfg:
  robot: ArticulationCfg = ROBOT_CFG


@configclass
class TpgActionCfg:
  joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True)


@configclass
class TpgObservationCfg:
  @configclass
  class PolicyCfg(ObsGroup):
    joint_pos = ObsTerm(func=mdp.joint_pos)

    def __post_init__(self):
      self.concatenate_terms = True

  policy: PolicyCfg = PolicyCfg()


@configclass
class TpgEventCfg:
  reset_robot_joints = EventTermCfg(
    func=mdp.reset_joints_by_offset, mode="reset", params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}
  )


class _NoCameras:
  """DexBench calls ``camera_config.set_use_tiled_camera`` on every embodiment; this one has no cameras."""

  def set_use_tiled_camera(self, _use: bool) -> None:
    pass


@register_asset
class TpgXarm6Wuji1Embodiment(EmbodimentBase):
  """xArm6 + Wuji Hand 1 (right) on a pedestal; absolute joint-position actions (26)."""

  name = "tpg_xarm6_wuji1"
  base_model = BASE_MODEL
  default_arm_mode = ArmMode.SINGLE_ARM

  def __init__(self, enable_cameras: bool = False, initial_pose: Pose | None = None, arm_mode: ArmMode | None = None, **_):
    super().__init__(enable_cameras, initial_pose, True, ArmMode.SINGLE_ARM)
    self.scene_config = TpgSceneCfg()
    self.action_config = TpgActionCfg()
    self.observation_config = TpgObservationCfg()
    self.event_config = TpgEventCfg()
    self.camera_config = _NoCameras()

  # Bodies that can touch a held object, per side (DB-R1's release term wants both sides; there is no left hand,
  # so "left" names link1, which never touches the fruit).
  held_object_contact_body_exprs = {"right": "(?:.*/)?(?:link[56]|right_[^/]*)", "left": "(?:.*/)?link1"}

  def get_ee_frame_name(self, arm_mode: ArmMode) -> str:
    return "link6"


def register() -> None:
  """Give the pedestal its Gondola station in the retail layouts (the class registers on import)."""
  from dexbench_arena.layouts import e1_retail_fc_layout as fc

  stations = {"Gondola": BASE_XYZ, "Fruit": FRUIT_XYZ, "Fridge": FRIDGE_XYZ}
  for spec in (v for v in vars(fc).values() if isinstance(v, fc.RetailE1LayoutSpec)):
    spec.anchor_overrides_by_base[BASE_MODEL] = stations
