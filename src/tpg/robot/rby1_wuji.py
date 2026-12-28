"""Fixed-base DexBench RB-Y1M with a simulated right Wuji1 mount.

All MuJoCo coordinates are base-relative. For TPG_RB_DUAL=1, replace the
parked Wuji2 by the vendor left Wuji1 and use the inspection posture for
the left arm and neck. Only the active right arm, torso and hand enter QP.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

from tpg.robot import xarm6_wuji as rw

ARM_XML = rw.ASSETS / "rby1" / "rby1.xml"
RIGHT_ARM = tuple(f"right_arm_{i}" for i in range(7))
TORSO = tuple(f"torso_{i}" for i in range(6))
READY = {
  **dict(zip(RIGHT_ARM, (0.45, -0.425, 0.0, -2.01, 0.0, -0.175, -0.3), strict=True)),
  **dict(zip(TORSO, (0.0, 0.5236, -1.0472, 0.5236, 0.0, 0.0), strict=True)),
  **dict(
    zip(
      (f"left_arm_{i}" for i in range(7)), (0.45, 0.425, 0.0, -2.01, 0.0, -0.175, 0.3), strict=True
    )
  ),
  "head_1": 0.9,
}
# DexBench wrist site centre. Fingers (+Z) along -Z, thumb side (+Y)
# along +Y in link_right_arm_6. This mount is not hardware calibrated.
MOUNT_POS = (0.0, 0.0, -0.1546)
MOUNT_QUAT = (0.0, 0.0, 1.0, 0.0)  # wxyz


@dataclass(frozen=True)
class RobotSpec:
  mode: str
  arm_joints: tuple[str, ...]
  hand_joints: tuple[str, ...] = rw.HAND_JOINTS

  @property
  def ready_arm(self) -> np.ndarray:
    return np.array([READY[j] for j in self.arm_joints])

  @property
  def base_world(self) -> np.ndarray:
    # Plain retail Gondola anchor, RB-Y1M override, no pedestal.
    return np.array(
      [[-1.0, 0.0, 0.0, 1.53], [0.0, -1.0, 0.0, 0.70], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )

  def build_spec(self, *, calibrated_gains: bool = True) -> mujoco.MjSpec:
    arm = mujoco.MjSpec.from_file(str(ARM_XML))
    arm.modelname = f"rby1m_wuji1_{self.mode}"
    assets = rw._mesh_assets(ARM_XML, arm)
    parked = READY
    if os.getenv("TPG_RB_DUAL") == "1":
      for exclude in list(arm.excludes):
        if exclude.bodyname1 == "left_wrist" or exclude.bodyname2 == "left_wrist":
          arm.delete(exclude)
      arm.delete(arm.body("left_wrist"))
      xml = rw.ASSETS / "wuji/mjcf/left_simplified.xml"
      left = mujoco.MjSpec.from_file(str(xml))
      left.option.tolerance = arm.option.tolerance
      left.option.iterations = arm.option.iterations
      left.option.integrator = arm.option.integrator
      assets.update(rw._mesh_assets(xml, left))
      arm.attach(left, frame=arm.body("link_left_arm_6").add_frame(pos=MOUNT_POS, quat=MOUNT_QUAT), prefix="")
      parked = dict(READY, left_arm_0=1.18, left_arm_1=.245, left_arm_3=-2.50,
                    left_finger1_joint1=.06, head_0=-.04, head_1=.82)
    for j in list(arm.joints):
      if j.name in self.arm_joints:
        continue
      # Each source body has one hinge at its frame origin.
      if np.any(j.pos) or j.type != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"Unexpected joint {j.name}")
      rot = np.empty(4)
      mujoco.mju_axisAngle2Quat(rot, j.axis / np.linalg.norm(j.axis), parked.get(j.name, 0.0))
      quat = np.empty(4)
      mujoco.mju_mulQuat(quat, j.parent.quat, rot)
      j.parent.quat = quat
      arm.delete(j)
    for act in list(arm.actuators):
      if act.name not in self.arm_joints:
        arm.delete(act)
    for i, geom in enumerate(arm.geoms):
      if not geom.name:
        geom.name = f"{geom.parent.name}_{'collision' if geom.contype else 'visual'}_{i}"
    # Filtering adjacent links stops at a world-welded parent in MuJoCo.
    if self.mode == "rb7":
      arm.add_exclude(bodyname1="link_torso_5", bodyname2="link_right_arm_0")
    elif self.mode == "rb8":
      arm.add_exclude(bodyname1="link_torso_4", bodyname2="link_torso_5")
    arm.option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
    hand = rw._hand_spec(calibrated_gains)
    flange = arm.body("link_right_arm_6")
    flange.add_site(name="flange_site", size=(0.004,), group=4)
    arm.attach(hand, frame=flange.add_frame(pos=MOUNT_POS, quat=MOUNT_QUAT), prefix="")
    arm.assets = {**assets, **hand.assets}
    arm.meshdir = ""
    arm.option.timestep = 0.01
    arm.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return arm


def spec(mode: str | None = None) -> RobotSpec:
  mode = mode or os.environ.get("TPG_ROBOT", "rb13")
  torso = {"rb7": (), "rb8": TORSO[-1:], "rb13": TORSO}
  if mode not in torso:
    raise ValueError(f"Unknown RB-Y1M mode {mode!r}")
  return RobotSpec(mode, RIGHT_ARM + torso[mode])


def build_spec(*, calibrated_gains: bool = True) -> mujoco.MjSpec:
  return spec().build_spec(calibrated_gains=calibrated_gains)
