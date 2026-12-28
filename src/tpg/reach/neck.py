"""Use live RB-Y1 neck feedback for the QP collision samples of a welded FK model."""

import numpy as np


def rotation(yaw, pitch):
  cy, sy = np.cos(yaw), np.sin(yaw)
  cp, sp = np.cos(pitch), np.sin(pitch)
  return np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0.0, cp]])


class NeckGeometry:
  """read() -> (measured yaw/pitch, latest command, age in seconds).

  Apply once *after* each FK refresh. No extra QP degrees of freedom. Only
  body transforms used by the collision point clouds are updated. The
  torso Jacobians at the transformed points still use the same screw axes.
  """

  def __init__(self, ctrl, read, stats):
    self.read, self.stats = read, stats
    self.yaw, self.head, self.camera = (
      ctrl.model.body(n).id for n in ("link_head_1", "link_head_2", "ego_zed_m_camera")
    )
    self.bodies = (self.yaw, self.head, self.camera)
    self.park = rotation(-0.04, 0.82)
    self.yaw_park = rotation(-0.04, 0)
    self.radius = {}
    for body, points, _ in ctrl.arm_points + ctrl.upper_arm_points:
      if body in self.bodies:
        offset = np.linalg.norm(ctrl.model.body_pos[body]) if body == self.camera else 0.0
        self.radius[body] = np.linalg.norm(points, axis=1).max() + offset
    self.sweep = {}
    stats.update(refreshes=0, stale=0, max_sweep_mm=0.0)

  def update(self, data):
    measured, command, age = self.read()
    q = np.asarray(measured, float)
    cmd = np.asarray(command, float)
    ok = (
      q.shape == cmd.shape == (2,)
      and 0 <= age <= 0.04
      and np.isfinite(q).all()
      and np.isfinite(cmd).all()
    )
    self.stats["refreshes"] += 1
    if ok:
      pivot = data.xpos[self.head].copy()
      root = data.xmat[self.head].reshape(3, 3) @ self.park.T
      twist = root @ rotation(*q) @ self.park.T @ root.T
      yaw = root @ rotation(q[0], 0.0) @ self.yaw_park.T @ root.T
      for body in self.bodies:
        R = yaw if body == self.yaw else twist
        data.xmat[body] = (R @ data.xmat[body].reshape(3, 3)).ravel()
        data.xpos[body] = pivot + R @ (data.xpos[body] - pivot)
      # Reserve the command tracking gap plus two 12 mrad neck slew
      # steps and sample age. This covers commanded motion, not impacts.
      delta = np.abs(cmd - q) + 1.2 * (0.02 + age)
    else:
      self.stats["stale"] += 1
      # The entire pivot-centred envelope about the parked pose.
      delta = np.array([2.0, 2.0])
    for b, radius in self.radius.items():
      angle = delta[0] if b == self.yaw else np.linalg.norm(delta)
      self.sweep[b] = float(radius * min(2.0, angle))
      self.stats["max_sweep_mm"] = max(self.stats["max_sweep_mm"], 1000 * self.sweep[b])
