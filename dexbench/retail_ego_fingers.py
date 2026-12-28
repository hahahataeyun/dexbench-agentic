"""Bounded third-finger adjustment for a two-finger lift of round fruit."""

import mujoco
import numpy as np
from ego_support import GripReserve, finger_loads


def lower_wrap(points, jac):
  """Move the spare pad towards the loaded one in the pinch plane.

  Maintain a minimum separation from the index. A spare finger can be
  at the correct closing depth, but outside the sphere to one side.
  """
  thumb, index, middle = points
  up = np.array([0.0, 0.0, 1.0])
  closing = thumb - index
  closing[2] = 0.0
  width = np.linalg.norm(closing)
  if not 0.045 < width < 0.103:
    return np.zeros(4)
  closing /= width
  spread = np.cross(up, closing)
  offset = spread @ (middle - index)
  if abs(offset) < 0.019:
    return np.zeros(4)
  # Approximate the apple by the sphere inscribed in the loaded pinch.
  # Aim slightly inside its lower hemisphere and stop at measured contact.
  radius = width / 2
  lateral = min(abs(offset), np.clip(0.58 * radius, 0.022, 0.029))
  depth = np.sqrt(max(0.0, radius**2 - lateral**2 - 0.011**2))
  inward = np.clip((index - middle) @ closing + radius - depth + 0.005, 0.0, 0.026)
  down = np.clip((middle - index) @ up + 0.011, 0.0, 0.019)
  if inward < 0.003:
    return np.zeros(4)
  target = closing * inward - up * down - spread * (offset - np.copysign(lateral, offset))
  dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.015**2 * np.eye(3), target)
  dq = np.clip(dq, -0.15, 0.32)
  if np.linalg.norm(jac @ dq) > 0.032:
    dq *= 0.032 / np.linalg.norm(jac @ dq)
  if np.sign(offset) * (offset + spread @ jac @ dq) < 0.019:
    return np.zeros(4)
  return dq


class Wrap(GripReserve):
  def __init__(self, mover, core, info):
    super().__init__(mover, core, info)
    self.core = core
    self.goal = None
    self.delta = np.zeros(4)
    self.done = False

  def observe(self, mover, arm, hand):
    super().observe(mover, arm, hand)
    qa, qh, eff = mover.b.read()
    loads = finger_loads(eff)
    if self.goal is None:
      self.goal = np.zeros(4)
      if min(loads[:2]) > 0.20 and loads[2] < 0.06:
        core = self.core
        core._forward(qa, qh)
        tips = core.slot_tips()
        jac = np.zeros((3, core.model.nv))
        mujoco.mj_jacSite(core.model, core.data, jac, None, core.sites5[2])
        self.goal = lower_wrap(tips, jac[:, core.dofs5[2]])
        self.info["third_finger_goal"] = self.goal.tolist()
    if not np.any(self.goal) or self.lost:
      return
    if min(loads[:2]) < 0.08 or loads[2] > 0.15 or self.info["samples"] > 40:
      self.done = True
    if not self.done:
      self.delta += np.clip(self.goal - self.delta, -0.012, 0.012)
    desired = np.clip(self.base[8:] + self.delta, self.lower[8:], self.upper[8:])
    mover.qh[8:12] = np.clip(desired, qh[8:12] - self.lead[8:], qh[8:12] + self.lead[8:])
    self.info.update(third_finger_delta=self.delta.tolist(), third_load=float(loads[2]))
