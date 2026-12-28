"""Optional RB-Y1 reach preferences. Only the QP objective is extended.

Lengths and occluders are in the controller's base frame. No scene IDs, lane
numbers, simulator poses, or solver settings are part of the agent interface.
"""

from dataclasses import dataclass, fields
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class Intent:
  torso: str = "free"
  head_travel_cm: float | None = None
  sightline_cm: float | None = None
  side_lean_deg: float | None = None

  def __post_init__(self):
    if self.torso not in ("free", "balanced", "quiet"):
      raise ValueError("torso must be free, balanced, or quiet")
    for name, value, lower, upper in (
      ("head_travel_cm", self.head_travel_cm, 5, 60),
      ("sightline_cm", self.sightline_cm, 1, 12),
      ("side_lean_deg", self.side_lean_deg, 3, 45),
    ):
      if value is not None and (type(value) not in (int, float) or not lower <= value <= upper):
        raise ValueError(f"{name} must be between {lower} and {upper}")

  @classmethod
  def parse(cls, obj):
    if not isinstance(obj, dict) or set(obj) - {f.name for f in fields(cls)}:
      raise ValueError("Invalid reach intent")
    return cls(**obj)


def ray_obstacles(head, target, boxes):
  """Retain the obstacle face away from the initial sight line.

  Use an axis-aligned enclosure and an initial transverse normal for each
  fixture. The controller evaluates the projected gap at the current depth
  fraction, freezing that fraction for one solve. It is a soft local proxy.
  A ray already passing through an obstacle cannot pick a side this way.
  """
  if len(boxes) == 0:
    return None
  ray = head - target
  length = np.linalg.norm(ray)
  if length < 0.1:
    return None
  axis = ray / length
  centres, half = boxes[:, :3] - target, boxes[:, 3:]
  depth = centres @ axis
  cross = depth[:, None] * axis - centres
  distance = np.linalg.norm(cross, axis=1)
  normals = cross / np.maximum(1e-8, distance[:, None])
  gap = distance - (np.abs(normals) * half).sum(1)
  valid = (depth > 0.075) & (depth < length) & (gap > 0.001) & (gap < 0.65)
  if not valid.any():
    return None
  return normals[valid], centres[valid], gap[valid]


class ReachView:
  """One stateful preference per reach. All settings are soft objectives."""

  def __init__(self, controller, intent, centre, fixtures=()):
    self.intent = intent
    self.centre = np.asarray(centre, dtype=float)
    self.torso = np.array([controller.arm_joints.index(f"torso_{i}") for i in range(6)])
    self.body = controller.model.body("link_head_2").id
    if intent.side_lean_deg is not None:
      self.chest = controller.model.body("link_torso_5").id
      self.lean_limit = np.sin(np.radians(intent.side_lean_deg))
      self.rotation_jac = np.zeros((3, controller.model.nv))
    self.boxes = np.empty((0, 6))
    if intent.sightline_cm is not None and len(fixtures):
      self.boxes = np.array(
        [
          np.r_[
            b["centre"],
            np.abs(np.asarray(b["rot"]).reshape(3, 3)) @ b["half"] if "rot" in b else b["half"],
          ]
          for b in fixtures
        ]
      )
    self.reset()

  def reset(self):
    self.origin = self.goal = self.obstacles = None
    self.calls = self.elapsed = self.ray_active = 0
    self.peak = 0.0

  def summary(self):
    return dict(
      intent=vars(self.intent),
      steps=self.calls,
      active_view_ticks=self.ray_active,
      predicted_head_peak_cm=round(100 * self.peak, 2),
      mean_us=round(self.elapsed / max(1, self.calls) / 1000, 2),
    )

  def lean(self, controller):
    """Height difference across a unit shoulder line, and its derivative."""
    import mujoco

    y = controller.data.xmat[self.chest].reshape(3, 3)[:, 1]
    mujoco.mj_jacBody(controller.model, controller.data, None, self.rotation_jac, self.chest)
    omega = self.rotation_jac[:, controller.dof[self.torso]]
    return y[2], y[1] * omega[0] - y[0] * omega[1]

  def add(self, controller, q, T, H, g):
    start = perf_counter_ns()
    head = controller.data.xpos[self.body]
    target = T[:3, :3] @ self.centre + T[:3, 3]
    if self.origin is None:
      self.origin = head.copy()
      self.initial = q[self.torso].copy()
    delta = head - self.origin
    dist = np.linalg.norm(delta)
    self.peak = max(self.peak, dist)
    self.calls += 1
    it = self.intent
    idx = self.torso
    if it.torso != "free":
      weight = {"balanced": 0.00045, "quiet": 0.002}[it.torso]
      H[idx, idx] += weight
      g[idx] += weight * 0.7 * (q[idx] - self.initial)
    if it.side_lean_deg is not None:
      # Keep the shoulder line level while still allowing the robot to bow.
      s, A = self.lean(controller)
      activation = min(1.0, abs(s) / self.lean_limit)
      w = 0.012 * (0.1 + 0.9 * activation**2)
      H[np.ix_(idx, idx)] += w * np.outer(A, A)
      g[idx] += w * A * 2.0 * (s - np.clip(s, -self.lean_limit, self.lean_limit))
    if it.head_travel_cm is not None or it.sightline_cm is not None:
      J = controller._point_jac(head, self.body)[:, idx]
      if it.head_travel_cm is not None:
        radius = it.head_travel_cm * 0.01
        activation = np.clip(dist / radius, 0.0, 1.0)
        W = 0.006 * (0.25 + 0.75 * activation**2)
        H[np.ix_(idx, idx)] += W * J.T @ J
        g[idx] += W * J.T @ (delta * max(0.0, 1.0 - radius / max(dist, 1e-6)))
      if it.sightline_cm is not None:
        if self.goal is None or np.linalg.norm(self.goal - target) > 0.01:
          self.goal = target.copy()
          self.obstacles = ray_obstacles(self.origin, target, self.boxes)
        if self.obstacles is not None:
          normals, centres, gap = self.obstacles
          ray = head - self.goal
          t = (centres @ ray) / max(1e-6, ray @ ray)
          room = gap + t * (normals @ delta)
          reserve = np.minimum(0.8 * gap, 0.01 * it.sightline_cm)
          deficit = np.where((t > 0.02) & (t < 1.0), reserve - room, -1.0)
          k = np.argmax(deficit)
          if deficit[k] > -0.04:
            A = t[k] * (normals[k] @ J)
            w = 0.09 * min(1.0, 1.0 + deficit[k] / 0.04) ** 2
            H[np.ix_(idx, idx)] += w * np.outer(A, A)
            g[idx] -= w * A * min(0.2, max(0.0, deficit[k]) * 3.0)
            self.ray_active += 1
    self.elapsed += perf_counter_ns() - start
