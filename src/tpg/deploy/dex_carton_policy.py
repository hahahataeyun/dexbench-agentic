"""Small structured carton actor. All perception feedback lives here.

An action is a translational and angular world-frame velocity residual for the palm
and a continuous hand waypoint coordinate (0 pre, 1 grasp, 2 squeeze). The rollout
applies IK, a common vertical lift, and joint interpolation. No simulator contacts,
disturbance labels, instance IDs or success information enter the actor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KIND = "dex_carton_v1"
NAMES = (
  "xy",
  "z",
  "rotation",
  "approach",
  "alignment_delay",
  "timing",
  "squeeze",
  "slip_squeeze",
  "effort_squeeze",
)
N_PARAMS = len(NAMES)
INIT = np.array([0.64, 0.30, 0.42, 0.18, 0.40, 0.0, 0.0, 0.15, 0.05])
MAX_V = 0.17
MAX_OMEGA = 1.2


def _checked(theta):
  x = np.asarray(theta, dtype=float)
  if x.shape != (N_PARAMS,) or not np.isfinite(x).all():
    raise ValueError(f"Expected {N_PARAMS} finite carton actor weights")
  return x.copy()


def save(path, theta, meta=None):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  info = dict(meta or {}, kind=KIND, names=NAMES)
  np.savez(path, theta=_checked(theta), meta=np.array(json.dumps(info, allow_nan=False)))


def load(path, *, library_sha256=None):
  with np.load(path, allow_pickle=False) as data:
    meta = json.loads(str(data["meta"]))
    if meta.get("kind") != KIND or meta.get("names") != list(NAMES):
      raise ValueError("Incompatible carton checkpoint")
    if library_sha256 is not None and meta.get("library_sha256", library_sha256) != library_sha256:
      raise ValueError("Checkpoint library SHA256 does not match dex_carton.npz")
    return _checked(data["theta"])


def _bound(v, limit):
  return v * (limit / max(limit, float(np.linalg.norm(v))))


class DexCartonPolicy:
  """Bilinear feedback actor with a bounded, phase-dependent closing schedule."""

  def __init__(self, theta, dt=0.05):
    self.theta = _checked(theta)
    self.w = np.tanh(self.theta)
    if not np.isfinite(dt) or dt <= 0:
      raise ValueError("Invalid control period")
    self.dt = dt
    self.ready = False

  def reset(self, T_obj, T_palm, T_grasp, q_pre, q_grasp, q_squeeze):
    # The synthesis target is object_from_palm. The three postures are used by
    # the action decoder. We need only their closing direction for the lag signal.
    self.relative = np.asarray(T_grasp, float).reshape(4, 4).copy()
    self.q_pre = np.asarray(q_pre, float).reshape(20).copy()
    closing = np.asarray(q_grasp, float).reshape(20) - self.q_pre
    self.project = closing / max(float(closing @ closing), 1e-8)
    self.ready = True

  def step(self, t, T_obj, T_palm, q_hand, effort):
    """Evaluate every control tick on fresh world_from_object and world_from_palm."""
    if not self.ready:
      raise RuntimeError("reset required")
    goal = np.asarray(T_obj) @ self.relative
    palm = np.asarray(T_palm)
    dp = goal[:3, 3] - palm[:3, 3]
    # Skew error = sin(angle)*axis in world coordinates, smooth for small offsets.
    r = goal[:3, :3] @ palm[:3, :3].T
    dr = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    xy, z, rot, approach, delay, timing, squeeze, slip, pressure = self.w
    # Taper arm corrections before the shared lift to avoid chasing a carried object.
    gate = min(1.0, max(0.0, (0.80 - t) / 0.22))
    v = dp * np.array([20.0 * xy, 20.0 * xy, 12.0 * z])
    omega = 12.0 * rot * dr
    # Lag along the hand closing direction advances the closure command selectively.
    phase = min(1.0, max(0.0, t / 0.6))
    lag = np.clip(phase - (np.asarray(q_hand) - self.q_pre) @ self.project, -0.4, 0.4)
    # A transverse error of 10 mm or an angular error of 0.15 rad is substantial.
    miss = min(1.0, float(np.linalg.norm(dp[:2])) / 0.010 + float(np.linalg.norm(dr)) / 0.15)
    close = phase + 4 * phase * (1.0 - phase) * (
      0.22 * timing + 0.35 * approach * lag - 0.36 * delay * miss
    )
    weakest = np.abs(np.asarray(effort)[:12].reshape(3, 4)[:, [0, 2, 3]]).max(axis=1).min()
    force = np.clip(
      1.0 + 0.5 * squeeze + 0.45 * slip * miss + 0.35 * pressure * (0.65 - weakest), 0.35, 1.5
    )
    progress = np.clip(close, 0.0, 1.0) + min(1.0, max(0.0, (t - 0.6) / 0.2)) * force
    return gate * _bound(v, MAX_V), gate * _bound(omega, MAX_OMEGA), float(progress)
