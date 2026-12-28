"""Transport feedback for a tracked object with per-finger normal force measurements.

Simulation only. Contact loads are not slip velocities. The object transform
relative to the measured palm is a separate observation, never a QP prediction.
"""
import math

import numpy as np


def contact_profile(history):
  """Short hold-window assessment. Columns: thumb, index, middle, optional other fingers."""
  samples = np.asarray(history, float)
  if (samples.ndim != 2 or not len(samples) or samples.shape[1] < 3 or
      not np.isfinite(samples).all() or np.any(samples < 0)):
    raise ValueError("Expected nonnegative finger forces in N")
  loaded = samples > .2
  opposed = loaded[:, 0] & loaded[:, 1:].any(axis=1)
  tripod = loaded[:, 0] & (loaded[:, 1:].sum(axis=1) >= 2)
  return dict(median_N=np.median(samples, axis=0).tolist(), opposed_fraction=float(opposed.mean()),
              tripod_fraction=float(tripod.mean()))


class GripState:
  """Hysteresis on contact loss and drift. The reference is fixed across waypoints."""

  def __init__(self, profile, dt):
    self.dt = dt
    self.baseline = np.asarray(profile["median_N"], float)
    self.filtered = self.baseline.copy()
    self.risk = 0.
    self.live = {}
    self.blend = np.zeros(3)
    self.ticks = 0
    self.info = dict(initial=profile, peak_drift_mm=0., peak_rotation_deg=0., peak_risk=0.,
                     slowed_ticks=0, corrected_ticks=0, peak_correction_rad=0., samples=[])

  def update(self, forces, drift, turn):
    forces = np.asarray(forces, float)
    if forces.shape != self.filtered.shape or not np.isfinite(forces).all() or np.any(forces < 0):
      raise ValueError("Invalid finger load")
    self.filtered += self.dt / (.04 + self.dt) * (forces - self.filtered)
    f = self.filtered
    remaining = f / np.maximum(.4, self.baseline)
    opposed = min(f[0], max(f[1:]))
    # Ignore a finger that never participated. Detect redistribution even if
    # thumb force is increasing. Treat transient sensor zeros conservatively.
    fading = np.where(self.baseline >= .4, np.clip((.55 - remaining) / .45, 0., 1.), 0.)
    movement = max((drift - .003) / .009, (turn - .07) / .22)
    danger = min(1., max(0., movement, (.5 - opposed) / .4, .8 * max(fading)))
    # Rise faster than recovery. No speed boost beyond the operator's envelope.
    self.risk += np.clip(danger - self.risk, -self.dt * .8, self.dt * 4.)
    # Bounded, non-accumulating displacement along each finger's measured
    # inward normal. Do not chase a lost object or tighten overloaded pads.
    demand = np.maximum(fading[:3], .45 * np.clip(movement, 0., 1.))
    demand[(f[:3] > 8.) | (self.baseline[:3] < .4)] = 0.
    if max(forces) > 14. or max(forces) < .15 or drift > .020 or turn > .40:
      demand[:] = 0.
    self.blend += np.clip(demand - self.blend, -self.dt * 2., self.dt * 4.)
    self.ticks += 1
    info = self.info
    info["peak_drift_mm"] = max(info["peak_drift_mm"], 1000 * drift)
    info["peak_rotation_deg"] = max(info["peak_rotation_deg"], math.degrees(turn))
    info["peak_risk"] = max(info["peak_risk"], float(self.risk))
    info["slowed_ticks"] += int(self.risk > .01)
    if self.ticks % 10 == 1:
      self.live.update(risk=round(float(self.risk), 3), drift_mm=round(1000 * drift, 2),
                       turn_deg=round(math.degrees(turn), 2))
      info["samples"].append([self.ticks, *np.round(forces, 2).tolist(), round(1000 * drift, 2),
                              round(math.degrees(turn), 2), round(float(self.risk), 3)])


class GraspGuard:
  def __init__(self, mover, asset, profile, forces, *, adjust_hand):
    from tpg.deploy.normal_hold import NormalHold

    self.state = GripState(profile, mover.dt)
    self.forces = forces
    self.reference = mover._object_in_palm()
    self.centre = np.asarray(asset.com, float)
    self.base = mover.qh.copy()
    self.delta = None
    self.drift = self.turn = 0.
    info = self.state.info
    info["hand"] = dict(applied=False, reason="external or non-tripod hand controller")
    if adjust_hand and mover._preload is None and mover.effort_hold is None and mover.core is None:
      plan = NormalHold(mover, asset, mm=1.5)
      info["hand"] = plan.info
      if plan.info["applied"]:
        self.delta = plan.commands[-1][:12] - self.base[:12]

  @property
  def risk(self):
    return self.state.risk

  def observe(self, mover, qa, qh):
    if self.state.ticks % 4 == 0:
      obj, age = mover.b.tracked_pose()
      if obj is None or age is None or not 0 <= age <= .1 or not np.isfinite(obj).all():
        raise ValueError("Grasp feedback requires a fresh tracked pose")
      palm = mover.ctrl.palm_pose(qa, qh)
      R = palm[:3, :3].T @ obj[:3, :3]
      t = palm[:3, :3].T @ (obj[:3, 3] - palm[:3, 3])
      ref = self.reference
      self.drift = float(np.linalg.norm(t - ref[:3, 3] + (R - ref[:3, :3]) @ self.centre))
      self.turn = math.acos(np.clip((np.sum(R * ref[:3, :3]) - 1.) / 2, -1., 1.))
    self.state.update(self.forces(), self.drift, self.turn)
    if self.delta is not None:
      offset = np.repeat(self.state.blend, 4) * self.delta
      mover.qh[:12] = self.base[:12] + offset
      peak = float(np.abs(offset).max())
      info = self.state.info
      info["corrected_ticks"] += int(peak > 1e-6)
      info["peak_correction_rad"] = max(peak, info["peak_correction_rad"])
