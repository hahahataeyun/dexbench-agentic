"""Hand support from proprioception, shared across the head camera controllers."""

import numpy as np


def finger_loads(effort):
  return np.abs(effort[:12]).reshape(3, 4).max(1)


class SupportWatch:
  """Enable QP acceleration limiting across waypoints and stop an empty hand."""

  smooth = True

  def __init__(self):
    self.lost = False
    self.weak_ticks = 0
    self.risk = 0.0

  def observe(self, mover, arm, hand):
    thumb, index, middle = finger_loads(mover.b.read()[2])
    supporting = min(thumb, max(index, middle))
    self.weak_ticks = self.weak_ticks + 1 if supporting < 0.08 else 0
    self.risk = float(np.clip(1.0 - supporting / 0.35, 0.0, 1.0))
    self.lost |= self.weak_ticks >= 10


class GripReserve(SupportWatch):
  """Maintain the measured closing torque as a round object settles.

  Use the stable-chord directions from the last policy targets. No object
  pose, contact truth, or force sensor hidden in the scene is required.
  """

  def __init__(self, mover, core, info):
    super().__init__()
    self.base = mover.qh[:12].copy()
    self.lower = core.hand_lower[:12]
    self.upper = core.hand_upper[:12]
    self.lead = core.hand_lead[:12]
    self.bias = np.zeros(12)
    self.ref = None
    self.info = info
    self.info.update(peak_bias_rad=0.0, samples=0)

  def observe(self, mover, arm, hand):
    super().observe(mover, arm, hand)
    _, measured, effort = mover.b.read()
    loads = finger_loads(effort)
    self.info["samples"] += 1
    if self.lost or min(loads[0], max(loads[1:])) < 0.08:
      return
    if self.ref is None:
      self.ref = measured[:12].copy()
      self.initial = np.clip(self.base - self.ref, -self.lead, self.lead)
      self.active = np.repeat(loads > 0.12, 4)
      self.info.update(initial_load=loads.tolist(), joint_lead_rad=self.initial.tolist())
    # As the fingers follow a slipping object, part of the PD error falls
    # away. Replace the missing lead along the initial load-bearing direction
    # only, with slew and magnitude bounds, never integrating a free finger.
    q = measured[:12]
    sign = np.sign(self.initial)
    travel = (q - self.ref) * sign
    reserve = 0.18 * np.abs(self.initial) + np.clip(travel, 0, 0.07)
    cap = np.minimum(0.09, 0.75 * np.abs(self.initial))
    target = np.where(self.active, sign * np.minimum(reserve, cap), 0.0)
    self.bias += np.clip(target - self.bias, -0.003, 0.003)
    cmd = np.clip(self.base + self.bias, self.lower, self.upper)
    cmd = np.clip(cmd, q - self.lead, q + self.lead)
    mover.qh[:12] = np.where(self.active, cmd, self.base)
    self.info["peak_bias_rad"] = max(self.info["peak_bias_rad"], float(np.max(abs(self.bias))))


class StabilityWatch:
  """Add transient risk on loss of opposing load relative to a slow envelope.

  The wrapped guard remains responsible for the hand and hard stop. Only
  the existing QP's velocity, rotation and acceleration requests are scaled.
  """

  def __init__(self, guard, report):
    self.guard = guard
    self.report = report
    self.reference = None
    self.extra = 0.0
    self.report.update(samples=0, reduced=0, peak_extra=0.0, min_support=None)

  def __getattr__(self, name):
    return getattr(self.guard, name)

  @property
  def risk(self):
    return max(self.guard.risk, self.extra)

  def observe(self, mover, arm, hand):
    self.guard.observe(mover, arm, hand)
    t, i, m = finger_loads(mover.b.read()[2])
    support = float(min(t, max(i, m)))
    if not np.isfinite([t, i, m]).all():
      self.guard.lost = True
      self.extra = 1.0
      return
    if self.reference is None:
      self.reference = max(0.08, support)
    # 100 Hz observations. A load loss of 20-55% raises the risk to 0-1.
    self.reference += (0.035 if support > self.reference else 0.012) * (support - self.reference)
    drop = (1.0 - support / max(0.08, self.reference) - 0.2) / 0.35
    self.extra = float(max(self.extra - 0.025, min(1.0, max(0.0, drop))))
    r = self.report
    r["samples"] += 1
    r["reduced"] += int(self.extra > self.guard.risk)
    r["peak_extra"] = max(r["peak_extra"], self.extra)
    r["min_support"] = support if r["min_support"] is None else min(support, r["min_support"])
