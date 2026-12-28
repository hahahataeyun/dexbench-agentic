"""Project a grasp policy's arm command away from obstacles during lift.

The 3-point controller computes an unconstrained damped inverse of the
palm Jacobian. On a redundant robot, the same motion may drive the other
arm through a shelf. Re-use the carry controller's body and scene rows to
find the closest safe twist; the policy still controls the fingers.
"""
from __future__ import annotations

from time import perf_counter_ns

import mujoco
import numpy as np

from tpg.reach.carry import CarryController, CarryParams
from tpg.reach.controller import WarmQP


class LiftProjection:
  def __init__(self, reach, boxes, *, dt=.01):
    self.ctrl = CarryController(reach, list(boxes),
                                CarryParams(dt=dt, tip_margin=0., horizon=.16, arm_acc_max=5.))
    if not self.ctrl.rb:
      raise ValueError("Lift projection requires RB kinematics")
    self.n = len(self.ctrl.arm_dof)
    self.qp = WarmQP(self.n)
    self.info = dict(ticks=0, modified=0, braking=0, blocked=0, peak_delta=0., min_mm=None, pair=None)
    self.reset()

  def reset(self):
    self.velocity = np.zeros(self.n)

  def _solve(self, nominal, lower, upper, rows, lo):
    c, n = self.ctrl, self.n
    M = np.asarray(rows, float).reshape(-1, n)
    limits = np.asarray(lo, float)
    if (np.all(nominal >= lower) and np.all(nominal <= upper) and np.all(M @ nominal >= limits)):
      return nominal
    jp, jr = np.empty((3, c.m.nv)), np.empty((3, c.m.nv))
    mujoco.mj_jacSite(c.m, c.d, jp, jr, c.site)
    J = np.vstack((jp[:, c.arm_dof], .22 * jr[:, c.arm_dof]))
    H = J.T @ J + np.diag(np.where(c.torso, .001, .00025))
    g = -H @ nominal
    high = np.r_[upper, np.full(len(limits), np.inf)]
    result, resolve = self.qp.solve(H, g, M, np.r_[lower, limits], high)

    def feasible(r, rhs):
      return (r.info.status_val in (1, 2) and r.x is not None and np.isfinite(r.x).all()
              and np.all(r.x >= lower-5e-5) and np.all(r.x <= upper+5e-5)
              and np.all(M @ r.x >= rhs-5e-5))

    if not feasible(result, limits):
      # Opposing, already-active margins can demand incompatible separating
      # velocities. Permit a stop but never ask to deepen a violation.
      self.info["braking"] += 1
      limits = np.minimum(limits, 0.)
      result = resolve(np.r_[lower, limits], high)
      if not feasible(result, limits):
        self.info["blocked"] += 1
        return np.zeros(self.n)
    return np.clip(result.x, lower, upper)

  def command(self, arm, hand, proposed, measured_arm, lead):
    start = perf_counter_ns()
    c = self.ctrl
    dt = c.p.dt
    c._set(arm, hand)
    rows, lo, _, _, _, _, raw = c._collision_rows(None)
    velocity = np.where(c.torso, .65, 1.25)
    travel = np.broadcast_to(np.asarray(lead, float), arm.shape)
    # If the previous target is already outside the preferred joint margin
    # or lead allowance only permit motion back in. Zero is always admissible.
    lower = np.maximum(-velocity, np.maximum((c.q_min-arm)/.10, (measured_arm-travel-arm)/dt))
    upper = np.minimum(velocity, np.minimum((c.q_max-arm)/.10, (measured_arm+travel-arm)/dt))
    step = c.p.arm_acc_max*dt
    lower = np.minimum(0., np.maximum(lower, self.velocity-step))
    upper = np.maximum(0., np.minimum(upper, self.velocity+step))
    nominal = (proposed-arm)/dt
    self.velocity = self._solve(nominal, lower, upper, rows, lo)
    change = float(np.max(np.abs(self.velocity - nominal)))
    stats = self.info
    stats["ticks"] += 1
    stats["modified"] += int(change > .0001)
    stats["peak_delta"] = max(change, stats["peak_delta"])
    if np.isfinite(raw[0]) and (stats["min_mm"] is None or raw[0]*1000 < stats["min_mm"]):
      stats.update(min_mm=1000*float(raw[0]), pair=raw[1])
    stats.setdefault("times_ms", []).append(round((perf_counter_ns()-start)*1e-6, 4))
    return arm + dt*self.velocity
