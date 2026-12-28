"""Bounded support for a three-finger grasp with target-specific tactile sensing.

All vectors in a single Cartesian frame. The measured force and normal point
*into the object*. A high normal load on a neighbour is not useful support.
Only the first three digits are eligible for an automatic correction.
"""
from __future__ import annotations

import math

import numpy as np


def tripod_ready(samples):
  """Evidence of an established tripod before the arm starts lifting.

  Require both opposing fingers on the target, not just three loaded
  motors. An object resting on a support need not carry its weight yet.
  """
  if len(samples) < 8:
    return False
  tail = samples[-8:]
  force = np.array([r["normal"][:3] for r in tail])
  off = np.array([r["other"][:3] for r in tail])
  inward = np.array([r["inward"][:3] for r in tail])
  alignment = np.einsum("ti,tji->tj", inward[:, 0], inward[:, 1:])
  valid = ((force > .4) & (force < 12.) & (off >= 0.) & (off < 1.)).all(axis=1)
  valid &= (alignment < -.15).all(axis=1) & np.isfinite(inward).all(axis=(1, 2))
  return bool(valid[-1] and np.count_nonzero(valid) >= 6)


def support_window(samples):
  """Persistence and opposition of measured contacts, without using the task or object identity."""
  if not samples:
    return dict(valid=False, sustained=False, opposed_fraction=0., tripod_fraction=0.)
  load = np.array([s["normal"] for s in samples])
  normals = np.array([s["inward"] for s in samples])
  vertical = np.array([s["force"][:, 2].sum() for s in samples])
  other = np.array([s["other"] for s in samples])
  if (load.ndim != 2 or load.shape[1] < 3 or normals.shape != (*load.shape, 3) or other.shape != load.shape or
      not np.isfinite(load).all() or not np.isfinite(normals).all() or not np.isfinite(vertical).all() or
      not np.isfinite(other).all() or (load < 0).any() or (other < 0).any()):
    raise ValueError("Invalid contact window")
  active = load > .2
  opposes = np.einsum("ti,tki->tk", normals[:, 0], normals[:, 1:]) < -.15
  supports = (opposes & active[:, 1:]).sum(1) * active[:, 0]
  fraction = (supports > 0).mean()
  force = float(np.median(vertical))
  return dict(valid=True, sustained=bool(len(samples) >= 10 and fraction >= .6 and force > .15),
              opposed_fraction=float(fraction), tripod_fraction=float((supports >= 2).mean()),
              median_vertical_N=force, median_N=np.median(load, axis=0).tolist(),
              off_target_N=float(np.median(other.sum(1))))


def wrench_request(sample):
  """Local force increment in N, with a shared closing budget on the two sides.

  Restore margin on sliding contacts, and unload downward shear on side
  contacts. Never attempt to lift by dragging a finger across the top face.
  """
  f = sample["normal"][:3]
  n = sample["inward"][:3]
  usage = sample["friction_used"][:3]
  vertical = sample["force"][:3, 2]
  request = np.zeros((3, 3))
  if not np.isfinite(np.r_[f, n.ravel(), usage, vertical]).all():
    return request
  ok = (f > .35) & (f < 10.) & (np.linalg.norm(n, axis=1) > .6)
  ok &= sample["other"][:3] <= np.maximum(1., .55 * f)
  ok[1:] &= n[1:] @ n[0] < -.25
  if not ok[0] or not ok[1:].any() or f.max() > 12.:
    return request
  # At most 1.5 N of extra normal load per side. A third digit is not
  # required and an absent digit must not move into neighbouring clutter.
  need = np.where(ok, np.clip((usage - .62) * f, 0., 1.5), 0.)
  extra = min(1.5, max(need[0], need[1:].sum()))
  weights = np.where(ok[1:], .15 + need[1:], 0.)
  goal = np.r_[extra, extra * weights / weights.sum()]
  for i in np.flatnonzero(ok):
    u = n[i] / np.linalg.norm(n[i])
    tangent = np.array([0., 0., 1.]) - u[2] * u
    # No vertical correction for a predominantly axial top/bottom contact.
    shear = np.clip(-.6 * vertical[i], 0., 1.35) if abs(u[2]) < .7 else 0.
    request[i] = goal[i] * u + shear * tangent
  return request


def pinch_pairs(sample, budget=2., *, retained=None):
  """Request internal forces along the segments joining opposing pads.

  Equal and opposite increments on a line between contacts have zero
  resultant force *and* moment. Independent normal increments need not,
  especially when all three pads sit above an object's equator. These are
  small feed-forward requests, not a guarantee about realised forces.
  """
  if not math.isfinite(budget) or not 0. <= budget <= 3.:
    raise ValueError("Expected a pinch budget between 0 and 3 N")
  f = sample["normal"][:3]
  other = sample["other"][:3]
  p = sample["pressure_center"][:3]
  n = sample["inward"][:3]
  usage = sample["friction_used"][:3]
  request = np.zeros((3, 3))
  if (not np.isfinite(np.r_[f, other, p.ravel(), n.ravel(), usage]).all()
      or f.max() > 10. or (usage < 0.).any() or (other < 0.).any()):
    return request
  if retained is not None:
    retained = np.asarray(retained, float)
    if retained.shape != (3,) or not np.isfinite(retained).all() or (retained < 0.).any():
      raise ValueError("Expected three finite, nonnegative friction demands")
    usage = np.maximum(usage, retained)
  ok = (f >= .4) & (other <= np.maximum(.6, .35*f))
  if not ok[0]:
    return request
  vec = p[1:] - p[0]
  distance = np.linalg.norm(vec, axis=1)
  line = vec / np.maximum(distance[:, None], 1e-8)
  # Reject grazing contacts and unreliable aggregate normals.
  pair = (ok[1:] & (distance > .012) & (distance < .145)
          & (line @ n[0] >= .81) & (np.sum(line*n[1:], axis=1) <= -.81))
  if not pair.any():
    return request
  # Reserve some support on the second finger if it is also in contact.
  need = np.clip((np.maximum(usage[0], usage[1:]) - .68) / .30, 0., 1.) * pair
  weights = (.22 + need) * pair
  strength = min(budget * need.max(), 10.-f[0])
  load = np.minimum(strength * weights / weights.sum(), 10.-f[1:])
  request[1:] = -line * load[:, None]
  request[0] = -request[1:].sum(axis=0)
  return request


class PinchWatch:
  """Notice a thinning pinch after lift-off, then ease pressure out gradually.

  A grip can pass its stationary check and lose a finger during a turn.
  Require a loaded, opposing pair near its friction limit for at least
  60 of the last 80 ms. Retain the *demand* for the surviving pads only.
  Their measured position, direction and pressure limits are rechecked
  on every tick, including the very first one after a pad lifts off.
  """

  def __init__(self, dt):
    if not np.isfinite(dt) or not 0. < dt <= .02:
      raise ValueError("Pinch watch requires a control period up to 20 ms")
    self.dt = dt
    self.history = np.zeros(round(.080/dt), dtype=bool)
    self.demand = np.zeros(3)
    self.info = dict(ticks=0, activation=None)

  @property
  def active(self):
    return self.info["activation"] is not None

  def observe(self, sample, *, phase):
    f = sample["normal"][:3]
    u = sample["friction_used"][:3]
    n = sample["inward"][:3]
    loaded = f >= .4
    other = sample["other"]
    clear = (other.sum() <= .5 and sample["external_peak"] < 1. and sample["body_peak"] < 1.)
    weak = (clear and loaded[0] and loaded[1] != loaded[2] and f.max() < 7.
            and n[0] @ n[1 if loaded[1] else 2] < -.15 and u[loaded].max() >= .60)
    tick = self.info["ticks"]
    self.info["ticks"] = tick + 1
    self.history[tick % len(self.history)] = weak
    if not self.active and weak and self.history.sum() >= .75 * len(self.history):
      self.info["activation"] = dict(phase=phase, tick=tick+1, normal_N=f.tolist(), friction=u.tolist())
    if self.active:
      # Do not accumulate corrections or reuse demand on a different
      # contact. The existing filter bounds finger displacement and slew.
      self.demand[:] = np.where(loaded & clear, np.maximum(self.demand - .5*self.dt, u), 0.)
    return self.active


def pinch_reserve(samples):
  """Detect persistent friction demand *before* accelerating a grasp.

  Use a 200 ms stationary window at 100 Hz. Narrow two-digit pinches and
  proximal thumb contacts can feel stationary until the last pad slides
  off an edge. Even a complete tripod can be close to slipping if *all*
  the pads are near their friction limits. Only request assistance when
  demand is sustained. Pressure and geometry limits in pinch_pairs still
  apply on each tick.
  """
  if len(samples) < 20:
    return dict(assist=False, reason="short_window")
  tail = samples[-20:]
  window = support_window(tail)
  if not window["sustained"] or window["off_target_N"] > .5:
    return dict(assist=False, reason="unverified_pinch")
  n = np.array([s["normal"][:3] for s in tail])
  use = np.array([s["friction_used"][:3] for s in tail])
  tip = np.array([s["tip"][0] for s in tail])
  if (not np.isfinite(use).all() or not np.isfinite(tip).all()
      or (use < 0).any() or (tip < 0).any()):
    raise ValueError("Invalid fingertip friction or pad contact")
  # Exclude high ratios on a barely loaded or already detached finger.
  usage = np.median(np.where(n >= .4, use, 0.), axis=0)
  proximal = float(np.mean((n[:, 0] >= .4) & (tip < .5*n[:, 0])))
  reason = "nominal"
  if window["tripod_fraction"] < .4 and usage.max() >= .70:
    reason = "two_digit_friction"
  elif proximal >= .7 and usage[0] >= .80:
    reason = "proximal_thumb_friction"
  elif window["tripod_fraction"] >= .7 and usage.min() >= .82:
    reason = "tripod_friction"
  return dict(assist=reason != "nominal", reason=reason, friction=usage.tolist(),
              proximal_thumb_fraction=proximal, tripod_fraction=window["tripod_fraction"])


def finger_increment(jac, force, inward, kp):
  """J^T F / Kp, projected away from first-order loss of contact, in radians."""
  change = (jac.T @ force) / kp
  grad = inward @ jac
  if grad @ change < 0:
    change -= (grad @ change) * grad / max(grad @ grad, 1e-12)
  return change / max(1., np.max(np.abs(change)) / .045, np.linalg.norm(jac @ change) / .003)


class SupportFilter:
  """Non-accumulating offset to the nominal actuator targets, with a slew limit."""

  def __init__(self, dt):
    self.dt = dt
    self.bias = np.zeros(12)
    self.info = dict(ticks=0, adjusted_ticks=0, peak_rad=0., peak_request_N=0.)

  def apply(self, nominal, target, lower, upper):
    target = np.clip(target, -.045, .045)
    self.bias += np.clip(target - self.bias, -self.dt * .45, self.dt * .45)
    result = nominal.copy()
    result[:12] = np.clip(nominal[:12] + self.bias, lower[:12], upper[:12])
    self.bias[:] = result[:12] - nominal[:12]
    info = self.info
    info["ticks"] += 1
    peak = float(np.max(np.abs(self.bias)))
    info["adjusted_ticks"] += int(peak > 1e-6)
    info["peak_rad"] = max(info["peak_rad"], peak)
    return result


def follow_grip(attached, measured, centre, dt):
  """Follow slow in-hand motion about the mesh centre in palm coordinates.

  This updates only the pose estimate used in the carry QP, including
  obstacle queries. Never change the physical object or the independent
  pose from which the slip detector measures drift.
  """
  from scipy.spatial.transform import Rotation

  if not math.isfinite(dt) or not 0. < dt <= .1:
    raise ValueError("Expected a control period in (0, 0.1] seconds")
  R = attached[:3, :3]
  old = attached[:3, 3] + R @ centre
  current = measured[:3, 3] + measured[:3, :3] @ centre
  rot = Rotation.from_matrix(measured[:3, :3] @ R.T).as_rotvec()

  def limited(v, rate):
    return v * min(dt / (.10 + dt), dt * rate / max(float(np.linalg.norm(v)), 1.e-12))

  result = attached.copy()
  result[:3, :3] = Rotation.from_rotvec(limited(rot, .22)).as_matrix() @ R
  result[:3, 3] = old + limited(current - old, .018) - result[:3, :3] @ centre
  return result


class SlipMonitor:
  """Separate drift of the object centre, rotation, slip speed and loss of support."""

  def __init__(self, dt, reference, centre):
    if not np.isfinite(dt) or dt <= 0.:
      raise ValueError("Expected a positive control period")
    self.dt = dt
    self.centre = np.asarray(centre, float)
    self.reference = reference.copy()
    if (self.centre.shape != (3,) or self.reference.shape != (4, 4) or
        not np.isfinite(self.centre).all() or not np.isfinite(reference).all()):
      raise ValueError("Expected finite centre and reference")
    self.prev = self.initial = self.position(reference)
    self.risk = self.speed = 0.
    self.absent = 0
    self.airborne = 0
    self.lost = False
    self.live = {}
    self.info = dict(ticks=0, slowed_ticks=0, peak_risk=0., peak_mm=0., peak_deg=0., peak_mm_s=0.,
                     unsupported_ticks=0, longest_loss_s=0., loss=None, samples=[])

  def position(self, transform):
    return transform[:3, 3] + transform[:3, :3] @ self.centre

  def update(self, relative, sample):
    if relative.shape != (4, 4) or not np.isfinite(relative).all():
      raise ValueError("Invalid measured transform")
    normal = sample["normal"]
    usage = sample["friction_used"]
    inward = sample["inward"]
    if (normal.ndim != 1 or len(normal) < 3 or usage.shape != normal.shape or
        inward.shape != (len(normal), 3) or not np.isfinite(inward).all() or
        not np.isfinite(normal).all() or not np.isfinite(usage).all() or
        np.any(normal < 0) or np.any(usage < 0)):
      raise ValueError("Invalid contact sample")
    pos = self.position(relative)
    dist = float(np.linalg.norm(pos - self.initial))
    angle = math.acos(np.clip((np.sum(relative[:3, :3] * self.reference[:3, :3])-1.) / 2., -1., 1.))
    # Suppress tremor. Measure relative velocity, not travel through the scene.
    self.speed += self.dt / (.06 + self.dt) * (np.linalg.norm(pos - self.prev) / self.dt - self.speed)
    self.prev = pos
    loaded = normal > .2
    # Two fingers can both be loaded on the same face while a carton is
    # pinned against an obstacle. Use the same test as the lift gate.
    opposed = loaded[0] and np.any(loaded[1:] & (inward[1:] @ inward[0] < -.15))
    self.absent = 0 if opposed else self.absent + 1
    self.airborne = 0 if loaded.any() else self.airborne + 1
    unsupported = self.absent * self.dt
    # One finger sliding down a wall can report load even after the
    # pinch failed. Demand both motion relative to the hand and persistent
    # loss of support. Do not re-arm on incidental subsequent contacts.
    if not self.lost and ((self.airborne * self.dt >= .08 and dist > .008)
                          or (unsupported >= .12 and dist > .022 and self.speed > .045)):
      self.lost = True
      self.info["loss"] = dict(tick=self.info["ticks"] + 1, drift_mm=1000 * dist,
                               unsupported_s=unsupported, no_contact_s=self.airborne * self.dt)
    # A single noisy force sample must not brake a well-supported grasp.
    friction = float(np.max(np.where(loaded, usage, 0.)))
    movement = max((dist - .004) / .012, (angle - .14) / .30, (self.speed - .020) / .045)
    use = min(1., max(0., (friction - .75) / .24))
    danger = min(1., max(0., (unsupported - .02) / .06, movement * (.55 + .45 * use)))
    self.risk += float(np.clip(danger - self.risk, -1.5 * self.dt, 6. * self.dt))
    s = self.info
    s["ticks"] += 1
    s["unsupported_ticks"] += int(not opposed)
    s["longest_loss_s"] = max(s["longest_loss_s"], unsupported)
    s["slowed_ticks"] += int(self.risk > .01)
    s["peak_risk"] = max(s["peak_risk"], self.risk)
    s["peak_mm"] = max(s["peak_mm"], 1000 * dist)
    s["peak_deg"] = max(s["peak_deg"], math.degrees(angle))
    s["peak_mm_s"] = max(s["peak_mm_s"], 1000 * float(self.speed))
    if s["ticks"] % 10 == 1:
      self.live.update(risk=round(self.risk, 3), drift_mm=round(dist*1000, 2), turn_deg=round(math.degrees(angle), 2))
      s["samples"].append([s["ticks"], round(dist*1000, 2), round(math.degrees(angle), 2),
                           round(float(self.speed)*1000, 2), round(friction, 3), round(self.risk, 3)])
    return dist, angle
