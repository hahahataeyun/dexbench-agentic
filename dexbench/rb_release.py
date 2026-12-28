"""Open loaded fingers away from a supported object in RB13 simulation."""
from __future__ import annotations

import mujoco
import numpy as np


def check_setdown(gap, xy_error):
  """Return the reason to abort opening above or beyond the support plane."""
  if not np.isfinite([gap, xy_error]).all():
    return "invalid pose"
  if gap > .012:
    return "above board"
  if gap < -.008:
    return "below board"
  if xy_error > .035:
    return "outside slot"
  return None


def opening_step(jac, outward, depth, lower, upper):
  """Damped inverse of one measured contact Jacobian, with joint and travel bounds."""
  if not .0 < depth <= .015 or not np.isfinite(depth):
    raise ValueError("Opening travel must be in (0, 15] mm")
  if (jac.shape != (3, 4) or np.shape(outward) != (3,) or not np.isfinite(jac).all()
      or not np.isfinite(outward).all() or not np.isfinite([lower, upper]).all()):
    raise ValueError("Invalid fingertip Jacobian or contact direction")
  n = outward / max(np.linalg.norm(outward), 1.e-9)
  # The shelf normal is +Z in the base frame. Keep the opening approximately
  # tangential to the board, even if the contact is on a bevel.
  goal = n.copy()
  goal[2] = np.clip(goal[2], 0., .20)
  J = jac
  dq = J.T @ np.linalg.solve(J @ J.T + .007**2 * np.eye(3), depth * goal)
  # Scale all joints together to preserve the outward velocity.
  denom = np.maximum(abs(dq), 1.e-10)
  remaining = np.maximum(0., np.where(dq >= 0., upper, -lower))
  dq *= min(1., float((np.minimum(.22, remaining) / denom).min()))
  if n @ (J @ dq) <= 0.:
    return np.zeros(4)
  return dq


def opening_hand(pipe, loads, depth=.008):
  """Estimate a local opening pose from the last 120 ms of target pressure.

  The original approach posture is not necessarily a good release pose.
  The object may have rotated in the pinch during transport. Start at
  measured hand angles, then move only fingers still supporting the load.
  """
  core, backend = pipe.core_v2, pipe.b
  qa, qh, _ = backend.read()
  hand = qh.copy()
  info = dict(request_mm=1000*depth, fingers=[], predicted_mm=[], max_rad=0.)
  samples = loads.rows[-12:]
  if not samples:
    return hand, info
  core._forward(qa, qh)
  R, t = backend.T_bw[:3, :3], backend.T_bw[:3, 3]
  jac = np.zeros((3, core.model.nv))
  for i in range(5):
    forces = np.array([s["normal"][i] for s in samples])
    others = np.array([s["other"][i] for s in samples])
    if not np.isfinite([forces, others]).all() or forces.mean() < .15 or others.mean() > 1.:
      continue
    weights = forces / forces.sum()
    normal = weights @ np.array([s["inward"][i] for s in samples])
    centre = weights @ np.array([s["pressure_center"][i] for s in samples])
    point = R @ centre + t
    if not np.isfinite([point, normal]).all() or np.linalg.norm(normal) < .6:
      continue
    distal = sum(s["tip"][i] for s in samples) >= .5 * forces.sum()
    body = core.bodies5[i] if distal else core.model.body(f"right_finger{i+1}_link3").id
    if np.linalg.norm(core.data.xpos[body] - point) > .065:
      continue
    mujoco.mj_jac(core.model, core.data, jac, None, point, body)
    J = jac[:, core.dofs5[i]]
    outward = -R @ (normal / np.linalg.norm(normal))
    sl = slice(4*i, 4*i+4)
    delta = opening_step(J, outward, depth, core.hand_lower[sl] - qh[sl], core.hand_upper[sl] - qh[sl])
    hand[sl] += delta
    info["fingers"].append(i+1)
    info["predicted_mm"].append(round(float(outward @ (J @ delta))*1000, 2))
  info["max_rad"] = float(np.max(abs(hand-qh)))
  return hand, info


def release(mover, pipe, loads, q_open, unload_s):
  """Unweight, then open 8 mm at loaded contacts. Leave empty readings on the stock path."""
  hand, info = opening_hand(pipe, loads)
  normal = any(travel >= 1. for travel in info["predicted_mm"])
  seconds = min(1., max(.6, unload_s + .40)) if normal else 1.
  info.update(used=normal, seconds=seconds)
  mover.release(hand if normal else q_open, fraction=1. if normal else .6,
                seconds=seconds, measured_unload_s=unload_s)
  return info


def release_over_bin(mover, pipe, loads, q_open, unload_s, *, object_half, centre_offset, empty_hand,
                     terminal=lambda: False):
  """Clear the measured contact surfaces before moving to the nominal open posture.

  A straight interpolation to an open joint pose can first bring thumb and
  index *together*. Keep the arm fixed and use the usual 0.8 second release
  budget. If a digit is still bearing weight, wait up to another 200 ms.
  Never begin the retreat with an unverified release.
  """
  config = dict(fraction=1., object_half=object_half, centre_offset=centre_offset)
  info = dict(used=False, clear=False, extra_ticks=0)
  if terminal():
    return info
  target = None
  if .02 <= unload_s <= .30:
    hand, spread = opening_hand(pipe, loads)
    info.update(spread)
    if sum(x >= 1. for x in spread["predicted_mm"]) >= 2:
      target = hand
  if target is None:
    mover.release(q_open, seconds=.8, measured_unload_s=unload_s, **config)
  else:
    info["used"] = True
    measured = mover.b.read()[1].copy()
    mover.open_fully(measured, unload_s)
    if terminal():
      return info
    mover.open_fully(target, .20)
    pause = round(.12 / mover.dt)
    for i in range(pause + round(.20 / mover.dt)):
      if terminal():
        return info
      if i >= pause:
        if empty_hand(loads.rows):
          break
        info["extra_ticks"] += 1
      mover.b.command(mover.qa.copy(), mover.qh.copy())
    if terminal() or not empty_hand(loads.rows):
      return info
    # Register the released object only after the contact has cleared.
    seconds = round((.8 - unload_s - .20 - .12) / mover.dt) * mover.dt
    mover.release(q_open, seconds=seconds, **config)
  info["clear"] = empty_hand(loads.rows)
  return info
