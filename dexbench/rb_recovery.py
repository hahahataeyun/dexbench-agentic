"""Release checks and short, guarded return paths for RB13 simulation.

All positions passed to the envelope functions are in the world frame.
Move targets are recorded, measured object poses in the robot base frame.
"""
from __future__ import annotations

import numpy as np


def world_box(T, offset, half):
  """Conservative footprint including the shift of a bottom-origin payload."""
  T = np.asarray(T, float)
  offset, half = np.asarray(offset, float), np.asarray(half, float)
  if (T.shape != (4, 4) or offset.shape != (3,) or half.shape != (3,)
      or not np.isfinite(T).all() or not np.isfinite([half, offset]).all() or np.any(half <= 0)):
    raise ValueError("Expected a finite object pose and positive half extents")
  R = T[:3, :3]
  return T[:3, 3] + R @ offset, np.abs(R) @ half


def bin_window(box, xy, half_xy, floor, rim, *, obstacles=(), max_gap=None):
  """A container is a release option only when the entire object fits inside.

  For a return to a pile, also estimate the gap to the highest box in
  the projected footprint. This is a conservative stop for lowering.
  """
  centre, extent = box
  margin = float(np.min(np.asarray(half_xy) - np.abs(centre[:2] - xy) - extent[:2]))
  bottom = float(centre[2] - extent[2])
  support = float(floor)
  for pos, radius in obstacles:
    if np.all(np.abs(centre[:2] - pos[:2]) < extent[:2] + radius[:2]):
      support = max(support, float(pos[2] + radius[2]))
  gap = bottom - support
  inside = bool(margin >= .005 and bottom >= floor - .010)
  low = bool(bottom <= rim + .080 and (max_gap is None or gap <= max_gap))
  return dict(inside=inside, allow=inside and low, margin_mm=round(1000*margin, 2),
              gap_mm=round(1000*gap, 2), rim_mm=round(1000*(bottom - rim), 2))


def source_window(box, initial):
  """Use only near the starting pose following a rejected test lift."""
  centre, extent = box
  before, half = initial
  shift = float(np.linalg.norm(centre[:2] - before[:2]))
  gap = float((centre[2] - extent[2]) - (before[2] - half[2]))
  inside = shift <= .025
  return dict(inside=inside, allow=inside and gap <= .035, gap_mm=round(1000*gap, 2),
              offset_mm=round(1000*shift, 2))


def lift_handoff(params, record, *, mode="1"):
  """Damp a short side lift when in-hand motion rivalled actual elevation.

  A can may settle into a three-digit hold while tilted. Just observing
  low velocity during the stationary hold misses the preceding slide.
  All normal carry checks still apply. A paired hold can also use a
  lower orientation cost once the target-specific pinch is confirmed.
  In adaptive mode, increase the damping and request help from the
  fingers only when the slide rivals the entire *commanded* elevation.
  Otherwise keep the pinch test in charge of the fingers.
  """
  from dataclasses import replace

  if mode not in ("1", "paired", "adaptive"):
    raise ValueError("Expected arm-only (1), paired, or adaptive lift handoff")
  rise = record.get("center_rise_end_mm")
  drift = (record.get("lift_drift_mm") or {}).get("end")
  lift = record["plan"].get("lift")
  if rise is None or drift is None or lift is None:
    return params, dict(active=False, reason="missing_lift")
  if not np.isfinite([rise, drift, lift]).all() or min(rise, lift) <= 0. or drift < 0.:
    raise ValueError("Expected finite lift measurements and positive elevation")
  info = dict(active=False, mode=mode, lift_mm=1000 * lift, rise_mm=rise, drift_mm=drift)
  if rise < 1000 * lift and drift >= .9 * rise:
    # Stronger damping allows the wrist to keep more orientation stiffness
    # without abrupt joint motion. Preserve stricter user limits.
    severe = mode == "adaptive" and drift >= .9 * info["lift_mm"]
    damping = .005 if severe else .002
    rotation = .03 if mode == "paired" else .05
    params = replace(params, w_damp=max(params.w_damp, damping), w_rot=min(params.w_rot, rotation))
    info.update(active=True, paired=mode == "paired" or severe, w_damp=params.w_damp, w_rot=params.w_rot)
  return params, info


def round_handoff(params, half, boxes, gaps):
  """Trade some orientation stiffness for joint damping on a crowded departure.

  Use the gap of surviving obstacles only. The positive part of a carry
  distance row asks for half of the margin deficit over one QP horizon.
  This estimate uses the whole-link margin and is conservative at a tip.
  The measured contact guard, all geometric constraints and the final
  pose tolerance remain in force.
  """
  from dataclasses import replace

  half = np.asarray(half, float)
  if (half.shape != (3,) or not np.isfinite(half).all() or half.min() <= 0.
      or not np.isfinite(params.horizon) or params.horizon <= 0.):
    raise ValueError("Expected positive payload extents and QP horizon")
  if half.max() > 1.5 * half.min():
    return params, dict(active=False, reason="elongated")
  speed, obstacle = 0., None
  for box in boxes:
    gap = gaps.get(id(box))
    if gap is not None and .5 * box.margin <= gap < box.margin:
      request = .5 * (box.margin - gap) / params.horizon
      if request > speed:
        speed, obstacle = request, box.name
  info = dict(active=False, box=obstacle, correction_mm_s=round(1000 * speed, 2))
  # At 50 Hz the first requested linear increment is at most 13 mm/s.
  # Near a tray the simultaneous lateral correction can exceed this.
  if speed >= .020:
    params = replace(params, w_damp=max(params.w_damp, .002), w_rot=min(params.w_rot, .03))
    info.update(active=True, w_damp=params.w_damp, w_rot=params.w_rot)
  return params, info


def tray_exit(position, retreat, box, initial, wrist_room, obstacles):
  """Short diagonal departure for a raised, round load near a wrist stop.

  Only the automatic tray path uses this. Its first waypoint starts to
  retreat before the wrist bends further. Require clearance along the
  entire horizontal exit from the *current* height. The static shelf and
  robot constraints remain in the QP.
  """
  centre, half = box
  before, h0 = initial
  p = np.asarray(position, float)
  axis = np.asarray(retreat, float)[:2] - p[:2]
  length = np.linalg.norm(axis)
  if not (0. <= wrist_room <= .13 and length >= .06 and half.min() > 0.
          and half.max() <= 1.5*half.min()):
    return None
  bottom = centre[2] - half[2]
  if not bottom - (before[2] - h0[2]) >= .06:
    return None
  lower = centre[:2] + np.minimum(axis, 0.) - half[:2] - .008
  upper = centre[:2] + np.maximum(axis, 0.) + half[:2] + .008
  for c, h in obstacles:
    if c[2] + h[2] < bottom - .008 or np.any(c[:2] - h[:2] > upper) or np.any(c[:2] + h[:2] < lower):
      continue
    return None
  first = p + np.r_[axis * (.020 / length), .025]
  second = p + np.r_[axis, .035]
  return [first.tolist(), second.tolist()]


def _unloaded(row):
  target = np.asarray(row["normal"])
  other = np.asarray(row.get("other", np.zeros(5)))
  # The payload may still rest on the palm even after all fingertips
  # have cleared it. Contact with the floor alone does not imply that.
  return bool(0. <= row.get("body_peak", 0.) < .1 and target.shape == other.shape == (5,)
              and np.all((target >= 0.) & (other >= 0.) & (target + other < .1)))


def empty_hand(rows):
  """No pressure on the target or other clutter on any digit for 100 ms."""
  return len(rows) >= 10 and all(_unloaded(row) for row in rows[-10:])


def confirm_empty(mover, rows, *, terminal=lambda: False):
  """Keep the same arm and hand targets while the last few samples arrive.

  The loss stop can fire after 80 ms without contact. Opening requires
  100 ms of empty readings. A loaded finger, a new contact or a terminal
  event vetoes further commands. Never clear the original loss latch.
  """
  if terminal():
    return False
  if empty_hand(rows):
    return True
  if not rows or mover.grasp_guard is None or not mover.grasp_guard.lost:
    return False
  for _ in range(9):
    last = rows[-1]
    if terminal() or not _unloaded(last):
      return False
    before = len(rows)
    mover.b.command(mover.qa, mover.qh)
    if terminal() or len(rows) != before + 1:
      return False
    if empty_hand(rows):
      return True
  return False


def settle(mover, retention, centre, *, terminal=lambda: False):
  """Pause in place before another move. Leave the slip reference intact."""
  guard = mover.grasp_guard
  if guard is None or guard.lost or terminal():
    return False
  z0 = float(centre()[2])
  for _ in range(10):
    guard.observe(mover, *mover.b.read()[:2])
    if guard.lost:
      return False
    mover.b.command(mover.qa, mover.qh)
    if terminal():
      return False
  return bool(abs(centre()[2] - z0) <= .005 and retention.can_resume())


def return_to_bin(mover, retention, poses, centre, window, *, max_goals=7, terminal=lambda: False,
                  verify_reversal=False):
  """Reverse completed legs and lower vertically, or leave the hand closed.

  Never start a new grip or relax a motion limit. A blocked leg cannot be
  skipped to take a shortcut. Return the evidence for the caller's decision.
  """
  info = dict(moves=[], action="hold")

  def check():
    if terminal():
      info.update(action="hold", terminal=True)
      return True
    info["envelope"] = window()
    if empty_hand(retention.loads.rows):
      info["action"] = "empty"
    elif info["envelope"]["allow"]:
      info["action"] = "return"
    return info["action"] != "hold"

  def step(goal, speed, *, transit=False):
    # A return waypoint is an observed mid-air pose. Holding the payload
    # still to sub-degree placement accuracy here can exhaust the grip as
    # it slowly pivots. Stop the arm within 6 mm / 5 degrees, recheck
    # support, and keep normal set-down accuracy for the final descent.
    precision = dict(tol=.006, rot_tol=np.deg2rad(5.)) if transit else {}
    res = mover.move(goal, speed=speed, fine=True, timeout=12., slip_tol=.06, slip_rot=1.2, **precision)
    info["moves"].append(res.summary())
    # The turn can time out with the measured payload centred above the
    # tote. Recheck the full footprint in its actual orientation, then
    # consider a straight descent from rest. Never skip a blocked leg.
    if (verify_reversal and transit and not res.reached and not res.cancelled and not res.lost
        and res.object_error <= .006 and not terminal() and window()["inside"]
        and settle(mover, retention, centre, terminal=terminal) and window()["inside"]):
      info["centred_after_turn"] = True
      return True
    return bool(not res.lost and not res.cancelled and res.reached)

  if mover.grasp_guard is not None and mover.grasp_guard.lost:
    confirm_empty(mover, retention.loads.rows, terminal=terminal)
  if check() or not settle(mover, retention, centre, terminal=terminal):
    check()
    return info
  for goal in list(reversed(poses))[:max_goals]:
    if check() or info["envelope"]["inside"]:
      break
    if verify_reversal:
      confidence = retention.reversal()
      info.setdefault("reversals", []).append(confidence)
      if not confidence["allowed"]:
        return info
    if not step(goal, .10, transit=True) or not retention.can_resume():
      check()
      return info
  if check() or not info["envelope"]["inside"] or not retention.can_resume():
    return info
  # RB13 stands on the ground with world/base z aligned. Bound both the
  # travel and the number of independent corrective motions.
  down = .001 * info["envelope"]["gap_mm"] - .018
  if 0. < down <= .40:
    T, age = mover.b.tracked_pose()
    if T is not None and age is not None and 0 <= age <= .1 and np.isfinite(T).all():
      # A rejected extraction still controls the palm. Never pass it the
      # object pose as a palm goal. Only the vertical displacement is shared.
      palm = getattr(mover.grasp_guard, "palm_motion", False)
      goal = mover.palm_pose().copy() if palm else T.copy()
      goal[2, 3] -= down
      step(goal, .045)
      check()
  return info
