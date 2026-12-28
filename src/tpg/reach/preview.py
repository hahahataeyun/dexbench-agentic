"""Read-only approach rollouts. Same controller, ideal tracking, no policy calls or robot commands."""

from copy import copy
from dataclasses import replace

import mujoco
import numpy as np

from tpg.reach.approach import ApproachParams, choose_reach_direction
from tpg.reach.view import Intent, ReachView

LEVEL = Intent(torso="quiet", side_lean_deg=10, sightline_cm=6)
PROFILES = {"BASE": Intent(), "LEVEL": LEVEL, "SOFT": Intent("balanced", None, 6, 10)}


class TipReserve:
  """Extra room at fixtures during fast transit, tapering to a positive final gap."""

  def __init__(self, final_mm=0.65, travel_mm=3.0):
    if not 0 <= final_mm <= travel_mm <= 25:
      raise ValueError("Invalid fingertip clearance")
    self.final, self.travel = final_mm * 0.001, travel_mm * 0.001
    self.current = self.travel

  def update(self, errors):
    u = min(1.0, max(0.0, (float(max(errors)) - 0.023) / 0.070))
    self.current = self.final + u * (self.travel - self.final)


def sight_gap(head, target, boxes):
  """Sampled line-of-sight gap to fixed AABBs in metres. Ignores the hand."""
  if not len(boxes):
    return None
  line = target + np.linspace(0.08, 1, 32)[:, None] * (head - target)
  d = np.abs(line[:, None, :] - boxes[:, :3]) - boxes[:, 3:]
  return float((np.linalg.norm(d.clip(min=0), axis=2) + d.max(axis=2).clip(max=0)).min())


def plan_reach(
  ctrl,
  asset,
  target,
  q,
  centre,
  fixtures,
  *,
  approach="auto",
  overrides=(),
  profiles=None,
  max_steps=260,
  dt=0.02,
  winner_only=False,
  compliant_lift=False,
):
  """Compare whole reaches on a fresh solver state, sharing immutable robot geometry.

  winner_only may stop losing previews once their lower bound exceeds the
  score of a complete feasible motion. Keep full previews for a human/agent
  menu, which can legitimately prefer any of the feasible motions.
  """
  if max_steps < 1 or not 0 < dt <= 0.05:
    raise ValueError("Invalid kinematic preview duration")
  profiles = PROFILES if profiles is None else profiles
  c = copy(ctrl)
  c.data = mujoco.MjData(ctrl.model)
  c.tip_reserve = copy(ctrl.tip_reserve)
  c._cloud_cache = {}
  c.reach_view = None
  c.reset()
  c.anchor_w_com = c.p.anchor_w_com if getattr(c, "anchor_object", None) is not None else 0.0
  mode = choose_reach_direction(
    c, asset, target, q, force=approach, params=replace(ApproachParams(), **dict(overrides))
  )
  if mode is None:
    return {name: dict(reason="no_contact_target") for name in profiles}
  view = ReachView(c, LEVEL, centre, fixtures)
  obj = target[:3, :3] @ centre + target[:3, 3]
  torso = view.torso
  arm = np.arange(c.n_arm)
  other = np.setdiff1d(arm, torso)
  chest = c.model.body("link_torso_5").id

  def rollout(name, intent, incumbent):
    if winner_only and _change_cost(name, compliant_lift) > incumbent:
      return dict(reason="dominated", steps=0)
    c.reach_view = None if intent == Intent() else ReachView(c, intent, centre, fixtures)
    c.reset()
    state = np.array(q, dtype=float, copy=True)
    right_room = np.inf
    gap, room, lean, trunk, travel = c.p.dist_max, np.inf, 0.0, 0.0, 0.0
    best, stalled = np.inf, 0.0

    def motion():
      return dict(
        fixture_or_neighbor_mm=round(float(gap) * 1000, 2),
        arm_room_deg=round(float(np.degrees(right_room)), 2),
        torso_deg=round(float(np.degrees(trunk)), 1),
        arm_deg=round(float(np.degrees(travel)), 1),
        lean_deg=round(float(np.degrees(np.arcsin(min(lean, 1.0)))), 1),
      )

    for i in range(max_steps):
      v, s = c._solve(state, target, dt)
      if s.target is None or not c.last_solve[0] or not np.isfinite(v).all():
        return dict(reason="target_or_qp", steps=i)
      labels, dist, _ = c._last_rows
      gap = min(
        gap,
        min(
          (
            d
            for label, d in zip(labels, dist, strict=True)
            if " vs box " in label or " vs neighbour" in label
          ),
          default=gap,
        ),
      )
      room = min(
        room, float(np.minimum(state[arm] - c.q_min[arm], c.q_max[arm] - state[arm]).min())
      )
      right_room = min(
        right_room, np.minimum(state[other] - c.q_min[other], c.q_max[other] - state[other]).min()
      )
      lean = max(lean, abs(c.data.xmat[chest, 7]))
      error = float(s.tip_error.max())
      if error < best - 0.005:
        best, stalled = error, 0.0
      else:
        stalled += dt
      if stalled > 0.75 and error > 0.05:
        return dict(reason="stalled", steps=i + 1, tip_error_mm=round(1000 * error, 2))
      if s.handoff or s.reselect:
        break
      if winner_only and i % 4 == 0 and incumbent < np.inf:
        # Travel and peak lean can only increase, minimum clearances can
        # only decrease. Omit the final sight penalty, which can improve.
        lower = _cost(name, motion(), compliant_lift)
        if lower > incumbent:
          return dict(reason="dominated", steps=i + 1, lower_bound=lower)
      step = v * dt
      trunk += np.linalg.norm(step[torso])
      travel += np.linalg.norm(step[other])
      state += step
    sight = sight_gap(c.data.xpos[view.body], obj, view.boxes)
    reason = (
      "no_handoff"
      if not s.handoff
      else "predicted_overlap"
      if gap < 0
      else "joint_limit"
      if room < -1e-4
      else "ok"
    )
    return dict(
      reason=reason,
      steps=i + 1,
      whole_body_room_deg=round(float(np.degrees(room)), 2),
      **motion(),
      sight_mm=None if sight is None else round(1000 * sight, 1),
      tip_error_mm=round(float(1000 * s.tip_error.max()), 2),
    )

  order = list(profiles)
  if winner_only and not compliant_lift:
    order.sort(key=lambda name: name != "LEVEL")
  best = np.inf
  result = {}
  for name in order:
    row = result[name] = rollout(name, profiles[name], best)
    if winner_only and row["reason"] == "ok":
      best = min(best, _cost(name, row, compliant_lift))
  # Exact ties must still follow the original order used by rank().
  return {name: result[name] for name in profiles}


def _change_cost(name, compliant_lift):
  return 200.0 if compliant_lift and name != "BASE" else 0.0


def _cost(name, r, compliant_lift):
  sight = r.get("sight_mm")
  return (
    _change_cost(name, compliant_lift)
    + r["torso_deg"]
    + 0.2 * r["arm_deg"]
    + 2 * r["lean_deg"]
    + 4 * max(0.0, 5.0 - r["arm_room_deg"])
    + 4 * max(0.0, 5.0 - r["fixture_or_neighbor_mm"])
    + 2 * max(0.0, 15.0 - sight if sight is not None else 0.0)
  )


def rank(rows, *, compliant_lift=False):
  """Hard rejects precede soft tradeoffs. Never infer grasp success from FK."""

  return sorted(
    (name for name, r in rows.items() if r["reason"] == "ok"),
    key=lambda name: _cost(name, rows[name], compliant_lift),
  )
