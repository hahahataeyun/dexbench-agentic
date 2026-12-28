"""Opt-in agent motion menu and telemetry for paired reach experiments."""

import json
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from tpg.reach.view import Intent, ReachView

PRIORITIES = {
  "visibility": "Keep the target visible past fixture edges even if you need to lean.",
  "posture": "Use the arm preferentially. Minimize total torso joint motion.",
  "balanced": "Balance torso motion, camera travel, and avoiding occlusion.",
  "steady": "Keep the head near its current spatial position, even if the torso bends.",
  "adaptive": "Prefer low total trunk motion, but preserve a stable lift first. "
  "A palm-following lift at an exposed left edge may lose opposition with extra posture "
  "costs. Weigh that risk when choosing a style. Use only this observation.",
}
STYLES = {
  "QUIET": (Intent(torso="quiet"), "Discourage movement in all six trunk joints"),
  "STEADY": (Intent(head_travel_cm=15), "Prefer head displacement within 15 cm"),
  "VIEW": (Intent(sightline_cm=6), "Reserve sightline past nearby fixtures, allows leaning"),
  "BLEND": (Intent("balanced", 18, 6), "Mild trunk damping, 18 cm head travel and sightline"),
}


@dataclass(frozen=True)
class Menu:
  priority: str

  def __post_init__(self):
    if not isinstance(self.priority, str) or self.priority not in PRIORITIES:
      raise ValueError("Unknown reach priority")

  def offer(self, choices):
    styles = STYLES
    if self.priority == "adaptive":
      styles = dict(**styles, BASE=(Intent(), "Original approach with no added posture costs"))
    mapping = {f"{key}_{name}": (key, item[0]) for key in choices for name, item in styles.items()}
    info = dict(
      goal=PRIORITIES[self.priority],
      styles={k: v[1] for k, v in styles.items()},
      instruction="Choose a candidate and a soft motion preference as one listed action. "
      "Only rank different objects by candidate order. For styles, use the goal and image.",
    )
    return mapping, info


def lift_context(found, idx, plan):
  """Recompute the planned R2 exit from the current stereo fits only."""
  import r2_scene

  settings = r2_scene.edge_plan(
    plan,
    np.asarray(found[idx]["T"]),
    [np.asarray(o["T"]) for i, o in enumerate(found) if i != idx],
    0.066,
  )
  return dict(palm_following_lift=settings.get("lift_hand") == "palm")


def study(raw):
  from ego_qp import Planner

  rows = json.loads(raw)
  if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
    raise ValueError("Use a list of 1 to 50 reach intents")
  return [
    Planner(r["planner"], r.get("wrap_mm"), r.get("winner_only", False))
    if isinstance(r, dict) and set(r) in ({"planner"}, {"planner", "wrap_mm"}, {"planner", "winner_only"})
    else Menu(r["agent"])
    if isinstance(r, dict) and set(r) == {"agent"}
    else Intent.parse(r)
    for r in rows
  ]


def preferences(env):
  """Return one direct request, or a list of instrumented trial requests."""
  batch = env.get("TPG_REACH_STUDY")
  direct = env.get("TPG_REACH_INTENT")
  priority = env.get("TPG_REACH_PRIORITY")
  if sum(bool(s) for s in (batch, direct, priority)) > 1:
    raise ValueError("Use only one of TPG_REACH_STUDY, TPG_REACH_INTENT or TPG_REACH_PRIORITY")
  if batch:
    return study(batch)
  if priority:
    return Menu(priority)
  return Intent.parse(json.loads(direct)) if direct else None


def attach(controller, intent, centre, fixtures, report, *, instrument=False):
  controller.reach_view = (
    None if intent == Intent() else ReachView(controller, intent, centre, fixtures)
  )
  if not instrument:
    return
  stats = report["reach_qp"] = dict(steps=0, unsolved=0, times_ms=[], solve_ms=[], tightest={})
  step = controller.step

  def measure(q, target):
    t = perf_counter_ns()
    velocity, status = step(q, target)
    stats["times_ms"].append(round((perf_counter_ns() - t) * 1e-6, 4))
    if controller._held[0] == 0:
      stats["solve_ms"].append(stats["times_ms"][-1])
    if status.target is not None:
      stats["steps"] += 1
      stats["unsolved"] += int(not controller.last_solve[0])
      labels, distances, margins = controller._last_rows
      for name, dist, margin in zip(labels, distances, margins, strict=True):
        kind = next((s for s in ("box", "neighbour", "ground", "object") if s in name), "other")
        if dist < stats["tightest"].get(kind, {}).get("metres", np.inf):
          stats["tightest"][kind] = dict(metres=float(dist), margin=float(margin), label=name)
    return velocity, status

  controller.step = measure
