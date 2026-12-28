"""Opt-in motion requests for onboard trials. No simulator state or object IDs."""

from dataclasses import dataclass, replace
from time import perf_counter_ns

from tpg.reach.neck import NeckGeometry
from tpg.reach.preview import PROFILES, TipReserve, plan_reach, rank


@dataclass(frozen=True)
class Planner:
  mode: str
  wrap_mm: int | None = None
  winner_only: bool = False

  def __post_init__(self):
    if type(self.winner_only) is not bool or (self.winner_only and self.mode != "adaptive"):
      raise ValueError("Only automatic selection can prune motion alternatives")
    if self.wrap_mm is not None and (
      self.mode != "guarded" or type(self.wrap_mm) is not int or not 12 <= self.wrap_mm <= 40
    ):
      raise ValueError("Expected guarded pre-grasp aperture between 12 and 40 mm")
    if self.mode not in ("agent", "adaptive", "guarded", "carry", "approach"):
      raise ValueError("Unknown QP planner")

  @property
  def preview(self):
    return self.mode in ("agent", "adaptive", "approach")

  @property
  def carry(self):
    return self.mode != "approach"


def preview(pipe, q, target, centre, fixtures, compliant, feedback, *, winner_only=False):
  """Snapshot feedback once. The virtual robot never issues commands or reads the live robot."""
  ctrl = pipe.reach
  sample = feedback()
  ctrl.neck_geometry = NeckGeometry(ctrl, lambda: sample, {})
  ctrl.tip_reserve = TipReserve()
  try:
    rows = plan_reach(
      ctrl,
      pipe.asset,
      target,
      q,
      centre,
      fixtures,
      approach=pipe.cfg.approach,
      overrides=pipe.cfg.approach_overrides,
      winner_only=winner_only,
      compliant_lift=compliant,
    )
  finally:
    ctrl.neck_geometry = None
    ctrl.tip_reserve = None
  return dict(rows=rows, compliant_lift=compliant, order=rank(rows, compliant_lift=compliant))


def menu(predictions, agent):
  offered = {}
  info = {}
  for key, pred in predictions.items():
    for style in pred["order"] if agent else pred["order"][:1]:
      action = f"{key}_{style}" if agent else key
      offered[action] = (key, PROFILES[style])
      info[action] = dict(**pred["rows"][style], compliant_lift=pred["compliant_lift"])
  return offered, dict(
    predictions=info,
    goal="First preserve grasp support. For compliant lifts prefer BASE, the original handoff. "
    "Otherwise prefer low torso motion and lean with good fixture clearance and line of sight. "
    "sight_mm is a sampled fixture-only gap, negative indicates possible occlusion. "
    "Estimates assume ideal tracking and do not guarantee contact or grip.",
  )


def geometry(ctrl, feedback, report, *, taper):
  ctrl.neck_geometry = NeckGeometry(ctrl, feedback, report.setdefault("neck", {}))
  ctrl.tip_reserve = TipReserve() if taper else None


def narrow(ctrl, wrap_mm):
  """Screen tighter finger targets without changing contacts or the learned close."""
  ctrl.p = replace(
    ctrl.p,
    neighbour_standoff=True,
    neighbour_fingertips=True,
    margin_neighbour_tip=max(
      0.001,
      ctrl.p.margin_neighbour_tip
      or (ctrl.p.margin_neighbour if ctrl.p.neighbour_fingertips else 0.0),
    ),
    wrap_retreat_cap=wrap_mm * 0.001,
  )
  ctrl.tip_reserve = TipReserve(6.0, 8.0)


def instrument_carry(mover, report, *, stable):
  """Measure real solves only, including any preparation before the solve."""
  from ego_support import StabilityWatch

  if stable:
    mover.grasp_guard = StabilityWatch(mover.grasp_guard, report.setdefault("stability", {}))
  stats = report["carry_qp"] = dict(times_ms=[], unsolved=0)
  ctrl = mover.ctrl
  solve = ctrl._solve
  prepare = ctrl.prepare_collisions
  pending = 0

  def time_prepare(*a, **kw):
    nonlocal pending
    start = perf_counter_ns()
    value = prepare(*a, **kw)
    pending = perf_counter_ns() - start
    return value

  def timed(*a, **kw):
    nonlocal pending
    start = perf_counter_ns()
    value = solve(*a, **kw)
    stats["times_ms"].append(round((pending + perf_counter_ns() - start) * 1e-6, 4))
    stats["unsolved"] += int(not ctrl.last_solve[0])
    pending = 0
    return value

  ctrl.prepare_collisions = time_prepare
  ctrl._solve = timed
