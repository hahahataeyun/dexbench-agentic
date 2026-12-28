"""RB13-specific retail planning, using the measured object and robot frames."""

import os
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

if __package__:
  from .rb_lift import (
    lift_hand_options,
    lift_metrics,
    lift_settle_seconds,
    palm_frames,
    record_lift,
    track_object,
  )
else:
  from rb_lift import (
    lift_hand_options,
    lift_metrics,
    lift_settle_seconds,
    palm_frames,
    record_lift,
    track_object,
  )

__all__ = ["fixed_options", "PreparedPipeline", "plan_for", "pipeline", "terminal", "success", "transport_posture", "palm_frames", "lift_metrics", "record_lift"]


def plan_for(task, plan, asset, pose):
  """Default to a centred grasp, slightly above mid-height on a can and near the apple's equator."""
  if task not in ("r1", "r2"):
    raise ValueError(f"Unsupported retail task {task!r}")
  if os.getenv("TPG_RB_GEOMETRY_PLAN") == "1":
    from tpg.deploy.geometry_plan import geometry_plan

    return geometry_plan(asset, pose, plan)
  apple = task == "r1"
  lo, hi = np.asarray(asset.bbox_min), np.asarray(asset.bbox_max)
  half = (hi - lo) / 2
  centre = (lo + hi) / 2
  vertical = pose[:3, :3].T @ np.array([0., 0., 1.])
  offset = 0. if apple else .12 * (np.abs(vertical) @ half)
  anchor = np.clip(centre + offset * vertical, lo, hi)
  return dict(anchor=anchor.tolist(), sigma=.015, **fixed_options(task)) | plan


def fixed_options(task):
  """Static R2 grasp parameters are available before object state or an anchor is known."""
  apple = task == "r1"
  defaults = dict(approach="top" if apple else "side", lift=.06 if apple else .03,
                  select_overrides=dict(width_comfort=.080 if apple else .068))
  if not apple:
    defaults["approach_overrides"] = dict(w_facing=1., max_facing_angle=.6, n_side=24, side_elevation=.12)
  return defaults


def _configuration(cfg, min_rise):
  hand_options = lift_hand_options(cfg.v2_lift_hand, cfg.v2_support_mm)
  delay = os.getenv("TPG_RB_LIFT_DELAY_S")
  if delay is not None:
    try:
      delay = float(delay)
    except ValueError as exc:
      raise ValueError("TPG_RB_LIFT_DELAY_S must be in [0, 1] seconds") from exc
    if not 0 <= delay <= 1:
      raise ValueError("TPG_RB_LIFT_DELAY_S must be in [0, 1] seconds")
  gate_mm = float(os.getenv("TPG_RB_TARGET_GATE_MM", "0"))
  if not np.isfinite(gate_mm) or gate_mm < 0:
    raise ValueError("TPG_RB_TARGET_GATE_MM must be finite and nonnegative")
  try:
    wrong_s = float(os.getenv("TPG_RB_WRONG_CONTACT_S", "0"))
  except ValueError as exc:
    raise ValueError("TPG_RB_WRONG_CONTACT_S must be a nonnegative number") from exc
  if not np.isfinite(wrong_s) or wrong_s < 0 or (wrong_s and not gate_mm):
    raise ValueError("TPG_RB_WRONG_CONTACT_S must be finite, nonnegative and requires TPG_RB_TARGET_GATE_MM when active")
  feedback = os.getenv("TPG_RB_TARGET_FEEDBACK", "0")
  if feedback not in ("0", "1") or (feedback == "1" and not gate_mm):
    raise ValueError("TPG_RB_TARGET_FEEDBACK must be 0 or 1 and requires positive TPG_RB_TARGET_GATE_MM when active")
  attempts = int(os.getenv("TPG_RB_GRASP_ATTEMPTS", "1"))
  if not 1 <= attempts <= 3:
    raise ValueError("TPG_RB_GRASP_ATTEMPTS must be 1, 2 or 3")
  if min_rise is None:
    min_rise = cfg.drop_rise if cfg.lift_height is None else .5 * cfg.lift_height
  cfg = replace(cfg, fingers=(1, 2, 3), grip=.7, grasp_attempts=attempts, stop_after="lift", recover=attempts > 1,
                hold_time=lift_settle_seconds(cfg.hold_time),
                drop_rise=min_rise, target_gate_m=gate_mm * .001, target_feedback=feedback == "1",
                wrong_contact_s=wrong_s, **hand_options)
  return cfg, delay


class PreparedPipeline:
  """A single unstarted RB13 pipeline. No live backend or measured geometry during setup."""

  def __init__(self, asset, policy, cfg, min_rise, *, geometry=False):
    from tpg.deploy.pipeline import Pipeline

    self.policy = policy
    self.geometry = geometry
    self.messages = []
    cfg, _ = _configuration(cfg, min_rise)
    self.pipe = Pipeline(None, asset, None, cfg, policy_v2=policy, robot="rb13",
                         log=lambda *parts: self.messages.append(parts))
    self.stats = dict(used=False, reason="pending")

  def _fixed(self, cfg):
    if self.geometry:
      # Only read at selection time. In particular, the measured width can
      # change as the object settles. Keep lift, joint limits and all model
      # construction options in the equality check.
      cfg = replace(cfg, approach_overrides=(), select_overrides=())
    return replace(cfg, table_z=0., reach_overrides=tuple((k, v) for k, v in cfg.reach_overrides if k != "boxes"))

  def take(self, backend, asset, policy, cfg, log):
    pipe, self.pipe = self.pipe, None
    if pipe is None:
      return None
    same_asset = asset is pipe.asset or (
        hasattr(asset, "dir") and asset.dir == getattr(pipe.asset, "dir", None) and asset.name == pipe.asset.name)
    if (not same_asset or self.policy is not policy
        or self._fixed(cfg) != self._fixed(pipe.cfg)):
      self.stats["reason"] = "configuration_changed"
      return None
    # RB13's safety pass-through does not consume table_z. The controller reads boxes and
    # ground_z from its parameters at solve time. Neither was used to construct the model.
    overrides = dict(cfg.reach_overrides)
    params = replace(pipe.reach_params, ground_z=overrides.get("ground_z", cfg.table_z), boxes=overrides.get("boxes", ()))
    pipe.b, pipe.asset, pipe.cfg, pipe.log = backend, asset, cfg, log
    pipe.reach_params = pipe.reach.p = params
    if self.geometry:
      from tpg.select.three_point import SelectParams

      pipe.reach.select_params = SelectParams(**dict(cfg.select_overrides))
    for parts in self.messages:
      log(*parts)
    self.stats.update(used=True, reason="matched")
    return pipe


def pipeline(backend, asset, policy, cfg, log, stage, *, min_rise=None, terminal_event=lambda: None, prepared=None):
  from tpg.deploy.pipeline import Abort, Pipeline

  cfg, delay = _configuration(cfg, min_rise)
  pipe = prepared.take(backend, asset, policy, cfg, log) if prepared is not None else None
  if pipe is None:
    pipe = Pipeline(backend, asset, None, cfg, policy_v2=policy, robot="rb13", log=log)
  if delay is not None:
    pipe.checkpoint_lift_delay_s = pipe.core_v2.p.lift_delay
    pipe.core_v2.p = replace(pipe.core_v2.p, lift_delay=delay)
    log(f"[lift] delay {delay:g} s (checkpoint {pipe.checkpoint_lift_delay_s:g} s)")
  track_object(pipe, stage)
  pipe.grasp_tries = []
  reach = pipe._reach
  send = pipe._send

  def check_running():
    event = terminal_event()
    if event:
      raise Abort(f"benchmark ended: {event}")

  def guarded_send(*args, **kwargs):
    # The official judge runs in backend.command. Do not submit another
    # command after its first terminal tick, including during close or lift.
    check_running()
    return send(*args, **kwargs)

  def tracked_reach():
    check_running()
    entry = dict(start_tick=len(pipe.rows), reason=None)
    pipe.grasp_tries.append(entry)
    try:
      return reach()
    except Abort as exc:
      entry["reason"] = str(exc)
      raise

  pipe._reach = tracked_reach
  pipe._send = guarded_send
  return pipe


def retry_report(pipe, result):
  tries = pipe.grasp_tries
  for i, entry in enumerate(tries):
    last = i == len(tries) - 1
    end = len(pipe.rows) if last else tries[i + 1]["start_tick"]
    entry["end_tick_exclusive"] = end
    if entry["reason"] is None:
      rows = pipe.rows[entry["start_tick"]:end]
      if any(row.get("close_reason") == "wrong_contact" for row in rows) and not (last and result["outcome"] == "aborted"):
        entry["reason"] = "wrong_contact"
        continue
      phases = {r["phase"] for r in rows}
      entry["reason"] = (result["reason"] or result["outcome"]) if last else ("dropped" if "lift" in phases else "no_lift")
  report = dict(grasp_attempts=pipe.cfg.grasp_attempts, grasp_tries=tries, recoveries=max(len(tries) - 1, 0),
                drop_rise_mm=pipe.cfg.drop_rise * 1000, v2_lift_hand=pipe.cfg.v2_lift_hand)
  if pipe.cfg.v2_support_mm is not None:
    report["v2_support_mm"] = pipe.cfg.v2_support_mm
  if pipe.cfg.wrong_contact_s:
    report["wrong_contact_s"] = pipe.cfg.wrong_contact_s
  if hasattr(pipe, "checkpoint_lift_delay_s"):
    report.update(checkpoint_lift_delay_s=pipe.checkpoint_lift_delay_s, lift_delay_s=pipe.core_v2.p.lift_delay)
  if pipe.cfg.target_gate_m:
    report.update(target_gate_mm=pipe.cfg.target_gate_m * 1000, target_surface_samples=pipe._target_gap.tree.n,
                  target_feedback=pipe.cfg.target_feedback)
  return report


def terminal(first):
  """Order benchmark events by simulated time. Failure and timeout take precedence over a simultaneous success."""
  return min(first, key=lambda key: (first[key], key == "success", key == "time_out"), default=None)


def success(first):
  return terminal(first) == "success"


@contextmanager
def transport_posture(mover, prefs, label):
  """One free-space carry segment, with the normal damping restored before approaching the basket."""
  from tpg.reach.posture_pref import PostureHook

  mover.ctrl._set(mover.qa, mover.qh)
  hook = PostureHook(mover.ctrl, prefs, period=1. / mover.ctrl.p.qp_rate, phase=label)
  mover.ctrl.cost_hook = hook
  try:
    yield hook
  finally:
    hook.remove()


def term_values(terms, env, *, batch=False, elapsed=None):
  """Evaluate every official predicate in order. Optional batching only defers reading the scalar results."""
  from time import perf_counter

  import torch

  results = []
  for name, term in terms.items():
    if elapsed is not None:
      start = perf_counter()
    try:
      result = torch.as_tensor(term.func(env, **term.params)).any()
      results.append(result if batch else bool(result))
    except Exception as exc:
      raise RuntimeError(f"Benchmark term {name} failed") from exc
    if elapsed is not None:
      elapsed[name] += (perf_counter() - start) * 1000
  if batch:
    if elapsed is not None:
      start = perf_counter()
    results = torch.stack([r.to(env.device) for r in results]).cpu().tolist()
    if elapsed is not None:
      elapsed["term_read"] += (perf_counter() - start) * 1000
  return dict(zip(terms, results, strict=True))
