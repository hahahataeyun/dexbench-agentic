"""Optional single-world read sharing for official DB-R1/R2 predicates in retail_pick.

All official terms and the original Arena progress tracker still run in order on every control tick.
Check mode runs an independent copy of the judge state against exactly the same physics observations.
"""

import os
from contextlib import contextmanager
from copy import deepcopy

import torch

if __package__:
  from .retail_rb import term_values
else:
  from retail_rb import term_values


# Mutable per-episode state used by Arena progress, the rest recorder, and DB-R1/R2 predicates.
_STATE = ("_progress_tracker", "_task_progress_step", "_object_initial_rest_pose_recorder", "_r1_state",
          "_dexbench_sustained_holds", "_dexbench_condition_status")


def _snapshot(env):
  return {name: vars(env)[name] for name in _STATE if name in vars(env)}


def _set_state(env, state):
  for name in _STATE:
    if name in state:
      vars(env)[name] = state[name]
    else:
      vars(env).pop(name, None)


def _fast_runner(runner, stats):
  """One world, one sequence. Keep the Arena evaluator and its per-step results cache."""
  original = runner.step
  name, chain = next(iter(runner.predicate_chains.items()))

  def step(env, step_index, active_envs, predicate_results_this_step, check_final_conditions=False):
    args = env, step_index, active_envs, predicate_results_this_step, check_final_conditions
    position = int(runner.current_predicate_index[name].item())
    if not 0 <= position < len(chain) or not bool(active_envs.item()):
      return original(*args)
    # A single unfinished sequence has exactly one eligible predicate. Arena's loop would
    # synchronize once per inactive slot, even though none can advance in this environment.
    predicate = chain[position][0]
    result = runner._evaluate_predicate_with_cache(predicate, env, predicate_results_this_step, active_envs)
    if bool(result.item()):
      # Let Arena create the event, score and completion mask. The cached predicate must not
      # update the hold or rest recorder twice. Reject an incompatible cache implementation.
      entry = predicate_results_this_step.get(id(predicate))
      if entry is None or not bool(entry[1].item()):
        raise RuntimeError("DB-R2 progress evaluator did not cache its active predicate")
      stats["progress_transitions"] += 1
      return original(*args)
    stats["progress_stays"] += 1
    return []

  return step


@contextmanager
def _single_progress(tracker, stats):
  # Restore the original bound methods even if the benchmark raises mid-step.
  replaced = []
  try:
    for runner in tracker.runners:
      if (runner.num_envs != 1 or len(runner.predicate_chains) != 1 or runner._consecutive_step_requirements
          or runner._num_required_sequences() != 1 or "step" in vars(runner)):
        continue
      runner.step = _fast_runner(runner, stats)
      replaced.append(runner)
    yield
  finally:
    for runner in replaced:
      del runner.step


def _check_progress(original, shadow, tick):
  def check(condition, name):
    if not condition:
      raise RuntimeError(f"DB-R2 progress mismatch at tick {tick}: {name}")

  a, b = original["_progress_tracker"], shadow["_progress_tracker"]
  check(original.get("_task_progress_step") == shadow.get("_task_progress_step"), "step")
  check(a._events == b._events, "events")
  for key in ("_task_success", "_last_processed_step"):
    check(torch.equal(getattr(a, key), getattr(b, key)), key)
  for left, right in zip(a.runners, b.runners, strict=True):
    for key in ("current_predicate_index", "sequence_score", "sequence_complete"):
      for name, value in getattr(left, key).items():
        check(torch.equal(value, getattr(right, key)[name]), key)
  holds = "_dexbench_sustained_holds"
  left, right = original.get(holds, {}), shadow.get(holds, {})
  check(left.keys() == right.keys(), "hold keys")
  for name, hold in left.items():
    for key, value in vars(hold).items():
      other = getattr(right[name], key)
      check(torch.equal(value, other) if torch.is_tensor(value) else value == other, f"{name}.{key}")


class Judge:
  def __init__(self, mode, task, env, terms, *, gpu=False, graph=False):
    if mode not in ("cache", "check") or task not in ("r1", "r2") or env.num_envs != 1:
      raise ValueError("TPG_RB_JUDGE=cache or check requires a single R1/R2 world")
    self.env, self.terms, self.task = env, terms, task
    self.stats = dict(mode=mode, ticks=0, compared=0, hits=0)
    self.shadow = deepcopy(_snapshot(env)) if mode == "check" else None
    self.progress = task == "r2" and os.getenv("TPG_RB_R2_PROGRESS") == "1"
    if self.progress:
      self.stats.update(progress_stays=0, progress_transitions=0)
    self.gpu = self.graph = None
    if gpu or graph:
      if __package__:
        from . import retail_gpu
      else:
        import retail_gpu

      self.gpu = retail_gpu.Fruit(env, **terms["fruit_lost"].params) if task == "r1" else retail_gpu.Drinks(env, terms)
      self.stats["gpu"] = True
      if graph and task == "r2":
        self.graph = retail_gpu.DrinkGraph(self.gpu, terms, self.stats, mode == "check",
                                           placement=os.getenv("TPG_RB_R2_PLACEMENT") == "1")

  def evaluate(self, *, batch, elapsed):
    self.stats["ticks"] += 1
    if self.shadow is None:
      with self._cached():
        return term_values(self.terms, self.env, batch=batch, elapsed=elapsed)

    # Keep the unmodified judge authoritative. Never feed a tracker or a hold its own second evaluation.
    reference = term_values(self.terms, self.env, batch=batch, elapsed=elapsed)
    original = _snapshot(self.env)
    try:
      _set_state(self.env, self.shadow)
      with self._cached():
        candidate = term_values(self.terms, self.env, batch=batch)
      self.shadow = _snapshot(self.env)
    finally:
      _set_state(self.env, original)
    if reference != candidate:
      raise RuntimeError(f"DB judge mismatch at tick {self.stats['ticks']}: {reference=} {candidate=}")
    if self.progress:
      _check_progress(original, self.shadow, self.stats["ticks"])
    self.stats["compared"] += 1
    return reference

  @contextmanager
  def _cached(self):
    # Scope substitutions to the synchronous judge call. Restore imports even if a predicate throws.
    old = []
    def bind(module, name, replacement):
      old.append((module, name, getattr(module, name)))
      setattr(module, name, replacement)

    try:
      if self.task == "r1":
        from dexbench_arena.tasks import r1_pick

        evaluate = r1_pick._evaluate
        previous = None
        def once(base, objects, fruit_id, rules, hand_sensor_names):
          # Arena deep-copies success parameters. DB-R1's own id(rules) cache therefore misses.
          nonlocal previous
          args = objects, fruit_id, rules, hand_sensor_names
          if previous is not None and base is self.env:
            try:
              same = args == previous[0]
            except (RuntimeError, ValueError):
              same = False
            if same:
              self.stats["hits"] += 1
              return previous[1]
          if self.gpu is not None and base is self.env and previous is None:
            result = self.gpu.run()
            if self.shadow is not None:
              expected = evaluate(base, *args)
              if result.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in result.items()):
                raise RuntimeError(f"DB-R1 GPU mask mismatch at tick {self.stats['ticks']}")
          else:
            result = evaluate(base, *args)
          if base is self.env:
            previous = args, result
          return result

        bind(r1_pick, "_evaluate", once)
      else:
        from dexbench_arena.tasks.predicates import e1_retail, geometry, rest

        self._r2(bind, e1_retail, geometry, rest)
      if self.progress:
        with _single_progress(self.env._progress_tracker, self.stats):
          yield
      else:
        yield
    finally:
      for module, name, original in reversed(old):
        setattr(module, name, original)

  def _r2(self, bind, retail, geo, rest):
    if self.gpu is not None:
      self.gpu.bind(bind, geo, rest)
      if self.graph is not None and self.graph.bind(bind, retail, rest):
        return
    # No physics or reset between terms. The first rest query records the official initial rest poses.
    def cache(module, name, key):
      func, values = getattr(module, name), {}
      def read(env, *args, **kwargs):
        if env is not self.env:
          return func(env, *args, **kwargs)
        try:
          k = key(*args, **kwargs)
          hash(k)
        except TypeError:
          # Some alternate task configs use nested per-world lists, which have no stable cache key.
          return func(env, *args, **kwargs)
        if k not in values:
          values[k] = func(env, *args, **kwargs)
        else:
          self.stats["hits"] += 1
        return values[k]
      bind(module, name, read)

    cache(rest, "record_rest_poses", lambda object_names, rest_gates=None: (tuple(object_names), rest_gates))
    cache(geo, "object_center_env", lambda object_name, object_center_offset_xyz: (object_name, tuple(object_center_offset_xyz)))
    cache(retail, "any_object_root_past_plane",
          lambda object_names, plane_y_m, toward_negative_y=True, plane_axis=1:
          (tuple(object_names), plane_y_m, toward_negative_y, plane_axis))
    cache(retail, "any_object_lifted_from_rest",
          lambda object_names, min_height_gain_m, rest_gates=None: (tuple(object_names), min_height_gain_m, rest_gates))

    # Same quat_apply and strict comparison as geometry.object_toppled, vectorized over default +Z neighbours.
    names = tuple(self.terms["neighbor_toppled"].params["object_names"])
    index = {name: i for i, name in enumerate(names)}
    alignment = None
    original = geo.object_toppled

    def toppled(env, object_cfg, max_up_alignment=.70, object_local_up_xyz=(0., 0., 1.)):
      nonlocal alignment
      if env is not self.env or object_cfg.name not in index or tuple(object_local_up_xyz) != (0., 0., 1.):
        return original(env, object_cfg, max_up_alignment, object_local_up_xyz)
      if alignment is None:
        quats = torch.cat([geo.root_quat_w(env, name) for name in names])
        up = geo.per_env_rows((0., 0., 1.), len(names), 1, quats)
        alignment = geo.quat_apply(quats, up)[:, 2]
      else:
        self.stats["hits"] += 1
      i = index[object_cfg.name]
      return alignment[i:i + 1] < max_up_alignment

    bind(geo, "object_toppled", toppled)
