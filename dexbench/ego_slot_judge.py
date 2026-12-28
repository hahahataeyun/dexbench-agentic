"""Batch DB-R3 shelf queries after Arena has recorded all neighbour rest poses.

Only the unchanging predicate inputs and views onto Newton buffers are retained.
Progress, object release, hold and every termination predicate still run each tick.
"""

from contextlib import contextmanager
from copy import deepcopy
from functools import wraps

import torch
from retail_gpu import Drinks, Views, _fixed
from retail_judge import _check_progress, _set_state, _single_progress, _snapshot
from retail_rb import term_values


class SlotJudge(Views):
  def __init__(self, env, terms, mode):
    self.names = tuple(terms["neighbor_toppled"].params["neighbor_names"])
    self.target = terms["object_outside_workspace"].params["object_cfg"].name
    super().__init__(env, (*self.names, self.target))
    self.terms = terms
    self.recorded = False
    self.parameters = {}
    self.rest = None
    self.stats = dict(mode=mode, ticks=0, fast_ticks=0, comparisons=0)
    self.check = mode == "check"
    self.axes = {}
    self.optimized = mode in ("fused", "parity")
    self.shadow = deepcopy(_snapshot(env)) if mode == "parity" else None
    self.stats.update(compared_ticks=0, progress_stays=0, progress_transitions=0)
    self.graph = None

  def evaluate(self):
    if self.shadow is None:
      return self._step()
    # Two separate trackers and hold counters, identical physical observations.
    # Only use the slow official judge for the verdict in parity mode.
    reference = term_values(self.terms, self.env, batch=True)
    original = _snapshot(self.env)
    try:
      _set_state(self.env, self.shadow)
      actual = self._step()
      self.shadow = _snapshot(self.env)
    finally:
      _set_state(self.env, original)
    if actual != reference:
      raise RuntimeError(f"DB-R3 mismatch at tick {self.stats['ticks']}: {actual=} {reference=}")
    if "_progress_tracker" in original:
      _check_progress(original, self.shadow, self.stats["ticks"])
    self.stats["compared_ticks"] += 1
    return reference

  def _step(self):
    from dexbench_arena.tasks.predicates import rest

    self.stats["ticks"] += 1
    if not self.recorded:
      values = term_values(self.terms, self.env, batch=True)
      initial = [rest.get_object_initial_rest_state(self.env, name) for name in self.names]
      if all(bool(flag.all()) for _, flag in initial):
        self.recorded = True
        self.rest = torch.cat([p for p, _ in initial], dim=0)
      return values
    self.stats["fast_ticks"] += 1
    with self.cached():
      if self.optimized and hasattr(self.env, "_progress_tracker"):
        with _single_progress(self.env._progress_tracker, self.stats):
          return term_values(self.terms, self.env, batch=True)
      return term_values(self.terms, self.env, batch=True)

  def _measure(self, geometry, axes):
    pos = torch.cat([self.pose[k] for k in self.names])
    delta = pos[:, :3] - self.rest
    alignment = geometry.quat_apply(pos[:, 3:].contiguous(), axes)[:, 2]
    return delta, torch.norm(delta, dim=-1), alignment

  def _graph_results(self, geometry):
    if self.graph is None:
      # Fixed thresholds stay in Python. Only the read-only calculations on
      # the live pose buffers are captured. Every tick replays the graph.
      ups = self.terms["neighbor_toppled"].params["neighbor_local_up_xyz"]
      self.graph_axes = _fixed(ups)
      axes = torch.cat([geometry.per_env_rows(up, 1, 1, self.rest) for up in ups])
      self.axes[self.graph_axes] = axes
      device = self.env.device
      current = torch.cuda.current_stream(device)
      stream = torch.cuda.Stream(device=device)
      stream.wait_stream(current)
      with torch.cuda.stream(stream):
        for _ in range(3):
          self._measure(geometry, axes)
      current.wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
        self.output = self._measure(geometry, axes)
    self.graph.replay()
    return self.output

  @contextmanager
  def cached(self):
    from dexbench_arena.tasks.predicates import e1_retail as retail
    from dexbench_arena.tasks.predicates import geometry, placement, release, rest

    old = []

    def bind(module, name, update):
      old.append((module, name, getattr(module, name)))
      setattr(module, name, update)

    # Support multiple predicate chains. Do not reuse any output across servo ticks.
    if self.optimized:
      delta, distance, alignment = self._graph_results(geometry)
    else:
      pos = torch.cat([self.pose[k] for k in self.names])
      delta = pos[:, :3] - self.rest
      distance = torch.norm(delta, dim=-1)

    def wrap(name, run):
      original = getattr(retail, name)

      @wraps(original)
      def read(env, names, *args, **kwargs):
        if env is not self.env or tuple(names) != self.names:
          return original(env, names, *args, **kwargs)
        result = run(*args, **kwargs).reshape(1)
        if self.check:
          expected = original(env, names, *args, **kwargs)
          if not torch.equal(result, expected):
            raise RuntimeError(f"R3 {name} mismatch: {result=} {expected=}")
          self.stats["comparisons"] += 1
        return result

      bind(retail, name, read)

    def toppled(max_up_alignment=0.7, object_local_up_xyz=None):
      ups = (
        object_local_up_xyz
        if object_local_up_xyz is not None
        else [(0.0, 0.0, 1.0)] * len(self.names)
      )
      key = _fixed(ups)
      if self.optimized:
        if key != self.graph_axes:
          raise ValueError("Different neighbour axes in the same R3 trial")
        return (alignment < max_up_alignment).any()
      if key not in self.axes:
        self.axes[key] = torch.cat([geometry.per_env_rows(up, 1, 1, pos) for up in ups])
      return (
        geometry.quat_apply(pos[:, 3:].contiguous(), self.axes[key])[:, 2] < max_up_alignment
      ).any()

    try:
      if not self.check:
        Drinks.bind(self, bind, geometry, rest)
        for module in (retail, placement, release):
          bind(module, "per_env_rows", geometry.per_env_rows)
      if self.optimized:
        for module in (retail, placement):
          bind(module, "root_quat_w", geometry.root_quat_w)
        # The same geometric centre is needed for the workspace, progress,
        # slot and diagnostic tests. Never retain it past the current tick.
        centers = {}
        original = geometry.object_center_env

        def center(env, name, offset):
          if env is not self.env:
            return original(env, name, offset)
          key = name, _fixed(offset)
          if key not in centers:
            centers[key] = original(env, name, offset)
          return centers[key]

        for module in (geometry, retail, placement):
          bind(module, "object_center_env", center)
      wrap("any_object_toppled", toppled)
      wrap(
        "any_object_fell_below_rest",
        lambda drop_height_m=0.15, rest_gates=None: (delta[:, 2] < -drop_height_m).any(),
      )
      wrap(
        "any_object_lifted_from_rest",
        lambda min_height_gain_m, rest_gates=None: (delta[:, 2] > min_height_gain_m).any(),
      )
      wrap(
        "any_object_shifted_from_rest",
        lambda max_shift_m, axis=0, rest_gates=None: (delta[:, axis].abs() > max_shift_m).any(),
      )
      wrap("max_rest_displacement", lambda rest_gates=None: distance.max())
      wrap(
        "objects_within_rest_displacement",
        lambda max_displacement_m=0.005, rest_gates=None: (distance <= max_displacement_m).all(),
      )
      yield
    finally:
      for module, key, previous in reversed(old):
        setattr(module, key, previous)
