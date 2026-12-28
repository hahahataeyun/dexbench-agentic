"""Single-environment DB-R1/R2 observation fast paths for a fixed Newton world, after its final reset."""

import torch


class Views:
  """Tier-1 link poses and COM velocities share Newton's live buffers while single-state stepping."""

  def __init__(self, env, names):
    if not env.sim.physics_manager._use_single_state or env.num_envs != 1:
      raise ValueError("Live judge views require single-state Newton stepping and one world")
    self.env = env
    self.pose, self.velocity = {}, {}
    for name in names:
      data = env.scene.rigid_objects[name].data
      pose, velocity = data.root_pose_w.torch, data.root_vel_w.torch
      if pose.shape != (1, 7) or velocity.shape != (1, 6):
        raise ValueError(f"Unexpected root state for {name}")
      self.pose[name], self.velocity[name] = pose, velocity


class Fruit(Views):
  """Capture only the stateless mask calculation. Hold, progress and release decisions run every tick."""

  def __init__(self, env, objects, fruit_id, rules, hand_sensor_names):
    import warp as wp
    from dexbench_arena.tasks import r1_pick

    super().__init__(env, [obj["name"] for obj in objects])
    self.task = r1_pick
    self.origins = env.scene.env_origins
    self.offset = self.origins.new_tensor([o["center_local"] for o in objects]).unsqueeze(0)
    self.half_sq = self.origins.new_tensor([o["half_extents"] for o in objects]).square()
    self.mass = self.origins.new_tensor([o["mass_kg"] for o in objects])
    self.eligible = torch.tensor([o["fruit_id"] == fruit_id for o in objects], device=self.origins.device)
    self.rules = dict(rules)
    for key in ("source_bounds", "basket_bounds", "workspace_xy_bounds"):
      # The official rules call new_tensor on these values. Keep this a device copy in capture.
      self.rules[key] = self.origins.new_tensor(rules[key])
    self.total = []
    for name in hand_sensor_names:
      sensor = env.scene.sensors[name]
      # copy_from_newton_kernel writes total force (including friction) verbatim to force_matrix_w.
      matrix = wp.to_torch(sensor.contact_view.force_matrix)
      if matrix.shape != (len(sensor.sensor_names), len(objects), 3) or sensor.cfg.update_period != 0:
        raise ValueError(f"Unexpected DB-R1 contact layout or sampling rate for {name}")
      self.total.append(matrix.unsqueeze(0))
    self.graph = None

  def masks(self):
    pose = torch.stack(tuple(self.pose.values()), dim=1)
    velocity = torch.stack(tuple(self.velocity.values()), dim=1)
    q = pose[..., 3:].contiguous()
    centers = pose[..., :3] + self.task.quat_apply(q, self.offset) - self.origins[:, None, :]
    half = torch.einsum("nfij,fj->nfi", self.task.matrix_from_quat(q).square(), self.half_sq).sqrt()
    forces = centers.new_zeros(centers.shape[:2])
    for matrix in self.total:
      forces += matrix.norm(dim=-1).sum(dim=1)
    return self.task.r1_rules.evaluate(centers, half, velocity[..., :3].contiguous(), velocity[..., 3:].contiguous(),
                                       forces, self.eligible, self.mass, **self.rules)

  def run(self):
    if self.graph is None:
      current = torch.cuda.current_stream(self.origins.device)
      stream = torch.cuda.Stream(device=self.origins.device)
      stream.wait_stream(current)
      with torch.cuda.stream(stream):
        for _ in range(3):
          self.masks()
      current.wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
        self.output = self.masks()
    self.graph.replay()
    return self.output


class Drinks(Views):
  def __init__(self, env, terms):
    self.names = tuple(terms["wrong_pick"].params["neighbor_names"])
    self.target = terms["target_outside_workspace"].params["object_cfg"].name
    super().__init__(env, (*self.names, self.target))
    self.recorded = False
    self.parameters = {}

  def bind(self, bind, geo, rest):
    # Static USD bounds, thresholds and local offsets are often small Python lists. Avoid
    # materializing an identical GPU tensor (and synchronizing the stream) every tick.
    rows = geo.per_env_rows
    def freeze(value):
      if isinstance(value, (tuple, list)):
        return tuple(map(freeze, value))
      if isinstance(value, (float, int)):
        return value
      raise TypeError

    def parameters(value, num_envs, row_shape_ndim, like):
      if not isinstance(value, (tuple, list)):
        return rows(value, num_envs, row_shape_ndim, like)
      try:
        key = freeze(value), num_envs, row_shape_ndim, like.dtype, like.device
      except TypeError:
        return rows(value, num_envs, row_shape_ndim, like)
      if key not in self.parameters:
        self.parameters[key] = rows(value, num_envs, row_shape_ndim, like)
      return self.parameters[key]
    bind(geo, "per_env_rows", parameters)

    for module, key, span in ((geo, "get_root_pos_w", slice(3)), (rest, "get_root_pos_w", slice(3)),
                              (geo, "root_quat_w", slice(3, 7))):
      fallback = getattr(module, key)
      def read(env, name, original=fallback, span=span):
        if env is self.env and name in self.pose:
          return self.pose[name][:, span]
        return original(env, name)
      bind(module, key, read)

    original = rest.record_rest_poses
    def record(env, object_names, rest_gates=None):
      if env is not self.env or tuple(object_names) != self.names or not self.names:
        return original(env, object_names, rest_gates)
      if not self.recorded:
        settled = original(env, object_names, rest_gates)
        self.recorded = bool(torch.stack([rest.get_object_initial_rest_state(env, n)[1] for n in self.names]).all())
        return settled
      # The initial rest recorder is write-once until reset. No state can change here.
      lin, ang = rest_gates or rest.REST_GATES_DEFAULT
      v = torch.cat([self.velocity[n] for n in self.names])
      return ((torch.linalg.vector_norm(v[:, :3], dim=-1) < lin) &
              (torch.linalg.vector_norm(v[:, 3:], dim=-1) < ang)).all().reshape(1)
    bind(rest, "record_rest_poses", record)


def _fixed(value):
  """Single-episode parameters. Never synchronize a GPU tensor to compare keys."""
  if isinstance(value, (tuple, list)):
    return tuple(_fixed(v) for v in value)
  if value is None or isinstance(value, (int, float, str)):
    return value
  if torch.is_tensor(value):
    return id(value), value.data_ptr()
  raise TypeError


class Placement:
  """Capture the three pure placement tests only after all write-once rest poses exist."""
  names = ("object_center_in_box", "object_settled", "objects_within_rest_displacement")

  def __init__(self, views, stats, check):
    self.views, self.stats, self.check = views, stats, check
    self.calls = {}
    self.recorded = False
    stats["placement_hits"] = dict.fromkeys(self.names, 0)

  def key(self, name, args):
    if name == "object_center_in_box":
      return _fixed((args[0].name, *args[1:]))
    return _fixed(args)

  def discover(self, bind, retail):
    for key in self.names:
      original = getattr(retail, key)
      def remember(env, *args, name=key, fn=original, **kwargs):
        if env is self.views.env and not kwargs and name not in self.calls:
          try:
            token = self.key(name, args)
          except TypeError:
            pass
          else:
            expected = self.views.names if name == "objects_within_rest_displacement" else self.views.target
            if token[0] == expected:
              self.calls[name] = fn, args, token
        return fn(env, *args, **kwargs)
      bind(retail, key, remember)

  def compute(self):
    result = {}
    for name, (fn, args, _) in self.calls.items():
      if name == "object_settled":
        # Same strict root speed bounds as Arena, without re-recording its rest pose.
        v = self.views.velocity[self.views.target]
        result[name] = ((torch.linalg.vector_norm(v[:, :3], dim=-1) < args[1]) &
                        (torch.linalg.vector_norm(v[:, 3:], dim=-1) < args[2]))
      else:
        result[name] = fn(self.views.env, *args)
    return result

  def replay(self, bind, retail, output):
    for key, (original, _, expected) in self.calls.items():
      def cached(env, *args, name=key, fn=original, token=expected, **kwargs):
        if env is self.views.env and not kwargs:
          try:
            matches = self.key(name, args) == token
          except TypeError:
            matches = False
          if matches:
            value = output[name]
            if self.check and not torch.equal(value, fn(env, *args)):
              raise RuntimeError(f"DB-R2 placement graph mismatch for {name}")
            self.stats["placement_hits"][name] += 1
            return value
        return fn(env, *args, **kwargs)
      bind(retail, key, cached)


class DrinkGraph:
  """Replay the stateless DB-R2 predicates after the neighbours' write-once rest recorder is complete.

  Capture the same callables with the same arguments used by the benchmark. The stateful target hold,
  progress tracker, target rest recorder and timeout remain eager, once per control tick.
  """
  def __init__(self, views, terms, stats, check, placement=False):
    self.views, self.stats, self.check = views, stats, check
    self.terms = {key: terms[key] for key in ("target_outside_workspace", "wrong_pick", "neighbor_toppled")}
    self.graph = self.knock = None
    self.placement = Placement(views, stats, check) if placement else None
    self.stats.update(graph_replays=0, graph_knock_hits=0)

  def _compute(self):
    results = {k: term.func(self.views.env, **term.params) for k, term in self.terms.items()}
    if self.placement is not None:
      results.update(self.placement.compute())
    if self.knock is not None:
      func, names, params = self.knock
      results["knocked"] = func(self.views.env, list(names), **params)
    return results

  def _capture(self):
    device = self.views.env.device
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
      for _ in range(3):
        self._compute()
    current.wait_stream(stream)
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
      self.output = self._compute()

  def bind(self, bind, retail, rest=None):
    knock = retail.db_r2_neighbor_knocked
    placement = self.placement
    if placement is not None and not placement.recorded:
      placement.recorded = bool(rest.get_object_initial_rest_state(self.views.env, self.views.target)[1].all())
    if not self.views.recorded or (placement is not None and not placement.recorded):
      if placement is not None:
        placement.discover(bind, retail)
      # Discover strict-tier parameters from the actual call, without duplicating its configuration.
      def remember(env, neighbor_names, **kwargs):
        if env is self.views.env and tuple(neighbor_names) == self.views.names:
          self.knock = knock, tuple(neighbor_names), dict(kwargs)
        return knock(env, neighbor_names, **kwargs)
      bind(retail, "db_r2_neighbor_knocked", remember)
      return False

    if self.graph is None:
      self._capture()
    self.graph.replay()
    if placement is not None:
      placement.replay(bind, retail, self.output)
    self.stats["graph_replays"] += 1
    for key, term in self.terms.items():
      def cached(env, name=key, **params):
        if env is not self.views.env:
          raise RuntimeError("A retail graph cannot be shared between worlds")
        return self.output[name]
      bind(term, "func", cached)

    if self.knock is not None:
      def checked(env, neighbor_names, **kwargs):
        if env is not self.views.env or tuple(neighbor_names) != self.knock[1] or kwargs != self.knock[2]:
          return knock(env, neighbor_names, **kwargs)
        self.stats["graph_knock_hits"] += 1
        value = self.output["knocked"]
        if self.check and not torch.equal(value, knock(env, neighbor_names, **kwargs)):
          raise RuntimeError("DB-R2 neighbour knock graph disagrees with the eager predicate")
        return value
      bind(retail, "db_r2_neighbor_knocked", checked)
    return True
