"""Experimental headless Newton bridge. Keep collision, conversion and sensor kernels in the original order.

TPG_RB_NATIVE=1 replaces only SolverMuJoCo._mujoco_warp_step in a new split graph.
TPG_NATIVE_NCONMAX / TPG_NATIVE_NJMAX bound only DMA packet sizes. Exceeding them aborts before upload.
TPG_NATIVE_PACK=1 uses one gather/scatter kernel per packet. TPG_NATIVE_PROFILE=1 saves bridge timing.
TPG_NATIVE_CONVEX_BLOCK=32 or 64 changes split convex block width. TPG_NATIVE_CONVEX_BLOCKS reduces grid size.
Add TPG_RB_NATIVE_SHADOW=1 to compare one substep and leave the original physics in control.
"""
import csv
import ctypes
import json
import os
from contextlib import contextmanager
from pathlib import Path
from threading import get_native_id
from time import perf_counter_ns, thread_time_ns

import numpy as np

STATE = ("qpos", "qvel", "qacc_warmstart", "act", "history")
INPUT = STATE + ("ctrl", "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat")
OUTPUT = STATE + ("qacc", "act_dot", "actuator_force", "qfrc_actuator", "qfrc_constraint", "xpos", "xquat")
CONTACT = ("geom", "dim", "dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction", "solimp",
           "adhesion")


def _limit(variable, actual):
  requested = int(os.getenv(variable, str(actual)))
  if requested < 1:
    raise ValueError(f"{variable} must be a positive transfer capacity")
  return min(requested, actual)


class Packet:
  """Capture fixed device-to-device gathers/scatters and a single pinned DMA per direction."""

  def __init__(self, wp, device, fields, *, pack=False, contacts=None, constraints=None):
    self.wp = wp
    self.parts, self.views = [], {}
    size = 0
    for key, array in fields.items():
      if not array.size:
        continue
      if not array.is_contiguous:
        raise ValueError(f"Non-contiguous native bridge array {key}")
      spec = array.numpy()  # infer Warp vector/matrix layout once, outside capture
      # One world, so the constraint row and contact arrays both have contiguous prefixes.
      # Only [0:nacon] and [0:nefc] are live. Keep all columns, including rolling friction.
      if contacts is not None and (key in CONTACT or key == "efc_address"):
        spec = spec[:contacts]
      if constraints is not None and key == "efc_force":
        if spec.shape[0] != 1:
          raise ValueError("Native packet requires exactly one constraint row")
        spec = spec[:, :constraints]
      size = (size + 15) & ~15
      raw = wp.array(ptr=array.ptr, dtype=wp.uint8, shape=(spec.nbytes,), device=device)
      self.parts.append((key, raw, size, spec.shape, spec.dtype))
      size += spec.nbytes
    self.gpu = wp.empty(size, dtype=wp.uint8, device=device)
    self.host = wp.empty(size, dtype=wp.uint8, device="cpu", pinned=True)
    buf = self.host.numpy()
    for key, _, offset, shape, dtype in self.parts:
      self.views[key] = np.ndarray(shape, dtype=dtype, buffer=buf, offset=offset)

    self.tiles = None
    if pack:
      if __package__:
        from .rb_native_pack import Tiles
      else:
        from rb_native_pack import Tiles

      self.tiles = Tiles(self.gpu, self.parts)
      # Eager warm-up before CUDA capture. Never scatter into live state during setup.
      self.tiles.launch(True)
      actual = self.gpu.numpy()
      for key, raw, offset, *_ in self.parts:
        if not np.array_equal(actual[offset:offset + raw.size], raw.numpy()):
          raise RuntimeError(f"Native packet gather disagrees with Warp copy for {key}")

  def download(self):
    if self.tiles is not None:
      self.tiles.launch(True)
    else:
      for _, raw, offset, *_ in self.parts:
        self.wp.copy(self.gpu, raw, dest_offset=offset, count=raw.size)
    self.wp.copy(self.host, self.gpu)

  def upload(self):
    self.wp.copy(self.gpu, self.host)
    if self.tiles is not None:
      self.tiles.launch(False)
    else:
      for _, raw, offset, *_ in self.parts:
        self.wp.copy(raw, self.gpu, src_offset=offset, count=raw.size)


def map_constraints(data, dst, dims):
  """Expand MuJoCo's base address to MJWarp's per-direction indices for elliptic contacts."""
  addr, force = dst["efc_address"], dst["efc_force"].reshape(-1)
  n = len(dims)
  if data.ncon != n or data.nefc > len(force) or n > len(addr):
    raise RuntimeError(f"Constraint capacity exceeded or reordered: {n=} ncon={data.ncon} nefc={data.nefc}")
  dst["nefc"][0] = data.nefc
  force.fill(0)
  force[:data.nefc] = data.efc_force
  addr.fill(-1)
  if n:
    start = np.asarray(data.contact.efc_address).reshape(n, 1)
    if dims.max() > addr.shape[1] or np.any((start[:, 0] >= 0) & (start[:, 0] + dims > data.nefc)):
      raise RuntimeError("Invalid native elliptic constraint dimensions")
    col = np.arange(addr.shape[1])
    addr[:n] = np.where((start >= 0) & (col < dims[:, None]), start + col, -1)


def forces(out, n):
  addr = out["efc_address"][:n]
  force = out["efc_force"].reshape(-1)
  return np.where(addr >= 0, force[np.maximum(addr, 0)], 0.)


def advance(native, src, dst):
  n = int(src["nacon"][0])
  if not 0 <= n <= len(src["dim"]):
    raise RuntimeError(f"Newton contact count {n} exceeds TPG_NATIVE_NCONMAX capacity {len(src['dim'])}")
  if getattr(native, "fast", False):
    try:
      return native.advance_packet(src, dst, INPUT, OUTPUT)
    except RuntimeError as exc:
      if getattr(exc, "code", -8) == -8 and native.data.nefc > dst["efc_force"].size:
        raise RuntimeError(f"Native constraint count {native.data.nefc} exceeds TPG_NATIVE_NJMAX capacity "
                           f"{dst['efc_force'].size}") from exc
      raise
  d = native.data
  d.time = float(src["time"][0])
  for key in INPUT:
    if key in src:
      np.copyto(getattr(d, key), src[key][0])
  contacts = {key: src[key][:n] for key in CONTACT}
  try:
    native.step(contacts)
  except RuntimeError as exc:
    if hasattr(exc, "code"):
      native.packet_failure(exc.code, src, dst)
    raise
  for key in OUTPUT:
    if key in dst:
      np.copyto(dst[key][0], getattr(d, key))
  dst["time"][0] = d.time
  if "solver_niter" in dst:
    # MJWarp has one count per world. Report the maximum across active CPU islands.
    dst["solver_niter"][0] = d.solver_niter[:max(1, d.nisland)].max(initial=0) if d.nefc else 0
  map_constraints(d, dst, contacts["dim"])
  if not np.isfinite(dst["qvel"]).all() or not np.isfinite(dst["qpos"]).all():
    raise RuntimeError("Non-finite native state")


def compare(src, ref, out):
  n = int(src["nacon"][0])
  frame = src["frame"][:n]
  def peak(diff):
    return float(np.abs(diff).max(initial=0))
  diffs = {key: peak(ref[key] - out[key]) for key in OUTPUT + ("time",) if key in out}
  diffs["contact_force"] = peak(forces(ref, n) - forces(out, n))
  return dict(ncon=n, nefc_gpu=int(ref["nefc"][0]), nefc_cpu=int(out["nefc"][0]),
              frame_orthogonality=peak(frame @ frame.transpose(0, 2, 1) - np.eye(3)), max_abs=diffs)


class Profile:
  """Wall times in microseconds. Waiting for the first graph includes pending upstream GPU work."""

  def __init__(self, out, config):
    self.path = out / "native_profile.json"
    self.report = dict(config=config, unit="us", stages=[])
    self.csv_path = out / "native_substeps.csv"
    self.getcpu = getattr(ctypes.PyDLL(None), "sched_getcpu", lambda: -1)
    self.details = []
    self.index = 0
    self.label = "start"
    self.samples, self.tails = [], []

  def stage(self, label):
    if self.samples:
      def summary(rows, names):
        values = np.asarray(rows, dtype=float)
        mean = values.mean(axis=0)
        p50, p95 = np.percentile(values, (50, 95), axis=0)
        return dict(n=len(rows), mean=dict(zip(names, mean, strict=True)), p50=dict(zip(names, p50, strict=True)),
                    p95=dict(zip(names, p95, strict=True)))

      columns = ("launch", "wait_gpu_d2h", "cpu", "total", "contacts", "constraints")
      n = len(self.samples) // len(self.tails)
      row = dict(stage=self.label, all=summary(self.samples, columns),
                 substeps=[summary(self.samples[i::n], columns) for i in range(n)],
                 tail=summary(self.tails, ("launch", "wait_gpu_h2d_sensors")))
      self.report["stages"].append(row)
      tmp = self.path.with_suffix(".tmp")
      tmp.write_text(json.dumps(self.report, indent=1))
      tmp.replace(self.path)
      with self.csv_path.open("a" if self.index else "w", newline="") as file:
        writer = csv.writer(file)
        if not self.index:
          writer.writerow(("stage", "index", "substep", "thread_time_us", "core_start", "core", "solver_niter",
                           "cpu_wall_us", "wait_gpu_d2h_us", "contacts", "constraints"))
        for i, (sample, detail) in enumerate(zip(self.samples, self.details, strict=True)):
          writer.writerow((self.label, self.index + i, i % n, *detail, sample[2], sample[1], *sample[4:]))
      self.index += len(self.samples)
      self.details.clear()
      self.samples.clear()
      self.tails.clear()
    self.label = label

  def run(self, bridge, stream):
    wp = bridge.wp
    for graph in bridge.graphs[:-1]:
      start = perf_counter_ns()
      wp.capture_launch(graph, stream=stream)
      launched = perf_counter_ns()
      wp.synchronize_stream(stream)
      synced = perf_counter_ns()
      core = self.getcpu()
      thread_start = thread_time_ns()
      if bridge.arm_ramp is not None:
        bridge.arm_ramp.apply(bridge.src.views["ctrl"])
      advance(bridge.native, bridge.src.views, bridge.dst.views)
      thread_us = (thread_time_ns() - thread_start) / 1000
      end = perf_counter_ns()
      # Both native paths export the island maximum even when Newton contact reports are off.
      niter = bridge.dst.views.get("solver_niter")
      self.details.append((thread_us, core, self.getcpu(), -1 if niter is None else int(niter[0])))
      self.samples.append(((launched-start)/1000, (synced-launched)/1000, (end-synced)/1000, (end-start)/1000,
                           int(bridge.src.views["nacon"][0]), int(bridge.dst.views["nefc"][0])))
    start = perf_counter_ns()
    wp.capture_launch(bridge.graphs[-1], stream=stream)
    launched = perf_counter_ns()
    # Extra synchronization in diagnostic mode only, so the sensor graph is accounted separately.
    wp.synchronize_stream(stream)
    self.tails.append(((launched-start)/1000, (perf_counter_ns()-launched)/1000))


@contextmanager
def support_threshold(builder, raw):
  """Use Newton's own accelerated convex support on smaller hulls during scene construction."""
  if raw not in ("32", "48", "64") or getattr(builder, "_CONVEX_SUPPORT_MIN_VERTICES", None) != 256:
    raise ValueError("TPG_NATIVE_SUPPORT_MIN requires 32, 48 or 64 and Newton's 256 vertex default")
  saved = builder._CONVEX_SUPPORT_MIN_VERTICES
  try:
    builder._CONVEX_SUPPORT_MIN_VERTICES = int(raw)
    yield
  finally:
    builder._CONVEX_SUPPORT_MIN_VERTICES = saved


@contextmanager
def detection_gap(bridge):
  """Opt-in Newton detection padding cap. Keep original MuJoCo activation margins and model arrays."""
  text = os.getenv("TPG_NATIVE_GAP_MM")
  if text is None:
    yield None
    return
  try:
    mm = float(text)
    if not .05 <= mm <= 20:
      raise ValueError
  except ValueError as exc:
    raise ValueError("TPG_NATIVE_GAP_MM must be in [0.05, 20]") from exc
  if (bridge.shadow or os.getenv("TPG_RB_CARRY_SUBSTEPS") is not None or
      os.getenv("TPG_RB_FAR_COLLISION") is not None or bridge.m._collision_decimation != 1):
    raise ValueError("Detection gap requires native, fixed substeps and full collision updates")
  model = bridge.m._solver.model
  original = model.shape_gap
  gap, margin = original.numpy(), model.shape_margin.numpy()
  if (gap.shape != margin.shape or gap.ndim != 1 or not gap.size or
      not np.isfinite(gap).all() or not np.isfinite(margin).all() or gap.min() < 0 or margin.min() < 0):
    raise ValueError("Invalid rigid shape gap or margin")
  capped = np.minimum(gap, mm * .001)
  stats = dict(cap_mm=mm, shapes=int(gap.size), changed=int(np.count_nonzero(capped != gap)),
               original_max_mm=float(gap.max()) * 1000, max_margin_mm=float(margin.max()) * 1000)
  if not stats["changed"] and os.getenv("TPG_NATIVE_GAP_AUDIT") != "1":
    raise ValueError(f"Detection gap cap would have no effect: {stats}")
  # Keep this allocation alive for the lifetime of the captured graphs. Swap only the
  # shape_gap binding, not the contents other graphs or the solver might have captured.
  bridge.gap_buffer = bridge.wp.array(capped, dtype=original.dtype, device=original.device)
  bridge.original_gap = original
  bridge.log(f"[native] detection gap {stats}")
  try:
    model.shape_gap = bridge.gap_buffer
    yield stats
  finally:
    model.shape_gap = original


def _active_contacts(packet):
  """Physical contact inputs, including material parameters. Ignore scheduling order, retain multiplicity."""
  n = int(packet["nacon"][0])
  if not 0 <= n <= len(packet["dim"]):
    raise RuntimeError("Gap audit contact packet overflow")
  active = (packet["dist"][:n] < packet["includemargin"][:n]).reshape(n)
  if "adhesion" in packet:
    active |= packet["adhesion"][:n].reshape(n) != 0
  arrays = [packet[k][:n].reshape(n, -1)[active] for k in CONTACT if k in packet] if n else []
  if not arrays or not active.any():
    return n, []
  raw = np.concatenate([a.view(np.uint8) for a in arrays], axis=1)
  return n, sorted(map(bytes, raw))


def _audit_contacts(candidate, full, stats):
  small_n, small = _active_contacts(candidate)
  full_n, reference = _active_contacts(full)
  stats["substeps"] += 1
  stats["full_candidates"] += full_n
  stats["capped_candidates"] += small_n
  stats["full_active"] += len(reference)
  stats["capped_active"] += len(small)
  if small != reference:
    stats["different"] += 1
    stats.setdefault("first_different", stats["substeps"])
    stats["count_changed"] += int(len(small) != len(reference))


@contextmanager
def convex_launch(manager, device, log):
  """MPR partitions candidates by block. GJK, refinement and manifold stride over all queue entries."""
  raw = os.getenv("TPG_NATIVE_CONVEX_BLOCK")
  count = os.getenv("TPG_NATIVE_CONVEX_BLOCKS")
  fused = os.getenv("TPG_NATIVE_FUSED_CONVEX") == "1"
  if raw is None and count is None and not fused:
    yield None
    return
  if raw is not None and raw not in ("32", "64"):
    raise ValueError("TPG_NATIVE_CONVEX_BLOCK must be 32 or 64")
  narrow = getattr(getattr(manager, "_collision_pipeline", None), "narrow_phase", None)
  if not (getattr(narrow, "split_gjk_mpr", False) and getattr(narrow, "has_generic_convex_pairs", False)):
    raise RuntimeError("Convex launch tuning requires Newton split GJK/MPR convex pairs")
  if fused:
    if count is not None:
      raise ValueError("Fused convex mode cannot override the number of blocks")
    old_width, old_threads = narrow.block_dim, narrow.total_num_threads
    width = int(raw) if raw is not None else old_width
    if width != old_width and (narrow.has_meshes or narrow.has_heightfields or narrow.hydroelastic_sdf is not None):
      raise ValueError("Fused block tuning requires a primitive/convex-only scene")
    if old_threads % old_width or old_threads // old_width != narrow.num_tile_blocks:
      raise RuntimeError("Unexpected Newton fused block count")
    for attr in ("primitive_kernel", "narrow_phase_kernel"):
      kernel = getattr(narrow, attr, None)
      load = getattr(getattr(kernel, "module", None), "load", None)
      if not callable(load) or not load(device, block_dim=width):
        raise RuntimeError(f"Cannot preload Newton fused {attr}")
    try:
      narrow.split_gjk_mpr = False
      narrow.block_dim = width
      narrow.total_num_threads = width * narrow.num_tile_blocks
      config = dict(fused=True, block_dim=narrow.block_dim, total_threads=narrow.total_num_threads)
      log(f"[native] fused convex capture {config}")
      yield config
    finally:
      narrow.block_dim, narrow.total_num_threads = old_width, old_threads
      narrow.split_gjk_mpr = True
    return
  old_width = getattr(narrow, "split_convex_block_dim", None)
  old_threads = getattr(narrow, "split_convex_total_num_threads", None)
  if not old_width or not old_threads or old_width < 1 or old_threads < 1 or old_threads % old_width:
    raise RuntimeError(f"Invalid Newton split convex dimensions: {old_width=} {old_threads=}")
  original_blocks = old_threads // old_width
  width = old_width if raw is None else int(raw)
  blocks = original_blocks
  if count is not None:
    if not count.isascii() or not count.isdecimal() or not 1 <= int(count) <= original_blocks:
      raise ValueError(f"TPG_NATIVE_CONVEX_BLOCKS must be 1..{original_blocks}, got {count!r}")
    blocks = int(count)
  # Newton passes this value as both the CUDA grid size in threads and the dynamic queue stride.
  # The existing candidate_pair_work_estimate allocations are independent of either dimension.
  threads = blocks * width
  # Warp specializes modules by block_dim. Load explicitly before capture_begin(force_module_load=False).
  # Never execute a warm-up step against the live simulation.
  for name in ("mpr", "refine", "gjk", "manifold"):
    kernel = getattr(narrow, f"narrow_phase_{name}_kernel", None)
    load = getattr(getattr(kernel, "module", None), "load", None)
    if not callable(load) or not load(device, block_dim=width):
      raise RuntimeError(f"Cannot preload Newton split convex {name} kernel for {width} threads")
  config = dict(blocks=blocks, original_blocks=original_blocks, original_block_dim=old_width,
                original_total_threads=old_threads, block_dim=width, total_threads=threads)
  try:
    narrow.split_convex_block_dim = width
    narrow.split_convex_total_num_threads = threads
    if narrow.split_convex_block_dim != width or narrow.split_convex_total_num_threads != threads:
      raise RuntimeError("Newton rejected split convex launch dimensions")
    log(f"[native] split convex capture {original_blocks}x{old_width}={old_threads} -> {blocks}x{width}={threads}")
    yield config
  finally:
    narrow.split_convex_block_dim = old_width
    narrow.split_convex_total_num_threads = old_threads


def far_interval(manager):
  raw = os.getenv("TPG_RB_FAR_COLLISION")
  if raw is None:
    return None
  if raw not in ("2", "3", "6"):
    raise ValueError("TPG_RB_FAR_COLLISION must be 2, 3 or 6")
  if manager._num_substeps != 6 or getattr(manager, "_collision_decimation", None) != 1:
    raise ValueError("TPG_RB_FAR_COLLISION requires six substeps and collision_decimation=1")
  if any(os.getenv(key) == "1" for key in ("TPG_NATIVE_PROFILE", "TPG_RB_NATIVE_SHADOW", "TPG_RB_CUDA_PROFILE")):
    raise ValueError("TPG_RB_FAR_COLLISION cannot be combined with profiling or shadow mode")
  return int(raw)


class ArmRamp:
  """Interpolate only direct RB13 position drives in the downloaded CPU packet, before capture/integration."""

  def __init__(self, backend, bridge):
    m, u = bridge.m, backend.u
    expected = {f"torso_{i}" for i in range(6)} | {f"right_arm_{i}" for i in range(7)}
    names = backend.arm_joints
    if (os.getenv("TPG_ROBOT") != "rb13" or len(names) != 13 or set(names) != expected
        or not backend.fast or not bridge.native.fast or bridge.shadow):
      raise ValueError("TPG_NATIVE_ARM_RAMP requires RB13 FAST native stepping without shadow")
    model = bridge.native.model
    requested = os.getenv("TPG_SUBSTEPS", "6")
    allowed = ("3", "4", "5", "6") if os.getenv("TPG_TASK") in ("r1", "r2") else ("6",)
    if requested not in allowed:
      raise ValueError(f"TPG_NATIVE_ARM_RAMP requires fixed substeps in {allowed}, got {requested!r}")
    self.n = 2 * int(requested)
    if (u.cfg.decimation != 2 or m._num_substeps != int(requested) or len(bridge.graphs) != m._num_substeps + 1
        or not np.allclose([backend.dt, u.step_dt, u.physics_dt * u.cfg.decimation,
                            self.n * m._solver_dt, self.n * model.opt.timestep], .01, rtol=1e-6, atol=0)):
      raise ValueError(f"TPG_NATIVE_ARM_RAMP requires 2 x {requested} native substeps per 10 ms command")
    self.indices = np.array([self._position_drive(model, name) for name in names])
    if len(set(self.indices)) != 13 or bridge.src.views["ctrl"].shape != (1, model.nu):
      raise ValueError("Invalid native arm ctrl layout")
    self.stats = dict(steps_per_tick=self.n, position_drives=dict(zip(names, self.indices.tolist(), strict=True)),
                      ticks=0, interpolated_ticks=0)
    self.active = False
    self.index = self.n
    self.previous = None
    self.backend = backend

  @staticmethod
  def _position_drive(model, name):
    # Newton emits separate fixed-gain position and velocity drives. Validate the MuJoCo
    # transmission and affine bias, independent of actuator order or scene prefixes.
    import mujoco as mj

    joints = [j for j in range(model.njnt) if model.joint(j).name == name or model.joint(j).name.endswith("_" + name)]
    if len(joints) != 1:
      raise ValueError(f"Expected one joint for {name}, got {joints}")
    drives = []
    for a in range(model.nu):
      if model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT or model.actuator_trnid[a, 0] != joints[0]:
        continue
      gain = model.actuator_gainprm[a, 0]
      if (model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED or model.actuator_biastype[a] != mj.mjtBias.mjBIAS_AFFINE
          or model.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE or model.actuator_gear[a, 0] != 1 or gain <= 0):
        raise ValueError(f"Unexpected native drive for {name}")
      if np.array_equal(model.actuator_biasprm[a, :3], [0, -gain, 0]):
        drives.append(a)
      elif not np.array_equal(model.actuator_biasprm[a, :3], [0, 0, -gain]):
        raise ValueError(f"Unexpected position/velocity bias for {name}")
    if len(drives) != 1:
      raise ValueError(f"Expected one position drive for {name}, got {drives}")
    return drives[0]

  def begin(self, active):
    if self.index != self.n:
      raise RuntimeError("Incomplete previous native arm tick")
    if active and self.previous is None:
      raise RuntimeError("Arm ramp needs an earlier unmodified native command")
    self.active = active
    self.index = 0

  def apply(self, ctrl):
    if self.index >= self.n:
      raise RuntimeError("Unexpected native substep outside a control tick")
    self.index += 1
    if not self.active:
      if self.index == self.n:
        self.previous = ctrl[0, self.indices]
      return
    target = ctrl[0, self.indices]
    if self.index == 1:
      if not np.isfinite(target).all() or not np.isfinite(self.previous).all():
        raise RuntimeError("Non-finite native arm command")
      self.target = target
      self.delta = target.astype(float) - self.previous
    elif not np.array_equal(self.target, target):
      raise RuntimeError("Native arm position target changed within a control tick")
    if self.index < self.n:
      ctrl[0, self.indices] = self.previous + (self.index / self.n) * self.delta
    else:
      # Leave the final float32 target untouched, including at a retry or stage boundary.
      self.previous = target

  def finish(self):
    if self.index != self.n:
      raise RuntimeError(f"Expected {self.n} native arm substeps, got {self.index}")
    self.stats["ticks"] += 1
    self.stats["interpolated_ticks"] += int(self.active)


def carry_steps(m):
  raw = os.getenv("TPG_RB_CARRY_SUBSTEPS")
  if raw is None:
    return None
  flags = ("TPG_NATIVE_PROFILE", "TPG_RB_NATIVE_SHADOW", "TPG_RB_CUDA_PROFILE", "TPG_NATIVE_CAPTURE",
           "TPG_NATIVE_FAILURE_DUMP", "TPG_PROFILE", "TPG_REPLAY", "TPG_NATIVE_REPLAY")
  if (raw not in ("3", "4") or os.getenv("TPG_TASK") not in ("r1", "r2") or os.getenv("TPG_ROBOT") != "rb13"
      or any(os.getenv(k) != "1" for k in ("TPG_RB_NATIVE", "TPG_NATIVE_FAST", "TPG_NATIVE_ARM_RAMP"))
      or os.getenv("TPG_SUBSTEPS") != "6" or m._num_substeps != 6 or m._collision_decimation != 1
      or os.getenv("TPG_RB_FAR_COLLISION") is not None or any(os.getenv(k, "0") != "0" for k in flags)
      or m._solver.mjw_data.nworld != 1 or os.getenv("TPG_COLLISION_DECIMATION", "1") != "1"):
    raise ValueError("TPG_RB_CARRY_SUBSTEPS requires 3/4, RB13 R1/R2 FAST native arm ramp, six baseline "
                     "substeps, one world, collision_decimation=1, no profiling, replay, capture, dump or far collision")
  return int(raw)


class CarrySubsteps:
  """Two native split graphs over identical live buffers. Switch only between completed arm ticks."""

  def __init__(self, bridge, base, count, log):
    self.bridge, self.base, self.count, self.log = bridge, base, count, log
    m = bridge.m
    self.ramp = bridge.arm_ramp
    self.dt = m.get_physics_dt()
    self.original = base._num_substeps, base._solver_dt
    if (self.original[0] != 6 or not np.isclose(self.dt, .005, atol=0, rtol=1e-6)
        or self.ramp.n != 12 or m._requires_initial_reset_before_graph_capture()):
      raise RuntimeError("Unexpected Newton baseline for carry substeps")
    self.data = m._solver.mjw_data
    self.warp_dt = m._solver.mjw_model.opt.timestep
    self.graphs = {6: bridge.graphs}
    buffers = [getattr(self.data, key) for key in ("time", *STATE)]
    before = [v.numpy().tobytes() for v in buffers]
    try:
      self._manager(count)
      bridge.graphs = []
      with convex_launch(m, bridge.device, log):
        bridge.capture()
      if len(bridge.graphs) != count + 1 or any(v.numpy().tobytes() != old for v, old in zip(buffers, before, strict=True)):
        raise RuntimeError("Carry graph capture changed live state or substep count")
      self.graphs[count] = bridge.graphs
    finally:
      bridge.graphs = self.graphs[6]
      base._num_substeps, base._solver_dt = self.original
    self.events = []
    self.pending = None
    self.active = 6
    self.physics = self.ramp.backend._physics
    self.ramp.backend._physics = self.checked_physics
    bridge.config["carry_substeps"] = dict(baseline=6, carry=count, events=self.events)

  def _manager(self, n):
    self.base._num_substeps, self.base._solver_dt = n, self.dt / n
    m = self.bridge.m
    if m._num_substeps != n or m.get_solver_dt() != self.dt / n or m._solver_dt != self.dt / n:
      raise RuntimeError("Newton did not accept native substeps")

  def _apply(self, n):
    b, ramp = self.bridge, self.ramp
    self._manager(n)
    b.graphs = self.graphs[n]
    b.native.model.opt.timestep = self.dt / n
    self.warp_dt.fill_(self.dt / n)
    ramp.index = ramp.n = 2 * n
    ramp.stats["steps_per_tick"] = ramp.n
    self.active = n

  def stage(self, label):
    if label == "Carry: grip check":
      n = self.count
    elif label.startswith("Release "):
      n = 6
    elif self.active == 6 or (label.startswith("Goal ") and " (carry QP)" in label):
      return
    else:
      raise RuntimeError(f"Unexpected stage during carry: {label}")
    old = self.active
    if old == n:
      return
    if (self.pending is not None or self.ramp.index != self.ramp.n or self.bridge.graphs is not self.graphs[old]
        or self.bridge.m._num_substeps != old or self.bridge.m._collision_decimation != 1):
      raise RuntimeError("Incomplete native tick or graph changed at carry boundary")
    self._apply(n)
    self.pending = dict(stage=label, previous=old, num_substeps=n, steps_per_tick=2*n,
                        tick=self.ramp.stats["ticks"], solver_dt=self.dt/n, verified=False)
    self.events.append(self.pending)

  def checked_physics(self):
    if self.pending is None:
      return self.physics()
    t0 = float(self.data.time.numpy()[0])
    result = self.physics()
    elapsed = float(self.data.time.numpy()[0]) - t0
    gpu = float(self.warp_dt.numpy()[0])
    b = self.bridge
    cpu = float(b.native.data.time) - float(b.src.views["time"][0])
    dt = self.dt / self.active
    self.pending.update(actual_solver_dt=gpu, native_dt=cpu, actual_tick_dt=elapsed)
    if (not np.allclose([gpu, cpu, b.native.model.opt.timestep, b.m.get_solver_dt()], dt, rtol=0, atol=1e-9)
        or not np.isfinite(elapsed) or abs(elapsed - .01) > max(1., t0) * 1.2e-7 * self.ramp.n
        or self.ramp.stats["ticks"] != self.pending["tick"] + 1):
      raise RuntimeError(f"Native carry switch timing mismatch: {self.pending}")
    self.pending["verified"] = True
    self.log(f"[native] carry substeps {self.pending}")
    self.pending = None
    return result

  def restore(self):
    self.ramp.backend._physics = self.physics
    if self.active != 6:
      self._apply(6)
    self.base._num_substeps, self.base._solver_dt = self.original


class Bridge:
  contact_log = None
  carry = None
  arm_ramp = None
  profile = None
  gap_audit = None
  affinity = None

  def pin(self, cpu):
    # Linux affinity is per TID. Workers and the solver pool have already been created.
    tid = get_native_id()
    previous = os.sched_getaffinity(tid)
    if cpu not in previous:
      raise ValueError(f"TPG_NATIVE_MAIN_CPU={cpu} outside current thread affinity {sorted(previous)}")
    self.config["main_cpu"] = cpu
    os.sched_setaffinity(tid, {cpu})
    self.affinity = (tid, previous)

  def unpin(self):
    if self.affinity is not None:
      os.sched_setaffinity(*self.affinity)
      self.affinity = None

  def pinned_run(self):
    try:
      return self.run()
    except BaseException:
      self.unpin()
      raise

  def __init__(self, m, log, out):
    import warp as wp

    if __package__:
      from .rb_native_step import NativeStep
    else:
      from rb_native_step import NativeStep

    s = m._solver
    d = s.mjw_data
    # The ego camera job renders explicitly between physics calls. Newton
    # handles Fabric synchronization outside _simulate_physics_only. Capture
    # just that graph, after initial reset and the first RTX-compatible step.
    ego_rtx = m._usdrt_stage is not None and os.getenv("TPG_R3_EGO") == "1"
    if (d.nworld != 1 or s.use_mujoco_cpu or s._use_speculative_contacts or s.mjw_model.opt.run_collision_detection
        or m._is_all_graphable() or not m._use_single_state or not m._needs_collision_pipeline
        or m._graph is None or m._graph_capture_pending or (m._usdrt_stage is not None and not ego_rtx)):
      raise ValueError("Native step requires one headless Newton collision world and eager actuators")
    if s.mjw_model.opt.run_rne_postconstraint:
      raise ValueError("Native bridge does not yet export body wrench observables")
    max_dim = int(s.mjw_model.nmaxcondim)
    address_width = d.contact.efc_address.shape[1]
    if max_dim > address_width or max_dim not in (1, 3, 4, 6):
      raise ValueError(f"Unsupported native contact layout: {max_dim=} {address_width=}")
    self.native = NativeStep(s.mj_model, dt=m._solver_dt, warp_model=s.mjw_model)
    self.wp, self.m, self.log, self.out = wp, m, log, Path(out)
    self.device = s.device
    self.shadow = os.getenv("TPG_RB_NATIVE_SHADOW") == "1"
    inputs = {k: getattr(d, k) for k in INPUT + ("time", "nacon")}
    inputs.update({k: getattr(d.contact, k) for k in CONTACT})
    outputs = {k: getattr(d, k) for k in OUTPUT + ("time", "nefc", "solver_niter")}
    outputs.update(efc_address=d.contact.efc_address, efc_force=d.efc.force)
    pack = os.getenv("TPG_NATIVE_PACK") == "1"
    contacts = _limit("TPG_NATIVE_NCONMAX", d.naconmax)
    constraints = _limit("TPG_NATIVE_NJMAX", d.njmax)
    self.src = Packet(wp, self.device, inputs, pack=pack, contacts=contacts)
    self.dst = Packet(wp, self.device, outputs, pack=pack, contacts=contacts, constraints=constraints)
    self.gap_audit = None
    if os.getenv("TPG_NATIVE_GAP_AUDIT") == "1":
      if os.getenv("TPG_NATIVE_GAP_MM") is None or os.getenv("TPG_NATIVE_PROFILE") == "1":
        raise ValueError("Gap audit requires TPG_NATIVE_GAP_MM without profiling")
      fields = {k: v for k, v in inputs.items() if k in CONTACT or k == "nacon"}
      self.gap_audit = Packet(wp, self.device, fields, pack=pack, contacts=contacts)
    self.graphs = []
    self.original = m._graph
    interval = far_interval(m)
    with convex_launch(m, self.device, log) as convex, detection_gap(self) as gap:
      if ego_rtx:
        if interval is not None:
          raise ValueError("Ego rendering uses fixed collision updates")
        wp.synchronize_device(self.device)
        with wp.ScopedStream(wp.Stream(device=self.device)):
          self.capture()
      else:
        self.capture()
      if interval is not None:
        self.capture_far(interval)
    self.config = dict(shadow=self.shadow, packed=pack, fast=self.native.fast, graphs=len(self.graphs), solver_dt=m._solver_dt,
                       native_threads=self.native.threads, input_bytes=self.src.gpu.size, output_bytes=self.dst.gpu.size,
                       transfer_nconmax=contacts, transfer_njmax=constraints, naconmax=d.naconmax, njmax=d.njmax,
                       max_condim=max_dim, address_width=address_width,
                       ls_iterations=self.native.model.opt.ls_iterations, report_contacts=m._report_contacts,
                       solver_niter_source="mjwarp" if self.shadow else "cpu_max_island")
    if convex is not None:
      self.config["convex_launch"] = convex
    if os.getenv("TPG_NATIVE_SUPPORT_MIN") is not None:
      support = s.model._shape_support_data.numpy()
      covered = int(np.count_nonzero(support[:, 0] >= 0))
      if not covered or not m._collision_pipeline.narrow_phase.convex_support_acceleration:
        raise RuntimeError("Newton did not enable convex support acceleration")
      self.config["support"] = dict(min_vertices=int(os.environ["TPG_NATIVE_SUPPORT_MIN"]),
                                    covered=covered, shapes=len(support))
      log(f"[native] convex support {self.config['support']}")
    if gap is not None:
      self.config["detection_gap"] = gap
      if self.gap_audit is not None:
        self.config["gap_audit"] = dict(integrated="original", substeps=0, full_candidates=0,
                                        capped_candidates=0, full_active=0, capped_active=0,
                                        different=0, count_changed=0)
    if interval is not None:
      self.config["far_collision"] = dict(approximate=True, interval=interval, threshold_m=.06, far_ticks=0,
                                          first_tick=None, last_tick=None, full_reason=None)
      log(f"[native] approximate far collision interval={interval}, first reach only, threshold=0.06m")
    if os.getenv("TPG_NATIVE_PROFILE") == "1" and not self.shadow:
      self.profile = Profile(self.out, self.config)
    log(f"[native] shadow={self.shadow} packed={pack} fast={self.native.fast} graphs={len(self.graphs)} dt={m._solver_dt} "
        f"threads={self.native.threads} input_bytes={self.src.gpu.size} output_bytes={self.dst.gpu.size} "
        f"ls_iterations={self.native.model.opt.ls_iterations} {max_dim=} {address_width=} "
        f"transfer_cap={contacts}/{constraints} solver_cap={d.naconmax}/{d.njmax}")

  def capture_far(self, interval):
    # Record using the very same live state and packet allocations. No warm-up replay.
    m = self.m
    data = m._solver.mjw_data
    buffers = (data.time, data.qpos, data.qvel, data.qacc_warmstart)
    before = [buf.numpy().tobytes() for buf in buffers]
    full, saved = self.graphs, m._collision_decimation
    try:
      self.graphs = []
      m._collision_decimation = interval
      self.capture()
      if len(self.graphs) != len(full) or any(
          old != buf.numpy().tobytes() for old, buf in zip(before, buffers, strict=True)):
        raise RuntimeError("Far collision graph capture changed integration state or substep count")
      self.far_graphs = self.graphs
    finally:
      self.graphs = full
      m._collision_decimation = saved

  def run_first_approach(self, pipe, tick):
    """Only the first _reach call can use the approximate graph. Keep all other commands full."""
    stats = self.config["far_collision"]
    reach, send, full = pipe._reach, pipe._send, self.graphs

    def latch(reason, error=None):
      self.graphs = full
      if stats["full_reason"] is None:
        stats.update(full_reason=reason, full_after_tick=tick(), min_tip_error_m=error)
        self.log(f"[native] far collision -> full {stats}")

    def guarded_send(phase, *args, **kwargs):
      if stats["full_reason"] is not None:
        return send(phase, *args, **kwargs)
      try:
        errors = np.asarray(kwargs.get("tip_error"), dtype=float)
      except (TypeError, ValueError, OverflowError):
        errors = None
      if phase != "reach":
        latch("phase_" + phase)
      elif errors is None or errors.shape != (3,) or not np.isfinite(errors).all():
        latch("invalid_tip_error")
      elif errors.min() <= stats["threshold_m"]:
        latch("near", float(errors.min()))
      else:
        self.graphs = self.far_graphs
        try:
          result = send(phase, *args, **kwargs)
        except BaseException:
          latch("send_exception")
          raise
        finally:
          self.graphs = full
        if not stats["far_ticks"]:
          stats["first_tick"] = tick()
        stats["far_ticks"] += 1
        stats["last_tick"] = tick()
        return result
      return send(phase, *args, **kwargs)

    def first_reach():
      pipe._reach = reach  # retries cannot enter this wrapper
      pipe._send = guarded_send
      try:
        return reach()
      except BaseException:
        latch("reach_exception")
        raise
      finally:
        pipe._send = send
        latch("reach_end")

    pipe._reach = first_reach
    try:
      return pipe.run()
    finally:
      pipe._reach, pipe._send = reach, send
      latch("pipeline_end")

  def capture(self):
    wp, m = self.wp, self.m
    s = m._solver
    original, step = s._mujoco_warp_step, s._step
    calls = 0
    def split():
      nonlocal calls
      calls += 1
      if self.shadow:
        if calls == 1:
          self.src.download()
        original()
        if calls == 1:
          self.dst.download()
      else:
        if self.gap_audit is not None:
          # The capped pass is only a probe. Regenerate full contacts for the very
          # same state before integration, so forces and sensor indices stay aligned.
          self.gap_audit.download()
          try:
            s.model.shape_gap = self.original_gap
            m._collision_pipeline.collide(m._state_0, m._contacts)
            s._convert_contacts_to_mjwarp(s.model, m._state_0, m._contacts)
          finally:
            s.model.shape_gap = self.gap_buffer
        self.src.download()
        self.graphs.append(wp.capture_end(device=self.device))
        wp.capture_begin(device=self.device, force_module_load=False)
        self.dst.upload()

    with wp.ScopedDevice(self.device):
      wp.capture_begin(device=self.device, force_module_load=False)
      try:
        s._step = 0
        s._mujoco_warp_step = split
        m._simulate_physics_only()
      finally:
        s._mujoco_warp_step, s._step = original, step
        self.graphs.append(wp.capture_end(device=self.device))
    if calls != m._num_substeps:
      raise RuntimeError(f"Unexpected number of MuJoCo calls {calls}")

  def run(self):
    wp = self.wp
    stream = wp.get_stream(self.device)
    if self.profile is not None:
      return self.profile.run(self, stream)
    for graph in self.graphs[:-1]:
      wp.capture_launch(graph, stream=stream)
      wp.synchronize_stream(stream)
      if self.gap_audit is not None:
        _audit_contacts(self.gap_audit.views, self.src.views, self.config["gap_audit"])
      if self.arm_ramp is not None:
        self.arm_ramp.apply(self.src.views["ctrl"])
      advance(self.native, self.src.views, self.dst.views)
      if self.contact_log is not None:
        self.contact_log.sample(self.src.views, self.dst.views)
    wp.capture_launch(self.graphs[-1], stream=stream)
    if self.shadow:
      wp.synchronize_stream(stream)
      self.restore()
      ref = {k: v.copy() for k, v in self.dst.views.items()}
      if ref["nefc"][0] > ref["efc_force"].size:
        raise RuntimeError(f"GPU constraint count {ref['nefc'][0]} exceeds shadow packet capacity")
      advance(self.native, self.src.views, self.dst.views)
      report = compare(self.src.views, ref, self.dst.views) | self.config
      report.update(niter_gpu=int(ref["solver_niter"][0]), niter_cpu_max_island=int(self.dst.views["solver_niter"][0]))
      (self.out / "native_shadow.json").write_text(json.dumps(report, allow_nan=False, indent=2))
      self.log("[native] shadow", report)

  def restore(self):
    if self.carry is not None:
      self.carry.restore()
      self.carry = None
    if self.arm_ramp is not None:
      self.arm_ramp.backend._arm_interpolator = None
      self.arm_ramp = None
    self.unpin()
    if self.original is None:
      return
    self.m._graph = self.original
    self.original = None
    if self.previous is None:
      # Setup may have failed before replacing an inherited manager method.
      if "_simulate_physics_only" in vars(self.m):
        del self.m._simulate_physics_only
    else:
      self.m._simulate_physics_only = self.previous
    if self.profile is not None:
      self.profile.stage("done")


def install(backend, out, log):
  if any(os.getenv(f"TPG_R3_{p}_SUBSTEPS") for p in ("TRAVEL", "TRANSIT", "INSERT", "APPROACH")):
    raise ValueError("Native step requires fixed substeps")
  manager = backend.u.sim.physics_manager
  m = manager if isinstance(manager, type) else type(manager)
  count = carry_steps(m)
  bridge = Bridge(m, log, out)
  bridge.previous = vars(m).get("_simulate_physics_only")
  cpu = os.getenv("TPG_NATIVE_MAIN_CPU")
  if cpu is not None:
    bridge.pin(int(cpu))
  try:
    if os.getenv("TPG_NATIVE_ARM_RAMP") == "1":
      bridge.arm_ramp = ArmRamp(backend, bridge)
      backend._arm_interpolator = bridge.arm_ramp
      bridge.config["arm_ramp"] = bridge.arm_ramp.stats
      log(f"[native] arm_ramp={bridge.arm_ramp.stats}")
    if count is not None:
      from isaaclab_newton.physics.newton_manager import NewtonManager

      bridge.carry = CarrySubsteps(bridge, NewtonManager, count, log)
    m._simulate_physics_only = staticmethod(bridge.run if cpu is None else bridge.pinned_run)
    m._graph = None
    if cpu is not None:
      log(f"[native] main control thread pinned to CPU {cpu}")
  except BaseException:
    bridge.restore()
    raise
  return bridge
