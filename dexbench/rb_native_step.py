"""One CPU MuJoCo integration with externally computed rigid contacts. Single-world experiment."""
import ctypes
import json
import os
import subprocess
import tempfile
from copy import copy
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np


@lru_cache(maxsize=1)
def _kernel():
  package = Path(mj.__file__).resolve().parent
  lib = package / f"libmujoco.so.{mj.mj_versionString()}"
  with tempfile.TemporaryDirectory(prefix="tpg-native-") as temp:
    target = Path(temp) / "rb_step.so"
    subprocess.run(["g++", "-std=c++17", "-shared", "-O3", "-fPIC", "-I", str(package / "include"),
                    str(Path(__file__).with_suffix(".cpp")), str(lib), "-o", str(target)], check=True)
    lib = ctypes.CDLL(str(target))
    fn = lib.rb_step
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 12
    fn.restype = ctypes.c_int
    fast = lib.rb_advance
    fast.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*2 + [ctypes.c_void_p] + [ctypes.c_int]*3
    fast.restype = ctypes.c_int
    return fn, fast


_FIELDS = dict(geom=2, dim=1, dist=1, pos=3, frame=9, includemargin=1, friction=5, solref=2, solreffriction=2, solimp=5)


def _sync_model(model, warp_model):
  """Mirror Newton's post-compilation changes before creating CPU data."""
  for key in ("body_mass body_subtreemass body_ipos body_iquat body_inertia body_invweight0 body_gravcomp "
              "dof_invweight0 dof_armature dof_damping dof_frictionloss jnt_range jnt_actfrcrange "
              "jnt_stiffness actuator_acc0 actuator_gainprm actuator_biasprm actuator_gear "
              "actuator_forcerange actuator_ctrlrange").split():
    target = getattr(model, key)
    if not target.size:
      continue
    source = getattr(warp_model, key).numpy().reshape(target.shape)
    if key in ("body_ipos", "body_iquat"):
      # A new principal axis or COM invalidates MuJoCo's coincident-frame shortcut.
      model.body_sameframe[np.any(source != target, axis=1)] = 0
    target[:] = source
  for key in ("integrator", "cone", "solver", "iterations", "ls_iterations", "disableflags", "enableflags"):
    if int(getattr(warp_model.opt, key)) != int(getattr(model.opt, key)):
      raise ValueError(f"CPU and MJWarp differ in opt.{key}")
  for key in ("tolerance", "ls_tolerance", "gravity", "density", "viscosity", "wind"):
    value = getattr(warp_model.opt, key).numpy().reshape(-1)
    setattr(model.opt, key, value.item() if value.size == 1 else value)


class NativeFailure(RuntimeError):
  def __init__(self, message, code):
    super().__init__(message)
    self.code = code


class NativeStep:
  """The caller supplies one MJWarp world's state, controls and contacts in MuJoCo order."""

  def __init__(self, model, dt, *, warp_model=None):
    if not np.isfinite(dt) or dt <= 0 or model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
      raise ValueError("Positive solver dt and an elliptic cone required")
    if model.opt.integrator not in (mj.mjtIntegrator.mjINT_EULER, mj.mjtIntegrator.mjINT_IMPLICITFAST):
      raise ValueError("Only Euler and implicitfast integration supported")
    self.model = copy(model)
    if warp_model is not None:
      _sync_model(self.model, warp_model)
    # Native line searches can stop before the first Newton update at MJWarp's 15.
    original = self.model.opt.ls_iterations
    limit = int(os.environ.get("TPG_NATIVE_LS_ITERATIONS", max(original, 50)))
    if limit < original:
      raise ValueError("TPG_NATIVE_LS_ITERATIONS must not reduce the model search limit")
    self.model.opt.ls_iterations = limit
    self.model.opt.timestep = dt
    self.data = mj.MjData(self.model)
    # MuJoCo schedules disconnected constraint islands on the data's own worker pool.
    self.threads = int(os.getenv("TPG_NATIVE_THREADS", "0"))
    if not 0 <= self.threads <= (os.cpu_count() or 1):
      raise ValueError("TPG_NATIVE_THREADS must be between zero and the number of CPUs")
    if self.threads:
      mj.mju_threadpool(self.data, self.threads)
    self._step, self._advance = _kernel()
    self.fast = os.getenv("TPG_NATIVE_FAST") == "1"
    self._packets = None
    self.capture = os.getenv("TPG_NATIVE_CAPTURE") == "1"
    self.capture_step = 0
    if self.capture:
      self.capture_stride = int(os.getenv("TPG_NATIVE_CAPTURE_STRIDE", "601"))
      self.capture_count = int(os.getenv("TPG_NATIVE_CAPTURE_COUNT", "60"))
      if min(self.capture_stride, self.capture_count) < 1:
        raise ValueError("Capture stride and count must be positive")

  def step(self, contacts):
    """Return (ncon, 6) elliptic efc forces in input order, zeros for excluded dimensions."""
    n = len(contacts["dist"])
    inputs = []
    for key, width in _FIELDS.items():
      a = np.ascontiguousarray(contacts[key], dtype=np.int32 if key in ("geom", "dim") else np.float64)
      if a.size != width*n or a.shape[0] != n:
        raise ValueError(f"Invalid {key} shape {a.shape} for {n} contacts")
      inputs.append(a)
    adhesion = contacts.get("adhesion")
    if adhesion is not None:
      adhesion = np.ascontiguousarray(adhesion, dtype=np.float64)
      if adhesion.size != n:
        raise ValueError("Invalid adhesion array")
    out = np.zeros((n, 6))
    code = self._step(self.model._address, self.data._address, n, *(a.ctypes.data for a in inputs),
                      None if adhesion is None else adhesion.ctypes.data, out.ctypes.data)
    if code:
      raise NativeFailure(f"Native external contact step failed ({code})", code)
    return out

  def advance_packet(self, src, dst, inputs, outputs):
    """Use stable, fixed packet views. Rebind if a different packet is supplied."""
    if self.capture:
      if self.capture_step % self.capture_stride == 0:
        folder = Path(os.environ["TPG_OUT"]) / "native_samples"
        if not self.capture_step:
          folder.mkdir(parents=True, exist_ok=True)
          mj.mj_saveModel(self.model, str(folder / "model.mjb"), None)
          meta = dict(solver_dt=self.model.opt.timestep, mujoco=mj.__version__,
                      stride=self.capture_stride, count_limit=self.capture_count)
          (folder / "meta.json").write_text(json.dumps(meta, indent=2))
          print(f"[native] capturing input packets in {folder}", flush=True)
        np.savez(folder / f"step{self.capture_step:06d}.npz", **src)
      self.capture_step += 1
      if self.capture_step > self.capture_stride * (self.capture_count - 1):
        self.capture = False
    if self._packets is None or self._packets[0] is not src or self._packets[1] is not dst:
      self._bind(src, dst, inputs, outputs)
    code = self._advance(*self._args)
    if code:
      self.packet_failure(code, src, dst)

  def packet_failure(self, code, src, dst):
    # This branch runs only after integration failed. The pinned source is still the exact input,
    # whereas MuJoCo may have already overwritten d.time, qacc, contacts and dynamic state.
    time_s = float(src["time"][0])
    meta = dict(valid=False, code=code, time_s=time_s, time_after_s=float(self.data.time),
                solver_dt=self.model.opt.timestep, mujoco=mj.__version__, native_threads=self.threads,
                fast=self.fast, contacts=int(src["nacon"][0]), contacts_after=int(self.data.ncon),
                ls_iterations=self.model.opt.ls_iterations)
    message = f"Native packet step failed ({code}) at t={time_s:.9g}s"
    if code == -11:
      warning = self.data.warning[mj.mjtWarning.mjWARN_BADQACC]
      dof = int(warning.lastinfo)
      meta.update(warning="mjWARN_BADQACC", dof=dof, warning_count=int(warning.number))
      message += f": unstable QACC at DOF {dof}"
      if 0 <= dof < self.model.nv:
        body = int(self.model.dof_bodyid[dof])
        joint = int(self.model.dof_jntid[dof])
        meta.update(body_id=body, body=self.model.body(body).name, joint_id=joint,
                    joint=self.model.joint(joint).name, joint_dof=dof - int(self.model.jnt_dofadr[joint]))
        message += f" body={meta['body']!r} (id={body}) joint={meta['joint']!r} (id={joint})"
    elif code == -5:
      message += f": contact count changed {meta['contacts']} -> {meta['contacts_after']}"
    if os.getenv("TPG_NATIVE_FAILURE_DUMP") == "1":
      try:
        root = Path(os.environ["TPG_OUT"]) / "native_failure"
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="step-", dir=root))
        meta["outputs"] = {k: dict(shape=a.shape, dtype=a.dtype.str) for k, a in dst.items()}
        np.savez(folder / "input.npz", **src)
        mj.mj_saveModel(self.model, str(folder / "model.mjb"), None)
        (folder / "failure.json").write_text(json.dumps(meta, indent=2))
        message += f" dump={folder}"
      except Exception as error:
        message += f" (failure dump unavailable: {error!r})"
    raise NativeFailure(message, code)

  def _bind(self, src, dst, inputs, outputs):
    fields, views = [], []

    def pointer(packet, key, shape, dtype=np.float32):
      a = packet[key]
      if (a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous or not a.flags.aligned
          or (packet is dst and not a.flags.writeable)):
        raise ValueError(f"Unsupported native packet layout for {key}: {a.shape} {a.dtype}")
      views.append(a)
      return a.ctypes.data

    for packet, keys in ((src, inputs), (dst, outputs)):
      for key in keys:
        if key == "eq_active":
          continue
        target = getattr(self.data, key)
        if not target.size:
          continue
        if target.dtype != np.float64 or not target.flags.c_contiguous:
          raise ValueError(f"Unsupported MuJoCo state layout for {key}")
        ptr = pointer(packet, key, (1, *target.shape))
        fields.append(_Transfer(ptr, target.ctypes.data, target.size))
      if packet is src:
        nin = len(fields)

    cap = len(src["dim"])
    width = dst["efc_address"].shape[1]
    force_cap = dst["efc_force"].size
    ptrs = [pointer(src, "nacon", (1,), np.int32), pointer(src, "time", (1,))]
    for key, count in (*_FIELDS.items(), ("adhesion", 1)):
      shape = (cap, 3, 3) if key == "frame" else ((cap,) if count == 1 else (cap, count))
      ptrs.append(pointer(src, key, shape, np.int32 if key in ("dim", "geom") else np.float32))
    ptrs.extend([
        pointer(src, "eq_active", (1, self.model.neq), np.bool_) if self.model.neq else None,
        pointer(dst, "time", (1,)), pointer(dst, "nefc", (1,), np.int32),
        pointer(dst, "solver_niter", (1,), np.int32) if "solver_niter" in dst else None,
        pointer(dst, "efc_address", (cap, width), np.int32),
        pointer(dst, "efc_force", (1, force_cap)),
    ])
    self._args = (self.model._address, self.data._address, (_Transfer * len(fields))(*fields),
                  nin, len(fields)-nin, (ctypes.c_void_p * 19)(*ptrs), cap, width, force_cap)
    self._packets = src, dst, views  # Keep storage alive for the lifetime of the bound pointers.


class _Transfer(ctypes.Structure):
  _fields_ = [("host", ctypes.c_void_p), ("native", ctypes.c_void_p), ("count", ctypes.c_int)]

def replay_failure(folder):
  """Standalone CPU replay. Propagate the integration failure, never mark it as a valid result."""
  if __package__:
    from .rb_native import advance
  else:
    from rb_native import advance

  folder = Path(folder)
  meta = json.loads((folder / "failure.json").read_text())
  if mj.__version__ != meta["mujoco"]:
    raise ValueError(f"Replay requires mujoco=={meta['mujoco']}")
  model = mj.MjModel.from_binary_path(str(folder / "model.mjb"))
  keys = dict(TPG_NATIVE_THREADS=str(meta["native_threads"]), TPG_NATIVE_FAST=str(int(meta["fast"])),
              TPG_NATIVE_LS_ITERATIONS=str(meta["ls_iterations"]), TPG_NATIVE_CAPTURE="0", TPG_NATIVE_FAILURE_DUMP="0")
  saved = {k: os.getenv(k) for k in keys}
  try:
    os.environ.update(keys)
    native = NativeStep(model, meta["solver_dt"])
    dst = {k: np.empty(v["shape"], dtype=v["dtype"]) for k, v in meta["outputs"].items()}
    with np.load(folder / "input.npz", allow_pickle=False) as packet:
      advance(native, dict(packet), dst)
  finally:
    for key, value in saved.items():
      if value is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = value
  raise RuntimeError("Recorded native failure did not reproduce on an isolated CPU step")


if __name__ == "__main__":
  import argparse
  parser = argparse.ArgumentParser(description="Replay one failed native step on CPU")
  parser.add_argument("folder", type=Path)
  replay_failure(parser.parse_args().folder)
