"""Isaac hardware boundary for R3. Scene handles stay in the simulator."""

import json
import os
from pathlib import Path

import numpy as np
from ego_async import servo_reader
from scipy.spatial.transform import Rotation

HEAD = (
  "{ENV_REGEX_NS}/Robot/Geometry/base/"
  + "/".join(f"link_torso_{i}" for i in range(6))
  + "/link_head_1/link_head_2"
)
LEFT = np.array([0.0276939720886537, 0.015823691002036552, 0.05795993357446777])
QUAT = (-0.49008310631483837, 0.5103343444683206, -0.4984392868061547, 0.5009348092607065)
BASELINE = 0.063


def configure(cfg):
  import isaaclab.sim as sim
  from isaaclab.sensors import CameraCfg
  from isaaclab_physx.renderers import IsaacRtxRendererCfg

  scale = float(os.getenv("TPG_EGO_SCALE", "1"))
  for i, name in enumerate(("left", "right")):
    pos = LEFT + i * BASELINE * Rotation.from_quat(QUAT).as_matrix()[:, 0]
    sensor = CameraCfg(
      prim_path=f"{HEAD}/{name}_cam",
      update_period=0.0,
      update_latest_camera_pose=True,
      width=int(1280 * scale),
      height=int(720 * scale),
      data_types=["rgb"],
      renderer_cfg=IsaacRtxRendererCfg(),
      spawn=sim.PinholeCameraCfg(
        focal_length=11.5, horizontal_aperture=20.0, clipping_range=(0.035, 60.0)
      ),
      offset=CameraCfg.OffsetCfg(pos=tuple(pos.tolist()), rot=QUAT, convention="ros"),
    )
    setattr(cfg.scene, f"ego_{name}", sensor)


def neck_rotation(yaw, pitch):
  return Rotation.from_euler("ZY", [yaw, pitch]).as_matrix()


class Gaze:
  """Slew the neck towards the specified point using only joint proprioception."""

  def __init__(self, io, kin):
    self.io = io
    self.kin = kin
    self.idx = [io.robot.joint_names.index(key) for key in ("head_0", "head_1")]
    self.point = None
    self.data = None
    if os.getenv("TPG_EGO_SPRINT") == "1":
      import mujoco

      self.data = mujoco.MjData(kin.model)

  def angles(self):
    return self.io.robot.data.joint_pos.torch[0].cpu().numpy()[self.idx]

  def feedback(self):
    return self.angles(), self.io._target[self.idx].copy(), 0.0

  def command(self, qa, qh):
    if self.point is not None:
      # Recover zero-neck frame from FK with the parked neck. The two hinges
      # intersect at link_head_2. Aim the stereo centre at the target.
      cam = head_poses(self.kin, qa, data=self.data)[0]
      rot = cam[:3, :3] @ Rotation.from_quat(QUAT).as_matrix().T
      origin = cam[:3, 3] - rot @ LEFT
      x, y, z = neck_rotation(-0.04, 0.82) @ rot.T @ (self.point - origin)
      aim = np.array([np.arctan2(y, x), np.arctan2(-z, np.hypot(x, y)) + 0.08])
      now = self.io._target[self.idx]
      self.io._target[self.idx] = now + np.clip(
        0.08 * (np.clip(aim, -1.5, 1.5) - now), -0.012, 0.012
      )
    self.io.command(qa, qh)


def head_poses(kin, arm, neck=(-0.04, 0.82), *, data=None):
  """Projection from proprioception, using the calibrated fixed scan neck configuration."""
  import mujoco

  d = mujoco.MjData(kin.model) if data is None else data
  d.qpos[kin.arm_adr] = arm
  if data is None:
    mujoco.mj_forward(kin.model, d)
  else:
    mujoco.mj_kinematics(kin.model, d)
  head = d.body("link_head_2")
  H = np.eye(4)
  H[:3, :3], H[:3, 3] = head.xmat.reshape(3, 3), head.xpos
  H[:3, :3] = H[:3, :3] @ neck_rotation(-0.04, 0.82).T @ neck_rotation(*neck)
  mount = np.eye(4)
  mount[:3, :3], mount[:3, 3] = Rotation.from_quat(QUAT).as_matrix(), LEFT
  left = np.linalg.inv(kin.model_from_world) @ H @ mount
  right = left.copy()
  right[:3, 3] += BASELINE * left[:3, 0]
  return left, right


def prime_sensors(u):
  """Compile the camera path before a timed run. Discard both frames."""
  import time

  if os.getenv("TPG_EGO_PRIME") != "1":
    return 0.0
  start = time.monotonic()
  for _ in range(3):
    u.sim.render()
  for side in ("left", "right"):
    sensor = u.scene.sensors[f"ego_{side}"]
    sensor.update(dt=0.0, force_recompute=True)
    image = sensor.data.output["rgb"]
    getattr(image, "torch", image)[0].detach().cpu()
  return time.monotonic() - start


def observe(u, path, extrinsics):
  from PIL import Image

  def arr(x):
    return getattr(x, "torch", x)[0].detach().cpu().numpy().copy()

  path.mkdir(exist_ok=True, parents=True)
  for _ in range(int(os.getenv("TPG_EGO_RENDER_PASSES", "6"))):
    u.sim.render()
  eyes = []
  for name, T in zip(("left", "right"), extrinsics, strict=True):
    sensor = u.scene.sensors[f"ego_{name}"]
    sensor.update(dt=0.0, force_recompute=True)
    d = sensor.data
    rgb = arr(d.output["rgb"])[..., :3]
    K = arr(d.intrinsic_matrices)
    if os.getenv("TPG_EGO_SPRINT") == "1":
      import cv2

      if not cv2.imwrite(
        str(path / f"{name}.png"), rgb[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 0]
      ):
        raise OSError("Cannot write camera image")
    else:
      Image.fromarray(rgb).save(path / f"{name}.png")
    print("[ego]", name, path.name, K[0, 0], round(float(rgb.mean()), 2), flush=True)
    eyes.append((rgb, K, T))
  np.savez(path / "calib.npz", K=eyes[0][1], poses=[e[2] for e in eyes])
  return eyes


def score_state(u, path, names):
  from dexbench_pick import pose_matrix

  data = {
    k: pose_matrix(u.scene[k].data.root_pose_w.torch[0].cpu().numpy()).tolist() for k in names
  }
  path.write_text(json.dumps(data, indent=1))


def scan_joints(q):
  q = q.copy()
  q[:4] = 1.23, -0.2, 0.0, -2.23
  q[7], q[-1] = 0.08, -1.34
  return q


def train_offsets(filename, selection):
  """Read the T2 reset offsets in the simulator. The custom base stays fixed."""
  rows = [json.loads(line) for line in filename.read_text().splitlines()]
  offsets = []
  for key in selection.split(","):
    index = int(key)
    if not 0 <= index < len(rows):
      raise ValueError("Unknown Train row")
    dx, dy, yaw = rows[index]["variations"]["target_carton.pose"]
    if yaw != 0:
      raise ValueError("Expected zero yaw on R3 T2 Train")
    offsets.append((index, dx, dy))
  return offsets


def random_resets(filename, seed):
  """Four T2 Train resets and four paired translations with and without yaw."""
  rng = np.random.default_rng(seed)
  n = len(filename.read_text().splitlines())
  selection = ",".join(map(str, rng.choice(n, 4, replace=False)))
  train = train_offsets(filename, selection)
  resets = []
  for pair, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
    x, y, yaw = rng.uniform([40, 25, -45], [160, 75, 45])
    row, tx, ty = train[pair]
    dx, dy = sx * x / 1000, sy * y / 1000
    for group, index, a, b, angle in (
      ("train", row, tx, ty, 0.0),
      ("wide", None, dx, dy, 0.0),
      ("turned", None, dx, dy, yaw),
    ):
      resets.append(dict(group=group, pair=pair, row=index, dx_m=a, dy_m=b, yaw_deg=angle))
  rng.shuffle(resets)
  return resets


def run(u, io, out, ready, base, fixtures, lib, theta, attempts, reach, kin, *, bridge=None):
  import time

  import ego_control
  from dexbench_pick import pose7, pose_matrix
  from multi_place import CARTONS
  from retail_rb import success, term_values

  from tpg.sim import scene

  root = Path(out)
  single = os.getenv("TPG_EGO_TASK", "slot") == "slot"
  names = CARTONS + (["fc_r3_neighbor_r3e2_0_0", "fc_r3_neighbor_r3e2_0_1"] if single else [])
  terms = (
    {name: u.termination_manager.get_term_cfg(name) for name in u.termination_manager.active_terms}
    if single
    else {}
  )
  print("[ego] robot", io.n, io.robot.joint_names, "terms", terms.keys(), flush=True)
  assert io.n == 55 and all(
    f"{side}_palm_link" in io.robot.body_names for side in ("left", "right")
  )
  if os.getenv("TPG_EGO_GRIP_SWEEP") in ("1", "2", "3"):
    from ego_sweep import tune

    return tune(
      u,
      io,
      root,
      kin,
      lib,
      theta,
      reach,
      base,
      observe(u, root / "scan00", head_poses(kin, io.read()[0])),
      fixtures,
    )
  batch = int(os.getenv("TPG_EGO_BATCH", "1"))
  rows = os.getenv("TPG_EGO_TRAIN_ROWS")
  randomize = os.getenv("TPG_EGO_RANDOM_RESETS") == "1"
  if rows or randomize:
    if not single or os.getenv("TPG_EGO_VARY") == "1" or (rows and randomize):
      raise ValueError("Use exactly one reset mode with the fixed slot task")
    folder = Path("/workspaces/dexbench_arena/outputs/db_conditions/db_r3_train")
    file = folder / "dexbench_retail_e1_fc_r3t2.jsonl"
    if randomize:
      resets = random_resets(file, int(os.environ["TPG_PILE_SEED"]))
      subset = os.getenv("TPG_EGO_RANDOM_ROWS")
      if subset:
        indices = [int(s) for s in subset.split(",")]
        if len(indices) != len(set(indices)) or any(i < 0 or i >= len(resets) for i in indices):
          raise ValueError("Expected unique random reset indices")
        resets = [resets[i] for i in indices]
      (root / "resets.json").write_text(json.dumps(resets, indent=2))
      batch = len(resets)
    else:
      offsets = train_offsets(file, rows)
      batch = len(offsets)
  rng = np.random.default_rng(int(os.environ["TPG_PILE_SEED"]))
  for trial in range(batch):
    if trial or rows or randomize:
      if not single:
        raise ValueError("Use a fresh pile launch per seed")
      u.reset()
      T = pose_matrix(u.scene["target_carton"].data.root_pose_w.torch[0].cpu().numpy())
      if randomize:
        reset = resets[trial]
        T[:2, 3] += [reset["dx_m"], reset["dy_m"]]
        T[:3, :3] = Rotation.from_euler("z", reset["yaw_deg"], degrees=True).as_matrix() @ T[:3, :3]
      elif rows:
        T[:2, 3] += offsets[trial][1:]
      elif os.getenv("TPG_EGO_VARY") == "1":
        T[:2, 3] += rng.uniform(-0.02, 0.02, 2)
        T[:3, :3] = (
          Rotation.from_euler("z", rng.uniform(-5, 5), degrees=True).as_matrix() @ T[:3, :3]
        )
      io.set_state(ready, scene.nominal_hand_pose(), pose7(T), settle_ticks=300)
    path = root / f"trial{trial:02d}"
    path.mkdir(exist_ok=True)
    n, first, trace = [0], {}, []
    profile = dict(actuation_and_step=0.0, judge=0.0, trace=0.0, cameras=0.0)

    wall_first = {}
    accelerated = None
    judge_modes = os.getenv("TPG_EGO_SLOT_JUDGE", "original").split(",")
    judge_mode = judge_modes[trial % len(judge_modes)]
    if judge_mode != "original":
      from ego_slot_judge import SlotJudge

      if not single or judge_mode not in ("cache", "check", "fused", "parity"):
        raise ValueError("Invalid slot judge mode")
      accelerated = SlotJudge(u, terms, judge_mode)
    timebase = {}

    def judge(
      n=n,
      first=first,
      trace=trace,
      profile=profile,
      accelerated=accelerated,
      wall_first=wall_first,
      timebase=timebase,
    ):
      t0 = time.monotonic()
      n[0] += 1
      if single:
        u.common_step_counter += 1
        u.episode_length_buf += 1
        values = accelerated.evaluate() if accelerated else term_values(terms, u, batch=True)
        for k, v in values.items():
          if v and k not in first:
            first[k] = n[0]
            wall_first[k] = time.monotonic() - timebase["start"]
            print("[judge]", k, n[0], flush=True)
      t1 = time.monotonic()
      profile["judge"] += t1 - t0
      if n[0] % 5 == 0:
        trace.append(
          (
            n[0],
            io.robot.data.joint_pos.torch[0].cpu().numpy().copy(),
            np.stack([u.scene[k].data.root_pose_w.torch[0].cpu().numpy() for k in names]),
          )
        )
      profile["trace"] += time.monotonic() - t1

    io.on_tick = judge
    gaze = Gaze(io, kin)
    if bridge is not None and os.getenv("TPG_QP_CONTACT_AUDIT") == "1":
      from ego_contact_log import ContactLog

      bridge.contact_log = ContactLog(bridge.native.model)

    def camera(name, path=path, gaze=gaze, profile=profile):
      t0 = time.monotonic()
      eyes = observe(u, path / name, head_poses(kin, io.read()[0], gaze.angles()))
      profile["cameras"] += time.monotonic() - t0
      return eyes

    def command(qa, qh, gaze=gaze, profile=profile):
      t0 = time.monotonic()
      gaze.command(qa, qh)
      profile["actuation_and_step"] += time.monotonic() - t0

    def look_at(point, gaze=gaze):
      gaze.point = np.asarray(point)

    score_state(u, path / "initial.json", names)
    supervisor = None
    if os.getenv("TPG_EGO_AGENT") == "1":
      from ego_agent import OverlapSupervisor, Supervisor

      if not single or not np.isclose(io.dt, 0.01):
        raise ValueError("Agent mode requires the R3 slot task at 100 Hz")
      rest = scene.nominal_hand_pose()
      mode = os.getenv("TPG_EGO_OVERLAP", "0").split(",")
      overlap = mode[trial % len(mode)] == "1"
      supervisor = (OverlapSupervisor if overlap else Supervisor)(
        path, lambda n=n: n[0], lambda command=command, rest=rest: command(ready, rest)
      )
    priming = prime_sensors(u) if trial == 0 else 0.0
    start = timebase["start"] = time.monotonic()
    io.native_arm_ramp = io._arm_interpolator is not None
    try:
      if os.getenv("TPG_EGO_QP") == "guarded":
        from ego_qp import geometry

        qp_stats = {}
        geometry(reach, gaze.feedback, qp_stats, taper=False)
      result = ego_control.solve(
        servo_reader(io.read, lambda n=n: n[0]),
        command,
        camera,
        base,
        fixtures,
        lib,
        theta,
        reach,
        kin,
        ready,
        single,
        attempts,
        look_at,
        supervisor=supervisor,
      )
      if os.getenv("TPG_EGO_QP") == "guarded":
        result.update(qp_stats)
        reach.neck_geometry = None
    finally:
      io.native_arm_ramp = False
      io.on_tick = None
      score_state(u, path / "judge.json", names)
      if trace:
        t, q, p = zip(*trace, strict=False)
        np.savez_compressed(
          path / "trace.npz", tick=t, q=q, poses=p, cartons=names, joints=io.robot.joint_names
        )
    elapsed = time.monotonic() - start
    if bridge is not None and bridge.contact_log is not None:
      bridge.contact_log.save(path)
      bridge.contact_log = None
    profile["actuation_and_step"] -= profile["judge"] + profile["trace"]
    profile.update(result.get("compute_s", {}))
    profile["remaining"] = elapsed - sum(profile.values())
    report = dict(
      seconds=elapsed,
      first_wall_s=wall_first,
      camera_startup_s=priming,
      wall_s=profile,
      judge_stats=accelerated.stats if accelerated else None,
      ticks=n[0],
      first=first,
      slot_success=success(first) if single else None,
      train_object_row=resets[trial]["row"] if randomize else offsets[trial][0] if rows else None,
      control=result,
      single=single,
    )
    if supervisor:
      (path / "timeline.json").write_text(json.dumps(supervisor.record(), indent=2))
    (path / "result.json").write_text(json.dumps(report, indent=1, default=lambda x: x.tolist()))
    print("[ego] done", trial, n[0], result["exit"], first, flush=True)
