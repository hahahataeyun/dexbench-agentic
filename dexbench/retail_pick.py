"""Launch R1 or R2 with the dual Wuji 1 robot and stereo observation."""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack, nullcontext

if os.getenv("TPG_RB_MESH_ONLY") == "1" and os.getenv("TPG_EMBREEX_PATH"):
  sys.path.insert(0, os.environ["TPG_EMBREEX_PATH"])

sys.path.insert(0, "/workspaces/dexbench_arena/scripts/imitation_learning")
sys.path.insert(0, "/workspaces/tpg_repo/src")
sys.path.insert(0, "/workspaces/tpg_repo/scripts")

from _dexbench_arena_script import (  # noqa: E402
  _install_upstream_script_patches,
  with_kit_args_first,
)
from replay_render import _add_cameras, _cams, _patch_registration  # noqa: E402

TASK = os.environ.get("TPG_TASK", "r2")
AGENT_DIR = os.environ.get("TPG_AGENT_DIR")


def _carry_box_gap(points, radii, box):
  """Minimum sphere clearance over the same strict 50 mm neighbourhood as the scalar carry filter."""
  import numpy as np

  centre, half = np.asarray(box.centre), np.asarray(box.half)
  offsets = points - centre
  cutoff = np.linalg.norm(half) + .05
  norms = np.linalg.norm(offsets, axis=1)
  if norms.min() > cutoff:
    return np.inf
  near = norms < cutoff
  # A row norm and a vector dot product can differ in the last bit at the strict cutoff.
  for i in np.flatnonzero(np.abs(norms - cutoff) <= 8 * np.spacing(cutoff)):
    near[i] = np.linalg.norm(offsets[i]) < cutoff
  if not near.any():
    return np.inf
  local = points[near] - np.asarray(centre, float)
  if box.rot is not None:
    # Batch 1x3 products to preserve the arithmetic of _oriented_box_distance on a single point.
    local = (local[:, None, :] @ np.asarray(box.rot, float).reshape(3, 3))[:, 0, :]
  q = np.abs(local) - np.asarray(half, float)
  distances = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(q.max(axis=1), 0.)
  return (distances - radii[near]).min()


def _carry_clear_boxes(ctrl, logs, *, initial_gaps=None):
  import numpy as np

  reach = ctrl.r
  sets = [reach._world_points(e) for e in (*reach.hand_points, *reach.arm_points)]
  points = np.vstack([p for _, p, _ in sets])
  radii = np.concatenate([np.full(len(p), r) for _, p, r in sets])
  if not ctrl.boxes:
    return []
  # The distance to the point cloud AABB bounds every centre-to-point distance from below.
  # Only skip the strict neighbourhood test for clear misses. Leave a generous FP32
  # rounding band for the original scalar cutoff and row-norm arithmetic.
  centres = np.asarray([box.centre for box in ctrl.boxes], float)
  halves = np.asarray([box.half for box in ctrl.boxes], float)
  low, high = points.min(axis=0), points.max(axis=0)
  nearest = np.clip(centres, low, high)
  lower_bound = np.linalg.norm(centres - nearest, axis=1)
  cutoff = np.linalg.norm(halves, axis=1) + .05
  far = lower_bound > cutoff + 1e-5 * np.maximum(1., cutoff)
  keep = []
  for box, skip in zip(ctrl.boxes, far, strict=True):
    if skip:
      keep.append(box)
      continue
    gap = _carry_box_gap(points, radii, box)
    if gap < box.margin * .5:
      logs.append(f"[carry] robot already at {1e3 * gap:.0f} mm of {box.name}: left out")
    else:
      keep.append(box)
      if initial_gaps is not None and gap < box.margin:
        initial_gaps[id(box)] = float(gap)
  return keep


def _reach_stuck_time(plan, rb):
  """Shared by R2 prebuild and every measured-pose replan. Only RB13 accepts this plan option."""
  value = plan.get("reach_stuck_time", 2.5) if rb else 2.5
  if type(value) not in (int, float) or not .25 <= value <= 5:
    raise ValueError("plan.reach_stuck_time must be a finite JSON number in [0.25, 5] seconds")
  return float(value)


def _retail_arm_ramp(text):
  """RB13 native arm interpolation ends before release, including after a failed goal."""
  return text == "Carry: grip check" or (text.startswith("Goal ") and " (carry QP)" in text)


def _configure_collision(physics, rb):
  raw = os.getenv("TPG_COLLISION_DECIMATION") if rb else None
  if raw is None:
    return None
  value = int(raw) if raw.isascii() and raw.isdecimal() else 0
  if not 1 <= value <= physics.num_substeps or physics.num_substeps % value:
    raise ValueError(f"TPG_COLLISION_DECIMATION must be a positive divisor of {physics.num_substeps}, got {raw!r}")
  physics.collision_decimation = value
  return value


def _collision_settings(manager, requested):
  actual = getattr(manager, "_collision_decimation", None)
  if actual is not None:
    actual = int(actual)
  print(f"[tpg] collision_decimation requested={requested} actual={actual}", flush=True)
  if requested is not None and actual is not None and requested != actual:
    raise RuntimeError(f"Newton collision_decimation mismatch: requested {requested}, actual {actual}")
  return dict(collision_decimation=actual, collision_decimation_requested=requested)


class _ApproachCapture:
  """Run the CUDA profiler once, between complete control ticks including judge and trace."""

  def __init__(self, cuda):
    self.cuda = cuda
    self.ticks = 0
    self.approach = self.active = self.done = False

  def stage(self, label):
    if self.done:
      return
    if label.startswith("Approach:"):
      self.approach = True
    elif self.approach:
      self.close()

  def tick(self):
    if not self.approach or self.done:
      return
    self.ticks += 1
    if self.ticks == 39:
      self.cuda.synchronize()
      self.cuda.cudart().cudaProfilerStart()
      self.active = True
      print("[capture] approach start tick=40", flush=True)
    elif self.ticks == 100:
      self.close()

  def close(self):
    self.done = True
    if self.active:
      self.active = False
      try:
        self.cuda.synchronize()
      finally:
        self.cuda.cudart().cudaProfilerStop()
      print(f"[capture] approach stop tick={self.ticks} captured={self.ticks - 39}", flush=True)


def _rb_carry_guard(rec, *, strict, terminal=None):
  """Evaluate the final grasp once, after Pipeline.run has exhausted or completed its own recovery."""
  held = rec.get("held")
  if terminal is not None:
    reason = "benchmark_ended"
  elif not rec["confirmed_lift"]:
    reason = "unconfirmed_lift"
  elif strict and held is None:
    reason = "missing_hold_measurement"
  elif strict and not held:
    reason = "not_held"
  else:
    reason = "passed"
  return dict(strict=strict, confirmed_lift=rec["confirmed_lift"], held=held, terminal=terminal,
              allowed=reason == "passed", reason=reason)


def _arg(name: str) -> str | None:
  for k, a in enumerate(sys.argv):
    if a == name and k + 1 < len(sys.argv):
      return sys.argv[k + 1]
    if a.startswith(name + "="):
      return a.split("=", 1)[1]
  return None


def _static_boxes(task, root="/workspaces/tpg_out", *, current=None):
  import numpy as np

  override = os.environ.get("TPG_R2_SCENE_BOXES") if task == "r2" else None
  if current is None:
    with open(override or f"{root}/{task}/scene_boxes.json") as f:
      raw = json.load(f)
  else:
    if override:
      raise ValueError("Use either current stock or a custom R2 obstacle file")
    raw = current
  if override:
    print(f"[tpg] R2 static boxes: {len(raw)} from {override}", flush=True)
  boxes = []
  for b in raw:
    box = dict(name=b["name"], centre=np.array(b["centre"]), half=np.array(b["half"]),
               margin=0.008, object_margin=0.006)
    if (override or current is not None) and b.get("rot") is not None:
      box["rot"] = np.array(b["rot"], float).reshape(3, 3)
    boxes.append(box)
  return boxes


def main() -> None:
  from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
  from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

  parser = get_isaaclab_arena_cli_parser()
  args, _ = parser.parse_known_args()
  rb = os.getenv("TPG_ROBOT") == "rb13"
  fixture_plan = os.getenv("TPG_RB_FIXTURE_PLAN") == "1"
  clutter = os.getenv("TPG_RB_CLUTTER") == "1"
  pad_corridor = os.getenv("TPG_RB_PINCH_CLEARANCE") == "1"
  edge_access = os.getenv("TPG_RB_EDGE_ACCESS") == "1"
  if edge_access and not (rb and TASK == "r2" and clutter and os.getenv("TPG_RB_CURRENT_STOCK") == "1"):
    raise ValueError("Edge access requires current R2 stock and RB13 clutter handling")
  mesh_bounds = os.getenv("TPG_RB_TIGHT_BOUNDS") == "1"
  if (pad_corridor or mesh_bounds) and not (rb and os.getenv("TPG_RB_GEOMETRY_PLAN") == "1"):
    raise ValueError("Pad corridors and mesh bounds require RB13 and TPG_RB_GEOMETRY_PLAN=1")
  if clutter and not (rb and os.getenv("TPG_RB_GEOMETRY_PLAN") == "1"):
    raise ValueError("TPG_RB_CLUTTER requires RB13 and TPG_RB_GEOMETRY_PLAN=1")
  if fixture_plan and not (rb and os.getenv("TPG_RB_GEOMETRY_PLAN") == "1"):
    raise ValueError("TPG_RB_FIXTURE_PLAN requires RB13 and TPG_RB_GEOMETRY_PLAN=1")
  if os.getenv("TPG_RB_CARRY_SUBSTEPS") is not None and not (rb and os.getenv("TPG_RB_NATIVE") == "1"):
    raise ValueError("TPG_RB_CARRY_SUBSTEPS requires RB13 native")
  far_collision = os.getenv("TPG_RB_FAR_COLLISION") is not None
  if far_collision and not (rb and os.getenv("TPG_RB_NATIVE") == "1"):
    raise ValueError("TPG_RB_FAR_COLLISION requires the RB13 native bridge")
  strict_carry = rb and os.getenv("TPG_RB_STRICT_CARRY") == "1"
  ego_mode = os.getenv("TPG_RETAIL_EGO")
  args.enable_cameras = bool(ego_mode) or not (rb and os.getenv("TPG_NO_RENDER") == "1")
  with SimulationAppContext(args), ExitStack() as cleanup:
    import gymnasium as gym
    import numpy as np
    from dexbench_pick import PEDESTAL, pose_matrix
    from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
    from isaaclab_arena_environments.cli import (
      get_arena_builder_from_cli,
      get_isaaclab_arena_environments_cli_parser,
    )

    from tpg.deploy.supervisor import warm_isaac_workers

    parser = get_isaaclab_arena_environments_cli_parser(parser)
    args, hydra = parser.parse_known_args()
    out = os.environ.get("TPG_OUT", f"/workspaces/tpg_out/{TASK}_run")
    os.makedirs(out, exist_ok=True)
    if AGENT_DIR:
      os.makedirs(AGENT_DIR, exist_ok=True)
    cams = _cams()
    name, cfg, kwargs = get_arena_builder_from_cli(args, hydra_overrides=hydra).build_registered()
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = 0.005, 2, 6
    if rb:
      print(f"[tpg] benchmark timeout {cfg.episode_length_s} s", flush=True)
    else:
      cfg.episode_length_s = 1.0e5
    cfg.sim.physics.num_substeps = int(os.environ.get("TPG_SUBSTEPS", "6"))
    collision_requested = _configure_collision(cfg.sim.physics, rb)
    cfg.sim.physics.solver_cfg.use_mujoco_contacts = os.environ.get("TPG_MUJOCO_CONTACTS", "0") == "1"
    # The benchmark's terminations, judged here (env.step would reset the scene on the first one that fires).
    terms = {}
    for k in list(vars(cfg.terminations)):
      v = getattr(cfg.terminations, k)
      if isinstance(v, TerminationTermCfg) and (rb or k != "time_out"):
        terms[k] = v
        # R1/R2 paired trials and R2 warm-up use real Arena resets.
        # Its recorder expects a registered success term. There is no env.step
        # here, so only the explicit Judge evaluates it during the timed trial.
        keep_for_reset = (ego_mode == "solve" and (TASK == "r2" or (TASK == "r1" and os.getenv("TPG_REACH_STUDY")))
                          and os.getenv("TPG_EGO_SPRINT") == "1"
                          and os.getenv("TPG_EGO_PRIME_PHYSICS") == "1" and k == "success")
        if not keep_for_reset:
          setattr(cfg.terminations, k, None)
    no_render = os.environ.get("TPG_NO_RENDER") == "1"
    if ego_mode == "replay":
      # Offline only. There is no control loop or agent in a replay job.
      view = ((3.48, 1.52, 1.48), (2.86, 2.16, .94)) if TASK == "r2" else (
          (2.04, .055, 1.50), (2.98, .59, 1.01))
      _add_cameras(cfg, {"review": view}, (1280, 720))
      cfg.scene.tpg_cam_review.spawn.focal_length = 10.0
      if os.getenv("TPG_REPLAY_PAIRED"):
        import ego_sim
        ego_sim.configure(cfg)
    elif ego_mode:
      import ego_sim
      if not (rb and no_render and os.getenv("TPG_RB_DUAL") == "1"):
        raise ValueError("Head stereo requires the dual hand robot and no external cameras")
      ego_sim.configure(cfg)
    elif not no_render:
      _add_cameras(cfg, cams, (1280, 720))
    warm_isaac_workers()
    construction = nullcontext()
    if os.getenv("TPG_NATIVE_SUPPORT_MIN") is not None:
      if not rb or os.getenv("TPG_RB_NATIVE") != "1":
        raise ValueError("TPG_NATIVE_SUPPORT_MIN requires native RB retail")
      from newton._src.sim import builder
      from rb_native import support_threshold
      construction = support_threshold(builder, os.environ["TPG_NATIVE_SUPPORT_MIN"])
    with construction:
      env = gym.make(name, cfg=cfg, **kwargs)
      env.reset()
    u = env.unwrapped
    collision = _collision_settings(u.sim.physics_manager, collision_requested) if rb else {}
    for c in terms.values():
      for v in c.params.values():
        if isinstance(v, SceneEntityCfg):
          v.resolve(u.scene)
    print(f"[tpg] judged terms: {list(terms)}", flush=True)

    table = json.load(open("/workspaces/tpg_robot/actuators.json"))
    robot = u.scene["robot"]
    T_root = pose_matrix(robot.data.root_pose_w.torch[0].cpu().numpy())
    T_wb = T_root.copy()
    if rb:

      from tpg.reach import posture_pref

      posture = posture_pref.parse(os.getenv("TPG_POSTURE_JSON"))

      print(f"[tpg] RB13 measured base {T_wb.round(5).tolist()}", flush=True)
    else:
      T_wb[:3, 3] = T_root[:3, 3] + T_root[:3, :3] @ np.array([0.0, 0.0, PEDESTAL])
    T_bw = np.linalg.inv(T_wb)
    R_bw = T_bw[:3, :3]

    if ego_mode == "replay":
      from pathlib import Path
      from shutil import copyfile

      from render_ego_trace import render
      try:
        paired = os.getenv("TPG_REPLAY_PAIRED")
        paths = paired.split(",") if paired else [os.environ["TPG_REPLAY_TRACE"]]
        for i, src in enumerate(paths):
          dest = Path(out)
          if paired:
            dest = dest / f"take{i:02d}"
            dest.mkdir()
          copyfile(src, dest / "trace.npz")
          render(env, dest, stride=2, expected_base=T_wb, observer=True, both=bool(paired))
      finally:
        env.close()
      return
    if ego_mode:
      import retail_ego_sim
      try:
        retail_ego_sim.run(env, TASK, out, T_wb, table, terms, ego_mode, _static_boxes, _carry_clear_boxes)
      finally:
        env.close()
      return
    raise ValueError("Use the ego launchers in docs/isaac.md")


if __name__ == "__main__":
  _patch_registration()
  _install_upstream_script_patches("tpg_retail_pick.py", patch_environment_cli=True, evaluation=True)
  sys.argv[1:] = with_kit_args_first(sys.argv[1:])
  main()
