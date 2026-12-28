"""Isaac R3 slot experiment with the dual Wuji 1 robot and head stereo."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

if os.getenv("TPG_RB_MESH_ONLY") == "1" and os.getenv("TPG_EMBREEX_PATH"):
  sys.path.insert(0, os.environ["TPG_EMBREEX_PATH"])

sys.path.insert(0, "/workspaces/dexbench_arena/scripts/imitation_learning")
sys.path.insert(0, "/workspaces/tpg_repo/src")
sys.path.insert(0, "/workspaces/tpg_repo/scripts")
sys.path.insert(0, "/workspaces/tpg_repo")

from _dexbench_arena_script import _install_upstream_script_patches, with_kit_args_first  # noqa: E402
from isaac_pick import IsaacBackend  # noqa: E402
from multi_place import CARTONS  # noqa: E402
from replay_render import _patch_registration  # noqa: E402

INPUTS = "/workspaces/tpg_out/dex_carton/inputs"
POLICY_SHA = "c55b02a607c8eaddcdd338f81b1c5e1dc4a1197e3a50d53821197eb8b5f3140e"
LIBRARY_SHA = "46445952067a396459facf5d642c60712cae69c3d25705d2cec11384d98861fb"


def sha256(path: str) -> str:
  return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> None:
  from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
  from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

  parser = get_isaaclab_arena_cli_parser()
  args, _ = parser.parse_known_args()
  if os.getenv("TPG_R3_EGO") != "1" or os.getenv("TPG_RB_DUAL") != "1" or os.getenv("TPG_EGO_TASK", "slot") != "slot":
    raise ValueError("Use the R3 slot launcher in docs/isaac.md")
  args.enable_cameras = True
  with SimulationAppContext(args):
    import gymnasium as gym
    import numpy as np
    from dexbench_pick import (
      pose7,
      pose_matrix,
      probe_scene_boxes_world,
      tote_boxes_world,
    )
    from isaaclab_arena_environments.cli import (
      get_arena_builder_from_cli,
      get_isaaclab_arena_environments_cli_parser,
    )

    from tpg.deploy import arm_kin, dex_carton_policy
    from tpg.heatmap.runtime import MeshTarget, for_asset
    from tpg.objects import ycb
    from tpg.reach.controller import ReachController
    from tpg.robot import rby1_wuji
    from tpg.sim import scene

    parser = get_isaaclab_arena_environments_cli_parser(parser)
    args, hydra = parser.parse_known_args()
    out = os.environ["TPG_OUT"]
    os.makedirs(out, exist_ok=True)
    seed = int(os.environ["TPG_PILE_SEED"])
    max_attempts = int(os.environ.get("TPG_MAX_ATTEMPTS", "12"))

    def log(*parts):
      print("[tpg]", *parts, flush=True)

    # -- frozen inputs ---------------------------------------------------------------------------------------------
    files = {"policy.npz": POLICY_SHA, "dex_carton.npz": LIBRARY_SHA}
    for name, digest in files.items():
      got = sha256(f"{INPUTS}/{name}")
      if got != digest:
        raise SystemExit(f"{name}: sha256 {got} != {digest}")
    theta = dex_carton_policy.load(f"{INPUTS}/policy.npz", library_sha256=LIBRARY_SHA)
    with np.load(f"{INPUTS}/dex_carton.npz") as d:
      lib = {k: d[k] for k in d.files}


    # -- scene -----------------------------------------------------------------------------------------------------
    name, cfg, kwargs = get_arena_builder_from_cli(args, hydra_overrides=hydra).build_registered()
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = 0.005, 2, 6
    cfg.sim.physics.num_substeps = int(os.environ.get("TPG_SUBSTEPS", "6"))
    cfg.sim.physics.solver_cfg.use_mujoco_contacts = os.environ.get("TPG_MUJOCO_CONTACTS", "0") == "1"
    solver = cfg.sim.physics.solver_cfg
    settings = {}
    for field, cast in (("iterations", int), ("ls_iterations", int), ("tolerance", float),
                        ("nconmax", int), ("njmax", int), ("collision_decimation", int)):
      collision = field == "collision_decimation"
      target = cfg.sim.physics if collision else solver
      key = ("TPG_" if collision else "TPG_SOLVER_") + field.upper()
      if not hasattr(target, field):
        if key in os.environ:
          raise ValueError(f"{key} unsupported by {type(target).__name__}")
        continue
      if key in os.environ:
        value = cast(os.environ[key])
        if not np.isfinite(value) or value < (1 if cast is int and not collision else 0):
          raise ValueError(f"Invalid {key}={value}")
        setattr(target, field, value)
      settings[field] = getattr(target, field)
    log("solver", settings)
    import ego_sim
    ego_sim.configure(cfg)
    env = gym.make(name, cfg=cfg, **kwargs)
    env.reset()
    u = env.unwrapped
    dev = u.device
    robot = u.scene["robot"]
    spec = rby1_wuji.spec()
    if spec.mode != "rb13":
      raise SystemExit("TPG_ROBOT=rb13 required")
    T_wb = pose_matrix(robot.data.root_pose_w.torch[0].cpu().numpy())
    if np.abs(T_wb - spec.base_world).max() > 1e-3:
      raise SystemExit("RB root is not at spec.base_world")
    T_bw = np.linalg.inv(T_wb)
    table = json.load(open("/workspaces/tpg_robot/actuators.json"))
    backend = IsaacBackend(env, T_bw, table)
    backend.fast = True
    backend.pipelined = False
    kin = arm_kin.load("rb13")
    arm_range = np.stack([kin.arm_lower, kin.arm_upper], axis=1)
    import r3_motion

    clear_ready = os.getenv("TPG_R3_CLEAR_READY", "0")
    q_ready, q_plan_seed = r3_motion.ready_poses(spec, clear_ready)
    asset = ycb.load("dexbench_r3t2")
    if os.getenv("TPG_RB_MESH_ONLY") == "1":
      asset = MeshTarget(asset.mesh(), name=asset.name)
      log("mesh-only contact candidates", len(for_asset(asset).base))
    reach = ReachController(asset, for_asset(asset))
    tote = [dict(name=f"tote_{k}", centre=c, half=h, margin=0.006, object_margin=0.006) for k, (c, h) in enumerate(tote_boxes_world())]
    static = [b for b in probe_scene_boxes_world("/workspaces/tpg/scene_obb.json") if b["name"] != "pedestal"]

    wall_flag = os.getenv("TPG_R3_WALL", "0")
    if wall_flag not in ("0", "1"):
      raise ValueError("TPG_R3_WALL must be 0 or 1")
    wall = None
    if wall_flag == "1":
      engine = getattr(u.sim.physics_manager, "_solver", None)
      wall = r3_motion.south_wall(getattr(engine, "mj_model", None), T_wb)
      static.append(wall)
      log("Newton south wall, 12 mm clearance", wall)

    def pose_of(nm):
      return pose_matrix(u.scene[nm].data.root_pose_w.torch[0].cpu().numpy())

    q_ready = ego_sim.scan_joints(q_ready)
    backend.carton = u.scene[CARTONS[0]]
    backend.set_state(q_ready, scene.nominal_hand_pose(), pose7(pose_of(CARTONS[0])), settle_ticks=10)
    for _ in range(300):
      backend.command(q_ready, scene.nominal_hand_pose())
    if clear_ready != "0":
      j = spec.arm_joints.index("torso_0")
      log("Ready torso_0 target / settled rad", q_ready[j], backend.read()[0][j], "mode", clear_ready)
    bridge = None
    if os.getenv("TPG_RB_NATIVE") == "1":
      from rb_native import install

      bridge = install(backend, out, log)
      backend.command(q_ready, scene.nominal_hand_pose())
    try:
      ego_sim.run(u, backend, out, q_ready, T_wb, static + tote, lib, theta, max_attempts, reach, kin, bridge=bridge)
    finally:
      if bridge is not None:
        (Path(out) / "native.json").write_text(json.dumps(bridge.config, indent=2, default=str))
        bridge.restore()
    if os.getenv("TPG_EGO_RENDER_BATCH") == "1":
      # This replay runs only after scoring all trials with the original physics.
      from render_ego_trace import render

      for folder in sorted(Path(out).glob("trial[0-9]*")):
        if not (folder / "trace.npz").is_file():
          continue
        print("[render] trial", folder.name, flush=True)
        render(env, folder, stride=int(os.getenv("TPG_EGO_RENDER_STRIDE", "2")))
    env.close()


if __name__ == "__main__":
  _patch_registration()
  _install_upstream_script_patches("tpg_dex_carton_front3.py", patch_environment_cli=True, evaluation=True)
  sys.argv[1:] = with_kit_args_first(sys.argv[1:])
  main()
