"""Post-run only. Render the recorded 20 Hz physical trajectory through the left head camera."""

import os
import sys
from pathlib import Path

from rb_replay_render import (
  _check_args,
  _check_base,
  _install_upstream_script_patches,
  rr,
  with_kit_args_first,
)


def render(env, folder, stride=1, *, expected_base=None, observer=False, both=False):
  import numpy as np
  import torch
  from dexbench_arena.video.video_io import VideoWriter

  if expected_base is None:
    _check_base(env)
  else:
    from dexbench_pick import pose_matrix

    measured = env.unwrapped.scene["robot"].data.root_pose_w.torch[0].cpu().numpy()
    np.testing.assert_allclose(pose_matrix(measured), expected_base, atol=1e-3)
  data = np.load(folder / "trace.npz")
  u = env.unwrapped
  robot = u.scene["robot"]
  names = list(data["joints"])
  if len(names) != 55 or set(names) != set(robot.joint_names):
    raise ValueError("Expected a dual Wuji 1 trace")
  ticks = data["tick"]
  if stride not in (1, 2, 4) or len(ticks) < 2 or not np.all(np.diff(ticks) == 5):
    raise ValueError("Expected regular 20 Hz frames")
  joints = data["q"][:, [names.index(n) for n in robot.joint_names]]
  objects = [u.scene[str(name)] for name in data["cartons"]]
  views = {}
  if observer or both:
    views["observer.mp4"] = u.scene.sensors["tpg_cam_review"]
  if not observer or both:
    views["head_replay.mp4"] = u.scene.sensors["ego_left"]
  zeros = torch.zeros((1, 6), device=u.device)
  writers = {}
  poses_by_frame = data["poses"]
  frames = list(range(0, len(ticks), stride))
  if stride > 1:
    frames = [min(i + stride - 1, len(ticks) - 1) for i in frames]
  for k, sample in enumerate(frames):
    q, poses = joints[sample], poses_by_frame[sample]
    position = torch.as_tensor(q[None], dtype=torch.float32, device=u.device)
    robot.write_joint_position_to_sim_index(position=position)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(position))
    for obj, p in zip(objects, poses, strict=True):
      obj.write_root_pose_to_sim_index(
        root_pose=torch.as_tensor(p[None], dtype=torch.float32, device=u.device)
      )
      obj.write_root_velocity_to_sim_index(root_velocity=zeros)
    u.scene.write_data_to_sim()
    u.sim.forward()
    for _ in range(8 if k == 0 else 2):
      u.sim.render()
    u.scene.update(dt=0.0)
    for dest, cam in views.items():
      cam.update(dt=0.0, force_recompute=True)
      image = cam.data.output["rgb"]
      frame = getattr(image, "torch", image)[0, ..., :3].cpu().numpy().copy()
      if dest not in writers:
        writers[dest] = VideoWriter(
          str(folder / dest), frame.shape, 20 // stride, codec="libx264", quality=18
        )
      writers[dest].write(frame)
    if k % 80 == 0:
      print("[render]", k, len(frames), flush=True)
  for writer in writers.values():
    writer.finish(writer.frames)
  print("[render] done", len(frames), flush=True)


def main():
  from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
  from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

  parser = get_isaaclab_arena_cli_parser()
  args, _ = parser.parse_known_args()
  args.enable_cameras = True
  with SimulationAppContext(args):
    import gymnasium as gym
    from ego_sim import configure
    from isaaclab_arena_environments.cli import (
      get_arena_builder_from_cli,
      get_isaaclab_arena_environments_cli_parser,
    )

    parser = get_isaaclab_arena_environments_cli_parser(parser)
    args, hydra = parser.parse_known_args()
    name, cfg, kwargs = get_arena_builder_from_cli(args, hydra_overrides=hydra).build_registered()
    configure(cfg)
    env = gym.make(name, cfg=cfg, **kwargs)
    try:
      env.reset()
      render(env, Path(os.environ["TPG_RENDER_TRIAL"]))
    finally:
      env.close()


if __name__ == "__main__":
  rr._patch_registration()
  _install_upstream_script_patches(
    "tpg_rb_replay_render.py", patch_environment_cli=True, evaluation=True
  )
  sys.argv[1:] = with_kit_args_first(_check_args(sys.argv[1:]))
  main()
