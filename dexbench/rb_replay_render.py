from __future__ import annotations

import os
import sys

sys.path.insert(0, "/workspaces/dexbench_arena/scripts/imitation_learning")
sys.path.insert(0, "/workspaces/tpg_repo/src")
sys.path.insert(0, "/workspaces/tpg_repo/scripts")

import replay_render as rr  # noqa: E402
from _dexbench_arena_script import _install_upstream_script_patches, with_kit_args_first  # noqa: E402

EMBODIMENT = "tpg_rby1m_wuji1"
RB_JOINTS = (*(f"torso_{i}" for i in range(6)), *(f"right_arm_{i}" for i in range(7)),
             *(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)))
# eye : look-at, world frame. rbside: behind the robot's right shoulder (tote, hand and shelf front in view);
# rbtote: over the tote from the far side, facing the robot; rbshelf: the slot from above the robot's left shoulder.
RB_CAMS = ("rbside:2.55,1.45,1.85:1.25,0.70,0.95;"
           "rbtote:1.45,2.05,1.95:1.38,1.05,1.00;"
           "rbshelf:1.70,0.10,1.90:1.05,0.85,1.00")


def _check_args(argv: list[str]) -> list[str]:
  if "--embodiment" in argv:
    k = argv.index("--embodiment")
    if argv[k + 1] != EMBODIMENT:
      raise SystemExit(f"rb_replay_render renders the RB only (--embodiment {EMBODIMENT}), not {argv[k + 1]}")
    return argv
  return [*argv, "--embodiment", EMBODIMENT]


def _check_traces() -> None:
  import numpy as np

  for path in (r for r in os.environ.get("TPG_REPLAY", "").split(",") if r):
    names = [str(n) for n in np.load(path, allow_pickle=True)["joint_names"]]
    if sorted(names) != sorted(RB_JOINTS):
      extra, missing = sorted(set(names) - set(RB_JOINTS)), sorted(set(RB_JOINTS) - set(names))
      raise SystemExit(f"{path}: not an RB trace (extra {extra[:6]}, missing {missing[:6]})")


def _check_base(env) -> None:
  """The RB root must stand where the controllers assumed (spec.base_world); abort otherwise."""
  import numpy as np
  from dexbench_pick import pose_matrix

  from tpg.robot import rby1_wuji

  T = pose_matrix(env.unwrapped.scene["robot"].data.root_pose_w.torch[0].cpu().numpy())
  off = float(np.abs(T - rby1_wuji.spec().base_world).max())
  print(f"[tpg] RB render: root vs spec.base_world max |diff| {off:.2e}", flush=True)
  if off > 1e-3:
    raise SystemExit("RB root is not at spec.base_world (--anchor Gondola, rby1_embodiment.register)")
