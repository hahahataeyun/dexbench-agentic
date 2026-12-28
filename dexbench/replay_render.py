"""Register the simulated Wuji 1 embodiments and optional replay cameras."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/workspaces/dexbench_arena/scripts/imitation_learning")


DEFAULT_CAMS = "side:2.35,0.55,1.75:1.38,1.12,0.98;tote:1.95,1.95,1.85:1.40,1.15,0.98"


def _patch_registration() -> None:
  import dexbench_arena.cli as dcli

  original = dcli.ensure_dexbench_environments_registered

  def ensure() -> None:
    original()
    from tpg_arena import embodiment, rby1_embodiment

    embodiment.register()
    rby1_embodiment.register()  # --embodiment tpg_rby1m_wuji1 (RB-Y1M + Wuji1); the xArm is unaffected

  dcli.ensure_dexbench_environments_registered = ensure


def _cams() -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
  out = {}
  for item in os.environ.get("TPG_CAMS", DEFAULT_CAMS).split(";"):
    name, eye, look = item.split(":")
    out[name] = (tuple(float(v) for v in eye.split(",")), tuple(float(v) for v in look.split(",")))
  return out


def _add_cameras(cfg, cams, res) -> None:
  import isaaclab.sim as sim_utils
  import torch
  from isaaclab.sensors import CameraCfg
  from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
  from isaaclab_physx.renderers import IsaacRtxRendererCfg

  renderer = IsaacRtxRendererCfg()
  for entry in vars(cfg.scene).values():  # the scene's own RTX settings (lighting look), as DexBench's recorder does
    other = getattr(entry, "renderer_cfg", None)
    if getattr(other, "renderer_type", None) == "isaac_rtx" and hasattr(other, "global_settings"):
      import copy

      renderer.global_settings = copy.deepcopy(other.global_settings)
      break
  for name, (eye, look) in cams.items():
    rot = quat_from_matrix(create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([look]), up_axis="Z"))
    setattr(cfg.scene, f"tpg_cam_{name}", CameraCfg(
      prim_path=f"{{ENV_REGEX_NS}}/TpgCam_{name}",
      update_period=0.0,
      width=res[0],
      height=res[1],
      data_types=["rgb"],
      renderer_cfg=renderer,
      spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.05, 50.0)),
      offset=CameraCfg.OffsetCfg(pos=eye, rot=tuple(rot[0].tolist()), convention="opengl"),
    ))
