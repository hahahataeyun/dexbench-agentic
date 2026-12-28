from __future__ import annotations
from pathlib import Path

import mujoco
import numpy as np
PEDESTAL = 0.75  # [m] link_base above the robot root (assets/robot_urdf/xarm6_wuji1_ped075.urdf)
TOTE_CENTRE_XY = (1.43, 1.28)  # FC_260821_R3_SUPPLY_CENTER_XY_M
TOTE_INNER_HALF = (0.275, 0.175)  # FC_260821_R3_TOTE_INTERIOR_HALF_EXTENTS_XY_M
TOTE_FLOOR_Z, TOTE_RIM_Z = 0.904, 1.08  # world, top tote
WALL = 0.012  # [m] wall half thickness


def pose_matrix(p7) -> np.ndarray:
  """(x, y, z, qx, qy, qz, qw) -> 4x4."""
  T = np.eye(4)
  q = np.array([p7[6], p7[3], p7[4], p7[5]])  # wxyz for MuJoCo
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
  T[:3, :3], T[:3, 3] = R.reshape(3, 3), p7[:3]
  return T


def pose7(T: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
  return np.concatenate([T[:3, 3], q[1:], q[:1]])


def tote_boxes_world() -> list[tuple[np.ndarray, np.ndarray]]:
  cx, cy = TOTE_CENTRE_XY
  hx, hy = TOTE_INNER_HALF
  zc, hz = 0.5 * (TOTE_FLOOR_Z + TOTE_RIM_Z), 0.5 * (TOTE_RIM_Z - TOTE_FLOOR_Z)
  floor_half = 0.10
  return [
    (np.array([cx, cy, TOTE_FLOOR_Z - floor_half]), np.array([hx + 2 * WALL, hy + 2 * WALL, floor_half])),
    (np.array([cx - hx - WALL, cy, zc]), np.array([WALL, hy + 2 * WALL, hz])),
    (np.array([cx + hx + WALL, cy, zc]), np.array([WALL, hy + 2 * WALL, hz])),
    (np.array([cx, cy - hy - WALL, zc]), np.array([hx + 2 * WALL, WALL, hz])),
    (np.array([cx, cy + hy + WALL, zc]), np.array([hx + 2 * WALL, WALL, hz])),
  ]


def _box(name, lo, hi, margin=0.010, object_margin=0.005):
  lo, hi = np.asarray(lo, float), np.asarray(hi, float)
  return dict(name=name, centre=0.5 * (lo + hi), half=0.5 * (hi - lo), margin=margin, object_margin=object_margin)


def r3_scene_boxes_world() -> list[dict]:
  """The DB-R3 scene as boxes (world frame), from the stage's world-aligned bounds (dexbench/shelf_probe.py):
  tote, the slot's shelf board (the carton is set on it: 1 mm margin), the board above, the gondola's back,
  the six neighbouring products, the price-tag rail and the robot's pedestal."""
  out = [dict(name=f"tote_{k}", centre=c, half=h, margin=0.010, object_margin=0.010)
         for k, (c, h) in enumerate(tote_boxes_world())]
  out += [
    # The board the cartons are set on: the fingertips reach about to a held carton's bottom, so the hand may come
    # within a few mm of it (a 10 mm margin stalled every slide into the back row).
    _box("shelf2", (0.63, 0.30, 0.97), (0.982, 1.10, 1.00), margin=0.004, object_margin=0.001),
    _box("shelf3", (0.63, 0.30, 1.35), (0.982, 1.10, 1.38), margin=0.020, object_margin=0.010),
    _box("gondola_back", (0.611, 0.30, 0.05), (0.629, 1.10, 1.80), margin=0.020, object_margin=0.010),
    _box("salto_1_0", (0.916, 0.506, 1.00), (0.966, 0.647, 1.05), margin=0.004, object_margin=0.004),
    _box("salto_1_1", (0.861, 0.506, 1.00), (0.911, 0.647, 1.05), margin=0.004, object_margin=0.004),
    _box("salto_0_0", (0.916, 0.362, 1.00), (0.966, 0.503, 1.05), margin=0.004, object_margin=0.004),
    _box("salto_0_1", (0.861, 0.362, 1.00), (0.911, 0.503, 1.05), margin=0.004, object_margin=0.004),
    _box("crumi_0_0", (0.937, 0.826, 1.00), (0.972, 1.038, 1.201), margin=0.004, object_margin=0.004),
    _box("crumi_0_1", (0.875, 0.826, 1.00), (0.910, 1.038, 1.201), margin=0.004, object_margin=0.004),
    _box("price_tag", (0.977, 0.51, 0.934), (1.005, 0.623, 1.002), margin=0.005, object_margin=0.005),
    _box("pedestal", (1.32, 0.67, 0.0), (1.58, 0.93, 0.75), margin=0.020, object_margin=0.020),
  ]
  return out


def probe_scene_boxes_world(path) -> list[dict]:
  """The static scene as oriented boxes (world frame) from the meshes themselves (``dexbench/shelf_probe.py`` ->
  ``scene_obb.json``): every gondola part in the workspace (boards, rails, brackets, posts, back panels, price
  tags), the CRUMI boxes, and the decorative products merged into one box per shelf and kind. Not included: the
  cartons (live poses), the tote (``tote_boxes_world``) and the pedestal (added here by hand).

  The hand-written list (``r3_scene_boxes_world``) left out the board above the slot's price tag, the other gondola
  next to the tote and every bracket; the arm went through some of them."""
  import json
  from collections import defaultdict

  rows = json.loads(Path(path).read_text())
  out, merged = [], defaultdict(list)
  for r in rows:
    p = r["path"]
    leaf = p.rsplit("/", 1)[-1]
    if any(k in p for k in ("target_carton", "r3t2_", "slot_frame", "retail_e1_fc_tote")):
      continue
    if "SM_chip" in leaf or "potatochips" in leaf or "SM_" in leaf and "pricetag" not in leaf:
      lo, hi = np.array(r["aabb"][0]), np.array(r["aabb"][1])
      merged[(leaf.split("_0")[0] if "potatochips" not in leaf else "potatochips", round(lo[2], 1), lo[1] > 1.15)].append((lo, hi))
      continue
    name = leaf.replace("GonFC_", "").lower()
    if "r3e2_0_0" in p or "r3e2_0_1" in p:
      name = "crumi_" + ("0_0" if "r3e2_0_0" in p else "0_1")
    if "shelf2" in name or "rail2" in name:
      margin, obj = 0.004, 0.001  # the board the cartons are set on
    elif "pricetag" in name or "crumi" in name or "rail" in name:
      margin, obj = 0.005, 0.004
    else:
      margin, obj = 0.010, 0.008
    out.append(dict(name=name, centre=np.array(r["centre"]), half=np.maximum(np.array(r["half"]), 0.001),
                    rot=np.array(r["rot"]), margin=margin, object_margin=obj))
  for (kind, z, west), boxes in merged.items():
    lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
    out.append(_box(f"{kind}_{'w' if west else 'e'}_{z}", lo, hi, margin=0.010, object_margin=0.008))
  out.append(_box("pedestal", (1.32, 0.67, 0.0), (1.58, 0.93, 0.75), margin=0.020, object_margin=0.020))
  return out


def boxes_in_base(boxes: list[dict], T_bw: np.ndarray) -> list[dict]:
  """World boxes in the robot base frame (turned 180 degrees about z, so still axis-aligned)."""
  out = []
  for b in boxes:
    if "rot" in b:  # oriented: same half sizes, rotation composed
      out.append(dict(b, centre=T_bw[:3, :3] @ b["centre"] + T_bw[:3, 3], rot=T_bw[:3, :3] @ np.asarray(b["rot"], float).reshape(3, 3)))
    else:
      out.append(dict(b, centre=T_bw[:3, :3] @ b["centre"] + T_bw[:3, 3], half=np.abs(T_bw[:3, :3]) @ b["half"]))
  return out
