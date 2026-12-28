"""Construct DB-R2's collision model for the active stocking layout.

The legacy surface sample was taken with one lane occupied by the target.
Which drinks are fixtures and which are tracked rigid bodies changes when
that lane changes. Never use a can from that sample as a fixed obstacle.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fixed_points(names):
  """Exclude all lane-dependent cans, both visual stock and simulated drinks."""
  return np.array([not any(key in n for key in ("/fc_stock_minifit_", "/r2_target_drink/", "/r2_neighbor_"))
                   for n in names], dtype=bool)


def fixtures(root):
  """Revoxelize only permanent fixtures. Include the actual angled shelf dividers."""
  from scene_boxes import boxes_from_points

  root = Path(root)
  frozen = root / "fixtures.json"
  if frozen.is_file():
    return json.loads(frozen.read_text())
  with np.load(root / "scene_points.npz", allow_pickle=False) as data:
    names, label, points = data["names"], data["label"], data["points"]
  static = fixed_points(names)[label]
  static &= (points[:, 2] > .02) & (points[:, 2] < 1.9)
  static &= np.sum((points[:, :2] - [2.63, 1.90])**2, axis=1) < 1.1**2
  # Separate meshes before voxelisation so unrelated surfaces in the
  # same cell do not close the gap between the LED strip and a drink.
  p, labels = points[static], label[static]
  boxes = []
  for ix in np.unique(labels):
    for b in boxes_from_points(p[labels == ix], .030, .004, .006):
      boxes.append(dict(b, name=f"fixed_{len(boxes)}"))
  frames = json.loads((root / "scene_boxes_minifit.json").read_text())
  rails = [b for b in frames if b["name"].startswith("FrgFC_MiniFit") and b["name"].endswith("_colproxy")]
  if not rails:
    raise ValueError("Missing DB-R2 shelf fixtures")
  return boxes + rails


def can_shape(width, height):
  """Local origin lies at the centre of the base of the can."""
  if not (.01 < width < .25 and .02 < height < .4):
    raise ValueError("Invalid drink dimensions")
  return np.array([0., 0., .5*height]), .5*np.array([width, width, height])


def edge_plan(plan, target, neighbours, width):
  """Adjust a side approach when the front row crowds just one side.

  In the DB-R2 shelf frame X runs along the row and +Y into the rack.
  Immediate neighbours are always simulated. Use their current poses, not
  lane numbers. Drinks further back still enter the collision constraints.
  The right hand has different clearance on the thumb and finger sides.
  """
  if plan.get("approach") not in (None, "", "auto", "side"):
    return plan
  origin = np.asarray(target, float)[:3, 3]
  other = np.array([np.asarray(T, float)[:3, 3] for T in neighbours]).reshape(-1, 3)
  if not (.01 < width < .25 and np.isfinite(origin).all() and np.isfinite(other).all()):
    raise ValueError("Expected finite R2 stock poses and a valid can width")
  dx, dy, dz = (other - origin).T
  row = (abs(dy) < .55 * width) & (abs(dz) < width) & (abs(dx) < 1.8 * width)
  left, right = (dx[row] < -.5*width).any(), (dx[row] > .5*width).any()
  if left == right:
    return plan
  result = dict(plan)
  # Use a shorter approach segment and a narrower split. While lifting
  # with a gap on the left, follow the palm to avoid chasing a rolling can.
  result.setdefault("lift", .045)
  if not left:
    result.setdefault("lift_hand", "palm")
  defaults = dict(
      reach_overrides=dict(via_dist=.075 if left else .070, neighbour_standoff=bool(left)),
      approach_overrides=dict(side_elevation=.12 if left else .18),
      select_overrides=dict(wrap_offset=.013, w_vertical=0., w_tilt=1. if left else .2),
  )
  for key, options in defaults.items():
    result[key] = options | {k: v for k, v in (plan.get(key) or {}).items() if v is not None}
  return result


def centre_exit(initial, lifted, goals):
  """Align the base of the lifted drink with its lane before the long pull.

  The grasp can pivot about its centre. The bottom rim then sits close
  to one divider. Use the original lane position as the lateral target,
  without retracting toward the back of the rack. The remaining route
  and collision margins are unchanged.
  """
  start = np.asarray(initial, float)[:3, 3]
  now = np.asarray(lifted, float)[:3, 3]
  if not np.isfinite([start, now]).all():
    raise ValueError("Expected valid measured can poses")
  x = float(np.clip(start[0], now[0] - .015, now[0] + .015))
  early = dict(xyz=[x, float(now[1] - .055), float(now[2] + .010)], speed=.055)
  first = goals[0] | dict(xyz=[x, *goals[0]["xyz"][1:]])
  return [early, first, *goals[1:]]


def layout_stock(layout, cfg, tracked):
  """Return current visual stock and exact role dimensions from Arena's row builder."""
  from scipy.spatial.transform import Rotation

  row = layout.fc_260821_r2_stocking_for(cfg)
  if row.draw or not np.isclose(row.shelf3_raise_m, .065):
    raise ValueError("Current stock expects one fixed target lane, Shelf3 +65 mm")
  sizes = layout.FC_260821_R2_SKU_FOOTPRINT_M
  sku = {asset: key for key, asset in layout.FC_260821_R2_SKU_ASSET_NAMES.items()}
  dynamic = {seat.instance_name: tuple(sizes[sku[seat.asset_name]]) for seat in row.seats[0]}
  if set(dynamic) != set(tracked):
    raise ValueError("The configured lane does not match Arena's moving objects")
  visual = layout.fc_260821_stock_placements(omit_source_prim_names=row.omitted_source_prim_names,
                                             extra_placements=row.backdrop_stock, produce_clutter=None)
  boxes = []
  for can in visual:
    if can.group != layout.FC_260821_STOCK_SHELF2_GROUP:
      continue
    R = Rotation.from_quat(can.rotation_xyzw).as_matrix()
    c, h = can_shape(*sizes[can.sku])
    centre = np.asarray(can.position_xyz) + R @ c
    boxes.append(dict(name="stock_" + can.source_prim_name, centre=centre.tolist(), half=h.tolist(), rot=R.tolist()))
  if not boxes or len({b["name"] for b in boxes}) != len(boxes):
    raise ValueError("Inconsistent static shelf inventory")
  return boxes, dynamic


def can_mesh(dimensions):
  """A round surface proxy for the approach controller's neighbour cloud."""
  import trimesh

  from tpg.heatmap.runtime import MeshTarget

  width, height = dimensions
  centre, _ = can_shape(width, height)
  mesh = trimesh.creation.cylinder(radius=.5*width, height=height, sections=48)
  mesh.apply_translation(centre)
  return MeshTarget(mesh, name=f"round_{width:.4f}_{height:.4f}")
