"""Static collision boxes of a DexBench station from its collider surface points (``dexbench/shelf_probe.py``).

The fridge's meshes are hollow frames (a liner, a standard, the LED frame): their oriented boxes enclose the whole
interior. Here the collider surface points near the robot are binned into voxels and each occupied voxel becomes
the tight axis-aligned box of its points (at least ``--min-half`` thick); runs of voxels along x with the same y and
z extents are merged. Movable objects (the task's fruit, drinks and neighbours) are left out: the scripts track them.

  uv run python scripts/scene_boxes.py --task r2 --centre 2.63,1.90 --radius 1.1
Writes outputs/dexbench/<task>/scene_boxes.json: [{"name", "centre", "half"}] in the world frame.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MOVABLE = ("r1_fruit_", "r2_target_drink", "r2_neighbor_")


def boxes_from_points(p: np.ndarray, voxel: float, min_half: float, merge_tol: float) -> list[dict]:
  key = np.floor(p / voxel).astype(np.int64)
  order = np.lexsort((key[:, 0], key[:, 1], key[:, 2]))
  key, p = key[order], p[order]
  cut = np.flatnonzero(np.any(np.diff(key, axis=0) != 0, axis=1)) + 1
  starts = np.concatenate([[0], cut])
  ends = np.concatenate([cut, [len(p)]])
  vox = []
  for s, e in zip(starts, ends, strict=True):
    if e - s < 3:  # stray samples
      continue
    lo, hi = p[s:e].min(0), p[s:e].max(0)
    vox.append((tuple(key[s]), lo, hi))
  # merge runs of neighbouring boxes with matching extents along x, then y, then z
  items = [(np.array(k), np.array(k), lo, hi) for k, lo, hi in vox]  # (voxel key min, max, lo, hi)
  for ax in (0, 1, 2):
    other = [i for i in range(3) if i != ax]
    items.sort(key=lambda v: (*[v[0][i] for i in other], *[v[1][i] for i in other], v[0][ax]))
    out, cur = [], None
    for kmin, kmax, lo, hi in items:
      if (cur is not None and all(kmin[i] == cur[0][i] and kmax[i] == cur[1][i] for i in other) and kmin[ax] == cur[1][ax] + 1
          and np.all(np.abs(lo[other] - cur[2][other]) < merge_tol) and np.all(np.abs(hi[other] - cur[3][other]) < merge_tol)):
        cur = (cur[0], kmax, np.minimum(cur[2], lo), np.maximum(cur[3], hi))
        continue
      if cur is not None:
        out.append(cur)
      cur = (kmin, kmax, lo, hi)
    if cur is not None:
      out.append(cur)
    items = out
  out = [(None, lo, hi, None) for _, _, lo, hi in items]
  boxes = []
  for _, lo, hi, _ in out:
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, min_half)
    boxes.append(dict(centre=np.round(c, 4).tolist(), half=np.round(h, 4).tolist()))
  return boxes


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--centre", required=True, help="robot station x,y (world)")
  ap.add_argument("--radius", type=float, default=1.1, help="keep points within this horizontal distance [m]")
  ap.add_argument("--zmax", type=float, default=1.9)
  ap.add_argument("--voxel", type=float, default=0.03)
  ap.add_argument("--min-half", type=float, default=0.004)
  ap.add_argument("--merge-tol", type=float, default=0.006)
  a = ap.parse_args()
  d = np.load(f"outputs/dexbench/{a.task}/scene_points.npz", allow_pickle=True)
  p, lab, names = d["points"], d["label"], [str(n) for n in d["names"]]
  movable = np.array([any(k in n for k in MOVABLE) for n in names])
  c = np.array([float(v) for v in a.centre.split(",")])
  keep = (~movable[lab]) & (np.linalg.norm(p[:, :2] - c, axis=1) < a.radius) & (p[:, 2] < a.zmax) & (p[:, 2] > 0.02)
  boxes = boxes_from_points(p[keep], a.voxel, a.min_half, a.merge_tol)
  for k, b in enumerate(boxes):
    b["name"] = f"scene_{k}"
  out = Path(f"outputs/dexbench/{a.task}/scene_boxes.json")
  json.dump(boxes, open(out, "w"))
  print(f"{keep.sum()} points -> {len(boxes)} boxes -> {out}")


if __name__ == "__main__":
  main()
