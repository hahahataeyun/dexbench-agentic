"""Apple hypotheses from the exposed surfaces in a calibrated rectified pair."""

import cv2
import numpy as np
from retail_ego_vision import pixel
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def cloud(eyes):
  (left, k, pose), (right, _, other) = eyes
  baseline = (np.linalg.inv(pose) @ other)[0, 3]
  if baseline <= 0 or not np.allclose(other[:3, :3], pose[:3, :3], atol=1e-5):
    raise ValueError("Expected the rectified head pair, left eye first")
  stereo = cv2.StereoSGBM_create(
    minDisparity=48,
    numDisparities=112,
    blockSize=5,
    P1=200,
    P2=800,
    uniquenessRatio=6,
    speckleWindowSize=70,
    speckleRange=2,
    disp12MaxDiff=1,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
  )
  disp = (
    stereo.compute(*[cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in (left, right)]).astype(float)
    / 16
  )
  v, u = np.nonzero(disp[::2, ::2] > 48)
  u, v = 2 * u, 2 * v
  d = k[0, 0] * baseline / disp[v, u]
  ray = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1) @ np.linalg.inv(k).T
  xyz = pose[:3, 3] + (ray @ pose[:3, :3].T) * d[:, None]
  x, y, z = xyz.T
  # Interior of the middle tilted fruit compartment, excluding the dividers.
  mask = (x > 3.06) & (x < 3.57) & (y > 0.515) & (y < 0.887) & (z > 1.015) & (z < 1.19)
  return xyz[mask]


def level(x):
  # Approximate equator above the known inclined tray.
  return 1.039 + 0.17 * (x - 3.10)


def size_proxy(fruit):
  """Select a small, medium or large apple mesh using only the fitted surface.

  The radii are the median vertex-to-box-centre distances of the meshes.
  The centre of the observed sphere is invariant to the choice of proxy.
  """
  sizes = [(0.03427, "v01", 0.03218), (0.03728, "v04", 0.0352), (0.04184, "v05", 0.03959)]
  _, suffix, h = min(sizes, key=lambda row: abs(row[0] - fruit["radius"]))
  transform = fruit["T"].copy()
  transform[:3, 3] += transform[:3, 2] * (fruit["half"][2] - h)
  return f"dexbench_apple_{suffix}", transform


def apples(eyes):
  pts = cloud(eyes)
  if len(pts) < 100:
    return []
  # Spherical Hough voting. Integrate support in a thin shell, then refine
  # the centre and radius on the raw stereo samples with a robust loss.
  tree = cKDTree(pts)
  x, y = np.meshgrid(np.arange(3.086, 3.544, 0.004), np.arange(0.54, 0.87, 0.004))
  grid = np.stack((x, y, level(x)), axis=-1)

  def counts(radius):
    return tree.query_ball_point(grid, radius, return_length=True).astype("f")

  shell = counts(0.043) - counts(0.028)
  votes = cv2.GaussianBlur(shell - 2 * counts(0.027), (5, 5), 1)
  ii, jj = np.nonzero((votes == cv2.dilate(votes, np.ones((9, 9), "B"))) & (votes > 42))
  objects = []
  for i, j in sorted(zip(ii, jj, strict=False), key=lambda ij: -votes[ij]):
    p = grid[i, j]
    if any(np.linalg.norm(p - c) < 0.055 for c, _, _ in objects):
      continue
    group = pts[tree.query_ball_point(p, 0.044)][::2]

    def res(params, group=group):
      c, r = params[:3], params[3]
      return np.r_[
        np.linalg.norm(group - c, axis=1) - r,
        np.repeat([r - 0.036, (c[2] - level(c[0])) * 0.55], len(group) // 8),
      ]

    f = least_squares(res, np.r_[p, 0.036], loss="soft_l1", f_scale=0.003, max_nfev=12)
    c, r = f.x[:3], f.x[3]
    if not (0.029 < r < 0.045 and np.linalg.norm(c - p) < 0.019):
      continue
    support = np.abs(np.linalg.norm(group - c, axis=1) - r) < 0.005
    score = float(support.mean() * min(1.0, np.sum(support) / 120))
    if score > 0.27:
      objects.append((c, r, score))
  found = []
  for c, r, score in objects:
    close = min(
      [np.linalg.norm(c - other) - r - s for other, s, _ in objects if other is not c] + [0.12]
    )
    wall = min(c[1] - 0.507, 0.893 - c[1]) - r
    space = min(close, wall)
    # Favour exposed apples, not a fixed fruit index or a scene-specific pose.
    rank = score - 2.5 * (c[0] - 3.08) + 8 * space + 2 * min(0.05, wall)
    T = np.eye(4)
    T[:3, 3] = c - [0, 0, 0.0352]
    found.append(
      dict(
        T=T,
        half=[0.0355, 0.038, 0.0352],
        pixel=pixel(eyes[0], c),
        clearance_mm=round(1000 * space),
        confidence=score,
        radius=float(r),
        rank=float(rank),
        eligible=False,
      )
    )
  found.sort(key=lambda o: -o["rank"])
  for o in found[:3]:
    o["eligible"] = o["confidence"] > 0.53 and o["T"][0, 3] < 3.29
  return found
