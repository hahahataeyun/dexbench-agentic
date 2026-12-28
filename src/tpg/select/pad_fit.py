"""Object-frame pad support for top approaches, computed once per anchor."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from tpg.heatmap.affordance import axis_distance


@dataclass(frozen=True, eq=False)
class PadFit:
  cost: np.ndarray  # additive selection cost, same units as the fingertip distance term
  offset: np.ndarray  # index/middle half-spacing in metres
  quality: np.ndarray

  def summary(self, index):
    if index is None or index < 0:
      return {"selected": False}
    return dict(selected=True, candidate=int(index), spacing_mm=float(2000 * self.offset[index]),
                geometry_score=float(self.quality[index]), cost=float(self.cost[index]))


def fit_pads(h, scores, up, params):
  """Search spacing for each still-accessible grasp, retaining online hand-pose selection.

  Sample the expected *executed* split along up x closing-axis. A wrap pair
  in the offline heatmap may lie on a completely different tangent. Use
  the sampled surface as a local tangent-plane approximation, never as a
  collision certificate. Scores and eligibility in the heatmap stay untouched.
  """
  ids = np.flatnonzero(scores >= params.min_score)
  cost = np.zeros(len(scores))
  offsets = np.full(len(scores), params.wrap_offset)
  quality = np.zeros(len(scores))
  if not len(ids):
    return PadFit(cost, offsets, quality)
  axis = h.axis[ids]
  split = np.cross(up, axis)
  split /= np.maximum(1e-9, np.linalg.norm(split, axis=1, keepdims=True))
  across = np.cross(axis, split)
  tree = cKDTree(h.thumb)
  # Each pad needs a locally supported patch, particularly the opposing thumb.
  def patch(point, outward, radius):
    probes = point[:, None, :] + radius * np.stack((split, -split, across, -across), axis=1)
    distance, j = tree.query(probes)
    normal = h.thumb_normal[j]
    agreement = np.clip((normal * outward[:, None, :]).sum(2), 0., 1.)
    error = np.abs(((probes - h.thumb[j]) * normal).sum(2))
    return (agreement * np.exp(-(error / .003)**2 - (distance / .009)**2)).mean(1)

  thumb = patch(h.thumb[ids], -axis, .006)
  wrap = h.centroid[ids]
  lever = axis_distance(h.com, h.thumb[ids], axis)
  # Include the torque arm about gravity and avoid nearly vertical top pinches.
  gravity_arm = np.linalg.norm(np.cross((wrap + h.thumb[ids]) * .5 - h.com, up), axis=1)
  fixed = .35 * (1 - thumb) + .15 * np.minimum(1., lever / .015) + .1 * np.minimum(1., gravity_arm / .020)
  best = np.full(len(ids), np.inf)
  for spacing in (params.wrap_offset, .012, .018):
    a = patch(wrap + spacing * split, axis, .004)
    b = patch(wrap - spacing * split, axis, .004)
    loss = fixed + .4 * (1 - np.minimum(a, b)) + .03 * abs(spacing - params.wrap_offset) / .003
    better = loss < best
    offsets[ids[better]] = spacing
    best = np.minimum(best, loss)
  quality[ids] = np.clip(1 - best, 0., 1.)
  cost[ids] = .08 * best
  return PadFit(cost, offsets, quality)
