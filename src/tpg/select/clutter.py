"""Rank exposed three-point pinches without changing object eligibility.

The score is a geometric heuristic in metres. It measures access for the
thumb and both opposing fingertips along the descent and closure, rather
than just a ray through the requested point. Never overrides an explicit
object or replaces the online contact selector or QP collision checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Envelope:
  centre: np.ndarray
  R: np.ndarray
  half: np.ndarray
  round: bool = False

  @classmethod
  def at(cls, T, centre, half, *, rounded=False):
    T = np.asarray(T, float)
    h = np.asarray(half, float)
    if (T.shape != (4, 4) or h.shape != (3,) or np.any(h <= 0) or not np.isfinite(T).all()
        or not np.isfinite(h).all() or np.shape(centre) != (3,) or not np.isfinite(centre).all()):
      raise ValueError("Expected finite pose, centre and positive half extents")
    return cls(T[:3, 3] + T[:3, :3] @ centre, T[:3, :3], h, rounded)

  def gaps(self, pts):
    p = (pts - self.centre) @ self.R
    if self.round:
      # Radial approximation for rounded clutter. Do not use as a safety distance.
      return (np.linalg.norm(p / self.half, axis=-1) - 1.) * self.half.min()
    d = np.abs(p) - self.half
    return np.linalg.norm(np.maximum(d, 0.), axis=-1) + np.minimum(0., d.max(axis=-1))


def access(centres, side, split, width, obstacles):
  """Score one or more oriented grasps, in the gravity-aligned base/world frame.

  The side axis points towards the thumb. Sample the opposite two pads
  separately. Return the narrowest clearance per digit and candidate.
  """
  side = np.atleast_2d(side).astype(float)
  split = np.atleast_2d(split).astype(float)
  contacts = (np.asarray(centres) + np.asarray(width)[..., None, None] * .5 *
              side[:, None] * np.array([1., -1., -1.])[None, :, None] +
              split[:, None] * np.array([0., .015, -.015])[None, :, None])
  # The end of the pad and two locations along the pre-shape standoff.
  probes = contacts[:, :, None] + side[:, None, None] * np.array(
      [[.011, .018, .025], [-.011, -.025, -.040], [-.011, -.025, -.040]])[None, :, :, None]
  xyz = probes[:, :, :, None, :] + np.array([0., 0., 1.]) * np.array([.0, .024, .050, .078])[:, None]
  points = xyz.reshape(-1, 3)
  lo, hi = points.min(0)-.05, points.max(0)+.05
  gaps = np.full(len(points), .045)
  for item in obstacles:
    radius = np.abs(item.R) @ item.half
    if (item.centre+radius < lo).any() or (item.centre-radius > hi).any():
      continue
    np.minimum(gaps, item.gaps(points), out=gaps)
  return gaps.reshape(len(side), 3, -1).min(axis=2) - .011


def room_score(gaps):
  # A single blocked pad is costly, even if both other pads are free.
  gap = np.minimum(gaps, .016)
  return .68 * gap.min(axis=-1) + .32 * gap.mean(axis=-1)


def nearby_fixtures(boxes, centre, radius):
  """Cull fixture boxes once per attempt, including tilted shelf dividers."""
  for b in boxes:
    offset = b["centre"] - centre
    rot = b.get("rot")
    if rot is not None:
      offset = offset @ np.asarray(rot).reshape(3, 3)
    if np.max(np.abs(offset) - b["half"]) <= radius:
      yield Envelope(b["centre"], np.eye(3) if rot is None else np.asarray(rot).reshape(3, 3), b["half"])


class PadCorridor:
  """Soft cost of the actual thumb and two *split* contacts for a reach direction.

  All geometry is frozen at the beginning of this reach, like the neighbour
  clouds. Cache only for this object and this approach. Never change the
  admissibility mask or the hard QP constraints. A pinched approach path
  matters less than an obstruction where one of the pads has to *stay*.
  """

  def __init__(self, heatmap, scores, params, pose, obstacles):
    self.T = np.asarray(pose, float).copy()
    self.items = list(obstacles)
    self.count = len(scores)
    self.indices = i = np.flatnonzero(scores >= params.min_score)
    self.offset = params.wrap_offset if params.pad_fit is None else params.pad_fit.offset[i, None]
    self.thumb = heatmap.thumb[i]
    self.centroid = heatmap.centroid[i]
    self.axis = heatmap.axis[i]
    wrap = heatmap.wrap_normal[i].mean(axis=1)
    wrap /= np.maximum(1e-9, np.linalg.norm(wrap, axis=1, keepdims=True))
    self.normals = np.stack((heatmap.thumb_normal[i], wrap, wrap), axis=1)
    self._cache = {}
    self.info = dict(candidates=len(i), obstacles=len(self.items), directions=0)

  def cost(self, reach_dir_object):
    u = np.asarray(reach_dir_object)
    key = tuple(u)
    if key not in self._cache:
      result = np.zeros(self.count)
      if len(self.indices) and self.items:
        result[self.indices] = self._score(u / np.linalg.norm(u))
      self._cache[key] = result
      self.info["directions"] = len(self._cache)
    return self._cache[key]

  def _score(self, u):
    split = np.cross(u, self.axis)
    split *= self.offset / np.maximum(1e-9, np.linalg.norm(split, axis=1, keepdims=True))
    contacts = np.stack((self.thumb, self.centroid + split, self.centroid - split), axis=1)
    pad = contacts + .011 * self.normals
    open_pad = contacts + np.array([.025, .040, .040])[:, None] * self.normals
    sweep = np.stack((pad, (pad + open_pad) * .5, open_pad, open_pad + .027*u, open_pad + .055*u), axis=2)
    xyz = sweep.reshape(-1, 3) @ self.T[:3, :3].T + self.T[:3, 3]
    gaps = np.full(len(xyz), .024)
    # Query the outer sphere first to avoid all-probes x all-voxels work
    # on the dense static display. Distances here are candidate preferences.
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    for item in self.items:
      radius = np.linalg.norm(item.half + .024)
      ix = tree.query_ball_point(item.centre, radius)
      if ix:
        gaps[ix] = np.minimum(gaps[ix], item.gaps(xyz[ix]))
    gaps = gaps.reshape(len(self.indices), 3, -1) - .011
    final = np.clip(.004 - room_score(gaps[:, :, 0]), 0., .045)
    approach = np.clip(.002 - room_score(gaps[:, :, 1:].min(axis=2)), 0., .045)
    return 5. * final + 2. * approach


def round_candidates(items, eligible, *, workspace=False, tray=False, preferred_span=None):
  """Rank equivalent rounded targets in the robot base frame, distances in m.

  A hand-specific preferred span is a soft cost. Large targets remain
  selectable even when the pile contains no comfortable pinch.
  """
  if preferred_span is not None and (not np.isfinite(preferred_span) or preferred_span <= 0.):
    raise ValueError("Expected a finite, positive preferred pinch span")
  theta = np.arange(24) * (2*np.pi/24)
  side = np.stack((np.cos(theta), np.sin(theta), np.zeros(len(theta))), axis=1)
  split = np.cross([0., 0., 1.], side)
  # For a broad tray, aim for the front band, away from the side lips.
  # Use the *whole* measured pile, including already attempted fruit. A
  # failed attempt does not change the inferred limits of the display.
  if tray and items:
    xy = np.array([v.centre[:2] for v in items.values()])
    left, right = np.min(xy[:, 1]), np.max(xy[:, 1])
    front = xy[:, 0].min()
    # Balance straight out from the robot (y=0) and the pile mid-line.
    y_aim = (left + right) / 4
    edge_room = min(.05, (right - left) / 4)
  ranked = []
  for name in eligible:
    item = items[name]
    widths = 2. * np.linalg.norm((side @ item.R) * item.half, axis=1)
    origin = item.centre + np.array([0., 0., .005])
    clear = access(origin, side, split, widths, [v for k, v in items.items() if k != name])
    # Broad objects leave little flexion left in the Wuji fingers. A near
    # vertical pinch reduces the lever arm of gravity.
    reward = room_score(clear) - .85 * np.maximum(0., widths - .069)
    best = int(np.argmax(reward))
    dist = float(np.linalg.norm(item.centre[:2]))
    cost = .12 * max(0., dist - .68) + .025 * dist
    if preferred_span is not None:
      # Once the best accessible pinch already needs a large opening,
      # there is little space to insert and curl *both* opposing pads.
      cost += 2. * max(0., widths[best] - preferred_span)
    # Prefer a pinch inside the arm's comfortable workspace. The fingertips
    # still need room to close, then the elbow must be able to retreat with
    # the load. A free side on the far rim rarely gives both. These are
    # soft RB13 preferences, never a reachability test.
    if workspace or tray:
      cost += (.235 * max(0., dist - .55) + .13 * max(0., abs(item.centre[1]) - .11)
               + .3 * max(0., widths[best] - .075))
    if tray:
      x, y = item.centre[:2]
      edge = min(y - left, right - y)
      cost += .32 * abs(y - y_aim) + .35 * max(0., edge_room - edge) + .4 * max(0., x - front - .02)
    top = item.centre[2] + np.linalg.norm(item.R[2] * item.half)
    score = reward[best] + .10 * top - cost
    ranked.append(dict(name=name, quality_mm=float(1000*score), width_mm=float(1000*widths[best]),
                       clearance_mm=np.round(clear[best]*1000, 1).tolist(), distance_m=dist,
                       axis=side[best].tolist()))
  return sorted(ranked, key=lambda x: -x["quality_mm"])
