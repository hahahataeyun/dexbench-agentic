"""Relative clearance between a held object's local box and the robot links.

The object travels with the palm in a QP solve. A torso link may translate
and rotate in the same solve, so a fixed world box is a poor approximation.
The grasping hand is intentionally absent from the obstacle list.
"""
from __future__ import annotations

import numpy as np


def radial_waypoint(start, end, base, radius):
  """One optional pass-through point outside the torso, in a level world frame.

  Bias an interior closest approach away from the vertical base axis. Keep
  the original interpolation in height. The moving-link QP still enforces
  distances on both legs. This is a routing hint, not a clearance guarantee.
  """
  a, b, c = np.asarray([start, end, base], float)
  if (a.shape != (3,) or not np.isfinite([a, b, c]).all() or not np.isfinite(radius)
      or not 0. <= radius <= .55):
    raise ValueError("Expected finite xyz points and a radius in [0, 0.55] m")
  v = b[:2] - a[:2]
  if radius == 0. or v @ v < .01:
    return None
  t = float((c[:2] - a[:2]) @ v / (v @ v))
  if not .10 < t < .90:
    return None
  point = a + t * (b - a)
  delta = point[:2] - c[:2]
  distance = np.linalg.norm(delta)
  if distance > radius - .02:
    return None
  if distance < 1e-6:
    direction = np.array([v[1], -v[0]]) / np.linalg.norm(v)
  else:
    direction = delta / distance
  point[:2] += direction * (radius - distance)
  return point.tolist()


class PayloadClearance:
  def __init__(self, points, entries, weld, palm):
    points = np.asarray(points, float)
    if points.ndim != 2 or not len(points) or points.shape[1] != 3 or not np.isfinite(points).all():
      raise ValueError("Expected finite 3D payload points")
    lo, hi = points.min(0), points.max(0)
    self.centre, self.half = (hi + lo) / 2, (hi - lo) / 2
    self.links = [e for e in entries if weld[e[0]] != weld[palm] and len(e[1])]
    self.ids = np.array([e[0] for e in self.links], dtype=int)
    # Broad phase on the robot link AABB, all in the respective link frames.
    self.low = np.array([pts.min(0) - rad for _, pts, rad in self.links])
    self.high = np.array([pts.max(0) + rad for _, pts, rad in self.links])
    self.radius = float(np.linalg.norm(self.half))

  def nearest(self, data, T, limit):
    """At most one closest pair per link. Normal points towards the held object."""
    if not self.links:
      return
    R = T[:3, :3]
    centre = T[:3, 3] + R @ self.centre
    rot = data.xmat[self.ids].reshape(-1, 3, 3)
    origins = data.xpos[self.ids]
    local = np.einsum("ni,nij->nj", centre - origins, rot)
    away = np.maximum(0., np.maximum(self.low - local, local - self.high))
    nearby = np.flatnonzero(np.einsum("ij,ij->i", away, away) <= (self.radius + limit) ** 2)
    for j in nearby:
      body, points, rad = self.links[j]
      x = (points - local[j]) @ (rot[j].T @ R)
      excess = np.abs(x) - self.half
      outside = np.maximum(excess, 0.)
      dsq = np.einsum("ij,ij->i", outside, outside)
      i = dsq.argmin()
      if dsq[i] > (rad + limit) ** 2:
        continue
      if dsq[i] > 1e-18:
        dist = np.sqrt(dsq[i])
        normal = -np.sign(x[i]) * outside[i] / dist
      else:
        # If a sphere centre is already inside, push through the nearest face.
        depth = excess.max(axis=1)
        i = depth.argmin()
        axis = excess[i].argmax()
        dist = depth[i]
        normal = np.zeros(3)
        normal[axis] = -1. if x[i, axis] >= 0. else 1.
      n = R @ normal
      point = centre + R @ x[i]
      yield body, point + dist * n, point, n, float(dist - rad)
