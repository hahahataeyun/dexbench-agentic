"""Common grasp defaults from a measured mesh pose. Coordinates are in metres."""

from itertools import product

import numpy as np

from tpg.reach.approach import ApproachParams
from tpg.reach.standoff import WRAP_STANDOFF


def _fixture_top(box, centre, relative_xy, ground):
  """Top of a nearby side fixture in the transverse plane through centre."""
  R = np.asarray(box.get("rot", np.eye(3)), float).reshape(3, 3)
  half = np.asarray(box["half"], float)
  delta = np.asarray(box["centre"], float) - centre
  bounds = np.abs(R) @ half
  if np.any(abs(delta[:2]) > bounds[:2] + np.max(abs(relative_xy), axis=0) + WRAP_STANDOFF):
    return None
  if delta[2] > bounds[2] or centre[2] + delta[2] + bounds[2] <= ground:
    return None
  # The longest horizontal projection defines the run of the fixture.
  run = R[:2, np.argmax(half * np.linalg.norm(R[:2], axis=0))]
  run = run / np.linalg.norm(run)
  across = np.array([-run[1], run[0]])
  # Intersect the 12 OBB edges with the plane. In particular, don't use
  # the high end of a ramp when the target is standing at its low end.
  corners = np.array(list(product((-1, 1), repeat=3))) * half @ R.T + delta
  a = np.array([i for j in (1, 2, 4) for i in range(8) if not i & j])
  b = a + np.repeat([1, 2, 4], 4)
  d = corners[:, :2] @ run
  cross = (d[a] * d[b] <= 0) & (d[a] != d[b])
  if not cross.any():
    return None
  a, b = a[cross], b[cross]
  section = corners[a] + (d[a] / (d[a] - d[b]))[:, None] * (corners[b] - corners[a])
  span = section[:, :2] @ across
  if span.min() <= 0 <= span.max():  # support underneath the target
    return None
  side = np.sign(span[0])
  gap = np.min(side * span) - np.max(relative_xy @ (side * across))
  if gap > WRAP_STANDOFF or section[:, 2].min() > 0:
    return None
  return float(centre[2] + section[:, 2].max())


def _refine_point(result, rotation, aim, strength, *, snap=False):
  """Move at most strength * sigma / 2, in the caller's coordinate frame."""
  sigma = float(result["sigma"])
  if not np.isfinite(sigma) or sigma <= 0:
    raise ValueError("anchor_refine requires a finite positive sigma")
  world_offset = "anchor_world" in result
  raw = rotation.T @ result["anchor_world"] if world_offset else np.asarray(result["anchor"])
  delta = aim - raw
  distance = float(np.linalg.norm(delta))
  radius = .5 if snap else 0.
  decay = np.exp(-.5 * max(0., distance / sigma - radius)**2)
  blend = strength * min(decay, .5 * sigma / max(distance, 1e-12))
  adjusted = aim if blend == 1. else raw + blend * delta
  if world_offset:
    result["anchor_world"] = (rotation @ adjusted).tolist()
  else:
    result["anchor"] = adjusted.tolist()


def geometry_plan(asset, pose, plan=None, *, fixtures=(), ground_z=None, clutter=False,
                  fit_band=False):
  """Build a grasp plan without task labels. Explicit plan fields take precedence.

  An anchor is an object-frame point. An anchor_world is a world-axis offset
  from the object origin, and takes priority at execution in retail_pick.
  Optional fixtures are world-space OBBs. Use the same support ground_z
  as the reach controller when the simulator provides it.
  With anchor_refine in (0, 1], treat the point as approximate. A local
  correction of at most half a sigma decays for distant parts like handles.
  With clutter enabled, prefer the exposed side of a tall upright object
  while leaving space above the top finger. A specified point stays exact
  unless the caller explicitly requests refinement.
  With fit_band, centre an automatic grasp in a narrow exposed band over
  a low fixture. Tall walls remain collision geometry for the controller.
  """
  result = dict(plan or {})
  rotation = np.asarray(pose, float)[:3, :3]
  vertices = np.asarray(asset.mesh().vertices, float)
  world = vertices @ rotation.T  # translation cancels in spans
  # Match the six horizontal directions used to classify tall objects in
  # choose_reach_direction. Measure the mesh rather than rotating a box.
  azimuth = np.arange(6) * np.pi / 6
  axes = np.stack((np.cos(azimuth), np.sin(azimuth)))
  width = float(np.ptp(world[:, :2] @ axes, axis=0).min())
  height = float(np.ptp(world[:, 2]))

  def merge(key, **defaults):
    explicit = result.get(key) or {}
    result[key] = defaults | {k: v for k, v in explicit.items() if v is not None}

  merge("approach_overrides", w_facing=1.0, max_facing_angle=0.6, n_side=24, side_elevation=0.12)
  merge("select_overrides", width_comfort=float(np.clip(width, 0.05, 0.085)))
  merge("reach_overrides", anchor_w_com=5.0)
  approach = ApproachParams(**result["approach_overrides"])
  tall = height > approach.tall and height > approach.tall_ratio * width
  for key, default in (("approach", "auto"), ("lift", 0.03 if tall else 0.06), ("sigma", 0.03)):
    if result.get(key) in (None, ""):
      result[key] = default

  for key in ("anchor", "anchor_world"):
    value = result.get(key)
    if value is None or np.size(value) == 0 or (isinstance(value, str) and not value):
      result.pop(key, None)
      continue
    point = np.asarray(value, float)
    if point.shape != (3,) or not np.isfinite(point).all():
      raise ValueError(f"{key} must contain three finite coordinates")
    result[key] = point.tolist()
  centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
  default_anchor = "anchor" not in result and "anchor_world" not in result
  if default_anchor:
    result["anchor"] = centre.tolist()
  refine = float(result.get("anchor_refine", 0.))
  if not 0. <= refine <= 1.:
    raise ValueError("anchor_refine must be between 0 and 1")
  side_aim = None
  if clutter and tall and result["approach"] in ("auto", "side") and (default_anchor or refine):
    from tpg.select.three_point import SelectParams

    axis = int(np.argmax(abs(rotation[2])))
    gap = float(result["select_overrides"].get("wrap_offset", SelectParams.wrap_offset))
    # Reserve one split offset plus pad radius and 6.5 mm of rim clearance.
    top_room = .5 * np.ptp(vertices[:, axis]) - (gap + .017)
    if abs(rotation[2, axis]) >= .94 and top_room > 0. and gap > 0.:
      point = centre.copy()
      point[axis] += np.sign(rotation[2, axis]) * min(2. * gap, top_room)
      if default_anchor and not refine:
        result["anchor"] = point.tolist()
      elif not default_anchor and refine:
        side_aim = point
      if (side_aim is not None or not refine) and (plan or {}).get("sigma") in (None, ""):
        result["sigma"] = float(np.clip(1.2 * gap, .010, .030))
  if refine and side_aim is None:
    from tpg.select.three_point import SelectParams

    aim = centre.copy()
    if tall and result["approach"] in ("auto", "side"):
      # Favour the upper half of the side while keeping the lower of the
      # two split contacts below the mid-plane on a vertical object.
      gap = result["select_overrides"].get("wrap_offset", SelectParams.wrap_offset)
      aim += rotation[2] * min(.5 * gap, .25 * height)
    _refine_point(result, rotation, aim, refine)
  if fixtures and tall and result["approach"] in ("auto", "side"):
    from tpg.select.three_point import SelectParams

    origin = np.asarray(pose, float)[:3, 3]
    centre_w = rotation @ centre + origin
    relative = world - rotation @ centre
    ground = float(ground_z) if ground_z is not None else origin[2] + world[:, 2].min()
    tops = (_fixture_top(b, centre_w, relative[:, :2], ground) for b in fixtures)
    # Follow the most upright local axis of a tilted standing object.
    axis = int(np.argmax(abs(rotation[2])))
    up = rotation[2, axis]
    top = centre_w[2] + abs(up) * np.ptp(vertices[:, axis]) / 2
    split = result["select_overrides"].get("wrap_offset", SelectParams.wrap_offset)
    pad = .0105  # largest Wuji fingertip pad offset
    # A wall extending above the available contact band cannot define its
    # bottom. Do not remove it from the corridor or the arm/hand constraints.
    usable = (z for z in tops if z is not None)
    if fit_band:
      usable = (z for z in usable if z <= top - 2 * (split + pad))
    rail = max(usable, default=ground)
    clearance = rail - ground + .003
    exposed = top - rail
    if clearance > ApproachParams.side_ground_clearance and exposed >= 2 * (split + pad):
      if default_anchor or side_aim is not None:
        # Lowest centre accommodating both pads keeps the grasp near COM.
        point = side_aim if side_aim is not None else np.asarray(result["anchor"])
        desired = (top + rail) / 2 if fit_band else rail + split + pad
        point[axis] += max(0., desired - (rotation @ point + origin)[2]) / up
        if default_anchor:
          result["anchor"] = point.tolist()
      if (plan or {}).get("sigma") in (None, ""):
        result["sigma"] = float(min(result["sigma"], (exposed - pad) / 2))
        if fit_band and default_anchor:
          result["sigma"] = float(min(result["sigma"], max(.005, exposed / 2 - split - pad)))
      result["approach_overrides"].setdefault("side_ground_clearance", clearance)
      result["reach_overrides"].setdefault("neighbour_standoff", True)
  if side_aim is not None:
    # For a rough click near the exposed band, use the same target as an
    # automatic side grasp. Recompute the bound after fixture clipping.
    _refine_point(result, rotation, side_aim, refine, snap=True)
  return result
