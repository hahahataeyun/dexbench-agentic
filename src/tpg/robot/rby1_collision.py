"""Body-frame collision samples for the RB-Y1M Reach and Carry controllers."""

import mujoco
import numpy as np


def _body_points(m, body):
  """Cover the convex envelope of all collision meshes on one rigid link."""
  import trimesh

  parts = []
  for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0)):
    mesh = m.geom_dataid[g]
    start = m.mesh_vertadr[mesh]
    vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    parts.append(vertices @ rot.reshape(3, 3).T + m.geom_pos[g])
  hull = trimesh.convex.convex_hull(np.vstack(parts))
  radius = float(np.clip(0.18 * hull.extents.min(), 0.003, 0.025))
  count = int(np.clip(3.0 * hull.area / radius**2, 80, 4500))
  surface, faces = trimesh.sample.sample_surface_even(hull, count, radius=0.65 * radius, seed=0)
  return body, surface - radius * hull.face_normals[faces], radius


def collision_sets(m, hand):
  links = {}
  for body in np.unique(m.geom_bodyid[m.geom_contype != 0]):
    name = m.body(body).name
    if body and name != "object" and not name.startswith("right_"):
      links[name] = _body_points(m, int(body))
  mobile = [e for e in links.values() if m.body_weldid[e[0]] != 0]
  fixed = [e for e in links.values() if m.body_weldid[e[0]] == 0]
  right = [links[f"link_right_arm_{i}"] for i in range(7)]
  torso = [links[f"link_torso_{i}"] for i in range(6)]
  left = [e for n, e in links.items() if n.startswith(("link_left_", "left_"))]
  head = [e for n, e in links.items() if n.startswith(("link_head_", "NECK_", "ego_"))]
  base = [e for n, e in links.items() if n == "base" or n.startswith("wheel_")]
  pairs = [
    (base + torso + left + head, right[2:] + hand, None),
    (right[:3], right[5:] + hand, None),
    (right[3:5], list(hand), None),
    (base + torso[:3], right[:2], None),
  ]
  if m.body_weldid[torso[5][0]]:
    pairs.append((base + torso[:2], left + head + torso[4:], None))
  return mobile, fixed, pairs


def torso_mesh_pairs(model):
  """The two shells interlock, so their whole-body convex envelopes overlap.

  These are the shell parts that can touch across torso_3 and torso_4 in a
  sweep of the active ranges. Keep the individual source hulls for this seam.
  """

  def geom(link, i):
    mesh_id = model.mesh(f"LINK_{link}_collision_{i}").id
    return int(np.flatnonzero(model.geom_dataid == mesh_id)[0])

  return [
    (geom(3, i), geom(5, j))
    for i, j in ((1, 0), (2, 0), (2, 1), (2, 6), (3, 0), (3, 3), (3, 6), (8, 0))
  ]


def torso_rows(model, data, pairs, add):
  segment = np.empty(6)
  for a, b in pairs:
    gap = mujoco.mj_geomDistance(model, data, a, b, 0.02, segment)
    if gap >= 0.02 or abs(gap) < 1e-10:
      continue
    normal = (segment[3:] - segment[:3]) / gap
    add(
      model.geom_bodyid[b],
      segment[3:],
      normal,
      gap,
      0.002,
      other=(model.geom_bodyid[a], segment[:3]),
      dist_max=0.02,
      horizon=0.15,
      what="torso",
    )
