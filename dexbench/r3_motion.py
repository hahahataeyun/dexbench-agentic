"""Optional smooth cruise speeds for the primary RB13 shelf moves.

The profile only changes desired linear and angular speeds before the carry QP.
For passes it returns to the original limits at the 30 mm waypoint tolerance.
For fine goals it restores the original approach field inside its 50 mm decay
distance. Corrections, retries and the final set-down keep their original limits.
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace

# Multipliers and nominal cruise ceilings (m/s, rad/s) at operator speed 1x.
# The angular and linear gains stay similar so a long turn and translation
# progress together. The short shelf insertion gets only a small boost.
_PROFILES = {
  "gentle": ((1.35, 0.045, 0.12), (1.50, 0.075, 0.18), (1.35, 0.045, 0.15), (1.10, 0.035, 0.12)),
  "natural": ((1.65, 0.050, 0.12), (2.00, 0.100, 0.24), (1.80, 0.060, 0.20), (1.25, 0.040, 0.15)),
}


def mode(name):
  if name in ("", "off"):
    return None
  if name not in ("moderate", "transit") and name not in _PROFILES:
    raise ValueError("TPG_R3_MOTION must be off, moderate, gentle, natural or transit")
  return name


def correction(aim, goal, residual):
  """Bound closed-loop fine corrections, including their accumulated offset.

  A failed 300 mm approach cannot be repaired by adding 300 mm to the
  command. In that case the caller must stop or replan the approach.
  """
  import numpy as np

  goal = np.asarray(goal, float)
  d = float(np.linalg.norm(residual))
  if not math.isfinite(d) or d > .050:
    return None
  offset = np.asarray(aim, float) - goal - np.asarray(residual) * min(1., .020 / max(d, 1e-9))
  return goal + offset * min(1., .035 / max(float(np.linalg.norm(offset)), 1e-9))


def roll_cost(current, desired, finger_z, object_bottom, ik_cost):
  """Prefer a supported shelf pose without rolling the load in the fingers.

  The carton has four equivalent long sides. A reachable IK solution may
  require the hand to pass through the board before the carton reaches it.
  All positions are in metres and the two rotations share a base frame.
  """
  import numpy as np

  turn = math.acos(float(np.clip((np.sum(np.asarray(current)*desired)-1.)*.5, -1., 1.)))
  height = float(finger_z - object_bottom)
  # 5 mm short of the preferred clearance costs a quarter-turn. Once
  # above the board there is no incentive to raise the fingers further.
  return float(ik_cost + .32 * turn + 100. * max(0., .003 - height))


def shelf_side_cost(centre, palm, outward):
  """Penalise putting the wrist behind the load in a one-sided shelf opening.

  All inputs share the same frame. Use the palm origin, which is rigidly
  defined by the current grasp even before solving for an arm posture.
  There is no reward for reaching farther out once the knuckles are clear.
  """
  import numpy as np

  points = np.asarray([centre, palm, outward], dtype=float)
  if points.shape != (3, 3) or not np.isfinite(points).all():
    raise ValueError("Expected finite 3D points and an outward direction")
  magnitude = float(np.linalg.norm(outward))
  if magnitude < 1e-6:
    raise ValueError("Missing shelf normal")
  gap = float((points[1] - points[0]) @ points[2]) / magnitude
  return 80. * max(.025 - gap, 0.), gap


def shelf_rank(hand_gap, palm_offset, score):
  """Prefer an unobstructed placement over a short path to an unusable pose."""
  if not all(math.isfinite(x) for x in (hand_gap, palm_offset, score)):
    raise ValueError("Invalid shelf clearance or IK cost")
  return hand_gap < 0., palm_offset < 0., score


def turn_with_arm(start, end, base, current, desired, *, radius=.40):
  """Route an almost half-turn in the same direction as the arm sweep.

  If the shortest object spin and the arm's azimuth change are nearly
  opposite, the wrist can exhaust its range before the object clears
  the torso. Split the equivalent turn at an intermediate *object* pose.
  Use a level world frame for positions and any z-up frame for rotations.
  """
  import numpy as np
  from scipy.spatial.transform import Rotation

  xyz = np.asarray([start, end, base], float)
  R, goal = np.asarray(current, float), np.asarray(desired, float)
  if (xyz.shape != (3, 3) or R.shape != (3, 3) or goal.shape != (3, 3)
      or not np.isfinite(xyz).all() or not np.isfinite([R, goal]).all()
      or not .25 <= radius <= .55):
    raise ValueError("Expected two finite poses, a base and a valid turn radius")
  a, b = xyz[:2, :2] - xyz[2, :2]
  if min(np.linalg.norm(a), np.linalg.norm(b)) < .10:
    return None
  a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
  sweep = math.atan2(a[0]*b[1] - a[1]*b[0], a @ b)
  relative = Rotation.from_matrix(goal @ R.T)
  _, _, z, w = relative.as_quat()
  if math.hypot(z, w) < .5 or np.linalg.norm(a + b) < .10:
    return None
  twist = math.remainder(2.*math.atan2(z, w), 2.*math.pi)
  if abs(twist) < math.radians(120) or abs(twist - sweep) < math.radians(240):
    return None
  # Apply half the required tilt around the payload and half of the
  # longer yaw. The original final orientation remains unchanged.
  spin = twist + math.copysign(2.*math.pi, sweep)
  tilt = Rotation.from_euler("z", -spin) * relative
  half = Rotation.from_euler("z", .5*spin) * Rotation.from_rotvec(.5*tilt.as_rotvec())
  point = xyz[:2].mean(0)
  point[:2] = xyz[2, :2] + radius * (a + b) / np.linalg.norm(a + b)
  return point.tolist(), half.as_matrix() @ R, math.degrees(spin)


def shoulder_at_limit(joint_names, limits):
  """Check the shoulder in a move summary, which uses one-based indices.

  An isolated wrist or torso limit is common part-way through a turn.
  The shoulder controls the elbow height. Keeping that soft preference
  at a shoulder stop can prevent the second half of the turn entirely.
  """
  return any(i in limits for i, name in enumerate(joint_names, 1)
             if name in ("right_arm_0", "right_arm_1", "right_arm_2"))


def _blend(x):
  t = min(1., max(0., x))
  return t**3 * (10. + t * (-15. + 6. * t))


@dataclass
class Cruise:
  speed: float
  turn: float
  base_speed: float
  base_turn: float
  settle: float
  elapsed: float = 0.

  def __call__(self, remaining, v_max, w_max, period):
    # v_max and w_max already include Mover's live speed multiplier. Allow more
    # braking distance at higher speeds. Use simulated time, unaffected by pauses.
    self.elapsed += period
    ramp = _blend(self.elapsed / 0.75)
    brake = _blend((remaining - self.settle) / max(0.04, 1.4 * v_max))
    blend = ramp * brake
    v = v_max * (1. - (1. - blend) * (1. - self.base_speed / self.speed))
    w = w_max * (1. - (1. - blend) * (1. - self.base_turn / self.turn))
    return v, w

  @contextmanager
  def apply(self, mover):
    original = mover.params
    saved_params, saved_hook = mover.ctrl.p, mover.ctrl.motion_hook
    mover.params = replace(original, w_max=self.turn)
    mover.ctrl.motion_hook = self
    try:
      yield self.speed
    finally:
      mover.ctrl.p, mover.ctrl.motion_hook = saved_params, saved_hook
      mover.params = original


def profile(name, index, count, fine, speed, turn, delta_x):
  """Return one fresh envelope per main goal, with no state carried into recovery."""
  if not name or index == count - 1:
    return None
  if not all(math.isfinite(x) and x > 0 for x in (speed, turn, delta_x)):
    raise ValueError("Expected positive finite carry limits")
  if name == "moderate":
    # Change only translation on the long pass to the shelf. Keep the original
    # lift, turn, shelf approach and insertion caps, including on the longer route.
    if index != 1 or fine or speed >= 0.056:
      return None
    return Cruise(min(1.12 * speed, 0.056), turn, speed, turn, 0.03)
  segment = 3 if index == count - 2 else min(index, 2)
  if name == "transit":
    # Speed up only free passes. Retain natural's extraction, precise
    # shelf approach, insertion and braking targets.
    if not fine and segment in (1, 2):
      return Cruise(max(speed, min(speed * 2.5, .125)), max(turn, min(turn * 2.5, .30)),
                    speed, turn, .03)
    name = "natural"
  gain, max_speed, max_turn = _PROFILES[name][segment]
  # Preserve any explicitly configured faster speed without increasing it further.
  v = max(speed, min(speed * gain, max_speed))
  w = max(turn, min(turn * gain, max_turn))
  return Cruise(v, w, speed, turn, delta_x if fine else 0.03)


def yaw_only(current, final, half, height):
  """Align long-axis heading about world Z, retaining the measured direction of gravity.

  Both rotations use the level robot base. Fall back to normal placement orientation if
  the heading is undefined or the tilted box would have under 10 mm shelf clearance
  at the lowest approach waypoint.
  """
  import numpy as np

  if np.linalg.norm(current[:2, 0]) < 1e-6 or np.abs(current[2]) @ half > height - .010:
    return None
  angle = math.atan2(final[1, 0], final[0, 0]) - math.atan2(current[1, 0], current[0, 0])
  c, s = math.cos(angle), math.sin(angle)
  return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ current


def ready_pose(spec, clear_tote):
  """Keep the right upper arm and forearm clear of the R3 tote at the initial reset."""
  q = spec.ready_arm.copy()
  if clear_tote == "near":
    # Four principal joint changes around the measured, contact-deflected
    # ready pose. On R3 the closest right arm mesh clears the tote by 2.84 mm.
    for joint, offset in (("torso_0", -.027), ("torso_4", -.004), ("right_arm_1", .009), ("right_arm_2", .003)):
      q[spec.arm_joints.index(joint)] += offset
  elif clear_tote in (True, "1"):
    # The compiled Newton meshes leave 6.55 mm here. The unmodified target
    # intersects the tote, deflecting torso_0 by ~23 mrad while settling.
    q[spec.arm_joints.index("torso_0")] -= .036
  elif clear_tote not in (False, "0"):
    raise ValueError("TPG_R3_CLEAR_READY must be 0, 1 or near")
  return q


def ready_poses(spec, mode):
  """Return the reset configuration and the virtual seed used solely to rank and solve candidate IK."""
  physical = ready_pose(spec, mode)
  return physical, spec.ready_arm.copy() if mode == "near" else physical.copy()


def south_wall(model, T_wb):
  """Recover the south wall's supporting face from Newton's compiled world-space mesh.

  Only the actual interior face is used for clearance. Fit the enclosing OBB
  behind it so its other faces also cover every mesh vertex. Reject layouts
  with an ambiguous wall or a different robot/world coordinate convention.
  """
  import mujoco
  import numpy as np

  if model is None:
    raise ValueError("TPG_R3_WALL requires the compiled Newton mj_model")
  walls = [i for i in range(model.ngeom) if "/Wall_S/" in model.geom(i).name
           and (model.geom_contype[i] or model.geom_conaffinity[i])]
  bases = [i for i in range(model.nbody) if model.body(i).name.endswith("_Robot_Geometry_base")]
  if len(walls) != 1 or len(bases) != 1:
    raise ValueError(f"Expected one Wall_S collision shape and one robot base, got {walls}, {bases}")
  g, b = walls[0], bases[0]
  if model.geom_bodyid[g] != 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
    raise ValueError("Wall_S must be a static world collision mesh")

  def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)

  root = np.eye(4)
  root[:3, :3], root[:3, 3] = rotation(model.body_quat[b]), model.body_pos[b]
  if model.body_parentid[b] or model.body_jntnum[b] or not np.allclose(root, T_wb, atol=1e-3, rtol=0):
    raise ValueError("Newton robot base transform differs from the measured world pose")
  mesh = model.geom_dataid[g]
  v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
  points = model.mesh_vert[v:v + model.mesh_vertnum[mesh]] @ rotation(model.geom_quat[g]).T + model.geom_pos[g]
  faces = model.mesh_face[f:f + model.mesh_facenum[mesh]]
  a, c, d = points[faces].transpose(1, 0, 2)
  normals = np.cross(c - a, d - a)
  areas = np.linalg.norm(normals, axis=1) / 2
  # A broad face towards the robot (world +Y), not a bevel or a decorative triangle.
  candidates = np.flatnonzero((areas > 0) & (normals[:, 1] > .98 * 2 * areas))
  if not len(candidates):
    raise ValueError("Missing Wall_S interior face towards +Y")
  face = candidates[np.argmax(areas[candidates])]
  normal = normals[face] / (2 * areas[face])
  x = np.cross(normal, [0., 0., 1.])
  x /= np.linalg.norm(x)
  rot = np.column_stack((x, normal, np.cross(x, normal)))
  local = points @ rot
  lo, hi = local.min(0), local.max(0)
  width, thickness, height = hi - lo
  base = root[:3, 3] @ rot
  if not (width > 1 and height > 1 and 0 < thickness < .5
          and areas[face] >= .1 * width * height and hi[1] - a[face] @ normal < 1e-5
          and base[1] > hi[1] and lo[0] < base[0] < hi[0]):
    raise ValueError("Wall_S has no broad supporting face towards this robot base")
  return dict(name="wall_s", centre=rot @ ((lo + hi) / 2), half=(hi - lo) / 2,
              rot=rot, margin=.012, object_margin=.010)


class LeftWall:
  """Check the welded left hand's exact collision-mesh support along its short servo sweep."""

  def __init__(self, ctrl, T_bw, wall):
    import mujoco
    import numpy as np

    self.margin = wall["margin"]
    self.normal = T_bw[:3, :3] @ wall["rot"][:, 1]
    self.offset = self.normal @ (T_bw[:3, :3] @ wall["centre"] + T_bw[:3, 3]) + wall["half"][1]
    self.m = m = ctrl.m
    self.d = d = mujoco.MjData(m)
    mujoco.mj_fwdPosition(m, d)
    self.body = b = m.body("left_wrist").id
    vertices = []
    for i in np.flatnonzero(m.geom_contype):
      body = m.geom_bodyid[i]
      if not m.body(body).name.startswith("left_"):
        continue
      if m.body_weldid[body] != m.body_weldid[b] or m.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError("Expected a welded left hand with collision meshes")
      j = m.geom_dataid[i]
      start = m.mesh_vertadr[j]
      v = m.mesh_vert[start:start + m.mesh_vertnum[j]]
      vertices.append(v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
    self.points = (np.vstack(vertices) - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
    self.arm_adr, self.arm_dof = ctrl.arm_adr, ctrl.arm_dof
    self.measured = None

  def support(self, q):
    import mujoco
    import numpy as np

    d, m, b = self.d, self.m, self.body
    d.qpos[self.arm_adr] = q
    mujoco.mj_kinematics(m, d)
    rotation = d.xmat[b].reshape(3, 3)
    point = rotation @ self.points[np.argmin(self.points @ (rotation.T @ self.normal))] + d.xpos[b]
    return float(point @ self.normal - self.offset), point

  def __call__(self, command):
    import mujoco
    import numpy as np

    start = command if self.measured is None else self.measured
    for q in (start, .5 * (start + command), command):
      gap, point = self.support(q)
      if gap < .06:
        mujoco.mj_comPos(self.m, self.d)
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jac, None, point, self.body)
        yield self.normal @ jac[:, self.arm_dof], gap, self.margin, "left hand vs wall_s"
