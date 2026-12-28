"""Selection of carton, symmetry and pre-grasp for dex_carton_pile.py: numpy + MuJoCo only (no Isaac), so that it
runs the same inside the Arena container and on a recorded pile locally (scripts/dex_carton_pile_check.py).

Frames: ``T_bw`` maps the DB world to the RB base (the MuJoCo model frame of ``arm_kin.load("rb13")`` and of the
reach / carry controllers). A carton pose is its root pose (origin at the bottom centre, x along its 140 mm length).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

CENTRE = np.array([0.0, 0.0, 0.025])
HALF = np.array([0.07, 0.025, 0.025])
TOTE_C = (1.43, 1.28)
RIM_Z, FLOOR_Z = 1.08, 0.904


def sym(k: int) -> np.ndarray:
  """The carton's symmetry: k quarter turns about its long (x) axis through its centre. T_obs = T_measured @ sym(k)
  is the same box with its virtual bottom origin on another long face."""
  a = k * np.pi / 2
  R = np.round(np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]))
  S = np.eye(4)
  S[:3, :3], S[:3, 3] = R, CENTRE - R @ CENTRE
  return S


def centre_of(T: np.ndarray) -> np.ndarray:
  return T[:3, 3] + T[:3, :3] @ CENTRE


def lowest_z(T: np.ndarray) -> float:
  return min(float((T[:3, :3] @ np.array([sx * HALF[0], sy * HALF[1], sz]) + T[:3, 3])[2])
             for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, 0.05))


def in_tote(T: np.ndarray) -> bool:
  return abs(T[0, 3] - TOTE_C[0]) < 0.30 and abs(T[1, 3] - TOTE_C[1]) < 0.20 and T[2, 3] < RIM_Z + 0.02


@dataclass
class Limits:
  palm_above_floor: float = 0.020  # pre-grasp palm site above the tote floor (the single-carton bank: 0.02 above the support)
  ik_pos: float = 0.003
  ik_rot_deg: float = 2.0
  ik_grasp_pos: float = 0.005
  ik_grasp_rot_deg: float = 3.0
  clear_pre: float = 0.002  # hand + arm at the pre-grasp vs tote, scene and the other cartons [m]
  clear_target: float = 0.0  # and vs the target carton (the library's pre-grasps leave 1-2 mm to the curled ring finger)
  w_thumb: float = 20.0  # cost per metre of the thumb contact's distance from the carton's middle (0.017 m -> 0.34)
  clear_grasp: float = -0.002  # hand + arm at the grasp vs tote, scene and other cartons (the target excluded)


class Planner:
  def __init__(self, kin, reach, ctrl, lib: dict, world_boxes_base: list, T_bw: np.ndarray, q_ready: np.ndarray,
               limits: Limits | None = None):
    """``world_boxes_base``: tote and scene boxes in the base frame as (centre, half, R or None, name)."""
    self.kin, self.reach, self.ctrl, self.lib, self.T_bw, self.q_ready = kin, reach, ctrl, lib, T_bw, q_ready
    self.fixed = world_boxes_base
    self.lim = limits or Limits()
    self.lift = True  # null-space wrist / elbow raise of the pre-grasp posture (lift_posture)
    self.kd = mujoco.MjData(kin.model)

  # -- kinematics --------------------------------------------------------------------------------------------------
  def ik(self, T_goal, q0, iters=200):
    """Damped least squares on the kinematic model only (ranking, never commanded): (q, pos err, rot err)."""
    kin, d, site = self.kin, self.kd, self._site()
    m = kin.model
    q = np.asarray(q0, float).copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
      d.qpos[kin.arm_adr] = q
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      p, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
      ep = T_goal[:3, 3] - p
      Re = T_goal[:3, :3] @ R.T
      er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
      if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 2e-3:
        break
      mujoco.mj_jacSite(m, d, jp, jr, site)
      J = np.vstack([jp[:, kin.arm_dofs], jr[:, kin.arm_dofs]])
      dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, er]))
      q = np.clip(q + np.clip(dq, -0.2, 0.2), kin.arm_lower, kin.arm_upper)
    d.qpos[kin.arm_adr] = q
    mujoco.mj_kinematics(m, d)
    R = d.site_xmat[site].reshape(3, 3)
    rot = float(np.arccos(np.clip((np.trace(T_goal[:3, :3] @ R.T) - 1) / 2, -1, 1)))
    return q, float(np.linalg.norm(T_goal[:3, 3] - d.site_xpos[site])), rot

  def lift_posture(self, q, T_goal, bodies=("link_right_arm_5", "link_right_arm_4", "link_right_arm_3"), iters=120,
                   step=0.05):
    """Same palm pose, arm higher: null-space steps that raise the given bodies' origins (the forearm and wrist,
    which otherwise hang into the tote walls for these side-on pre-grasps), with the palm held by the task Jacobian.
    Kinematic model only."""
    kin, d, site = self.kin, self.kd, self._site()
    m = kin.model
    ids = [m.body(b).id for b in bodies]
    q = np.asarray(q, float).copy()
    jp, jr, jb = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
      d.qpos[kin.arm_adr] = q
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      p, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
      ep = T_goal[:3, 3] - p
      Re = T_goal[:3, :3] @ R.T
      er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
      mujoco.mj_jacSite(m, d, jp, jr, site)
      J = np.vstack([jp[:, kin.arm_dofs], jr[:, kin.arm_dofs]])
      Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
      g = np.zeros(len(q))
      for b in ids:
        mujoco.mj_jacBody(m, d, jb, None, b)
        g += jb[2, kin.arm_dofs]
      # Joint-limit room as a second, weak goal (keeps the posture off its limits).
      mid = 0.5 * (kin.arm_lower + kin.arm_upper)
      g -= 0.05 * (q - mid) / (kin.arm_upper - kin.arm_lower) ** 2
      null = (np.eye(len(q)) - Jp @ J) @ g
      dq = Jp @ np.concatenate([ep, er]) + step * null / max(1.0, float(np.linalg.norm(null)) / 0.5)
      q = np.clip(q + np.clip(dq, -0.1, 0.1), kin.arm_lower + 0.02, kin.arm_upper - 0.02)
    d.qpos[kin.arm_adr] = q
    mujoco.mj_kinematics(m, d)
    R = d.site_xmat[site].reshape(3, 3)
    rot = float(np.arccos(np.clip((np.trace(T_goal[:3, :3] @ R.T) - 1) / 2, -1, 1)))
    return q, float(np.linalg.norm(T_goal[:3, 3] - d.site_xpos[site])), rot

  def _site(self):
    from tpg.robot import xarm6_wuji as rw

    return self.kin.model.site(rw.PALM_SITE).id

  # -- geometry ----------------------------------------------------------------------------------------------------
  def carton_box(self, T_world, name):
    T = self.T_bw @ T_world
    return (centre_of(T), HALF, T[:3, :3], name)

  def clearance(self, qa, qh, boxes, near_c, radius=0.6):
    """Smallest gap [m] of the hand and arm point sets to the boxes near ``near_c``, and its pair."""
    from tpg.reach.controller import _oriented_box_distance

    self.ctrl._set(qa, qh)
    near = [b for b in boxes if np.linalg.norm(np.asarray(b[0]) - near_c) < radius + float(np.max(b[1]))]
    entries = self.reach.hand_points + self.reach.arm_points
    if not near or not entries:
      return np.inf, ""
    # A box SDF is 1-Lipschitz. The distance at the point cloud's centre minus its
    # enclosing radius is a lower bound, even inside the box. Evaluate the original
    # exact kernel only for pairs that can still win, including ties in input order.
    clouds = [self.reach._world_points(e) for e in entries]
    centres = np.array([np.asarray(pts).mean(axis=0) for _, pts, _ in clouds])
    radii = np.array([r + np.linalg.norm(np.asarray(pts)-c, axis=1).max()
                      for (_, pts, r), c in zip(clouds, centres, strict=True)])
    rotations = np.array([b[2] if b[2] is not None else np.eye(3) for b in near]).reshape(-1, 3, 3)
    delta = centres[:, None, :] - np.array([b[0] for b in near])
    local = np.einsum("ijk,jkl->ijl", delta, rotations)
    q = np.abs(local) - np.array([b[1] for b in near])
    lower = (np.linalg.norm(np.maximum(q, 0.), axis=2) + np.minimum(q.max(axis=2), 0.)
             - radii[:, None]).ravel()
    best, winner, pair = np.inf, len(lower), ""
    for offset in np.argsort(lower):
      if lower[offset] > best + 1e-10:
        break
      i, j = divmod(int(offset), len(near))
      body, pts, r = clouds[i]
      box = near[j]
      dist = float(_oriented_box_distance(pts, box)[0]) - r
      if dist < best or (dist == best and offset < winner):
        best, winner = dist, offset
        pair = f"{self.kin.model.body(body).name} vs {box[3]}"
    return best, pair

  # -- selection ---------------------------------------------------------------------------------------------------
  def select(self, poses_world: dict, tried=frozenset(), keep_rejected: int = 0, *, interrupt=None):
    """Every (carton in the tote, symmetry, candidate), scored. Returns (cartons in the tote, ranked options best
    first, rejection counts, examples of rejected options with their reason (up to ``keep_rejected``))."""
    lim, lib = self.lim, self.lib
    left = [n for n, T in poses_world.items() if in_tote(T)]
    rej = dict(tried=0, palm_below_floor=0, ik_pre=0, ik_grasp=0, clear_target=0, clear_pre=0, clear_grasp=0)
    examples, ranked = [], []
    for nm in left:
      T_w = poses_world[nm]
      others = [self.carton_box(poses_world[o], f"carton_{o[-3:]}") for o in left if o != nm]
      target = self.carton_box(T_w, "target")
      centre_b = centre_of(self.T_bw @ T_w)
      for k in range(4):
        T_o = self.T_bw @ T_w @ sym(k)
        for i in range(len(lib["T_pre"])):
          # In a live session a confirmed 3-point choice supersedes this search.
          if interrupt is not None and interrupt():
            return None
          if (nm, k, i) in tried:
            rej["tried"] += 1
            continue
          T_pre, T_g = T_o @ lib["T_pre"][i], T_o @ lib["T_grasp"][i]
          info = dict(carton=nm, sym=k, idx=i)
          if T_pre[2, 3] < FLOOR_Z + lim.palm_above_floor:
            rej["palm_below_floor"] += 1
            continue
          q, ep, er = self.ik(T_pre, self.q_ready)
          if ep > lim.ik_pos or er > np.radians(lim.ik_rot_deg):
            rej["ik_pre"] += 1
            continue
          if self.lift:
            q2, ep2, er2 = self.lift_posture(q, T_pre)
            if ep2 <= lim.ik_pos and er2 <= np.radians(lim.ik_rot_deg):
              q = q2
          qg, epg, erg = self.ik(T_g, q)
          if epg > lim.ik_grasp_pos or erg > np.radians(lim.ik_grasp_rot_deg):
            rej["ik_grasp"] += 1
            continue
          d_pre, p_pre = self.clearance(q, lib["q_pre"][i], self.fixed + others, centre_b)
          d_t, p_t = self.clearance(q, lib["q_pre"][i], [target], centre_b)
          if d_t < lim.clear_target:
            rej["clear_target"] += 1
            if len(examples) < keep_rejected:
              examples.append(dict(info, reason="clear_target", mm=1e3 * d_t, pair=p_t))
            continue
          if d_pre < lim.clear_pre:
            rej["clear_pre"] += 1
            if len(examples) < keep_rejected:
              examples.append(dict(info, reason="clear_pre", mm=1e3 * d_pre, pair=p_pre))
            continue
          d_g, p_g = self.clearance(qg, lib["q_grasp"][i], self.fixed + others, centre_b)
          if d_g < lim.clear_grasp:
            rej["clear_grasp"] += 1
            if len(examples) < keep_rejected:
              examples.append(dict(info, reason="clear_grasp", mm=1e3 * d_g, pair=p_g))
            continue
          room = float(np.min(np.minimum(q - self.kin.arm_lower, self.kin.arm_upper - q)))
          travel = float(np.abs(q - self.q_ready).sum())
          # Thumb contact near the middle of the carton's length preferred when the rest is similar (off centre,
          # gravity turns the carton about the pinch: s21 smoke a02, thumb 17 mm off, slid out at extraction).
          thumb_x = float(lib["contact_point"][i, 0, 0]) if "contact_point" in lib else 0.0
          cost = (travel - 2.0 * min(room, 0.3) + 20.0 * max(0.0, 0.02 - d_pre) + 20.0 * max(0.0, 0.01 - d_g)
                  - 10.0 * (centre_b[2] - FLOOR_Z) + lim.w_thumb * abs(thumb_x))
          ranked.append(dict(info, cost=cost, travel=travel, room=room, clear_pre_mm=1e3 * d_pre, clear_pre_pair=p_pre, clear_target_mm=1e3 * d_t,
                             clear_grasp_mm=1e3 * d_g, clear_grasp_pair=p_g, centre_z=float(centre_b[2]),
                             up=float(T_w[2, 2]), palm_z=float(T_pre[2, 3]), thumb_x_mm=1e3 * thumb_x, q_ik=q.tolist()))
    ranked.sort(key=lambda r: r["cost"])
    return left, ranked, rej, examples
