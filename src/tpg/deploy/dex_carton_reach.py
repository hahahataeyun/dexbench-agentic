"""Dexonomy R3 carton PoC: QP approach of the RB-Y1M (rb13: right arm + torso) with the right Wuji Hand 1 to a
pre-grasp of a single carton (``dexbench_r3t2``, 14 x 5 x 5 cm, mesh origin at its bottom centre) standing on a
support, in CPU MuJoCo.

Everything here runs through real commands: the arm and torso joints follow the carry QP (``tpg.deploy.move.Mover``,
the empty palm as the controlled frame, the support and the carton as obstacles) from the ready posture, and the
fingers are ramped to the candidate's ``q_pre`` by position targets. Nothing is teleported; inverse kinematics is
used only to rank candidates before any command is sent.

Interface (fixed, shared with the RL agent that grasps and lifts from the bank):

* ``make_world(seed=0)`` -> ``SimWorld`` with the bank's configuration (``TPG_ROBOT=rb13``, ``SUPPORT`` box).
* Candidates (``weights/dex_carton.npz``): ``T_pre`` (N, 4, 4) the palm site's pose in the carton frame
  (``T_world_palm = T_world_object @ T_pre``; the carton frame's origin is its bottom centre), ``q_pre`` (N, 20)
  absolute hand joints [rad]; ``T_grasp`` / ``q_grasp`` / ``T_squeeze`` / ``q_squeeze`` / ``anchor`` are not used here.
* Arm commands carry a gravity feed-forward (``Approach.gravity_ff``): the position sent is the QP's target plus
  ``qfrc_bias / kp``. A bank row's ``qa`` is the last command actually sent, ``qa_target`` the QP's target.
* Robot-support and robot-carton contacts are checked on every tick of the approach; a row has none at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROBOT = "rb13"
OBJECT = "dexbench_r3t2"
# Support (a table) in the RB base / model frame: top at z = 0.80, near edge at x = 0.30 (clear of the torso).
TABLE_TOP = 0.80
SUPPORT = ((0.70, -0.30, TABLE_TOP - 0.02), (0.40, 0.45, 0.02))
CARTON_XY = (0.45, -0.30)  # default carton centre on the support
CANDIDATES = Path(__file__).resolve().parents[3] / "weights" / "dex_carton.npz"


def _robot_env() -> None:
  robot = os.environ.get("TPG_ROBOT")
  if robot is None:
    os.environ["TPG_ROBOT"] = ROBOT
  elif robot != ROBOT:
    raise RuntimeError(f"dex_carton_reach needs TPG_ROBOT={ROBOT}, got {robot}")


def make_world(seed: int = 0, hand_model: str = "legacy"):
  """The bank's simulation: RB-Y1M rb13 + right Wuji Hand 1, the carton, one support box."""
  _robot_env()
  from tpg.deploy.sim_backend import SimWorld
  from tpg.objects import ycb

  return SimWorld(ycb.load(OBJECT), boxes=(SUPPORT,), seed=seed, hand_model=hand_model)


def carton_pose(x: float, y: float, yaw: float, lift: float = 0.0005) -> np.ndarray:
  """Carton standing on the support (mesh origin = bottom centre) at (x, y), turned by ``yaw``."""
  c, s = np.cos(yaw), np.sin(yaw)
  T = np.eye(4)
  T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
  T[:3, 3] = (x, y, TABLE_TOP + lift)
  return T


def ready_state():
  """(q_arm ready posture, q_hand open) of rb13."""
  _robot_env()
  from tpg.deploy import arm_kin
  from tpg.robot import xarm6_wuji as rw

  lo, hi = rw.hand_soft_limits()
  return np.asarray(arm_kin.load(ROBOT).ready_arm, float).copy(), np.clip(np.zeros(20), lo, hi)


def reset_world(world, T_obj: np.ndarray, settle: float = 0.3) -> None:
  """Robot at ready with the hand open, carton at ``T_obj``; a short settle under constant commands."""
  q_arm, q_hand = ready_state()
  world.set_state(q_arm, q_hand, T_obj)
  for _ in range(int(settle / world.dt)):  # with the gravity feed-forward of ``CartonReach.gravity_ff``
    ff = world.data.qfrc_bias[world.arm_dof] / world.model.actuator_gainprm[world.arm_act, 0]
    world.command(q_arm + ff, q_hand)


def file_sha256(path) -> str:
  import hashlib

  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_candidates(path: Path | str | None = None) -> tuple[dict, str, str]:
  """The candidate library (``weights/dex_carton.npz``): (arrays, path, sha256 of the file read)."""
  p = Path(path) if path else CANDIDATES
  raw = p.read_bytes()
  import hashlib
  import io

  with np.load(io.BytesIO(raw)) as d:
    arrays = {k: d[k] for k in d.files}
  for k in ("T_pre", "q_pre"):
    if k not in arrays:
      raise ValueError(f"{p}: no {k}")
  return arrays, str(p), hashlib.sha256(raw).hexdigest()


def _rotvec_norm(R: np.ndarray) -> float:
  return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


@dataclass
class Approach:
  """Settings of one approach (all in metres, seconds, radians)."""

  standoff: float = 0.08  # back-off from T_pre, away from the carton centre, for the first (coarse) move
  finger_time: float = 0.6  # ramp of the fingers to q_pre at the ready posture
  margin_far: float = 0.015  # carton box margin during the coarse move
  margin_near: float = 0.002  # and during the final move
  support_margin: float = 0.008
  speed_far: float = 0.25
  speed_near: float = 0.06
  timeout_far: float = 8.0
  timeout_near: float = 5.0
  hold: float = 0.15  # still at the end, before the snapshot
  corrections: int = 2  # re-aims of the final move by the measured palm error
  gravity_ff: bool = True  # arm command = target + qfrc_bias / kp (the position servo's steady-state sag)
  allow_carton_touch: bool = False  # any robot-carton contact on the way fails the approach
  pos_tol: float = 0.005  # success: palm site within this of T_pre
  rot_tol: float = np.radians(3.0)
  carton_tol: float = 0.003  # and the carton moved less than this
  traj_every: int = 2  # keep every n-th tick of qpos
  extra: dict = field(default_factory=dict)


class CartonReach:
  """One world, one reach model; runs approaches from a restored start state."""

  def __init__(self, world=None, approach: Approach | None = None):
    from tpg.heatmap.runtime import for_asset
    from tpg.reach.controller import ReachController

    self.w = world if world is not None else make_world()
    self.a = approach or Approach()
    self.reach = ReachController(self.w.asset, for_asset(self.w.asset))
    m = self.w.model
    from tpg.robot import xarm6_wuji as rw

    # Robot geoms (the subtree of the RB root body) and the others (support, carton, ground).
    palm_root = m.body_rootid[m.body(rw.PALM_BODY).id]
    self.robot_geom = m.body_rootid[m.geom_bodyid] == palm_root
    self.object_geom = m.geom_bodyid == self.w.object_body
    self.support_geom = np.array([m.geom(g).name.startswith("obstacle_") for g in range(m.ngeom)])
    from tpg.deploy import arm_kin

    self.kin = arm_kin.load(ROBOT)
    self._kd = mujoco.MjData(self.kin.model)
    self._ksite = self.kin.model.site(rw.PALM_SITE).id

  # -- checks ------------------------------------------------------------------------------------
  def contacts(self) -> dict:
    """Robot contacts now: with the support / ground, with the carton, between robot parts (not hand-internal)."""
    d, m = self.w.data, self.w.model
    out = {"support": 0, "carton": 0, "other": 0}
    for c in d.contact[: d.ncon]:
      g1, g2 = c.geom1, c.geom2
      r1, r2 = self.robot_geom[g1], self.robot_geom[g2]
      if not (r1 or r2):
        continue
      other = g2 if r1 else g1
      if r1 and r2:
        out["other"] += 1
      elif self.object_geom[other]:
        out["carton"] += 1
      else:
        out["support"] += 1
    del m
    return out

  def gravity_ff(self) -> np.ndarray:
    """Arm position offset that cancels the bias force (gravity, Coriolis) at the current state for the position
    actuators: qfrc_bias[arm dofs] / kp."""
    w = self.w
    return w.data.qfrc_bias[w.arm_dof] / w.model.actuator_gainprm[w.arm_act, 0]

  def palm_world(self) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = self.w.data.site_xmat[self.w.palm].reshape(3, 3)
    T[:3, 3] = self.w.data.site_xpos[self.w.palm]
    return T

  def ik_rank(self, T_goal: np.ndarray, q0: np.ndarray, iters: int = 200) -> tuple[np.ndarray, float, float]:
    """Damped least squares on the kinematic model only (ranking, never commanded). (q, pos err, rot err)."""
    kin, d, site = self.kin, self._kd, self._ksite
    m = kin.model
    q = q0.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    lo, hi = kin.arm_lower, kin.arm_upper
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
      q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
    d.qpos[kin.arm_adr] = q
    mujoco.mj_kinematics(m, d)
    R = d.site_xmat[site].reshape(3, 3)
    return q, float(np.linalg.norm(T_goal[:3, 3] - d.site_xpos[site])), _rotvec_norm(T_goal[:3, :3] @ R.T)

  def rank(self, cands: dict, T_obj: np.ndarray, top: int = 6) -> list[dict]:
    """Score every candidate for this carton pose: palm above the support, IK reachable from ready, joint travel
    and joint-limit room. Returns the feasible ones, best first, with the reasons of the others counted."""
    q_ready, _ = ready_state()
    lo, hi = self.kin.arm_lower, self.kin.arm_upper
    out = []
    self.reject = {"below_support": 0, "ik": 0}
    for i in range(len(cands["T_pre"])):
      T_pre_w = T_obj @ cands["T_pre"][i]
      if T_pre_w[2, 3] < TABLE_TOP + 0.02:
        self.reject["below_support"] += 1
        continue
      q, ep, er = self.ik_rank(T_pre_w, q_ready)
      if ep > 0.003 or er > np.radians(2.0):
        self.reject["ik"] += 1
        continue
      room = float(np.min(np.minimum(q - lo, hi - q)))
      cost = float(np.abs(q - q_ready).sum()) - 2.0 * min(room, 0.3)
      out.append(dict(idx=i, cost=cost, travel=float(np.abs(q - q_ready).sum()), room=room))
    out.sort(key=lambda r: r["cost"])
    return out[:top]

  # -- execution ---------------------------------------------------------------------------------
  def standoff_pose(self, T_pre_w: np.ndarray, T_obj: np.ndarray) -> np.ndarray:
    centre = T_obj[:3, :3] @ np.array([0, 0, 0.025]) + T_obj[:3, 3]
    away = T_pre_w[:3, 3] - centre
    away = away / max(np.linalg.norm(away), 1e-6)
    T = T_pre_w.copy()
    T[:3, 3] = T_pre_w[:3, 3] + self.a.standoff * away
    T[2, 3] = max(T[2, 3], TABLE_TOP + 0.04)
    return T

  def run(self, start: dict, T_obj: np.ndarray, T_pre: np.ndarray, q_pre: np.ndarray) -> dict:
    """From ``start`` (a snapshot at ready): fingers to ``q_pre``, then the QP to the standoff and to ``T_pre``
    (carton frame). Returns the outcome with the final snapshot and last commands, and the qpos trajectory."""
    from tpg.deploy.move import Mover
    from tpg.reach.carry import Box, CarryParams

    a, w = self.a, self.w
    w.restore(start)
    traj = []
    k = [0]
    orig_command = w.command

    log = {"support": [], "carton": [], "other": []}  # ticks with robot contacts (other: robot-robot), whole approach
    sent = [None]

    def command(qa, qh):  # gravity feed-forward, then record contacts and the trajectory
      qa = np.asarray(qa, float)
      cmd = qa + (self.gravity_ff() if a.gravity_ff else 0.0)
      sent[0] = cmd
      orig_command(cmd, qh)
      k[0] += 1
      c = self.contacts()
      for key in log:
        if c[key]:
          log[key].append(k[0])
      if k[0] % a.traj_every == 0:
        traj.append(w.data.qpos.copy())

    w.command = command
    try:
      q_arm, q_hand, _ = w.read()
      qa = q_arm.copy()
      rest = w.snapshot()["target"]
      qh0 = np.asarray(rest, float)
      n = max(int(a.finger_time / w.dt), 1)
      for i in range(n):
        s = 0.5 * (1.0 - np.cos(np.pi * (i + 1) / n))
        w.command(qa, qh0 + s * (q_pre - qh0))
      c_ready = self.contacts()
      T_pre_w = T_obj @ T_pre
      R_obj = tuple(T_obj[:3, :3].ravel())
      centre = tuple(T_obj[:3, :3] @ np.array([0, 0, 0.025]) + T_obj[:3, 3])
      support = Box(SUPPORT[0], SUPPORT[1], a.support_margin, 0.005, "support")

      def carton(margin):
        return Box(centre, (0.07, 0.025, 0.025), margin, 0.005, "carton", R_obj)

      mover = Mover(w, self.reach, [support, carton(a.margin_far)], CarryParams(), log=lambda *x: None)
      mover.qa, mover.qh = qa.copy(), np.asarray(q_pre, float).copy()
      T_far = self.standoff_pose(T_pre_w, T_obj)
      r1 = mover.move(T_far, speed=a.speed_far, tol=0.01, rot_tol=0.05, timeout=a.timeout_far)
      r2 = None
      if r1.reached:
        mover.set_boxes([support, carton(a.margin_near)])
        r2 = mover.move(T_pre_w, speed=a.speed_near, fine=True, tol=0.002, rot_tol=0.017, timeout=a.timeout_near)
      for _ in range(int(a.hold / w.dt)):
        w.command(mover.qa, mover.qh)
      # The commanded arm settles a few mm off the QP's (commanded) palm pose under load: aim the goal by the
      # measured error and move again, at most ``corrections`` times.
      corrections = 0
      T_palm = self.palm_world()
      T_aim = T_pre_w.copy()
      while (r2 is not None and r2.reached and corrections < a.corrections
             and np.linalg.norm(T_palm[:3, 3] - T_pre_w[:3, 3]) >= 0.6 * a.pos_tol):
        T_aim[:3, 3] += T_pre_w[:3, 3] - T_palm[:3, 3]
        r2 = mover.move(T_aim, speed=a.speed_near, fine=True, tol=0.0015, rot_tol=0.017, timeout=2.0)
        for _ in range(int(a.hold / w.dt)):
          w.command(mover.qa, mover.qh)
        corrections += 1
        T_palm = self.palm_world()
      pos_err = float(np.linalg.norm(T_palm[:3, 3] - T_pre_w[:3, 3]))
      rot_err = _rotvec_norm(T_pre_w[:3, :3].T @ T_palm[:3, :3])
      T_now = w.object_pose()
      moved = float(np.linalg.norm(T_now[:3, 3] - T_obj[:3, 3]))
      c_end = self.contacts()
      touched = {key: len(v) for key, v in log.items()}
      ok = (r1.reached and r2 is not None and pos_err < a.pos_tol and rot_err < a.rot_tol and moved < a.carton_tol
            and c_end["support"] + c_end["carton"] == 0 and touched["support"] == 0 and touched["other"] == 0
            and (touched["carton"] == 0 or a.allow_carton_touch))
      if ok:
        reason = "ok"
      elif not r1.reached:
        reason = f"standoff:{'stalled' if r1.stalled else 'timeout'}:{r1.closest}"
      elif r2 is None or not r2.reached:
        reason = f"final:{'stalled' if r2 and r2.stalled else 'timeout'}:{r2.closest if r2 else ''}"
      elif moved >= a.carton_tol:
        reason = "carton_moved"
      elif c_end["support"] + c_end["carton"]:
        reason = "contact_at_handoff"
      elif touched["support"]:
        reason = "support_contact_on_the_way"
      elif touched["other"]:
        reason = "self_contact_on_the_way"
      elif touched["carton"] and not a.allow_carton_touch:
        reason = "carton_contact_on_the_way"
      else:
        reason = "pose_error"
      return dict(
        ok=bool(ok), reason=reason, pos_err_mm=1e3 * pos_err, rot_err_deg=float(np.degrees(rot_err)),
        carton_moved_mm=1e3 * moved, corrections=corrections, contacts_ready=c_ready,
        contact_ticks=touched, first_contact_tick={key: (v[0] if v else None) for key, v in log.items()}, ticks=k[0], contacts_end=c_end,
        far=dict(reached=r1.reached, pos_mm=1e3 * r1.pos_error, rot_deg=float(np.degrees(r1.rot_error)), seconds=r1.seconds,
                 closest=r1.closest, closest_mm=r1.closest_mm, at_limit=list(r1.at_limit)),
        near=None if r2 is None else dict(reached=r2.reached, pos_mm=1e3 * r2.pos_error,
                                          rot_deg=float(np.degrees(r2.rot_error)), seconds=r2.seconds,
                                          closest=r2.closest, closest_mm=r2.closest_mm, at_limit=list(r2.at_limit)),
        state=w.snapshot(), qa=np.asarray(sent[0], float).copy(), qa_target=np.asarray(mover.qa, float).copy(),
        qh=np.asarray(mover.qh, float).copy(),
        T_obj_end=T_now, T_palm_end=T_palm, traj=np.array(traj, dtype=np.float32),
      )
    finally:
      w.command = orig_command


def split_cases(n_train: int = 12, n_val: int = 4, n_test: int = 12, seed: int = 0) -> list[dict]:
  """Reproducible carton placements on the support, a separate random stream per split. x in [0.40, 0.52],
  y in [-0.42, -0.18], yaw in [-90, 90) degrees (the carton is symmetric under a half turn)."""
  cases = []
  for k, (split, n) in enumerate((("train", n_train), ("val", n_val), ("test", n_test))):
    rng = np.random.default_rng([seed, k])
    for i in range(n):
      x, y = rng.uniform(0.40, 0.52), rng.uniform(-0.42, -0.18)
      yaw = rng.uniform(-np.pi / 2, np.pi / 2)
      cases.append(dict(case_id=f"{split}_{i:02d}", split=split, x=float(x), y=float(y), yaw=float(yaw)))
  return cases
