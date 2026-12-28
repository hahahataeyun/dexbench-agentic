"""Frozen R3 policy and paired scoring in RB base coordinates.

The driver supplies Isaac measurements at 100 Hz and applies the returned
targets (before gravity compensation and hand filtering) and world wrench
about the carton COM. MuJoCo is used solely for robot FK and Jacobians.
"""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from scripts import dex_carton_roll as roll
from tpg.deploy import arm_kin, dex_carton_policy
from tpg.deploy.grasp_core import GraspParams, lift_twist
from tpg.robot import xarm6_wuji as rw

INPUTS = Path(__file__).resolve().parents[1] / "outputs/dexbench/dex_carton/inputs"
END = roll.END
WEIGHTS = np.array([1.0] * 7 + [0.1] * 6)


@lru_cache(maxsize=1)
def _robot():
  return arm_kin.load("rb13")


class Controller:
  """Single trial. Alternate step (before physics) and record (after physics)."""

  def __init__(self, case, mode="live"):
    if mode not in ("live", "frozen", "open", "init"):
      raise ValueError(mode)
    self.mode = mode
    self.case = case
    self.robot = _robot()
    self.model = self.robot.model
    self.site = self.model.site(rw.PALM_SITE).id
    self.data = mujoco.MjData(self.model)
    self.jp, self.jr = np.zeros((2, 3, self.model.nv))
    self.params = GraspParams(lift_damping=0.025)
    theta = {"open": np.zeros(dex_carton_policy.N_PARAMS), "init": dex_carton_policy.INIT}.get(
      mode, case["theta"]
    )
    self.actor = dex_carton_policy.DexCartonPolicy(theta, dt=roll.DT * roll.DECIMATION)
    self.qa, self.qh = case["qa_target"].copy(), case["qh"].copy()
    self.lo, self.hi = rw.hand_soft_limits()
    self.k = 0
    self.pending = False
    self.history = {
      key: []
      for key in (
        "q_arm",
        "q_hand",
        "T_object",
        "T_palm",
        "effort",
        "touches",
        "support",
        "arm_target",
        "hand_target",
        "wrench",
      )
    }

  def palm(self, q_arm, q_hand):
    """World_from_palm_site with world at the RB base."""
    d = self.data
    d.qpos[self.robot.arm_adr] = q_arm
    d.qpos[self.robot.hand_adr] = q_hand
    mujoco.mj_kinematics(self.model, d)
    mujoco.mj_comPos(self.model, d)
    T = np.eye(4)
    T[:3, 3] = d.site_xpos[self.site]
    T[:3, :3] = d.site_xmat[self.site].reshape(3, 3)
    return T

  def palm_link(self, q_arm, q_hand):
    self.palm(q_arm, q_hand)
    body = self.data.body(rw.PALM_BODY)
    T = np.eye(4)
    T[:3, 3] = body.xpos
    T[:3, :3] = body.xmat.reshape(3, 3)
    return T

  def _log(self, **fields):
    for name, value in fields.items():
      self.history[name].append(np.array(value, copy=True))

  def step(self, q_arm, q_hand, T_object, T_palm, effort):
    k, c = self.k, self.case
    if self.pending or k >= END:
      raise RuntimeError("Unexpected command tick")
    pre, grasp, squeeze = c["q_pre"], c["q_grasp"], c["q_squeeze"]
    if k == 0:
      self._log(q_arm=q_arm, q_hand=q_hand, T_object=T_object, T_palm=T_palm, effort=effort)
      self.actor.reset(T_object, T_palm, c["T_grasp"], pre, grasp, squeeze)
      self.wrench = roll._shove(c["push"], T_object, c["mass"])
    if k % roll.DECIMATION == 0:
      observed = self.history["T_object"][0] if self.mode in ("frozen", "open") else T_object
      self.v, self.omega, progress = self.actor.step(k * roll.DT, observed, T_palm, q_hand, effort)
      goal = pre + min(progress, 1.0) * (grasp - pre) + max(progress - 1.0, 0.0) * (squeeze - grasp)
      self.delta = (np.clip(goal, self.lo, self.hi) - self.qh) / roll.DECIMATION
    self.qh = self.qh + self.delta
    if k < roll.HOLD_START:
      self.palm(q_arm, q_hand)
      mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, self.site)
      v = self.v.copy()
      v[2] += roll._lift(k)
      dofs = self.robot.arm_dofs
      dq = WEIGHTS * lift_twist(
        self.jp[:, dofs] * WEIGHTS, self.jr[:, dofs] * WEIGHTS, v, self.omega, self.params
      )
      self.qa = np.clip(self.qa + roll.DT * np.clip(dq, -1.5, 1.5), *c["arm_range"].T)
    wrench = self.wrench if 3 <= k < 6 else np.zeros(6)
    self._log(arm_target=self.qa, hand_target=self.qh, wrench=wrench)
    self.pending = True
    return self.qa.copy(), self.qh.copy(), wrench.copy()

  def record(self, q_arm, q_hand, T_object, T_palm, effort, touches, support):
    if not self.pending:
      raise RuntimeError("Missing command")
    self._log(
      q_arm=q_arm,
      q_hand=q_hand,
      T_object=T_object,
      T_palm=T_palm,
      effort=effort,
      touches=np.asarray(touches, bool)[:3],
      support=bool(support),
    )
    self.k += 1
    self.pending = False

  def trace(self):
    return {name: np.asarray(values) for name, values in self.history.items()}

  def metrics(self):
    if self.k != END:
      raise RuntimeError("Incomplete trial")
    t, c = self.trace(), self.case
    lower, upper = c["arm_range"].T
    q = t["q_arm"][1:]
    geometry = dict(
      arm_violation_rad=float(max(0.0, (q - upper).max(), (lower - q).max())),
      support_ticks=int(t["support"].sum()),
    )
    row = roll._metrics(
      c,
      self.mode,
      c["push"],
      self.wrench,
      c["T_grasp"],
      t["T_object"],
      t["T_palm"],
      t["touches"],
      t["effort"][1:, :12],
      geometry,
    )
    row["kinematic"] = bool(
      row["min_rise_mm"] >= 60 and row["min_palm_rise_mm"] >= 65 and row["drift_mm"] < 35
    )
    row["episode"] = c["episode"]
    return row
