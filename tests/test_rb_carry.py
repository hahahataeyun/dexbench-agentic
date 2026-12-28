"""RB carry kinematics and retry gating, without archived data or Isaac."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from tpg.deploy.move import Mover
from tpg.reach.carry import Box, CarryParams
from tpg.reach.controller import ReachController
from tpg.robot import rby1_wuji as rb
from tpg.sim import scene


class Backend:
  def __init__(self, spec):
    self.qa = spec.ready_arm
    self.qh = scene.nominal_hand_pose()
    self.sent = []

  def read(self):
    return self.qa.copy(), self.qh.copy(), None

  def command(self, qa, qh):
    self.sent.append(qa.copy())

  def tracked_pose(self):
    return None, None


def setup(mode, monkeypatch):
  monkeypatch.setenv("TPG_QP_BACKEND", "legacy")
  monkeypatch.setenv("TPG_QP_SOLVER", "osqp")
  monkeypatch.setenv("TPG_QP_RATE", "50")
  monkeypatch.setenv("TPG_QP_REDUCE", "0")
  reach = ReachController.__new__(ReachController)
  spec = reach.robot_spec = rb.spec(mode)
  reach.model = spec.build_spec().compile()
  reach.data = mujoco.MjData(reach.model)
  reach.arm_pairs, reach.arm_points, reach.upper_arm_points, reach.hand_points = [], [], [], []
  reach.object_points = np.zeros((1, 3))
  return Mover(Backend(spec), reach, [], CarryParams(arm_acc_max=1e3), log=lambda *_: None)


@pytest.mark.parametrize("mode", ["rb7", "rb8", "rb13"])
def test_rb_ik_and_bounds(mode, monkeypatch):
  mover = setup(mode, monkeypatch)
  ctrl, q = mover.ctrl, mover.qa
  goal = mover.palm_pose()
  ctrl.attach(q, mover.qh, None)
  np.testing.assert_array_equal(ctrl.d.qpos[ctrl.arm_adr], q)
  np.testing.assert_array_equal(ctrl.posture, [1.] * 7 + ([16.] * 5 if mode == "rb13" else []) + ([1.] if mode != "rb7" else []))
  assert np.all(mover.arm_lead[ctrl.torso] <= .05)
  _, ep, er = mover._ik(goal, q + 0.01)
  assert ep < 5e-4 and er < 2e-3
  dq, _ = ctrl.step(q, mover.qh, goal, q_ref=q+1., w_joint=20.)
  assert ctrl.last_solve[0] and dq.shape == q.shape
  assert np.all(np.abs(dq[ctrl.torso]) <= 0.8)
  ctrl.attach(q, mover.qh, None)
  ctrl.p = replace(ctrl.p, w_wrap=1000., w_j5=1000.)
  same, _ = ctrl.step(q, mover.qh, goal, q_ref=q+1., w_joint=20.)
  np.testing.assert_allclose(dq, same, atol=1e-5)
  mover.qa[-1] = ctrl.q_max[-1]
  assert len(q) in mover._at_limit()


def test_rb_predictive_retry_never_sends_rejected_command(monkeypatch):
  mover = setup("rb13", monkeypatch)
  goal = mover.palm_pose()
  mover.ctrl.robot_points = [(mover.ctrl.palm_body, np.zeros((1, 3)), 0.005)]
  mover.set_boxes([Box(tuple(goal[:3, 3]), (0.025, 0.025, 0.025), name="obstruction")])
  res = mover.move(goal, q_ref=mover.qa)
  assert res.stalled and not res.reached and not mover.b.sent
  assert mover.last_prediction["reason"] == "penetration"
  mover.params = replace(mover.params, rb_retry=False)
  mover.set_boxes([])
  mover.move(goal, q_ref=mover.qa)
  assert not mover.b.sent and mover.last_prediction["reason"] == "disabled"
  mover.params = replace(mover.params, rb_retry=True)
  assert mover.move(goal, q_ref=mover.qa).reached
  assert len(mover.b.sent) == 1 and mover.last_prediction["approved"]


def test_clearance_ranking_isolates_live_controller(monkeypatch):
  mover = setup("rb13", monkeypatch)
  monkeypatch.setenv("TPG_RB_CLEARANCE", "1")
  ctrl = mover.ctrl
  palm = mover.palm_pose()
  held = np.eye(4)
  held[:3, 3] = palm[:3, 3]
  mover.b.tracked_pose = lambda: (held.copy(), None)
  ctrl.r.hand_points = [(ctrl.palm_body, np.zeros((1, 3)), .005)]
  ctrl.robot_points = list(ctrl.r.hand_points)
  ctrl.attach(mover.qa, mover.qh, held)
  ctrl.step(mover.qa, mover.qh, held)
  before = ctrl.d.qpos.copy(), ctrl._qdot_prev.copy(), ctrl.T_attach.copy()
  cache, solver = ctrl._held, ctrl._qp
  R, q = mover.orientation_for(0., held[:3, 3], centre_offset=(0., 0., 0.), rolls=(0.,), seeds=0)
  assert q is not None and R is not None
  assert cache is ctrl._held and solver is ctrl._qp
  for prior, current in zip(before, (ctrl.d.qpos, ctrl._qdot_prev, ctrl.T_attach), strict=True):
    np.testing.assert_array_equal(prior, current)
  assert not mover.b.sent


def test_rb13_torso_shells_constrain_carry(monkeypatch):
  from tpg.robot.rby1_collision import torso_mesh_pairs

  mover = setup("rb13", monkeypatch)
  ctrl = mover.ctrl
  ctrl.r._torso_pairs = torso_mesh_pairs(ctrl.m)
  # A posture that interpenetrated the two shells before the narrow-phase check.
  q = mover.qa.copy()
  q[10:12] = [1.41, -0.46]
  ctrl.attach(q, mover.qh, None)
  dq, st = ctrl.step(q, mover.qh, ctrl.palm_pose(q, mover.qh))
  assert st.raw_distance < 0 and "link_torso_4" in st.raw_pair
  assert ctrl.last_solve[0]
  q += 0.02 * dq
  ctrl.attach(q, mover.qh, None)
  _, after = ctrl.step(q, mover.qh, ctrl.palm_pose(q, mover.qh))
  assert after.raw_distance > st.raw_distance


@pytest.mark.parametrize("backend", ["legacy", "bvh"])
def test_robot_clearance_matches_fresh_solve_without_running_qp(backend, monkeypatch):
  from tpg.robot.rby1_collision import torso_mesh_pairs
  monkeypatch.setenv("TPG_FAST_SELF", "1")
  mover = setup("rb13", monkeypatch)
  c = mover.ctrl
  c.qp_backend = backend
  c.r._torso_pairs = torso_mesh_pairs(c.m)
  palm = mover.palm_pose()
  c.robot_points = [(c.palm_body, np.array([[0., 0., 0.], [0., 0., .02]]), .005)]
  c.boxes = [Box(tuple(palm[:3, 3]), (.025, .025, .025), name="obstruction")]
  for posture in (mover.qa, mover.qa + .05, mover.qa - .02):
    c.attach(posture, mover.qh, None)
    assert c._held is None
    got = c.robot_clearance(posture, mover.qh)
    assert c._held is None
    _, status = c.step(posture, mover.qh, c.frame(posture, mover.qh))
    assert got == (status.raw_distance, status.raw_pair)
    if posture is mover.qa:
      assert got[0] < 0 and "obstruction" in got[1]
  c.robot_points = [(c.palm_body, np.array([[.2, .2, .2]]), .005)]
  gap, pair = c.robot_clearance(mover.qa, mover.qh)
  assert "obstruction" not in pair
  c.attach(mover.qa, mover.qh, palm)
  with pytest.raises(ValueError, match="payload"):
    c.robot_clearance(mover.qa, mover.qh)
  c.attach(mover.qa, mover.qh, None)
  c.sweep = lambda q: []
  with pytest.raises(ValueError, match="sweep"):
    c.robot_clearance(mover.qa, mover.qh)


def test_grasp_risk_limits_motion_before_solve(monkeypatch):
  mover = setup("rb13", monkeypatch)
  ctrl = mover.ctrl
  ctrl.p = replace(ctrl.p, arm_acc_max=1., v_const=.12)
  q, h = mover.qa, mover.qh
  origin = mover.palm_pose()
  goal = origin.copy()
  goal[0, 3] += .3
  ctrl._collision_rows = lambda t: ([], [], (1., "none"), [], [], [], (1., "none"))
  for risk in (None, 0., 1.):
    ctrl.attach(q, h, origin)
    ctrl.grasp_risk = risk
    dq, _ = ctrl.step(q, h, goal, through=True)
    if risk is None:
      original = dq
    elif risk == 0.:
      np.testing.assert_allclose(dq, original, atol=1e-4)
    else:
      assert np.max(abs(dq)) <= .01101
      assert np.max(abs(dq)) < np.max(abs(original))
