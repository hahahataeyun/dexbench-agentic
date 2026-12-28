"""Agent-facing rollouts, neck sweep and post-run recorder, without Isaac."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tpg.heatmap.runtime import for_asset
from tpg.objects import ycb
from tpg.reach.carry import CarryController
from tpg.reach.controller import ReachController, ReachParams
from tpg.reach.neck import NeckGeometry, rotation
from tpg.reach.preview import PROFILES, TipReserve, plan_reach, rank
from tpg.sim import scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexbench"))
from ego_contact_log import ContactLog
from ego_qp import Planner, menu
from ego_support import StabilityWatch, SupportWatch
from ego_view_study import study


def test_menu_is_restricted_and_recovery_never_offers_an_invalid_fallback():
  assert study('[{"planner":"agent"}]') == [Planner("agent")]
  assert study('[{"planner":"adaptive","winner_only":true}]') == [Planner("adaptive", winner_only=True)]
  for raw in ('{"planner":"agent","winner_only":true}', '{"planner":"adaptive","winner_only":1}'):
    with pytest.raises(ValueError):
      study(f"[{raw}]")
  with pytest.raises(ValueError):
    study('[{"planner":"bypass"}]')
  row = dict(
    reason="ok",
    arm_deg=120,
    arm_room_deg=4,
    torso_deg=80,
    lean_deg=30,
    fixture_or_neighbor_mm=15,
    sight_mm=10,
  )
  rows = dict(BASE=row, LEVEL=dict(row, torso_deg=35, lean_deg=5), SOFT=dict(reason="stalled"))
  assert rank(rows) == ["LEVEL", "BASE"]
  assert rank(rows, compliant_lift=True) == ["BASE", "LEVEL"]
  pred = dict(P0=dict(rows=rows, order=rank(rows), compliant_lift=False))
  full, state = menu(pred, True)
  assert list(full) == ["P0_LEVEL", "P0_BASE"]
  assert list(state["predictions"]) == list(full)
  assert menu(pred, False)[0] == {"P0": ("P0", PROFILES["LEVEL"])}
  pred["P0"]["order"] = rank({"BASE": {"reason": "predicted_overlap"}})
  assert menu(pred, True)[0] == {}


def test_risk_is_additive_and_does_not_change_the_hand():
  guard = SupportWatch()
  stats = {}
  watch = StabilityWatch(guard, stats)
  effort = np.ones(20)
  h = np.arange(20.0)
  mover = SimpleNamespace(b=SimpleNamespace(read=lambda: ([], h, effort)))
  watch.observe(mover, None, h)
  effort[:] = 0.42
  watch.observe(mover, None, h)
  assert watch.risk > guard.risk == 0.0
  assert stats["reduced"] == 1
  effort[:] = 0
  for _ in range(10):
    watch.observe(mover, None, h)
  assert watch.lost and guard.lost
  np.testing.assert_array_equal(h, np.arange(20.0))


def test_taper_and_neck_geometry(monkeypatch):
  t = TipReserve()
  t.update([0.2, 0.1, 0.3])
  assert t.current == 0.003
  t.update([0.02, 0.01, 0.01])
  assert t.current == pytest.approx(0.00065)
  monkeypatch.setenv("TPG_ROBOT", "rb13")
  monkeypatch.setenv("TPG_RB_DUAL", "1")
  asset = ycb.load("cube")
  c = ReachController(asset, for_asset(asset), ReachParams(ground_z=0.86))
  target = scene.resting_pose(asset, [0.61, -0.22], lift=0.86)
  q = np.r_[c.robot_spec.ready_arm, c.q_hand_nominal[:12]]
  c._set_state(q, target)
  pos = c.data.xpos.copy()
  mat = c.data.xmat.copy()
  stats = {}
  angles = np.array([0.37, 0.52])
  age = 0.0
  n = c.neck_geometry = NeckGeometry(c, lambda: (angles, angles, age), stats)
  c._set_state(q, target)
  root = mat[n.head].reshape(3, 3) @ rotation(-0.04, 0.82).T
  np.testing.assert_allclose(
    c.data.xmat[n.head].reshape(3, 3), root @ rotation(*angles), atol=1e-10
  )
  moved = c.data.xpos.copy()
  assert np.linalg.norm(pos[n.camera] - moved[n.camera]) > 0.001
  np.testing.assert_allclose(pos[n.head], moved[n.head])
  assert 0.0 < n.sweep[n.camera] < 0.02
  cc = CarryController(c, [])
  cc._set(q[:13], c.q_hand_nominal)
  np.testing.assert_allclose(c.data.xpos, moved)
  age = 0.1
  c._set_state(q, target)
  np.testing.assert_allclose(c.data.xpos, pos)
  assert n.sweep[n.camera] >= 0.1 and stats["stale"] == 1
  c.neck_geometry = None
  before = q.copy()
  rows = plan_reach(c, asset, target, q, np.zeros(3), [], max_steps=3)
  assert set(rows) == set(PROFILES)
  assert not rank(rows)
  short = plan_reach(c, asset, target, q, np.zeros(3), [], max_steps=3, winner_only=True)
  assert list(short) == list(PROFILES)
  assert short == rows  # no feasible incumbent, so all profiles must be attempted
  np.testing.assert_array_equal(q, before)
  assert c._held is None and c._qp is None and c._prev_index is None
  np.testing.assert_allclose(c.data.xpos, pos)


def test_recorder_keeps_only_real_constraint_addresses(tmp_path):
  mj = SimpleNamespace(
    nbody=1,
    ngeom=2,
    geom_bodyid=np.array([0, 0]),
    body=lambda i: SimpleNamespace(name="base"),
    geom=lambda i: SimpleNamespace(name=str(i)),
  )
  log = ContactLog(mj)
  src = dict(nacon=[2], geom=np.array([[0, 1], [1, 0]]), dist=np.array([-0.001, 0.1]))
  dst = dict(efc_address=np.array([[1], [-1]]), efc_force=np.array([2.0, 3.0]))
  log.sample(src, dst)
  src["geom"][:] = 99
  src["nacon"] = [0]
  log.sample(src, dst)
  log.save(tmp_path)
  with np.load(tmp_path / "physical_contacts.npz") as f:
    np.testing.assert_array_equal(f["counts"], [1, 0])
    np.testing.assert_array_equal(f["pairs"], [[0, 1]])
    np.testing.assert_array_equal(f["force"], [3.0])


def test_clutter_does_not_override_a_stronger_neighbor_margin():
  from ego_qp import narrow

  for invalid in (6, 41, True, "0.1"):
    with pytest.raises(ValueError):
      Planner("guarded", invalid)
  with pytest.raises(ValueError):
    Planner("agent", 20)
  assert study('[{"planner":"guarded","wrap_mm":22}]') == [Planner("guarded", 22)]
  ctrl = SimpleNamespace(p=ReachParams(neighbour_fingertips=True, margin_neighbour=0.009))
  narrow(ctrl, 22)
  assert ctrl.p.neighbour_fingertips and ctrl.p.neighbour_standoff
  assert ctrl.p.wrap_retreat_cap == pytest.approx(0.022)
  assert ctrl.p.margin_neighbour_tip >= 0.009
  assert ctrl.tip_reserve.final >= 0.006
  with pytest.raises(ValueError):
    ReachParams(wrap_retreat_cap=-0.01)
