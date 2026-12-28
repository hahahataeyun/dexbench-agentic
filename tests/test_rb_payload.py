from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexbench.rb_lift import payload_margin
from tpg.reach.payload import PayloadClearance


def box():
  return np.array([[-.04, -.03, 0.], [.04, .03, .04]])


def test_bounds(monkeypatch):
  for value in ("nan", "inf", "-1", "81", "foo"):
    monkeypatch.setenv("TPG_RB_PAYLOAD_MARGIN_MM", value)
    with pytest.raises(ValueError):
      payload_margin()
  monkeypatch.setenv("TPG_RB_PAYLOAD_MARGIN_MM", "25")
  assert payload_margin() == .025


@pytest.mark.parametrize("x,dist", [(.075, .025), (.035, -.015), (-.055, .005)])
def test_payload_signed_gap_and_direction(x, dist):
  T = np.eye(4)
  T[:3, :3] = Rotation.from_rotvec([.3, .28, -.17]).as_matrix()
  T[:3, 3] = [.7, -.9, .2]
  p = T[:3, :3] @ [x, 0., .02] + T[:3, 3]
  data = SimpleNamespace(xmat=np.tile(np.eye(3).ravel(), (3, 1)), xpos=np.tile(p, (3, 1)))
  data.xpos[1] += 3.
  checker = PayloadClearance(box(), [(i, np.zeros((1, 3)), .01) for i in range(3)], np.arange(3), 2)
  (body, point, other, normal, gap), = checker.nearest(data, T, .1)
  assert body == 0 and gap == pytest.approx(dist)
  np.testing.assert_allclose(other, p)
  np.testing.assert_allclose(point, p + (dist + .01) * normal)
  np.testing.assert_allclose(normal, -np.sign(x)*T[:3, 0])
  assert not list(PayloadClearance(box(), [], [0], 0).nearest(data, T, .1))
  if dist > 0:
    assert not list(checker.nearest(data, T, .5*dist))


def test_radial_hint_only_on_close_crossing():
  from tpg.reach.payload import radial_waypoint

  a, b = np.array([.1, -.4, 1.3]), np.array([.1, .4, 1.2])
  hint = radial_waypoint(a, b, np.zeros(3), .36)
  np.testing.assert_allclose(hint, [.36, 0., 1.25])
  assert radial_waypoint(a, b, [-.4, 0., 0.], .36) is None
  assert radial_waypoint(a, b, [0., .8, 0.], .36) is None
  assert radial_waypoint(a, b, np.zeros(3), 0.) is None
  with pytest.raises(ValueError):
    radial_waypoint(a, b, np.zeros(3), np.nan)


def test_moving_link_constraint_matches_finite_difference(monkeypatch):
  from dataclasses import replace

  from test_rb_carry import setup

  from tpg.reach.carry import CarryController

  mv = setup("rb13", monkeypatch)
  reach = mv.ctrl.r
  body = reach.model.body("link_torso_5").id
  reach.arm_points = [(body, np.array([[.01, .02, .03]]), .012)]
  reach.object_points = box()
  ctrl = CarryController(reach, [], replace(mv.params, payload_margin=.026))
  qa, qh = mv.qa, mv.qh
  ctrl._set(qa, qh)
  link = ctrl.d.xpos[body] + ctrl.d.xmat[body].reshape(3, 3) @ reach.arm_points[0][1][0]
  T = np.eye(4)
  T[:3, 3] = link + [.067, 0., -.02]
  ctrl.attach(qa, qh, T)
  current = ctrl.frame(qa, qh)
  rows, _, _, _, _, _, _ = ctrl._collision_rows(current)
  assert len(rows) == 1

  def gap(q):
    held = ctrl.frame(q, qh)
    return next(ctrl.payload.nearest(ctrl.d, held, .1))[-1]

  eps = 1e-6
  grad = np.array([(gap(qa+eps*v)-gap(qa-eps*v))/(2*eps) for v in np.eye(len(qa))])
  np.testing.assert_allclose(rows[0] / ctrl.p.payload_horizon, grad, atol=2e-7)
  # The torso degrees of freedom move both frames equally.
  assert np.linalg.norm(grad[:7]) > .01
  np.testing.assert_allclose(grad[7:], 0., atol=1e-7)
