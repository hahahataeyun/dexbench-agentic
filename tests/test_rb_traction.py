import copy

import numpy as np
import pytest

from dexbench.rb_lift import pick_ramp
from dexbench.rb_retention import mode
from tpg.deploy.traction import (
  SlipMonitor,
  SupportFilter,
  finger_increment,
  support_window,
  wrench_request,
)


def reading():
  return dict(normal=np.array([5., 3., 2., 0., 0.]), other=np.zeros(5),
              inward=np.array([[1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.], [0., 0., 0.], [0., 0., 0.]]),
              friction_used=np.zeros(5),
              force=np.array([[5., 0., 1.], [-3., 0., .5], [-2., 0., .25], [0., 0., 0.], [0., 0., 0.]]))


def test_support_requires_opposition_and_upward_load():
  s = reading()
  assert not support_window([])["sustained"]
  assert support_window([s]*25)["sustained"]
  assert support_window([s]*25)["tripod_fraction"] == 1.
  s["inward"][1:3, 0] = 1
  assert not support_window([s]*25)["sustained"]
  s = reading()
  s["normal"][1] = 0.
  assert support_window([s]*25)["sustained"]
  assert support_window([s]*25)["tripod_fraction"] == 0.
  s["force"][:, 2] *= -.1
  assert not support_window([s]*25)["sustained"]
  s["force"][0, 2] = np.nan
  with pytest.raises(ValueError):
    support_window([s])


def test_extra_lift_requires_stable_loaded_pinch_without_other_contacts(monkeypatch):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  monkeypatch.delenv("TPG_RB_TRIPOD_TRIGGER", raising=False)
  sample = reading() | dict(external_peak=0., body_peak=0.)
  ctrl = Retention(SimpleNamespace(asset=None), SimpleNamespace(rows=[sample] * 25), "guard")
  assert ctrl.rim_adjustment(-.0045) == pytest.approx(.0395)
  assert ctrl.rim_adjustment(-.015) == pytest.approx(.050)
  for clear in (np.nan, -.025, .015, .03):
    assert ctrl.rim_adjustment(clear) == 0.
  for name in ("external_peak", "body_peak"):
    ctrl.loads.rows[-1] = sample | {name: 2.}
    assert ctrl.rim_adjustment(.01) == 0.
  ctrl.loads.rows[:] = [sample | {"other": np.ones(5)}] * 25
  assert ctrl.rim_adjustment(.01) == 0.
  ctrl.loads.rows[:] = [sample] * 25
  ctrl.info["extraction"] = {"loss": {"tick": 20}}
  assert ctrl.rim_adjustment(.01) == 0.


def test_takeoff_check_uses_measured_centre_and_resets_each_attempt(monkeypatch):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  monkeypatch.setenv("TPG_RB_PROOF_LIFT", "1")
  pose = np.eye(4)
  # The origin of this object is at its base. A rocking origin alone
  # can give the appearance of upward travel even with no centre rise.
  asset = SimpleNamespace(bbox_min=[-.03, -.03, 0.], bbox_max=[.03, .03, .10])
  backend = SimpleNamespace(tracked_pose=lambda: (pose.copy(), 0.))
  pipe = SimpleNamespace(asset=asset, cfg=SimpleNamespace(fingers=(1, 2, 3)))
  empty = reading()
  empty["normal"][:] = 0.
  empty["force"][:] = 0.
  empty["other"][:] = 2.
  loads = SimpleNamespace(rows=[empty] * 12)
  ctrl = Retention(pipe, loads, "guard")
  assert pipe.check_takeoff(backend, 0., start=True)
  pose[:3, :3] = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
  pose[2, 3] = .05
  assert pipe.check_takeoff(backend, .015, start=False)
  assert not pipe.check_takeoff(backend, .025, start=False)
  assert ctrl.info["test_lifts"][0]["target_mm"] == 0.
  assert pipe.check_takeoff(backend, 0., start=True)
  pose[2, 3] += .01
  assert pipe.check_takeoff(backend, .025, start=False)
  assert pipe.check_takeoff(backend, .05, start=False)
  loads.rows = [reading()] * 12
  assert pipe.check_takeoff(backend, 0., start=True)
  assert pipe.check_takeoff(backend, .025, start=False)
  assert len(ctrl.info["test_lifts"]) == 3
  backend.tracked_pose = lambda: (None, None)
  with pytest.raises(ValueError):
    pipe.check_takeoff(backend, 0., start=True)


def test_request_relieves_downward_shear_and_balances_sides():
  s = reading()
  assert not wrench_request(s).any()
  s["force"][1, 2] = -2.
  s["friction_used"][0] = 1.
  force = wrench_request(s)
  assert force[1, 2] > 0 and force[2, 2] == 0 and force[0, 0] > 0
  assert np.sum(force[:, 0]) == pytest.approx(0.)
  s["other"][1] = 8.
  force = wrench_request(s)
  assert not force[1].any() and force[0, 0] == -force[2, 0]
  s["other"][0] = 9.
  assert not wrench_request(s).any()
  s["other"].fill(0.)
  s["normal"][0] = 15.
  assert not wrench_request(s).any()


def test_increment_is_bounded_and_does_not_release_normal_pressure():
  rng = np.random.default_rng(1)
  for _ in range(80):
    jac = rng.normal(size=(3, 4)) * .10
    normal = rng.normal(size=3)
    normal /= np.linalg.norm(normal)
    change = finger_increment(jac, 5*rng.normal(size=3), normal, np.ones(4)*2.5)
    assert normal @ jac @ change >= -1e-10
    assert np.linalg.norm(jac @ change) <= .0030001
    assert np.max(abs(change)) <= .045001


def test_filter_slews_and_does_not_integrate():
  f = SupportFilter(.01)
  x = np.arange(20)*.01
  lower, upper = x - 1, x + .03
  first = f.apply(x, np.ones(12), lower, upper)
  assert np.max(first-x) <= .00450001
  for _ in range(500):
    y = f.apply(x, np.ones(12), lower, upper)
  np.testing.assert_allclose(y[:12]-x[:12], .03)
  np.testing.assert_array_equal(x[12:], y[12:])
  for _ in range(10):
    y = f.apply(x, np.zeros(12), lower, upper)
  np.testing.assert_allclose(x, y)


def test_monitor_distinguishes_centre_and_origin_and_recovers():
  s = reading()
  centre = np.array([0., 0., .08])
  m = SlipMonitor(.01, np.eye(4), centre)
  T = np.eye(4)
  a = .09
  T[:3, :3] = [[np.cos(a), 0., -np.sin(a)], [0., 1., 0.], [np.sin(a), 0., np.cos(a)]]
  T[:3, 3] = centre - T[:3, :3] @ centre
  assert np.linalg.norm(T[:3, 3]) > .006
  for _ in range(40):
    m.update(T, s)
  assert m.risk == 0 and m.info["peak_mm"] == pytest.approx(0)
  missing = copy.deepcopy(s)
  missing["normal"][0] = 0.
  m.update(T, missing)
  assert not m.risk
  for _ in range(25):
    m.update(T, missing)
  assert m.risk == pytest.approx(1.)
  for _ in range(100):
    m.update(T, s)
  assert m.risk == pytest.approx(0.)
  for _ in range(15):
    T[0, 3] += .001
    m.update(T, s)
  assert m.risk > .5 and m.info["peak_mm"] == pytest.approx(15.)


def test_privileged_assist_unavailable_to_direct_agent(monkeypatch):
  for k in ("TPG_RB_RETENTION", "TPG_RB_PICK_RAMP", "TPG_NATIVE_ARM_RAMP"):
    monkeypatch.delenv(k, raising=False)
  assert mode() == pick_ramp() == "off"
  monkeypatch.setenv("TPG_RB_PICK_RAMP", "lift")
  with pytest.raises(ValueError):
    pick_ramp()
  monkeypatch.setenv("TPG_RB_RETENTION", "carry")
  monkeypatch.setenv("TPG_RB_NATIVE", "1")
  monkeypatch.setenv("TPG_ROBOT", "rb13")
  assert mode() == "carry"
  for k in ("TPG_R3_MODULES", "TPG_R3_RGBD", "TPG_R3_SENSOR_ONLY", "TPG_R3_GRASP_AWARE"):
    monkeypatch.setenv(k, "1")
    with pytest.raises(ValueError):
      mode()
    monkeypatch.delenv(k)


def test_loss_requires_relative_motion_and_persistent_missing_load():
  missing = reading()
  missing["normal"].fill(0.)
  T = np.eye(4)
  monitor = SlipMonitor(.01, T, np.zeros(3))
  for _ in range(30):
    monitor.update(T, missing)
  assert not monitor.lost
  monitor.update(T, reading())
  T[1, 3] = .009
  for _ in range(7):
    monitor.update(T, missing)
  assert not monitor.lost
  monitor.update(T, missing)
  assert monitor.lost
  assert monitor.info["loss"]["no_contact_s"] == .08
  for _ in range(12):
    monitor.update(T, reading())
  assert monitor.lost
  assert not support_window([reading()])["sustained"]
  missing["friction_used"][1] = np.nan
  with pytest.raises(ValueError):
    monitor.update(T, missing)


def test_pinch_against_robot_cannot_rearm_grasp():
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention
  guard = Retention.__new__(Retention)
  guard.info = {}
  guard.loads = SimpleNamespace(rows=[dict(**reading(), body_peak=0., external_peak=0.) for _ in range(10)])
  assert guard.can_resume()
  guard.loads.rows[-2]["body_peak"] = 50.
  assert not guard.can_resume()
  guard.loads.rows[-2]["body_peak"] = 0.
  guard.info["carry"] = dict(loss=dict(tick=2))
  assert not guard.can_resume()
  assert not guard.ready(True)


@pytest.mark.parametrize("where", ["body_peak", "external_peak"])
def test_recovery_does_not_depend_on_two_pads_braced_against_a_surface(where):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention
  guard = Retention.__new__(Retention)
  guard.info = {}
  rows = [dict(**reading(), body_peak=0., external_peak=0.) for _ in range(10)]
  guard.loads = SimpleNamespace(rows=rows)
  for i, sample in enumerate(rows):
    sample["normal"][2:] = 0.
    sample[where] = .25 if i < 5 else 0.
  assert guard.can_resume()
  rows[5][where] = .25
  assert not guard.can_resume()
  assert guard.info["resume_veto"]["reason"] == "braced_pair"
  rows[5][where] = np.nan
  assert not guard.can_resume()


def test_paired_pressure_has_zero_net_force_and_moment():
  from tpg.deploy.traction import pinch_pairs

  s = reading()
  s['pressure_center'] = np.array([[-.035, .0, .004], [.035, .013, .005], [.035, -.013, -.002],
                                   [0., 0., 0.], [0., 0., 0.]])
  assert not pinch_pairs(s).any()
  s['friction_used'][:3] = [.83, .68, .99]
  for budget in [0., .5, 2., 3.]:
    delta = pinch_pairs(s, budget)
    assert np.linalg.norm(delta[0]) <= budget + 1e-10
    assert np.linalg.norm(delta[0]) >= .95 * budget
    assert np.linalg.norm(delta[2]) >= np.linalg.norm(delta[1])
    np.testing.assert_allclose(delta.sum(0), 0., atol=1e-12)
    # Check moment about an arbitrary, remote point as well.
    torque = np.cross(s['pressure_center'][:3]-[1., .2, 1.4], delta)
    np.testing.assert_allclose(torque.sum(0), 0., atol=1e-12)
  s['other'][2] = 3.
  delta = pinch_pairs(s)
  assert not delta[2].any() and delta[1, 0] < 0.
  s['inward'][1, :] = [0., 0., -1.]
  assert not pinch_pairs(s).any()
  s['pressure_center'][0] = [np.nan, .1, .2]
  assert not pinch_pairs(s).any()
  with pytest.raises(ValueError):
    pinch_pairs(s, 4.)


def test_follow_grip_is_bounded_and_rotates_about_the_object_centre():
  from scipy.spatial.transform import Rotation

  from tpg.deploy.traction import follow_grip

  c = np.array([0., 0., .062])
  T = np.eye(4)
  T[:3, :3] = Rotation.from_rotvec([.4, -.6, .3]).as_matrix()
  T[:3, 3] = [.02, -.03, .1]
  initial = T.copy()
  obs = T.copy()
  obs[:3, :3] = Rotation.from_rotvec([.5, .12, 0.]).as_matrix() @ obs[:3, :3]
  def at(x):
    return x[:3, :3] @ c + x[:3, 3]
  obs[:3, 3] += at(T) - at(obs)
  following = follow_grip(T, obs, c, .01)
  np.testing.assert_allclose(at(following), at(T), atol=1e-10)
  assert Rotation.from_matrix(following[:3, :3] @ T[:3, :3].T).magnitude() == pytest.approx(.0022)
  obs[:3, 3] += [.01, .02, 0.]
  assert np.linalg.norm(at(follow_grip(T, obs, c, .01)) - at(T)) == pytest.approx(.00018)
  for _ in range(550):
    following = follow_grip(following, obs, c, .01)
  np.testing.assert_allclose(obs, following, atol=1e-9)
  np.testing.assert_array_equal(T, initial)
  with pytest.raises(ValueError):
    follow_grip(T, obs, c, np.nan)


def test_tripod_requires_persistent_opposing_target_pressure_and_fresh_evidence():
  from tpg.deploy.traction import tripod_ready

  s, bad = reading(), reading()
  bad["other"][1] = 3.
  assert not tripod_ready([s]*7)
  assert not tripod_ready([bad]*3+[s]*5)
  assert tripod_ready([bad]*2+[s]*6)
  assert not tripod_ready([s]*7+[bad])
  bad = copy.deepcopy(s)
  bad["normal"][2] = .15
  assert not tripod_ready([bad]*8)
  bad = copy.deepcopy(s)
  bad["inward"][2] = bad["inward"][0]
  assert not tripod_ready([bad]*8)
  bad = copy.deepcopy(s)
  bad["normal"][0] = 16.
  assert not tripod_ready([bad]*8)


def test_same_face_load_does_not_hide_slip_or_allow_tracking():
  sample = reading()
  sample["inward"][1:, 0] = .9
  T = np.eye(4)
  guard = SlipMonitor(.01, T, np.zeros(3))
  for _ in range(16):
    guard.update(T, sample)
  assert guard.absent == 16 and guard.airborne == 0
  assert guard.risk > .6 and not guard.lost
  for _ in range(18):
    T[2, 3] -= .002
    guard.update(T, sample)
  assert guard.lost
  assert guard.info["loss"]["no_contact_s"] == 0.


def test_pinch_reserve_checks_sustained_demand_and_proximal_thumb():
  from tpg.deploy.traction import pinch_reserve

  sample = reading()
  sample["tip"] = sample["normal"].copy()
  sample["friction_used"][:3] = [.82, .6, .4]
  nominal = [sample] * 20
  assert not pinch_reserve(nominal)["assist"]
  weak = copy.deepcopy(sample)
  weak["normal"][1] = weak["tip"][1] = 0.
  assert not pinch_reserve([weak]*19)["assist"]
  assert not pinch_reserve(nominal[:16]+[weak]*4)["assist"]
  assert pinch_reserve([weak]*20)["reason"] == "two_digit_friction"
  shoulder = copy.deepcopy(sample)
  shoulder["tip"][0] = .1
  assert pinch_reserve([shoulder]*20)["reason"] == "proximal_thumb_friction"
  shoulder["friction_used"][0] = .55
  assert not pinch_reserve([shoulder]*20)["assist"]
  weak["other"][0] = 2.
  assert pinch_reserve([weak]*20)["reason"] == "unverified_pinch"
  sample["friction_used"][1] = np.nan
  with pytest.raises(ValueError):
    pinch_reserve(nominal)


def test_pinch_reserve_does_not_chase_an_unloaded_finger():
  from tpg.deploy.traction import pinch_reserve

  sample = reading()
  sample["normal"][2] = .001
  sample["tip"] = sample["normal"].copy()
  sample["friction_used"][:] = [.2, .4, 1., 1., 1.]
  assert not pinch_reserve([sample]*25)["assist"]


def test_pinch_reserve_requires_sustained_high_demand_across_a_tripod():
  from tpg.deploy.traction import pinch_reserve

  can = reading()
  can["tip"] = can["normal"].copy()
  can["friction_used"][:3] = [.90, .98, .99]
  assert pinch_reserve([can]*20)["reason"] == "tripod_friction"
  rest = copy.deepcopy(can)
  rest["friction_used"][2] = .35
  assert not pinch_reserve([rest]*14+[can]*6)["assist"]
  blocked = copy.deepcopy(can)
  blocked["other"][1] = 1.6
  assert not pinch_reserve([blocked]*20)["assist"]


def test_reserve_crosses_palm_to_object_handoff_without_double_loading():
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  nominal = reading()
  nominal["tip"] = nominal["normal"].copy()
  narrow = copy.deepcopy(nominal)
  narrow["normal"][2] = narrow["tip"][2] = 0.
  narrow["friction_used"][1] = .91
  loads = SimpleNamespace(rows=[narrow]*20)
  asset = SimpleNamespace(bbox_min=[-.07, -.025, 0.], bbox_max=[.07, .025, .05])
  pipe = SimpleNamespace(cfg=SimpleNamespace(fingers=(1, 2, 3)), asset=asset, core_v2=None, b=None, dt=.01)
  mover = SimpleNamespace(qh=np.zeros(20), dt=.01, _preload=None, core=None, effort_hold=None,
                          _object_in_palm=lambda: np.eye(4))
  controller = Retention(pipe, loads, "reserve")
  controller.guard(mover, extraction=True, returning=True)
  assert mover.grasp_guard.servo is None
  assert "extraction_reserve" not in controller.info
  controller.guard(mover, extraction=True)
  assert mover.grasp_guard.servo is controller.servo
  assert controller.info["extraction_reserve"]["reason"] == "two_digit_friction"
  # The hand is supported now. Continue to ramp the bias down, without
  # adding the extraction increment a second time.
  loads.rows.extend([nominal]*25)
  controller.servo.filter.bias[0] = .012
  mover.qh[0] = .012
  controller.guard(mover)
  assert controller.info["reserve"]["continued_from_extraction"]
  assert mover.grasp_guard.servo is controller.servo
  np.testing.assert_array_equal(mover.grasp_guard.nominal, np.zeros(20))
  fresh = Retention(pipe, loads, "reserve")
  fresh.guard(mover, extraction=True)
  assert mover.grasp_guard.servo is None
  fresh.guard(mover)
  assert mover.grasp_guard.servo is None
  # Earlier in-hand motion can warrant assistance even though demand
  # during the stationary hold looks nominal. Only a verified hold on
  # the intended object can activate this path.
  fresh.guard(mover, slid_on_lift=True)
  assert fresh.info["reserve"]["reason"] == "slide_on_lift"
  assert mover.grasp_guard.servo is fresh.servo
  fresh.guard(mover, slid_on_lift=True, extraction=True)
  assert mover.grasp_guard.servo is None
  fresh.guard(mover, slid_on_lift=True, returning=True)
  assert mover.grasp_guard.servo is None
  loads.rows = [nominal]*19
  fresh.guard(mover, slid_on_lift=True)
  assert fresh.info["reserve"]["reason"] == "short_window" and mover.grasp_guard.servo is None
  loads.rows = [dict(nominal, other=np.array([1., 0., 0., 0., 0.]))]*25
  fresh.guard(mover, slid_on_lift=True)
  assert fresh.info["reserve"]["reason"] == "unverified_pinch" and mover.grasp_guard.servo is None


def test_fixed_five_finger_hand_keeps_targets_and_requires_opposed_loads(monkeypatch):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  monkeypatch.setenv("TPG_RB_PROOF_LIFT", "1")
  monkeypatch.setenv("TPG_RB_CARRY_TRACK", "1")
  nominal = reading()
  # Thumb and ring finger only. The V2 hand servo only controls digits 1–3,
  # but the fixed-hand guard must evaluate all five.
  for field in ("normal", "inward", "force"):
    nominal[field][3] = nominal[field][1]
    nominal[field][1:3] = 0.
  nominal.update(external_peak=0., body_peak=0.)
  rows = [nominal]*25
  loads = SimpleNamespace(rows=rows, latest=nominal)
  asset = SimpleNamespace(bbox_min=[-.07, -.025, 0.], bbox_max=[.07, .025, .05])
  hand = np.linspace(0., 1., 20)
  mover = SimpleNamespace(qh=hand.copy(), dt=.01, _preload=None, core=None, effort_hold=None,
                          _object_in_palm=lambda: np.eye(4),
                          b=SimpleNamespace(tracked_pose=lambda: (np.eye(4), .0)),
                          ctrl=SimpleNamespace(palm_pose=lambda *_: np.eye(4)))
  with pytest.raises(ValueError, match="fixed hand"):
    Retention(None, loads, "paired", fixed_asset=asset)
  with pytest.raises(ValueError, match="fixed hand"):
    Retention(None, loads, "guard")
  ctrl = Retention(None, loads, "guard", fixed_asset=asset)
  for extract in (True, False):
    ctrl.guard(mover, extraction=extract)
    mover.grasp_guard.observe(mover, np.zeros(13), hand)
    assert mover.grasp_guard.servo is None
    assert mover.grasp_guard.track == (not extract)
    assert ctrl.ready(True)
    np.testing.assert_array_equal(mover.qh, hand)
  loads.rows = [dict(nominal, normal=np.zeros(5))]*25
  assert not ctrl.ready(True)


def thin_pinch():
  s = reading()
  s.update(pressure_center=np.array([[-.035, .0, .004], [.035, .013, .005], [.035, -.013, -.002],
                                     [0., 0., 0.], [0., 0., 0.]]), external_peak=0., body_peak=0.)
  s["normal"][2] = 0.
  s["friction_used"][:3] = [.95, .57, 1.]
  s["tip"] = s["normal"].copy()
  return s


def test_monitor_detects_sustained_loss_of_one_pad_and_clears_stale_pressure():
  from tpg.deploy.traction import PinchWatch, pinch_pairs

  s = thin_pinch()
  w = PinchWatch(.01)
  for _ in range(5):
    assert not w.observe(s, phase="extraction")
  assert w.observe(s, phase="extraction")
  assert w.info["activation"]["tick"] == 6
  assert w.info["activation"]["phase"] == "extraction"
  s["friction_used"][:] = 0.
  assert w.observe(s, phase="carry")
  assert w.info["activation"]["tick"] == 6
  np.testing.assert_allclose(w.demand, [.945, .565, 0.])
  request = pinch_pairs(s, retained=w.demand)
  assert 1. < np.linalg.norm(request[0]) <= 2.
  assert not request[2].any()
  np.testing.assert_allclose(request.sum(axis=0), 0.)
  assert not pinch_pairs(s).any()
  s["normal"][0] = 0.
  assert not pinch_pairs(s, retained=w.demand).any()
  w.observe(s, phase="carry")
  assert w.demand[0] == 0.
  s["external_peak"] = 1.5
  w.observe(s, phase="carry")
  assert not w.demand.any()
  with pytest.raises(ValueError):
    pinch_pairs(thin_pinch(), retained=[.8, .9, np.nan])


@pytest.mark.parametrize("mode", ["same_face", "pinned", "other", "tripod", "high_load", "free_pad"])
def test_no_monitor_activation_for_unreliable_loads(mode):
  from tpg.deploy.traction import PinchWatch

  s = thin_pinch()
  if mode == "same_face":
    s["inward"][1] = s["inward"][0]
  elif mode == "pinned":
    s["body_peak"] = 2.
  elif mode == "other":
    s["other"][2] = .8
  elif mode == "tripod":
    s["normal"][2] = 2.
  elif mode == "high_load":
    s["normal"][0] = 10.
  elif mode == "free_pad":
    s["friction_used"][:2] = 0.
  w = PinchWatch(.01)
  for _ in range(40):
    assert not w.observe(s, phase="carry")


def test_monitor_can_activate_midway_and_preserve_one_bias_at_handoff(monkeypatch):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  monkeypatch.setenv("TPG_RB_LOAD_WATCH", "1")
  s = thin_pinch()
  initial = dict(s, normal=reading()["normal"], friction_used=np.zeros(5))
  loads = SimpleNamespace(rows=[initial]*25, latest=s)
  asset = SimpleNamespace(bbox_min=[-.07, -.025, 0.], bbox_max=[.07, .025, .05])
  pipe = SimpleNamespace(cfg=SimpleNamespace(fingers=(1, 2, 3)), asset=asset, core_v2=None, b=None, dt=.01)
  mv = SimpleNamespace(qh=np.zeros(20), dt=.01, _preload=None, core=None, effort_hold=None,
                       _object_in_palm=lambda: np.eye(4), b=SimpleNamespace(tracked_pose=lambda: (np.eye(4), .0)),
                       ctrl=SimpleNamespace(palm_pose=lambda *_: np.eye(4)))
  ctrl = Retention(pipe, loads, "reserve")
  ctrl.guard(mv, extraction=True)
  assert mv.grasp_guard.servo is None
  commands = []
  ctrl.servo.command = lambda qa, qh, nom, **kw: commands.append(nom.copy()) or nom.copy()
  for _ in range(6):
    mv.grasp_guard.observe(mv, np.zeros(13), np.zeros(20))
  assert len(commands) == 1 and ctrl.info["watch"]["activation"]["phase"] == "extraction"
  ctrl.servo.filter.bias[0] = mv.qh[0] = .01
  ctrl.guard(mv)
  assert mv.grasp_guard.servo is ctrl.servo
  np.testing.assert_array_equal(mv.grasp_guard.nominal, np.zeros(20))
  ctrl.guard(mv, extraction=True, returning=True)
  assert mv.grasp_guard.servo is None and mv.grasp_guard.standby is None


def test_reversal_checks_motion_history_as_well_as_recent_pressure():
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  guard = Retention.__new__(Retention)
  guard.info = dict(carry=dict(peak_mm=10., peak_deg=14.))
  pair = dict(**reading(), body_peak=0., external_peak=0., tip=np.array([5., 3., 0., 0., 0.]))
  pair["normal"][2] = 0.
  guard.loads = SimpleNamespace(rows=[pair]*25)
  assert guard.can_resume()
  assert not guard.reversal()["allowed"]
  guard.info["carry"].update(peak_mm=3., peak_deg=5.)
  assert guard.reversal()["allowed"]
  pair["friction_used"][0] = .90
  assert not guard.reversal()["allowed"]
  pair["normal"][2] = 2.
  assert guard.reversal()["allowed"]
  pair["other"][3] = 1.
  assert not guard.reversal()["allowed"]
  guard.loads.rows = []
  assert not guard.reversal()["allowed"]


def test_reversal_reserve_applies_even_with_three_loaded_digits(monkeypatch):
  from types import SimpleNamespace

  from dexbench.rb_retention import Retention

  guard = Retention.__new__(Retention)
  prev = dict(peak_mm=9., peak_deg=12.)
  guard.info = dict(carry=prev)
  pad = dict(**reading(), body_peak=0., external_peak=0., tip=np.array([5., 3., 2., 0., 0.]))
  guard.loads = SimpleNamespace(rows=[pad]*25)
  monkeypatch.setenv("TPG_RB_REVERSE_CHECK", "strict")
  assert guard.reversal()["allowed"]
  pad["friction_used"][1] = .74
  report = guard.reversal()
  assert not report["allowed"] and not report["friction_reserve"]
  assert report["motion_reserve"] and report["max_friction"] == pytest.approx(.74)
  pad["friction_used"][1] = .6
  prev.update(peak_mm=11.)
  assert not guard.reversal()["allowed"] and not guard.reversal()["motion_reserve"]
  prev.update(peak_mm=3., peak_deg=16.)
  assert not guard.reversal()["allowed"]
  monkeypatch.setenv("TPG_RB_REVERSE_CHECK", "1")
  assert guard.reversal()["allowed"] and "motion_reserve" not in guard.reversal()
  monkeypatch.setenv("TPG_RB_REVERSE_CHECK", "strict")
  guard.info = {}
  assert not guard.reversal()["allowed"]
  guard.loads.rows.clear()
  assert not guard.reversal()["allowed"]
