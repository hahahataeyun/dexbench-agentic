"""Isaac-only adapter for target-specific support during RB13 lift and carry."""
from __future__ import annotations

import os

import mujoco
import numpy as np

from tpg.deploy.traction import (
  PinchWatch,
  SlipMonitor,
  SupportFilter,
  finger_increment,
  follow_grip,
  pinch_pairs,
  pinch_reserve,
  support_window,
  tripod_ready,
  wrench_request,
)

_TRACK_DISTANCE = .020  # m
_TRACK_ANGLE = .50  # rad


def mode():
  value = os.getenv("TPG_RB_RETENTION", "off")
  if value not in ("off", "guard", "lift", "carry", "both", "paired", "reserve"):
    raise ValueError("TPG_RB_RETENTION must be off, guard, lift, carry, both, paired or reserve")
  if value != "off":
    if os.getenv("TPG_RB_NATIVE") != "1" or os.getenv("TPG_ROBOT") != "rb13":
      raise ValueError("TPG_RB_RETENTION requires native RB13 simulation")
    if any(os.getenv(key) == "1" for key in ("TPG_R3_SENSOR_ONLY", "TPG_R3_RGBD", "TPG_R3_MODULES")):
      raise ValueError("Retention experiments require the policy-driven simulation")
    if os.getenv("TPG_R3_GRASP_AWARE") == "1" or os.getenv("TPG_RB_CARRY_HAND") == "normal":
      raise ValueError("Select a single automatic grasp controller")
  return value


class Servo:
  """One bias state across lift, extraction and carry. Never feed the bias back into the nominal hand."""
  def __init__(self, pipe, loads, *, paired=False):
    self.core, self.b, self.loads = pipe.core_v2, pipe.b, loads
    self.filter = SupportFilter(pipe.dt)
    self.force_request = pinch_pairs if paired else wrench_request
    self.watch = None

  def reset(self):
    self.filter.bias.fill(0.)

  def command(self, qa, qh, nominal, *, enabled=True):
    core = self.core
    sample = self.loads.latest
    if enabled and self.watch is not None and self.watch.active:
      request = pinch_pairs(sample, retained=self.watch.demand)
    else:
      request = self.force_request(sample) if enabled else np.zeros((3, 3))
    target = np.zeros(12)
    if request.any():
      core._forward(qa, qh)
      jac = np.zeros((3, core.model.nv))
      rot, trans = self.b.T_bw[:3, :3], self.b.T_bw[:3, 3]
      for i in np.flatnonzero(np.any(request != 0., axis=1)):
        body = core.bodies5[i]
        if sample["tip"][i] < .5 * sample["normal"][i]:
          body = core.model.body(f"right_finger{i+1}_link3").id
        point = rot @ sample["pressure_center"][i] + trans
        if np.linalg.norm(core.data.xpos[body] - point) > .065:
          continue
        mujoco.mj_jac(core.model, core.data, jac, None, point, body)
        sl = slice(4*i, 4*i+4)
        target[sl] = finger_increment(jac[:, core.dofs5[i]], rot @ request[i],
                                      rot @ sample["inward"][i], self.b.kp[sl])
      info = self.filter.info
      info["peak_request_N"] = max(info["peak_request_N"], float(np.linalg.norm(request, axis=1).max()))
    return self.filter.apply(nominal, target, core.hand_lower, core.hand_upper)

  def lift(self, qa, qh, nominal):
    cmd = self.command(qa, qh, nominal)
    # Keep the policy's measured-joint lead limit during lift.
    cmd[:12] = np.clip(cmd[:12], qh[:12]-self.core.hand_lead[:12], qh[:12]+self.core.hand_lead[:12])
    self.filter.bias[:] = cmd[:12] - nominal[:12]
    return cmd


class TransportFeedback:
  def __init__(self, mover, asset, loads, servo, *, extraction, standby=None):
    self.loads = loads
    self.palm_motion = extraction
    self.smooth = os.getenv("TPG_RB_CARRY_SMOOTH") == "1"
    self.track = not extraction and os.getenv("TPG_RB_CARRY_TRACK") == "1"
    can_adjust = mover._preload is None and mover.effort_hold is None and mover.core is None
    self.standby = standby if can_adjust else None
    self.servo = servo if can_adjust else None
    self.nominal = mover.qh.copy()
    if self.servo is not None:
      self.nominal[:12] -= self.servo.filter.bias
    centre = (np.asarray(asset.bbox_min) + np.asarray(asset.bbox_max)) * .5
    self.centre = centre
    self.state = SlipMonitor(mover.dt, mover._object_in_palm(), centre)
    self.state.info["reference_centre"] = centre.tolist()
    self.state.info["adjust_hand"] = self.servo is not None
    self.state.info["smooth"] = self.smooth
    if self.track:
      self.state.info["tracking_ticks"] = 0

  @property
  def risk(self):
    return self.state.risk

  @property
  def lost(self):
    return self.state.lost

  def observe(self, mover, qa, qh):
    T, age = mover.b.tracked_pose()
    if T is None or age is None or not 0 <= age <= .1 or not np.isfinite(T).all():
      raise ValueError("Retention control requires a fresh object pose")
    palm = mover.ctrl.palm_pose(qa, qh)
    relative = np.linalg.inv(palm) @ T
    drift, turn = self.state.update(relative, self.loads.latest)
    if self.track:
      self.measurement = None
      if (not self.lost and self.state.absent == 0 and self.state.speed < .04
          and drift < _TRACK_DISTANCE and turn < _TRACK_ANGLE and self.loads.latest["external_peak"] < 3.
          and self.loads.latest["body_peak"] < 3.):
        self.measurement = relative
    enabled = not self.lost and drift < .025 and turn < .5
    if enabled and self.standby is not None:
      phase = "extraction" if self.palm_motion else "carry"
      if self.standby.watch.observe(self.loads.latest, phase=phase):
        self.servo = self.standby
        self.state.info["adjust_hand"] = True
    if self.servo is not None:
      mover.qh = self.servo.command(qa, qh, self.nominal, enabled=enabled)

  def follow(self, controller):
    if self.measurement is not None:
      controller.T_attach = follow_grip(controller.T_attach, self.measurement, self.centre, self.state.dt)
      self.state.info["tracking_ticks"] += 1


class Retention:
  def __init__(self, pipe, loads, setting, *, fixed_asset=None):
    self.setting, self.loads = setting, loads
    self.info = dict(mode=setting)
    self.servo = None
    if pipe is None:
      # A controller that supplies its own hand targets (e.g. the
      # Dexonomy pre-grasp + five-finger policy) has no V2 hand model.
      # Still protect the load and throttle the arm on a slipping grasp.
      if fixed_asset is None or setting != "guard":
        raise ValueError("A fixed hand requires an asset and guard mode")
      self.asset = fixed_asset
      self.info["fixed_hand"] = True
      return
    self.asset = pipe.asset
    if os.getenv("TPG_RB_PROOF_LIFT") == "1":
      self.initial_height = None
      self.info["test_lifts"] = []
      pipe.check_takeoff = self.check_takeoff
    if os.getenv("TPG_RB_TRIPOD_TRIGGER") == "1" and tuple(pipe.cfg.fingers) == (1, 2, 3):
      self.info["tripod_trigger_s"] = None
      pipe.tripod_ready = self.tripod_ready
    if setting in ("lift", "carry", "both", "paired", "reserve") and tuple(pipe.cfg.fingers) == (1, 2, 3):
      self.servo = Servo(pipe, loads, paired=setting in ("paired", "reserve"))
      self.info["hand"] = self.servo.filter.info
      if setting in ("paired", "reserve") and os.getenv("TPG_RB_LOAD_WATCH") == "1":
        self.servo.watch = PinchWatch(pipe.dt)
        self.info["watch"] = self.servo.watch.info
      if setting in ("lift", "both"):
        pipe.lift_assist = self.servo
      if setting in ("carry", "both", "paired"):
        pipe.hold_assist = self.servo

  def tripod_ready(self, seconds):
    # Allow the actor's normal contact transition first. If the effort
    # estimate is late, use a sustained target-specific three-point pinch
    # instead of pressing for the whole two-contact timeout.
    if seconds >= .50 and tripod_ready(self.loads.rows):
      self.info["tripod_trigger_s"] = float(seconds)
      return True
    return False

  def check_takeoff(self, backend, rise, *, start):
    """Once per lift, check whether the target is moving with the palm.

    In a pile, two loaded fingers may be touching two different bodies.
    A negative result requires both an almost stationary target and an
    absence of opposed target loads. The regular full lift test still
    decides whether the object can be carried.
    """
    if not start and (self.initial_height is None or rise < .025):
      return True
    T, age = backend.tracked_pose()
    if T is None or age is None or not 0 <= age <= .1 or not np.isfinite(T).all():
      raise ValueError("Test lift requires a fresh object pose")
    centre = (np.asarray(self.asset.bbox_min) + np.asarray(self.asset.bbox_max)) * .5
    height = float(T[2, 3] + T[2, :3] @ centre)
    if start:
      self.initial_height = height
      return True
    dz = height - self.initial_height
    self.initial_height = None
    recent = self.loads.rows[-12:]
    profile = support_window(recent)
    reject = len(recent) == 12 and dz < .004 and profile["opposed_fraction"] < .16
    self.info["test_lifts"].append(dict(palm_mm=round(1000 * rise, 2), target_mm=round(1000 * dz, 2),
                                        passed=not reject, **profile))
    return not reject

  def guard(self, mover, *, extraction=False, returning=False, slid_on_lift=False):
    servo = self.servo if self.setting in ("carry", "both", "paired") else None
    if self.setting == "reserve" and self.servo is not None and not returning:
      # Check the actual pinch before the first palm motion out of a bin.
      # A weak pair can slip during that leg, well before transport. When
      # switching to object control keep the same bias and its slew limit.
      key = "extraction_reserve" if extraction else "reserve"
      profile = self.info[key] = pinch_reserve(self.loads.rows)
      keep = not extraction and self.info.get("extraction_reserve", {}).get("assist", False)
      if keep:
        profile["continued_from_extraction"] = True
      if slid_on_lift and not extraction and profile["reason"] == "nominal":
        profile.update(assist=True, reason="slide_on_lift")
      if profile["assist"] or keep:
        servo = self.servo
    standby = None
    if self.servo is not None and self.servo.watch is not None and not returning:
      standby = self.servo
      if standby.watch.active:
        servo = standby
    mover.grasp_guard = TransportFeedback(mover, self.asset, self.loads, servo, extraction=extraction, standby=standby)
    self.info["extraction" if extraction else "carry"] = mover.grasp_guard.state.info
    return mover.grasp_guard.state.live

  def ready(self, settled):
    profile = self.profile()
    self.info["pre_carry"] = dict(**profile, settled=bool(settled))
    return bool(settled and profile["sustained"] and not self.info.get("carry", {}).get("loss"))

  def can_resume(self):
    """Reject renewing a slip reference against a wall or a moving robot body."""
    recent = self.loads.rows[-10:]
    if len(recent) < 10 or self.info.get("carry", {}).get("loss"):
      return False
    profile = support_window(recent)
    if not profile["sustained"]:
      return False
    # A stopped arm can brace the payload against its torso or a fixture.
    # Even a fraction of a newton then makes a weak two-pad pinch look
    # stationary. Do not start a reversal on that evidence. Ignore brief
    # brushes, but keep the instantaneous hard-contact veto.
    contact = np.array([[s["body_peak"], s["external_peak"]] for s in recent])
    if not np.isfinite(contact).all() or np.any(contact < 0.) or np.max(contact) > 5.:
      return False
    braced = (contact.max(axis=1) >= .15).sum()
    if braced >= 6 and profile["tripod_fraction"] < .6:
      self.info["resume_veto"] = dict(reason="braced_pair", ticks=int(braced),
                                      peak_N=float(np.max(contact)))
      return False
    return True

  def profile(self):
    return support_window(self.loads.rows[-25:])

  def reversal(self):
    """Can this grasp tolerate changing direction outside a drop zone?

    Recent pressure can look steady after a stall even if the object has
    already pivoted in the hand. The continuous guard preserves that history.
    A marginal pair can continue holding without being ready for a reversal.
    """
    window = self.profile()
    prior = self.info.get("carry", {})
    peak = float(prior.get("peak_mm", np.inf))
    turn = float(prior.get("peak_deg", np.inf))
    friction = pinch_reserve(self.loads.rows)
    strong = window["tripod_fraction"] >= .6
    steady_pair = (peak < 6. and turn < 8. and friction["reason"] == "nominal")
    allowed = (self.can_resume() and window["sustained"] and window["off_target_N"] <= .5
               and np.isfinite([peak, turn]).all() and (strong or steady_pair))
    extra = {}
    if os.getenv("TPG_RB_REVERSE_CHECK") == "strict":
      # A stalled forward leg can leave all three digits in contact after
      # the load has already pivoted. Reserve half of the tracking band for
      # a reversal and a third of the estimated friction at each loaded pad.
      use = max(friction.get("friction", ()), default=None)
      room = peak * .001 < .5 * _TRACK_DISTANCE and np.radians(turn) < .5 * _TRACK_ANGLE
      reserve = use is not None and use <= 2. / 3.
      extra = dict(motion_reserve=bool(room), friction_reserve=reserve, max_friction=use)
      allowed = allowed and room and reserve
    return dict(allowed=bool(allowed), tripod_fraction=window["tripod_fraction"],
                friction=friction["reason"], peak_mm=peak if np.isfinite(peak) else None,
                peak_deg=turn if np.isfinite(turn) else None, **extra)

  def rim_adjustment(self, clearance):
    """One short vertical correction if pivoting left a corner near the bin rim.

    Ask for an extra lift only while opposing digits still bear the weight.
    Out-of-range poses, support loss or a neighbouring load are vetoes.
    The caller must still check the original full stationary hold.
    """
    if not -.015 <= clearance < .015 or self.info.get("extraction", {}).get("loss"):
      return 0.
    profile = self.profile()
    samples = self.loads.rows[-10:]
    if (not profile["sustained"] or profile["off_target_N"] > .5 or
        any(s["external_peak"] > 1. or s["body_peak"] > 1. for s in samples)):
      return 0.
    return min(.050, .035 - clearance)
