"""Shared RB13 V2 lift measurements and mesh-centre gate for R1, R2 and R3."""

import os

import numpy as np


def payload_margin():
  """Optional moving-body clearance, using the same units in all retail scenes."""
  mm = float(os.getenv("TPG_RB_PAYLOAD_MARGIN_MM", "0"))
  if not 0 <= mm <= 80:
    raise ValueError("TPG_RB_PAYLOAD_MARGIN_MM must be in [0,80]")
  return mm * .001


def pick_ramp():
  """Decide whether to interpolate arm commands in the lift and/or extraction."""
  mode = os.getenv("TPG_RB_PICK_RAMP", "off")
  if mode not in ("off", "lift", "extract", "both"):
    raise ValueError("TPG_RB_PICK_RAMP must be off, lift, extract or both")
  if mode != "off" and os.getenv("TPG_NATIVE_ARM_RAMP") != "1":
    raise ValueError("TPG_RB_PICK_RAMP requires TPG_NATIVE_ARM_RAMP=1")
  return mode


def lift_settle_seconds(default):
  """Duration at the final lift command before measuring rise, in simulation seconds."""
  raw = os.getenv("TPG_RB_LIFT_SETTLE_S")
  if raw is None:
    return default
  try:
    value = float(raw)
  except ValueError as exc:
    raise ValueError("TPG_RB_LIFT_SETTLE_S must be in [0.1, 1]") from exc
  if not .1 <= value <= 1:
    raise ValueError("TPG_RB_LIFT_SETTLE_S must be in [0.1, 1]")
  return value


def lift_hand_options(default_mode="policy", support_mm=None):
  """Shared V2 lift-hand overrides for the three retail tasks, in RunConfig units."""
  lift_hand = os.getenv("TPG_RB_LIFT_HAND", default_mode)
  if lift_hand not in ("policy", "hold", "palm", "support"):
    raise ValueError("TPG_RB_LIFT_HAND must be policy, hold, palm or support")
  if "TPG_RB_SUPPORT_MM" in os.environ:
    try:
      support_mm = float(os.environ["TPG_RB_SUPPORT_MM"])
    except ValueError as exc:
      raise ValueError("TPG_RB_SUPPORT_MM must be in [0, 12] mm") from exc
    if lift_hand != "support" or not 0 <= support_mm <= 12:
      raise ValueError("TPG_RB_SUPPORT_MM requires TPG_RB_LIFT_HAND=support and a value in [0, 12] mm")
  return dict(v2_lift_hand=lift_hand, v2_support_mm=support_mm)


def track_object(pipe, stage=None):
  """Capture the target in the robot frame before every command, including during lift and hold."""
  send = pipe._send
  phases = {"reach": "Approach: 3-point anchor (QP)", "close": "Hand-off: 3-point policy V2 closes",
            "lift": "Lift: 3-point policy V2", "hold": "Hold: frozen hand targets"}
  last = None
  smooth_lift = pick_ramp() in ("lift", "both")

  def send_phase(phase, qa, qh, **extra):
    nonlocal last
    if stage is not None and phase != last:
      stage(phases.get(phase, phase))
      last = phase
    if smooth_lift and getattr(pipe.b, "_arm_interpolator", None) is not None:
      pipe.b.native_arm_ramp = phase == "lift"
    # Pipeline logs measured joints before command(). Match that instant in every phase.
    if "target_gap_m" not in extra:
      pose, _ = pipe.b.tracked_pose()
      extra["T_object"] = pose.copy() if pose is not None else np.full((4, 4), np.nan)
    return send(phase, qa, qh, **extra)

  pipe._send = send_phase


def palm_frames(core, arms, hands):
  """Measured joint FK in the robot frame, without changing the controller's state."""
  import mujoco

  data = mujoco.MjData(core.model)
  frames = np.repeat(np.eye(4)[None], len(arms), axis=0)
  for T, arm, hand in zip(frames, arms, hands, strict=True):
    data.qpos[core.arm_adr], data.qpos[core.hand_adr] = arm, hand
    mujoco.mj_kinematics(core.model, data)
    mujoco.mj_comPos(core.model, data)
    T[:3, 3] = data.site_xpos[core.palm]
    T[:3, :3] = data.site_xmat[core.palm].reshape(3, 3)
  return frames


def lift_metrics(arrays, centre, T_wb, T0, T_end, palm_end, outcome, min_rise):
  """Use each command's result (next measurement, plus the actual final state) for phase attribution."""
  def centres(T):
    return T[..., :3, :3] @ centre + T[..., :3, 3]

  obj = np.concatenate((arrays["T_object"], T_end[None]))
  palm = np.concatenate((arrays["T_palm"], palm_end[None]))
  rise = centres(T_wb @ obj)[:, 2] - centres(T0)[2]
  rel = np.einsum("nji,nj->ni", palm[:, :3, :3], centres(obj) - palm[:, :3, 3])
  mask = np.isin(arrays["phase"], ["lift", "hold"])
  # Summarise only the last grasp. Earlier attempts remain available in the trace.
  attempt = arrays.get("grasp_attempt")
  drift = np.full(len(mask), np.nan)
  if attempt is None:
    groups = [mask]
  else:
    groups = [mask & (attempt == i) for i in np.unique(attempt)]
    mask = mask & (attempt == arrays["last_grasp_attempt"])
  for group in groups:
    if group.any():
      drift[group] = np.linalg.norm(rel[1:][group] - rel[group.argmax()], axis=1)
  # The last ten samples are 100 ms at the 100 Hz policy rate.
  tail = rise[1:][mask][-10:]

  def mm(x):
    return round(float(x) * 1000, 2)

  metrics = dict(center_rise_peak_mm=mm(rise.max()), center_rise_end_mm=mm(rise[-1]),
                 center_rise_tail_min_mm=mm(tail.min()) if len(tail) else None, min_rise_mm=mm(min_rise))
  if outcome != "lifted":
    reason = "policy_did_not_lift"
  elif not len(tail):
    reason = "no_lift_samples"
  elif not rise[-1] > min_rise:
    reason = "center_below_threshold"
  else:
    reason = "center_above_threshold"
  metrics.update(confirmed_lift=reason == "center_above_threshold", confirmed_lift_reason=reason)
  if mask.any():
    for phase in ("lift", "hold"):
      d = drift[mask & (arrays["phase"] == phase)]
      if len(d):
        metrics[phase + "_drift_mm"] = dict(peak=mm(d.max()), end=mm(d[-1]))
  arrays.update(center_local=centre, T_world_base=T_wb, T_initial_world=T0, T_object_end=T_end, T_palm_end=palm_end,
                center_rise_after_m=rise[1:], palm_center_drift_after_m=drift)
  return metrics


def record_lift(pipe, backend, asset, T_wb, T0, outcome, min_rise):
  arrays = pipe.log_arrays()
  if hasattr(pipe, "grasp_tries"):
    starts = [entry["start_tick"] for entry in pipe.grasp_tries]
    arrays["grasp_attempt"] = np.searchsorted(starts, np.arange(len(pipe.rows)), side="right")
    arrays["last_grasp_attempt"] = len(starts)
  arm, hand, _ = backend.read()
  palms = palm_frames(pipe.core_v2, [*arrays["q_arm"], arm], [*arrays["q_hand"], hand])
  arrays["T_palm"] = palms[:-1]
  centre = (np.asarray(asset.bbox_min) + np.asarray(asset.bbox_max)) / 2
  end_pose = backend.tracked_pose()[0]
  if end_pose is None:
    end_pose = np.full((4, 4), np.nan)
  metrics = lift_metrics(arrays, centre, T_wb, T0, end_pose, palms[-1], outcome, min_rise)
  metrics["confirmed_lift_definition"] = "policy lifted and final mesh bbox centre rise from plan start > min_rise_mm"
  if hasattr(pipe.cfg, "drop_rise"):
    metrics["held_definition"] = "mesh centre and lowest point rise from handoff >= drop_rise_mm"
    metrics["drop_rise_mm"] = float(pipe.cfg.drop_rise) * 1000
  return arrays, metrics
