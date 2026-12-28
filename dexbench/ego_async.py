"""Opt-in tuning for the camera-driven robot. Times are measured in servo ticks."""

import os
from dataclasses import replace

import numpy as np


def fast():
  return os.getenv("TPG_EGO_SPRINT") == "1"


def predict():
  return fast() and os.getenv("TPG_EGO_PREDICT", "1") == "1"


def lookahead():
  return predict() and os.getenv("TPG_EGO_LOOKAHEAD") == "1"


def approach(params):
  return replace(params, w_max=1.55, rot_gain=5.0, delta_x=0.025) if fast() else params


def carry(params):
  return (
    replace(params, w_max=0.79, rot_gain=4.8, delta_x=0.028, arm_acc_max=6.0) if fast() else params
  )


def speeds(stage, default):
  if not fast():
    return default
  return {
    "raise": 0.38,
    "over_bin": 0.48,
    "standoff": 0.25,
    "hover": 0.17,
    "pre": 0.133,
    "extract": 0.255,
    "transit": 0.36,
    "align": 0.21,
    "insert": 0.17,
    "lower": 0.08,
    "withdraw_up": 0.15,
    "withdraw": 0.30,
  }.get(stage, default)


def forecast(lib, choice, T, symmetry, centre):
  # Predict the next free-space pose before the agent selects the actual template.
  pre = T @ symmetry(choice["sym"]) @ lib["T_pre"][choice["idx"]]
  far = pre.copy()
  away = pre[:3, 3] - centre(T @ symmetry(choice["sym"]))
  far[:3, 3] += 0.08 * away / np.linalg.norm(away)
  high = far.copy()
  high[2, 3] = max(1.245, high[2, 3])
  return pre, far, high


def servo_reader(read, tick):
  """At most one joint download per step, scoped to one synchronous trial."""
  if not fast():
    return read
  last = None
  snapshot = None

  def sample():
    nonlocal snapshot, last
    now = tick()
    if now != last or snapshot is None:
      snapshot = read()
      last = now
    return tuple(x.copy() for x in snapshot)

  return sample


def braking_cap(distance, linear, angular, period):
  """Brake before a fine approach under the controller's 0.65 m/s² slew limit."""
  # Use less than the full acceleration budget. Reserve a QP period and 70 ms
  # of tracking lag, then solve d = v * lag + v² / (2a) for the speed cap.
  a = 0.43
  lag = 0.07 + period
  cap = np.sqrt((a * lag) ** 2 + 2 * a * max(0.0, distance)) - a * lag
  # The built-in fine controller already brings the last 28 mm to rest.
  return min(linear, max(0.075, cap)), angular


def open_row_side(target, others, width):
  """Unit sign along shelf X for an exposed side, or zero if ambiguous."""
  delta = np.array([o[:3, 3] - target[:3, 3] for o in others]).reshape(-1, 3)
  dx, dy, dz = delta.T
  adjacent = (abs(dy) < width * 0.55) & (abs(dz) < width) & (abs(dx) < 1.8 * width)
  left = bool((dx[adjacent] < -0.5 * width).any())
  right = bool((dx[adjacent] > 0.5 * width).any())
  return int(left) - int(right)


class OpenSide:
  """Prefer the two spread pads in the wider gap. Preserve every QP row."""

  def __init__(self, corridor, axes, shelf_x_in_object, side, *, square=False):
    self.corridor = corridor
    toward_gap = (axes @ shelf_x_in_object) * side
    # Do not reorder grasps already pointing the two pads outwards.
    self.penalty = 0.24 * np.clip(-toward_gap * 2.0, 0.0, 1.0)
    # A palm-following lift does not correct an oblique pinch. Prefer
    # thumb and opposing pads at equal depth to resist rotation on exit.
    if square:
      self.penalty += 0.42 * np.sqrt(np.clip(1 - toward_gap**2, 0.0, 1.0))

  def cost(self, reach_dir_object):
    return self.corridor.cost(reach_dir_object) + self.penalty


def predicted_choice(choices):
  """Ablation only. Change the forecast, never the agent's options or order."""
  keys = tuple(choices)
  if lookahead() and os.getenv("TPG_EGO_TEST_SECOND") == "1" and len(keys) > 1:
    return keys[1]
  return keys[0]
