"""Legacy NumPy observation helpers shared with the V2 close controller."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_FINGER, N_ARM = 12, 6
OBS_DIM = 2 * (N_FINGER + N_FINGER + N_FINGER + N_ARM)  # two stacked steps


class NumpyPolicy:
  def __init__(self, path: Path | str):
    data = np.load(path)
    self.weights = [data[f"w{i}"] for i in range(3)]
    self.biases = [data[f"b{i}"] for i in range(3)]
    self.mean, self.std, self.eps = data["obs_mean"], data["obs_std"], float(data["obs_eps"])
    self.meta = json.loads(str(data["meta"]))
    # A policy trained with TPG_SUPPORT_ACT also sees and drives the ring and little finger (8 joints).
    self.n_support = self.weights[-1].shape[0] - (N_FINGER + N_ARM)
    expected = 2 * (2 * (N_FINGER + self.n_support) + N_FINGER + N_ARM + self.n_support)
    if self.n_support not in (0, 8) or self.weights[0].shape[1] != expected:
      raise ValueError(f"{path}: unexpected policy shape")

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = (np.asarray(obs, dtype=np.float64) - self.mean) / (self.std + self.eps)
    for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
      x = w @ x + b
      if i < 2:
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU
    return x


class ObsHistory:
  """Observation of the RL task: finger position, finite-difference velocity and previous
  action, each stacked over two steps (oldest first), concatenated term by term."""

  def __init__(self):
    self._terms = None

  def reset(self, q_fingers: np.ndarray, n_action: int = N_FINGER + N_ARM) -> None:
    q = np.asarray(q_fingers, float)
    first = (q, np.zeros(len(q)), np.zeros(n_action))
    self._terms = [[t.copy(), t.copy()] for t in first]

  def push(self, q_fingers, finger_vel, prev_action) -> np.ndarray:
    for hist, new in zip(self._terms, (q_fingers, finger_vel, prev_action), strict=True):
      hist[0], hist[1] = hist[1], np.asarray(new, float).copy()
    return self.vector()

  def vector(self) -> np.ndarray:
    return np.concatenate([x for hist in self._terms for x in hist])
