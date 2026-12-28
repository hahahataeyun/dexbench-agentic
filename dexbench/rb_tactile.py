"""Read-only virtual fingertip measurements for the native Newton simulation.

Observe the *last completed* physics substep, before the next control tick.
No forces are injected and no actuator or solver state is modified. Geometry
IDs are used only here, to emulate target-specific fingertip sensing. This
is privileged simulator telemetry, not an RGB-D or real-hand observation.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


class TargetLoads:
  """Keep fingertip support for one tracked object separate from other loads."""

  def __init__(self, bridge, name):
    if bridge is None:
      raise ValueError("TargetLoads requires TPG_RB_NATIVE=1")
    self.bridge = bridge
    model = bridge.native.model
    # Include the last two links, as in the R3 contact sensors. Ignore hand
    # self contact and contacts with the robot's own forearm and torso.
    self.digit = np.full(model.ngeom, -1, dtype=int)
    self.distal = np.zeros(model.ngeom, bool)
    self.robot = np.zeros(model.ngeom, bool)
    self.target = np.zeros(model.ngeom, bool)
    self.labels = {}
    for geom in range(model.ngeom):
      label = model.geom(geom).name
      # USD labels contain the full ancestor path, including link3 for a link4 shape.
      links = re.findall(r"right_finger([1-5])_link([34])(?=\D|$)", label)
      if links:
        digit, link = links[-1]
        self.digit[geom] = int(digit) - 1
        self.distal[geom] = link == "4"
      self.robot[geom] = "/Robot/" in label or bool(links)
      self.target[geom] = f"/{name}/" in label
      self.labels[geom] = label
    if not self.target.any() or set(self.digit[self.digit >= 0]) != set(range(5)):
      raise ValueError(f"Expected five fingers and target geometry for {name}")
    self.name = name
    self.rows = []
    self.phase = []
    self.latest = self._zero()

  @staticmethod
  def _zero():
    # Normal load magnitudes are summed across both distal links. Resultants
    # include friction and are signed forces *on the object*, in world axes.
    return dict(normal=np.zeros(5), tip=np.zeros(5), other=np.zeros(5),
                pressure_center=np.zeros((5, 3)), inward=np.zeros((5, 3)),
                force=np.zeros((5, 3)), friction_used=np.zeros(5), external_force=np.zeros(3),
                external_peak=0., external_geom=-1, body_peak=0., body_geom=-1,
                other_peak=0., other_geom=-1, other_digit=-1)

  def read_packet(self, src, dst):
    out = self._zero()
    n = int(src["nacon"][0])
    if not 0 <= n <= len(src["geom"]):
      raise ValueError("Contact packet length out of bounds")
    pair = src["geom"][:n]
    # Skip constraints not active in the elliptic contact solve.
    addr = dst["efc_address"][:n, :3]
    ids = np.flatnonzero((addr[:, 0] >= 0) & ((self.digit[pair] >= 0) | self.target[pair]).any(1))
    if not len(ids):
      return out
    indices = addr[ids]
    loads = np.where(indices >= 0, dst["efc_force"].reshape(-1)[np.maximum(indices, 0)], 0.)
    if not np.isfinite(loads).all():
      raise ValueError("Nonfinite contact load")
    for index, f in zip(ids, loads, strict=True):
      if f[0] <= 0:
        continue
      a, b = pair[index]
      sign = 1.
      if self.digit[a] < 0:
        a, b, sign = b, a, -1.
      i = self.digit[a]
      if i < 0:
        # Remaining contacts involve the payload and something other than a
        # fingertip. Keep separate for recovery decisions and diagnostics.
        if not self.target[b]:
          a, b, sign = b, a, -sign
        if self.robot[a]:
          if f[0] > out["body_peak"]:
            out.update(body_peak=float(f[0]), body_geom=int(a))
        else:
          out["external_force"] += sign * (f @ src["frame"][index].reshape(3, 3))
          if f[0] > out["external_peak"]:
            out.update(external_peak=float(f[0]), external_geom=int(a))
        continue
      if self.robot[b]:
        continue
      if not self.target[b]:
        out["other"][i] += f[0]
        if f[0] > out["other_peak"]:
          out.update(other_peak=float(f[0]), other_geom=int(b), other_digit=int(i+1))
        continue
      out["normal"][i] += f[0]
      if self.distal[a]:
        out["tip"][i] += f[0]
      frame = src["frame"][index].reshape(3, 3)
      out["pressure_center"][i] += f[0] * src["pos"][index]
      out["inward"][i] += sign * f[0] * frame[0]
      out["force"][i] += sign * (f @ frame)
      mu = np.asarray(src["friction"][index]).reshape(-1)[:2]
      if np.all(mu > 0):
        out["friction_used"][i] += np.linalg.norm(f[1:3] / mu)
    denom = np.maximum(out["normal"], 1e-8)
    out["pressure_center"] /= denom[:, None]
    out["inward"] /= denom[:, None]
    out["friction_used"] /= denom
    return out

  def observe(self, stage, tick):
    self.latest = self.read_packet(self.bridge.src.views, self.bridge.dst.views)
    self.rows.append(dict(tick=tick, **self.latest))
    self.phase.append(stage)

  def save(self, folder, attempt):
    if not self.rows:
      return
    keys = self.rows[0].keys()
    ids = sorted({row[key] for row in self.rows for key in ("external_geom", "body_geom", "other_geom") if row[key] >= 0})
    np.savez_compressed(Path(folder) / f"loads_a{attempt:02d}.npz", phase=np.array(self.phase), target=self.name,
                        geom_ids=np.array(ids, dtype=int), geom_labels=np.array([self.labels[i] for i in ids], dtype=str),
                        **{key: np.array([row[key] for row in self.rows]) for key in keys})
