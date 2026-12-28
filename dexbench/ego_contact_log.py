"""Passive Newton/MJWarp contact packet recorder for post-trial analysis only."""

import numpy as np


class ContactLog:
  def __init__(self, model):
    self.info = dict(
      body_id=model.geom_bodyid.copy(),
      body=[model.body(i).name for i in range(model.nbody)],
      geom=[model.geom(i).name for i in range(model.ngeom)],
    )
    self.counts, self.pairs, self.gaps, self.forces = [], [], [], []

  def sample(self, src, dst):
    n = int(src["nacon"][0])
    address = dst["efc_address"][:n, 0]
    active = address >= 0
    self.counts.append(int(active.sum()))
    self.pairs.append(src["geom"][:n][active])
    self.gaps.append(src["dist"][:n][active])
    self.forces.append(dst["efc_force"].reshape(-1)[address[active]])

  def save(self, path):
    if self.counts:
      np.savez_compressed(
        path / "physical_contacts.npz",
        **self.info,
        counts=self.counts,
        pairs=np.concatenate(self.pairs),
        gap=np.concatenate(self.gaps),
        force=np.concatenate(self.forces),
      )
