"""Verified V2 hand policy loader for the R1/R2 retail pipeline."""

import hashlib
import io
import os
import re
from pathlib import Path

import numpy as np

from tpg.deploy.grasp_core_v2 import PolicyV2


CHECKPOINT = Path("/workspaces/tpg_repo/deploy/policy/v2ED_s2_1499.npz")
CHECKPOINT_SHA = "9da3a14af258eeb9863467a5692ff600e63bdb9b1ef37df1813f4a91518c9fd8"


def load_policy(path=None):
  """Load the pinned default or an explicitly hashed deploy/policy export for this run."""
  if path is None:
    name = os.getenv("TPG_POLICY_V2", CHECKPOINT.name)
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.npz", name):
      raise ValueError("TPG_POLICY_V2 must be a local .npz filename in deploy/policy")
    path = CHECKPOINT.parent / name
  else:
    # Existing offline tests pass the local checkout's default file explicitly.
    path = Path(path)
    if path.name != CHECKPOINT.name:
      raise ValueError("Select custom policies using TPG_POLICY_V2 and TPG_POLICY_V2_SHA256")
  expected = os.getenv("TPG_POLICY_V2_SHA256", "").lower()
  if path.name == CHECKPOINT.name:
    if expected and expected != CHECKPOINT_SHA:
      raise ValueError("Cannot override the pinned default checkpoint SHA256")
    expected = CHECKPOINT_SHA
  elif not re.fullmatch("[0-9a-f]{64}", expected):
    raise ValueError("A custom checkpoint requires TPG_POLICY_V2_SHA256 (64 hex digits)")
  if path.is_symlink() or not path.is_file():
    raise ValueError(f"Expected a local checkpoint file: {path}")
  raw = path.read_bytes()
  actual = hashlib.sha256(raw).hexdigest()
  if actual != expected:
    raise ValueError(f"Unexpected three-point checkpoint SHA256: {path.name} ({actual})")
  # Parse precisely the bytes that were verified, even if a training job replaces the file.
  policy = PolicyV2(io.BytesIO(raw))
  if (policy.meta.get("v2") is not True or policy.meta.get("effort_obs") is not True
      or policy.mean.shape != (254,) or policy.std.shape != (254,)
      or not np.isfinite(policy.mean).all() or not np.isfinite(policy.std).all()
      or np.any(policy.std < 0) or not np.isfinite(policy.eps) or policy.eps <= 0):
    raise ValueError("Expected V2 effort observations with a valid 254-input normalizer")
  width = 254
  for w, b in zip(policy.weights, policy.biases, strict=True):
    if (w.ndim != 2 or w.shape[1] != width or not w.shape[0] or b.shape != (w.shape[0],)
        or not np.isfinite(w).all() or not np.isfinite(b).all()):
      raise ValueError("Invalid V2 actor layer")
    width = w.shape[0]
  if width != 26 or not np.isfinite(policy(np.zeros(254))).all():
    raise ValueError("Expected 26 finite V2 actor outputs")
  policy.checkpoint_info = dict(checkpoint=path.name, checkpoint_sha256=actual)
  return policy
