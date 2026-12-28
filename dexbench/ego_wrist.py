"""Fallback for deep totes. Keep the grasp centred and move the wrist inwards."""

import numpy as np
from scipy.spatial.transform import Rotation


def incline(lib, hand_range, roll, pitch, open_index):
  """Rotate the palm around the pinch region, preserving the template frame.

  Rotate contact points and forces together. Open the index MCP a little
  further during descent so that the distal phalanx clears the carton.
  """
  out = {name: a.copy() for name, a in lib.items()}
  for i, pre in enumerate(lib["T_pre"]):
    sign = np.sign(pre[1, 3])
    rot = Rotation.from_euler("xy", sign * np.array([roll, pitch]), degrees=True).as_matrix()
    centre = lib["contact_point"][i].mean(0)
    delta = np.eye(4)
    delta[:3, :3] = rot
    delta[:3, 3] = centre - rot @ centre
    for key in ("T_pre", "T_grasp", "T_squeeze"):
      out[key][i] = delta @ lib[key][i]
    out["contact_point"][i] = (lib["contact_point"][i] - centre) @ rot.T + centre
    out["lift_wrench"][i, :, :3] = lib["lift_wrench"][i, :, :3] @ rot.T
    out["lift_wrench"][i, :, 3:] = lib["lift_wrench"][i, :, 3:] @ rot.T
    out["q_pre"][i, 4] = np.clip(lib["q_pre"][i, 4] - open_index, *hand_range)
  return out


def skip_unusable(objects, lib, *, inclined=False):
  """Prune the same wrist candidates that would later be rejected at the shelf."""
  return frozenset(
    (name, k, i)
    for name, observed in objects.items()
    for k in range(4)
    for i in range(len(lib["T_pre"]))
    if (k != 0 or (inclined and i < 10) or not outside_shelf(lib, dict(sym=k, idx=i), observed))
  )


def recover(planner, objects, *, prune=False):
  original = planner.lib
  joint = planner.kin.model.joint(planner.kin.hand_joints[4])
  # An inward wrist can be collision free but hide both head cameras and
  # block insertion. Keep that solution in reserve while searching outward.
  backup = None
  tilts = [(5.5, 12, 0.175), (9, 12, 0.19), (11, 16, 0.25), (10, 6, 0.09), (6, 15, 0.23)]
  if prune:
    # Against the outer wall the forearm can cover both head cameras
    # with an inward wrist. Try a steeper outward approach before falling
    # back. Keep the same fingertip and wall clearance checks.
    tilts.append((17, 12, 0.22))
  for angles in tilts:
    adjusted = incline(original, joint.range, *angles)
    planner.lib = adjusted
    _, ranked, _, _ = (
      planner.select(objects, tried=skip_unusable(objects, adjusted, inclined=True))
      if prune
      else planner.select(objects)
    )
    feasible = [
      r
      for r in ranked
      if r["sym"] == 0
      and r["idx"] >= 10
      and min(r["clear_pre_mm"], r["clear_grasp_mm"]) > 5.9
      and r["clear_target_mm"] > 0.35
    ]
    if feasible:
      for r in feasible:
        r["wrist_deg"] = angles[:2]
        r["extra_index_open_rad"] = angles[2]
      if any(outside_shelf(adjusted, r, objects[r["carton"]]) for r in feasible):
        return adjusted, feasible
      if backup is None:
        backup = adjusted, feasible
  if backup:
    planner.lib = backup[0]
    return backup
  planner.lib = original
  return original, []


def outside_shelf(lib, row, observed):
  """Prefer wrist on the open (+world X) side at the closest slot yaw."""
  if row["sym"] != 0:
    return False
  # The carton long axis ends along +Y or -Y. The local Y axis consequently
  # points towards -X or +X. Choose the same yaw symmetry as transport().
  direction = 1 if observed[1, 0] >= 0 else -1
  return bool(-direction * lib["T_grasp"][row["idx"], 1, 3] > 0.015)
