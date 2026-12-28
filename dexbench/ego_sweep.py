"""Isolated, unscored grip diagnostic. Spawn at IK pregrasp, never count as R3."""

import json
import os

import numpy as np
from dex_carton_pile_plan import Planner, centre_of
from dexbench_pick import pose_matrix
from ego_control import Estimate, close_lift
from ego_vision import detect
from scipy.spatial.transform import Rotation

from tpg.reach.carry import CarryController, CarryParams


def tune(u, io, path, kin, lib, theta, reach, base, eyes, fixtures):
  [(quality, object_world)] = detect(eyes, single=True)
  bw = np.linalg.inv(base)
  measured = bw @ object_world
  fk = CarryController(reach, [], CarryParams())
  planner = Planner(kin, reach, fk, lib, [], bw, kin.ready_arm)

  # Physics reset and offline scoring only. The controller sees the same measured pose in every trial.
  def raw():
    return u.scene["target_carton"].data.root_pose_w.torch[0].cpu().numpy().copy()

  initial = raw()
  results = []
  if os.getenv("TPG_EGO_GRIP_SWEEP") == "3":
    return carry_sweep(
      io, kin, lib, theta, measured, planner, fk, base, fixtures, reach, initial, raw, path
    )
  settings = [
    (80, 0.85, 0.0),
    (67, 1.0, 0.0),
    (67, 1.0, 0.006),
    (72, 1.25, 0.006),
    (73, 1.2, 0.0),
    (65, 0.62, 0.005),
  ]
  long = os.getenv("TPG_EGO_GRIP_SWEEP") == "2"
  configs = [(o, g, d, 0.0, 1.0) for o, g, d in settings]
  if long:
    configs = [
      (64, 1.2, 0.0, 1.0, 1.3),
      (73, 1.2, 0.0, 0.0, 1.0),
      (64, 1.6, 0.0, 1.0, 1.0),
      (69, 1.2, 0.004, 1.0, 1.8),
      (70, 1.5, 0.0, 0.5, 2.0),
      (64, 1.9, 0.0, 1.0, 2.5),
    ]
  for onset, gain, depth, blend, boost in configs:
    for idx in [11, 1, 13] if long else [11, 3, 1, 13]:
      T = measured.copy()
      T[2, 3] -= depth
      goal = T @ lib["T_pre"][idx]
      q, ep, er = planner.ik(goal, kin.ready_arm)
      q, ep, er = planner.lift_posture(q, goal)
      if ep > 0.003 or er > 0.04:
        continue
      io.set_state(q, lib["q_pre"][idx], initial, settle_ticks=25)
      robot = Estimate(io.read, io.command, fk.palm_pose, T)
      qa, qh, _ = close_lift(
        robot, kin, lib, theta, idx, q, T, onset=onset, gain=gain, blend=blend, index_force=boost
      )
      for _ in range(410 if long else 42):
        io.command(qa, qh)
      predicted = robot.tracked_pose()[0]
      predicted[:3, 3] += predicted[:3, 2] * depth
      actual = bw @ pose_matrix(raw())
      err = np.linalg.norm(centre_of(predicted) - centre_of(actual))
      ang = Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).magnitude()
      row = dict(
        template=idx,
        onset=onset,
        gain=gain,
        depth=depth,
        blend=blend,
        index_force=boost,
        mm=round(err * 1e3, 2),
        deg=round(np.rad2deg(ang), 2),
        z=round(centre_of(actual)[2], 3),
        effort=io.read()[2][:12].round(2).tolist(),
      )
      results.append(row)
      print("[sweep]", idx, onset, gain, depth, row["mm"], row["deg"], row["z"], flush=True)
      (path / "sweep.json").write_text(json.dumps(results, indent=2))


def carry_sweep(
  io, kin, lib, theta, measured, planner, fk, base, fixtures, reach, initial, raw, path
):
  from dexbench_pick import boxes_in_base
  from ego_control import transport

  from tpg.reach.carry import Box

  def ignore(*args):
    pass

  fixed = [b for b in fixtures if not b["name"].startswith("crumi_")]
  boxes = boxes_in_base(fixed, np.linalg.inv(base))
  world = [
    Box(
      tuple(b["centre"]),
      tuple(b["half"]),
      b["margin"],
      b["object_margin"],
      b["name"],
      tuple(np.asarray(b["rot"]).ravel()) if "rot" in b else None,
    )
    for b in boxes
  ]

  # Diagnostics only. Stop the trial at the release pose to inspect residual tilt.
  class Reached(Exception):
    pass

  def camera(stage):
    if stage == "at_slot":
      raise Reached

  runs = [
    (4, -3, 1.6, 1.0, 0.17),
    (0, -4, 1.45, 1.0, 0.14),
    (4, -4, 1.6, 1.0, 0.095),
    (0, -4, 1.6, 1.45, 0.18),
    (4, -5, 1.45, 1.45, 0.22),
    (4, -5, 1.3, 1.0, 0.18),
    (8, -5, 1.6, 0.9, 0.18),
    (-4, -5, 1.5, 1.0, 0.18),
  ]
  rows = []
  idx = 11
  from ego_pads import lower

  stock = lib
  runs.extend([(0, 0, 1.25, 1.0, 0.17), (0, 0, 1.6, 1.0, 0.17), (0, -4, 1.5, 1.0, 0.17)])
  for j, (dx, dz, gain, boost, speed) in enumerate(runs):
    variant = "stock" if j < 8 else ("low" if j < 10 else "thumb")
    lib = stock if j < 8 else lower(stock, idx, variant)
    T = measured.copy()
    T[:3, 3] += T[:3, :3] @ (np.array([dx, 0, dz]) * 0.001)
    goal = T @ lib["T_pre"][idx]
    q, ep, er = planner.ik(goal, kin.ready_arm)
    q, ep, er = planner.lift_posture(q, goal)
    if ep > 0.003 or er > 0.04:
      continue
    io.native_arm_ramp = False
    io.set_state(q, lib["q_pre"][idx], initial, settle_ticks=25)
    io.native_arm_ramp = io._arm_interpolator is not None
    robot = Estimate(io.read, io.command, fk.palm_pose, measured)
    qa, qh, _ = close_lift(
      robot, kin, lib, theta, idx, q, T, onset=64, gain=gain, blend=1.0, index_force=boost
    )
    result = dict(moves=[])
    try:
      transport(
        robot, reach, world, base, qa, qh, lib["q_pre"][idx], result, ignore, camera, traverse=speed
      )
    except Reached:
      result["exit"] = "at_slot"
    predicted = base @ robot.tracked_pose()[0]
    actual = pose_matrix(raw())
    err = np.linalg.norm(centre_of(predicted) - centre_of(actual))
    tilt = Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).as_euler("xyz", degrees=True)
    row = dict(
      template=variant,
      dx=dx,
      dz=dz,
      gain=gain,
      index=boost,
      speed=speed,
      exit=result["exit"],
      mm=round(err * 1000, 2),
      deg=tilt.round(1).tolist(),
      xyz=centre_of(actual).round(4).tolist(),
    )
    rows.append(row)
    print("[carry sweep]", row, flush=True)
    (path / "sweep.json").write_text(json.dumps(rows, indent=2))
