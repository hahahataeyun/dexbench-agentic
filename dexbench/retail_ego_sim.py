"""Simulator-only boundary. Pass pixel observations, proprioception and static fixtures to the policy."""

import json
import os
import time
from pathlib import Path

import numpy as np
from ego_agent import OverlapSupervisor
from ego_async import servo_reader
from ego_sim import Gaze, head_poses, observe, prime_sensors, score_state
from isaac_pick import IsaacBackend
from retail_rb import success

from tpg.deploy import arm_kin
from tpg.robot import rby1_wuji


def sensor_pose(kin, mount, io, gaze):
  # The authored FK world is Gondola. Only transfer the head-in-base transform.
  world = mount @ np.linalg.inv(rby1_wuji.spec().base_world)
  return tuple(world @ p for p in head_poses(kin, io.read()[0], gaze.angles()))


def write(path, value):
  path.write_text(json.dumps(value, indent=2, default=lambda v: v.tolist(), allow_nan=False))


def run(env, task, out, base, table, terms, mode, static_boxes, clear_boxes):
  raw = os.getenv("TPG_REACH_STUDY")
  if raw:
    from ego_view_study import preferences

    if task not in ("r1", "r2") or mode != "solve" or os.getenv("TPG_EGO_PRIME_PHYSICS") != "1":
      raise ValueError("Reach study requires the R1/R2 solve and reset path")
    intents = preferences(os.environ)
  else:
    intents = [None]
  for i, intent in enumerate(intents):
    if i:
      env.reset()
    _trial(env, task, out, base, table, terms, mode, static_boxes, clear_boxes, i, intent)


def _trial(env, task, out, base, table, terms, mode, static_boxes, clear_boxes, trial, intent):
  u = env.unwrapped
  root = Path(out)
  # RTX defers Newton graph compilation to the first step. Capture it
  # in a throwaway world, then reset all actors, clocks and the backend.
  prime_physics = (
    task == "r2"
    and mode == "solve"
    and os.getenv("TPG_EGO_SPRINT") == "1"
    and os.getenv("TPG_EGO_PRIME_PHYSICS") == "1"
  )
  warming = time.monotonic()
  if prime_physics:
    warm = IsaacBackend(env, np.linalg.inv(base), table)
    warm.fast = True
    warm._target = warm.robot.data.joint_pos.torch[0].cpu().numpy().copy()
    warm._hand_filtered = warm._target[warm.idx[warm.na :]].copy()
    warm.command(*warm.read()[:2])
    env.reset()
    del warm
  physics_startup = time.monotonic() - warming if prime_physics else 0.0
  io = IsaacBackend(env, np.linalg.inv(base), table)
  io.fast = True
  assert io.n == 55
  kin = arm_kin.load("rb13")
  gaze = Gaze(io, kin)
  io._target = io.robot.data.joint_pos.torch[0].cpu().numpy().copy()
  io._hand_filtered = io._target[io.idx[io.na :]].copy()
  arm, hand, _ = io.read()
  names = (
    ["r2_target_drink", *terms["wrong_pick"].params["neighbor_names"]]
    if task == "r2"
    else [obj["name"] for obj in terms["fruit_lost"].params["objects"]]
  )
  write(root / "base.json", base)
  scan = np.array([-0.19, 0.56 if task == "r1" else 0.62])

  def ready():
    io._target[gaze.idx] += np.clip(scan - io._target[gaze.idx], -0.012, 0.012)
    io.command(arm, hand)

  def capture(folder, label):
    pair = observe(u, folder / label, sensor_pose(kin, base, io, gaze))
    print("[stereo]", label, gaze.angles(), flush=True)
    return pair

  if mode == "probe":
    for _ in range(30):
      ready()
    score_state(u, root / "initial.json", names)
    capture(root, "scan00")
    print("[retail ego] scan only", flush=True)
    return
  if mode != "solve":
    raise ValueError("Expected probe or solve")
  import r2_scene
  import retail_ego_control
  from rb_native import install
  from retail_judge import Judge
  from retail_rb import terminal

  # Known station geometry. No stock positions or task-specific object IDs enter the controller.
  geometry = static_boxes(
    task, current=r2_scene.fixtures("/workspaces/tpg_out/r2") if task == "r2" else None
  )
  path = root / f"trial{trial:02d}"
  path.mkdir()
  first = {}
  first_wall = {}
  elapsed = dict(physics=0.0, judge=0.0, camera=0.0)
  trace = []
  tick = 0
  judge = Judge("cache", task, u, terms, gpu=True, graph=task == "r2")
  bridge = None

  def assess():
    nonlocal tick
    j0 = time.monotonic()
    tick += 1
    u.common_step_counter += 1
    u.episode_length_buf += 1
    for name, val in judge.evaluate(batch=True, elapsed=None).items():
      if val and name not in first:
        first[name] = tick
        first_wall[name] = time.monotonic() - started
        print("[retail verdict]", name, tick, flush=True)
    if tick % 5 == 0:
      trace.append(
        (
          tick,
          io.robot.data.joint_pos.torch[0].cpu().numpy().copy(),
          np.stack([u.scene[n].data.root_pose_w.torch[0].cpu().numpy() for n in names]),
        )
      )

    elapsed["judge"] += time.monotonic() - j0

  io.on_tick = assess
  qa, qh = arm.copy(), hand.copy()

  def command(a, h):
    nonlocal qa, qh
    qa, qh = a.copy(), h.copy()
    if not first:
      t0 = time.monotonic()
      before = elapsed["judge"]
      gaze.command(a, h)
      elapsed["physics"] += (time.monotonic() - t0) - (elapsed["judge"] - before)

  def look_at(xyz):
    gaze.point = (rby1_wuji.spec().base_world @ np.linalg.inv(base) @ np.r_[xyz, 1.0])[:3]

  def camera(label):
    t0 = time.monotonic()
    pair = capture(path, label)
    elapsed["camera"] += time.monotonic() - t0
    return pair

  class EndOfTrial(Exception):
    pass

  # Stop a servo hold as soon as the benchmark terminates, even on time-out.
  def guarded(a, h):
    if first:
      raise EndOfTrial
    command(a, h)

  def wait():
    guarded(qa, qh)

  sup = OverlapSupervisor(path, lambda: tick, wait)
  state = {}
  model = retail_ego_control.prepare(task)
  priming = prime_sensors(u)
  if prime_physics:
    warming = time.monotonic()
    bridge = install(io, out, lambda *msg: print(*msg, flush=True))
    physics_startup += time.monotonic() - warming
  started = time.monotonic()
  setup = None
  try:
    sup.stage("inspect")
    for _ in range(30):
      ready()
    score_state(u, path / "initial.json", names)
    if bridge is None:
      bridge = install(io, out, lambda *msg: print(*msg, flush=True))
    if os.getenv("TPG_QP_CONTACT_AUDIT") == "1":
      from ego_contact_log import ContactLog

      bridge.contact_log = ContactLog(bridge.native.model)
    wait()  # Prime the interpolation history with one native command at rest.
    io.native_arm_ramp = True
    setup = time.monotonic() - started
    retail_ego_control.solve(
      task,
      base,
      geometry,
      servo_reader(io.read, lambda: tick),
      guarded,
      wait,
      look_at,
      camera,
      sup,
      state,
      model,
      clear_boxes,
      study_intent=intent,
      neck_feedback=gaze.feedback,
    )
  except EndOfTrial:
    state["stopped_on_judge"] = True
  finally:
    io.on_tick = None
    io.native_arm_ramp = False
    if bridge is not None:
      bridge.restore()
  if bridge.contact_log is not None:
    bridge.contact_log.save(path)
  score_state(u, path / "judge.json", names)
  if trace:
    ts, q, p = zip(*trace, strict=True)
    np.savez_compressed(
      path / "trace.npz", tick=ts, q=q, poses=p, cartons=names, joints=io.robot.joint_names
    )
  result = dict(
    task=task,
    ticks=tick,
    first_wall_s=first_wall,
    wall_s=elapsed,
    setup_until_scan_s=setup,
    camera_startup_s=priming,
    physics_startup_s=physics_startup,
    seconds=time.monotonic() - started,
    first=first,
    terminal=terminal(first),
    success=success(first),
    control=state,
    substeps=int(os.getenv("TPG_SUBSTEPS", "6")),
  )
  write(path / "timeline.json", sup.record())
  write(path / "result.json", result)
  print("[retail ego] done", task, first, state.get("exit"), tick, flush=True)
  if os.getenv("TPG_EGO_RETAIL_RENDER") == "1" and len(trace) > 1:
    from render_ego_trace import render

    render(env, path, stride=2, expected_base=base)
