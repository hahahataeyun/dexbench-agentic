"""R3 policy: stereo -> Dexonomy carton grasp -> velocity-field QP -> release.

No simulator imports or object state handles. The only time-varying inputs
are calibrated RGB pairs, joint encoders and normalized actuator effort.
"""

import os
from time import monotonic

import ego_async as sprint
import mujoco
import numpy as np
from dex_carton_control import END, Controller
from dex_carton_pile_plan import Planner, centre_of, sym
from dexbench_pick import boxes_in_base
from ego_evidence import at_front_lip, covered_at_contact, proximity, stereo_precheck
from ego_support import SupportWatch, finger_loads
from ego_vision import detect, slot_fix

from tpg.deploy.move import Mover, pose, yaw_matrix
from tpg.reach.carry import Box, CarryController, CarryParams
from tpg.robot import xarm6_wuji as rw


def log(*args):
  print("[control]", *args, flush=True)


class Estimate:
  """Object prediction from the last camera fix and the robot's own FK."""

  def __init__(self, read, command, fk, obj):
    self.read, self.command, self.fk, self.obj = read, command, fk, obj
    self.relative = None

  def palm(self):
    return self.fk(*self.read()[:2])

  def tracked_pose(self):
    if self.relative is None:
      return self.obj, 0.0
    return self.palm() @ self.relative, 0.0


def load_offsets(kin, lib, i):
  """Contact-wrench projection for the selected Dexonomy template, in rad."""
  model = kin.model
  d = mujoco.MjData(model)
  d.qpos[kin.hand_adr] = lib["q_grasp"][i]
  mujoco.mj_forward(model, d)
  palm = d.site(rw.PALM_SITE)
  X = pose(palm.xmat.reshape(3, 3), palm.xpos) @ np.linalg.inv(lib["T_grasp"][i])
  torque = np.zeros(model.nv)
  for finger, (point, wrench) in enumerate(
    zip(lib["contact_point"][i], lib["lift_wrench"][i], strict=True), 1
  ):
    jac = np.zeros((3, model.nv))
    tip = model.body(f"right_finger{finger}_link4").id
    mujoco.mj_jac(model, d, jac, None, (X @ np.r_[point, 1])[:3], tip)
    torque += jac.T @ (X[:3, :3] @ wrench[:3])
  dof = [model.joint(joint).dofadr[0] for joint in kin.hand_joints[:12]]
  act = rw.hand_actuator_params()
  return np.clip(torque[dof], -act["forcerange"][:12], act["forcerange"][:12]) / act["kp"][:12]


def close_lift(
  robot,
  kin,
  lib,
  theta,
  i,
  arm,
  T,
  onset=80,
  gain=0.85,
  blend=0.0,
  index_force=1.0,
  supervisor=None,
):
  q_pre = lib["q_pre"][i]
  read, command = robot.read, robot.command
  case = dict(
    qa_target=arm.copy(),
    qh=q_pre.copy(),
    q_pre=q_pre,
    q_grasp=lib["q_grasp"][i],
    q_squeeze=lib["q_squeeze"][i],
    T_grasp=lib["T_grasp"][i],
    theta=theta,
    push=np.zeros(2),
    mass=0.146,
    arm_range=np.stack([kin.arm_lower, kin.arm_upper], axis=1),
    case_id="ego",
    idx=i,
    split="ego",
    episode=0,
  )
  ctl = Controller(case, "frozen")

  def state():
    qa, qh, e = read()
    return qa, qh, T, ctl.palm(qa, qh), e

  delta = load_offsets(kin, lib, i)
  delta[4:8] *= index_force
  log("preload", delta.round(3))

  for k in range(END):
    if supervisor and k in (0, 80, 150):
      supervisor.stage({0: "close", 80: "lift", 150: "stabilize"}[k])
    if k == 80:
      robot.relative = np.linalg.inv(robot.palm()) @ robot.obj
    qa, qh, _ = ctl.step(*state())
    if k >= onset:
      if k == onset:
        start = read()[1][:12].copy()
        rest = (1.0 - blend) * start + blend * lib["q_grasp"][i, :12]
        hold = np.clip(rest + gain * delta, ctl.lo[:12], ctl.hi[:12])
      qh[:12] = start + min(1.0, (k - onset + 1) / 12.0) * (hold - start)
    command(qa, qh)
    ctl.record(*state(), np.zeros(3, bool), False)
  return qa, qh, delta


def solve(
  read,
  command,
  camera,
  base,
  fixtures,
  lib,
  theta,
  reach,
  kin,
  ready,
  single,
  attempts,
  look_at=lambda point: None,
  supervisor=None,
):
  if supervisor:
    supervisor.stage("scan")
  eyes = camera("scan00")
  t0 = monotonic()
  obs = detect(eyes, single=single)
  partial = single and not obs
  label_search = False
  if partial:
    from ego_vision import visible_end

    obs = visible_end(eyes)
    log("occluded end recovery", len(obs))
    if not obs:
      from ego_vision import rim_label

      label_search = True
      obs = rim_label(eyes)
      log("visible print recovery", len(obs))
  compute = dict(detection=monotonic() - t0)
  if supervisor:
    supervisor.elapse(compute["detection"])
    supervisor.stage("plan")
  result = dict(found=[dict(quality=q, T=t) for q, t in obs], moves=[], exit="no_detection")
  result["compute_s"] = compute
  result["partial_search"] = partial
  result["label_search"] = label_search
  log("vision", [(round(q, 2), centre_of(t).round(4)) for q, t in obs])
  if not obs:
    return result
  t0 = monotonic()
  bw = np.linalg.inv(base)
  # Except for the opening, reserve the neighbouring shelf bays as occupied.
  # Never read product transforms from the static scan or from the simulator.
  fixture_boxes = [b for b in fixtures if not b["name"].startswith("crumi_")]
  fixture_boxes.append(
    dict(
      name="right_bay",
      centre=np.array([0.847, 0.96325, 1.103]),
      half=np.array([0.127, 0.13675, 0.103]),
      margin=0.004,
      object_margin=0.004,
    )
  )
  if single:
    fixture_boxes.append(
      dict(
        name="left_bay",
        centre=np.array([0.847, 0.47325, 1.025]),
        half=np.array([0.127, 0.17325, 0.025]),
        margin=0.004,
        object_margin=0.004,
      )
    )
  boxes = boxes_in_base(fixture_boxes, bw)
  fixed = [
    (
      np.asarray(b["centre"]),
      np.asarray(b["half"]),
      None if "rot" not in b else np.asarray(b["rot"]).reshape(3, 3),
      b["name"],
    )
    for b in boxes
  ]
  fk = CarryController(reach, [], CarryParams())
  planner = Planner(kin, reach, fk, lib, fixed, bw, kin.ready_arm)
  objects = {f"seen{i}": t for i, (_, t) in enumerate(obs)}
  prune = single and len(objects) == 1 and sprint.fast()
  if prune:
    from ego_wrist import skip_unusable

    _, ranked, reject, _ = planner.select(objects, tried=skip_unusable(objects, lib))
  else:
    _, ranked, reject, _ = planner.select(objects)
  if single and len(objects) == 1:
    from ego_wrist import outside_shelf, recover

    # A grasp that puts the wrist inside the shelving at insertion can
    # reach the carton perfectly and still have no useful transfer path.
    outward = [r for r in ranked if outside_shelf(lib, r, obs[0][1])]
    # The reference IK at the rim can force the elbow across the
    # cameras. If even the roomiest candidate is inside the inclined
    # approach's clearance margin, try that approach before committing.
    if (
      prune
      and outward
      and not any(min(r["clear_pre_mm"], r["clear_grasp_mm"]) > 5.9 for r in outward)
    ):
      alt, candidates = recover(planner, objects, prune=True)
      safer = [r for r in candidates if outside_shelf(alt, r, obs[0][1])]
      if safer:
        lib, outward = alt, safer
        result["low_clearance_recovery"] = True
      else:
        planner.lib = lib
    if not outward:
      alt, candidates = recover(planner, objects, prune=prune)
      if prune and not candidates:
        # Keep the original inward-wrist fallback for unusual rotations.
        planner.lib = lib
        _, ranked, reject, _ = planner.select(objects)
        alt, candidates = recover(planner, objects)
      outward = [r for r in candidates if outside_shelf(alt, r, obs[0][1])]
      if outward or not ranked:
        lib, ranked = alt, candidates
      else:
        planner.lib = lib
      log("angled wrist recovery", len(candidates))
    if outward:
      ranked = outward
  compute["planning"] = monotonic() - t0
  if supervisor:
    supervisor.elapse(compute["planning"])
  log("options", [(r["carton"], r["idx"], r["sym"]) for r in ranked[:10]], reject)
  if not ranked:
    result["exit"] = "no_grasp"
    return result

  def score(r):
    return r["cost"] + 0.65 * (r["idx"] < 10) + 52 * abs(lib["anchor"][r["idx"]][0])

  overlap = supervisor is not None and supervisor.overlap
  if supervisor:
    choices = {f"G{r['idx']}_{r['sym']}": r for r in sorted(ranked, key=score)}
    candidates = {
      key: dict(
        offset_mm=round(float(1000 * lib["anchor"][r["idx"]][0]), 1),
        approach_clearance_mm=round(float(r["clear_pre_mm"]), 2),
        closed_clearance_mm=round(float(r["clear_grasp_mm"]), 2),
        cost=round(float(score(r)), 3),
      )
      for key, r in choices.items()
    }
    if overlap:
      if len(objects) != 1:
        raise ValueError("A common raise requires a single carton")
      supervisor.begin("choose", "scan00", [*choices, "STOP"], dict(grasps=candidates))
    else:
      action = supervisor.choose("choose", "scan00", [*choices, "STOP"], dict(grasps=candidates))
      if action == "STOP":
        result["exit"] = "agent_stop_choose"
        return result
      ch = choices[action]
  else:
    ch = min(ranked, key=score)
  # Raising the open hand above the tote is independent of the contact template.
  name = next(iter(objects)) if overlap else ch["carton"]
  T = bw @ objects[name]
  if not overlap:
    T = T @ sym(ch["sym"])
  robot = Estimate(read, command, fk.palm_pose, T)
  look_at(centre_of(objects[name]))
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
  for k, t in objects.items():
    if k != name:
      world.append(
        Box(
          tuple(centre_of(bw @ t)),
          (0.070, 0.025, 0.025),
          0.004,
          0.003,
          k,
          tuple((bw @ t)[:3, :3].ravel()),
        )
      )
  target = Box(
    tuple(centre_of(T)), (0.070, 0.025, 0.025), 0.002, 0.003, "pick", tuple(T[:3, :3].ravel())
  )
  m = Mover(
    robot,
    reach,
    world + [target],
    sprint.approach(CarryParams(limit_margin=0.015, torso_posture_weight=4.0)),
    log=log,
  )

  go = movement(m, result, supervisor)
  up = m.palm_pose()
  up[2, 3] = max(up[2, 3] + 0.10, 1.23)
  anticipating = overlap and sprint.predict()
  if anticipating:
    expected = sprint.predicted_choice(choices)
    projected_pre, _, projected = sprint.forecast(lib, choices[expected], T, sym, centre_of)
    result["forecast"] = dict(choice=expected, high=projected)
    # Rotate while rising. At this gate the hand remains open above the bin.
    up[:3, :3] = projected[:3, :3]
  raised = go("raise", up, 0.21, tol=0.020, rot_tol=3.16 if anticipating else 0.15, timeout=6.0)
  parallel = anticipating and sprint.lookahead()
  if parallel and raised:
    # This photo and the predicted contact are available before selection.
    # The controller still has to reach, re-observe and verify the actual grasp.
    overhead = camera("forecast")
    supervisor.predict_close(
      "forecast",
      expected,
      dict(
        template=int(choices[expected]["idx"]),
        candidate=candidates[expected],
        required_alignment_mm=3,
        predicted_palm_mm=(1000 * projected_pre[:3, 3]).round(1).tolist(),
      ),
    )
    result["forecast"]["parallel_close"] = True
  if anticipating and raised:
    raised = go("predict_over", projected, 0.44, tol=0.028, rot_tol=0.17, timeout=8.0)
  # If selection is late, use only the high, collision-checked free-space
  # pose to spread the hand. No descent or contact until the selection gate.
  spread_early = parallel and raised and not supervisor.ready()
  if spread_early:
    supervisor.stage("forecast_spread")
    m.open_fully(lib["q_pre"][choices[expected]["idx"]], seconds=0.32)
    result["forecast"]["spread_early"] = True
  if overlap:
    action = supervisor.finish(lambda: command(m.qa, m.qh))
    if action == "STOP" or not raised:
      result["exit"] = "agent_stop_choose" if action == "STOP" else "raise"
      return result
    ch = choices[action]
    if min(ch["clear_pre_mm"], ch["clear_grasp_mm"]) <= 0:
      result["exit"] = "candidate_blocked"
      return result
    T = T @ sym(ch["sym"])
    robot.obj = T
  result["selected"] = ch
  i = ch["idx"]
  log("selected", i)
  aim = T.copy()
  # Bias the pad contact away from the top edge and towards the middle finger.
  aim[:3, 3] += T[:3, :3] @ np.array([0.004, 0, -0.003])
  pre = T @ lib["T_pre"][i]
  q_pre = lib["q_pre"][i]
  ref = np.asarray(ch["q_ik"])
  far = pre.copy()
  away = pre[:3, 3] - centre_of(T)
  far[:3, 3] += 0.08 * away / np.linalg.norm(away)
  high = far.copy()
  high[2, 3] = max(1.245, high[2, 3])
  if anticipating:
    result["forecast"].update(
      chosen=action, correction_mm=1000 * float(np.linalg.norm(projected[:3, 3] - high[:3, 3]))
    )
  correcting = False
  over = go("over_bin", high, 0.25, tol=0.020, rot_tol=0.10, timeout=9.0)
  if overlap:
    if not over:
      return result
    if parallel and expected != action:
      # Never reuse an approval for a different grasp. If the forecast
      # is outstanding, request the correction from the selection worker
      # right away. A veto by either worker still stops the attempt.
      correcting = not supervisor.ready() and os.getenv("TPG_EGO_PARALLEL_REPLAN", "1") == "1"
      result["forecast"]["overlap_correction"] = correcting
      if not correcting and supervisor.finish(lambda: command(m.qa, m.qh)) != "REPLAN":
        result["exit"] = "agent_stop_forecast"
        return result
      result["forecast"]["replanned"] = True
    if parallel and expected == action:
      # The rim test requires the later, overhead view for occluded contacts.
      if single and at_front_lip(objects[name]):
        overhead = camera("above")
    else:
      frame = "corrected_above" if parallel else "above"
      overhead = camera(frame)
      state = dict(
        template=int(i),
        candidate=candidates[action],
        required_alignment_mm=3,
        **(dict(predicted_palm_mm=(1000 * pre[:3, 3]).round(1).tolist()) if anticipating else {}),
      )
      if correcting:
        supervisor.correct_close(action, state)
      else:
        supervisor.begin("plan_close", frame, ["CLOSE", "STOP"], state)
  if not spread_early or expected != action:
    if supervisor:
      supervisor.stage("spread")
    m.open_fully(q_pre, seconds=0.32 if sprint.fast() else 0.60)
  # The pregrasp reference pulls toward the final contact pose, which
  # can oppose the intervening waypoint. Use the Cartesian QP alone on
  # the inclined path. Keep the exact pregrasp target and collision rows.
  inclined = "wrist_deg" in ch
  if not go("standoff", far, 0.18, None if inclined else ref, tol=0.01, rot_tol=0.05, timeout=8.0):
    last = result["moves"][-1]
    if not (
      last["stalled"] and not last["lost"] and last["closest_mm"] >= 0 and last["error_mm"] <= 35
    ):
      return result
    if not go("standoff", far, 0.075, fine=True, tol=0.01, rot_tol=0.05, timeout=3.0):
      return result
  near_lip = single and at_front_lip(objects[name])
  if inclined:
    # Bring the pads over the intended contacts before descending. A joint
    # reference below the rim can sweep the fingers across a rotated carton
    # even away from the front wall.
    hover = pre.copy()
    hover[2, 3] += 0.047
    if not go("hover", hover, 0.10, fine=True, tol=0.004, rot_tol=0.02, timeout=4.0):
      return result
    for _ in range(6 if sprint.fast() else 12):
      command(m.qa, m.qh)
    ref = None
  if not go("pre", pre, 0.06, ref, fine=True, tol=0.002, rot_tol=0.017, timeout=5.0):
    return result
  # The last millimetres are part of closing. Keep them local to the
  # accepted QP posture and use the same finger posture as the approach.
  aligned, ep, er = planner.ik(aim @ lib["T_pre"][i], m.qa)
  if ep > 0.001 or er > 0.005 or np.max(abs(aligned - m.qa)) > 0.060:
    result["exit"] = "alignment"
    return result
  if supervisor:
    supervisor.stage("contact_pose")
  for s in np.linspace(0, 1, 26):
    command(m.qa + (aligned - m.qa) * s * s * (3 - 2 * s), m.qh)
  m.qa = aligned
  for _ in range(15):
    command(m.qa, m.qh)
  pre_eyes = None if overlap and sprint.fast() else camera("at_pre")
  result["pre_error"] = np.linalg.norm(robot.palm()[:3, 3] - (aim @ lib["T_pre"][i])[:3, 3])
  log("pre error", result["pre_error"])
  if supervisor:
    state = dict(template=int(i), alignment_mm=round(float(1000 * result["pre_error"]), 2))
    if overlap:
      if correcting and supervisor.finish(lambda: command(m.qa, m.qh)) != "REPLAN":
        result["exit"] = "agent_stop_forecast"
        return result
      action = supervisor.finish(lambda: command(m.qa, m.qh))
      if sprint.fast() and action == "CLOSE":
        # Encoder tracking can lag the nominal end of the position ramp.
        # Allow a bounded settling interval without moving the contact target.
        wanted = (aim @ lib["T_pre"][i])[:3, 3]
        extra = 0
        while extra < 24 and np.linalg.norm(robot.palm()[:3, 3] - wanted) > 0.00285:
          command(m.qa, m.qh)
          extra += 1
        result["pre_tracking_ticks"] = extra
      if pre_eyes is None:
        pre_eyes = camera("at_pre")
      elif supervisor.calls[-1]["end"] > supervisor.calls[-1]["gate"]:
        pre_eyes = camera("pre_recheck")
      supervisor.stage("pre_guard")
      t0 = monotonic()
      check = stereo_precheck(pre_eyes, objects[name])
      if near_lip and not check["carton_near_hand"]:
        # Only if the observed glove covers the small region the tote rim
        # leaves visible. Both eyes must have matched the print just above.
        check["covered"] = covered_at_contact(overhead, pre_eyes, objects[name])
        check["carton_near_hand"] = check["covered"]["carton_near_hand"]
      compute["pre_guard"] = monotonic() - t0
      supervisor.elapse(compute["pre_guard"], lambda: command(m.qa, m.qh))
      result["pre_guard"] = check
      if not check["carton_near_hand"]:
        result["exit"] = "visual_mismatch_pre"
        return result
    else:
      action = supervisor.choose(
        "confirm", "at_pre", ["CLOSE", "STOP"], state, lambda: command(m.qa, m.qh)
      )
    residual = np.linalg.norm(robot.palm()[:3, 3] - (aim @ lib["T_pre"][i])[:3, 3])
    result["pre_error_after_wait"] = residual
    if action != "CLOSE" or residual > 0.003:
      result["exit"] = "agent_stop_confirm" if action != "CLOSE" else "alignment_after_wait"
      return result
  qa, qh, delta = close_lift(
    robot,
    kin,
    lib,
    theta,
    i,
    m.qa,
    aim,
    onset=64,
    gain=1.6,
    blend=1.0,
    index_force=1.0,
    supervisor=supervisor,
  )
  result["preload"] = delta
  if not sprint.fast():
    camera("lifted")
  measured = read()
  result["grasp_error"] = qh - measured[1]
  result["effort"] = measured[2]
  log("closed", result["grasp_error"][:12].round(2), measured[2][:12].round(2))
  return transport(
    robot, reach, world, base, qa, qh, q_pre, result, look_at, camera, supervisor=supervisor
  )


def can_refine_standoff(r):
  """Allow the precise pregrasp QP to finish a small residual wrist rotation."""
  return bool(
    r.stalled
    and not r.cancelled
    and not r.lost
    and r.closest_mm >= 0
    and r.pos_error <= 0.010
    and r.rot_error <= np.deg2rad(5.0)
  )


def movement(m, result, supervisor=None):
  def go(stage, G, speed, ref=None, **kw):
    if supervisor:
      supervisor.stage(stage)
    result["exit"] = stage
    speed = sprint.speeds(stage, speed)
    r = None
    if ref is not None:
      r = m.move(G, speed=speed, q_ref=ref, w_joint=0.1, **kw)
    if r is None or r.closest == "retry skipped":
      r = m.move(G, speed=speed, **kw)
    result["moves"].append(dict(stage=stage, **r.summary()))
    log(
      stage,
      r.reached,
      round(1e3 * r.pos_error, 1),
      round(np.degrees(r.rot_error), 1),
      r.closest,
      r.at_limit,
    )
    if stage == "standoff" and not r.reached and can_refine_standoff(r):
      # Standoff is 80 mm outside the grasp. Keep the original report and
      # require the independent 2 mm pregrasp move before closing the hand.
      result["refine_standoff"] = True
      log("completing standoff orientation on approach")
      return True
    return r.reached

  return go


def release_window(T, xy):
  """Check the predicted carton centre, with margin inside the 20 mm slot window."""
  c = centre_of(T)
  return bool(np.max(np.abs(c[:2] - xy)) <= 0.014 and 1.025 <= c[2] <= 1.042 and T[2, 2] > 0.997)


def transport(
  robot,
  reach,
  world,
  base,
  qa,
  qh,
  q_pre,
  result,
  look_at,
  camera,
  traverse=0.17,
  diagonal=True,
  supervisor=None,
):
  bw = np.linalg.inv(base)
  read, command = robot.read, robot.command
  m = Mover(
    robot,
    reach,
    world,
    sprint.carry(CarryParams(w_max=0.32, arm_acc_max=3.5, tip_margin=0.0, limit_margin=0.015)),
    log=log,
  )
  m.hold(None, qa, qh, q_pre, squeeze=0.0)
  go = movement(m, result, supervisor)
  m.grasp_guard = SupportWatch()
  if os.getenv("TPG_EGO_QP") in ("baseline", "guarded"):
    from ego_qp import instrument_carry

    instrument_carry(m, result, stable=os.getenv("TPG_EGO_QP") == "guarded")
  current = robot.tracked_pose()[0]
  lift = current.copy()
  lift[2, 3] = 1.156
  look_at(centre_of(base @ lift))
  if not go("extract", lift, 0.17, tol=0.021, rot_tol=0.14, timeout=8.0):
    return result
  R = bw[:3, :3] @ yaw_matrix(np.pi / 2)
  if np.dot(R[:, 0], current[:3, 0]) < 0:
    R = R @ yaw_matrix(np.pi)

  def goal(x, y, z):
    return pose(R, (bw @ np.array([x, y, z, 1.0]))[:3])

  x, y = 0.9555, 0.7365
  overlap = supervisor is not None and supervisor.overlap
  if not sprint.fast():
    camera("extracted")
  loads = finger_loads(read()[2])
  result["extracted_loads"] = loads
  log("extraction loads", loads.round(2))
  if loads[0] < 0.08 or max(loads[1:]) < 0.08:
    result["exit"] = "empty_after_extract"
    return result
  look_at([x, y, 1.06])
  if not diagonal and not go("clear_bin", goal(1.122, 1.053, 1.144), 0.215, timeout=8.0, tol=0.055):
    return result
  early = overlap and sprint.predict()
  if not early and not go("transit", goal(1.103, 0.786, 1.125), traverse, timeout=11.0, tol=0.045):
    return result
  arrival = camera("arrived")
  defer_open = False
  if overlap:
    loads = finger_loads(read()[2])
    opposed = bool(not m.grasp_guard.lost and loads[0] >= 0.08 and max(loads[1:]) >= 0.08)
    if not opposed:
      result["exit"] = "unsupported_arrival"
      return result
    # At some torso yaws the left image shows the slot but the held carton
    # is outside the frame. Ask once when both are visible, never retry STOP.
    t0 = monotonic()
    cue = proximity(*arrival[0], centre_of(base @ robot.tracked_pose()[0]))
    result["compute_s"]["arrival_guard"] = monotonic() - t0
    result["arrival_guard"] = cue
    defer_open = not cue["carton_near_hand"]
    if not defer_open:
      supervisor.begin(
        "plan_open",
        "arrived",
        ["OPEN", "STOP"],
        dict(
          opposition=opposed,
          thumb_index_middle=loads.round(3).tolist(),
          slot_xy_m=[x, y],
          required_window_mm=14,
          **(
            dict(
              forecast="after extraction, approaching shelf",
              goal_base_mm=(1000 * goal(x, y, 1.011)[:3, 3]).round(1).tolist(),
            )
            if early
            else {}
          ),
        ),
      )
  if early and not go("transit", goal(1.103, 0.786, 1.125), traverse, timeout=11.0, tol=0.045):
    return result
  if not go("align", goal(1.063, y, 1.062), 0.13, timeout=8.0, tol=0.017, rot_tol=0.055):
    return result
  # Preserve clearance for the fingertips on the occupied side of the slot.
  sx, sy = x + (0.010 if sprint.fast() else 0.004), y - 0.006
  if not go("insert", goal(sx, sy, 1.037), 0.098, timeout=6.0, tol=0.010, rot_tol=0.04):
    return result
  go("lower", goal(sx, sy, 1.011), 0.045, timeout=4.0, fine=True, tol=0.005, rot_tol=0.03)
  predicted = base @ robot.tracked_pose()[0]
  if sprint.fast() and not m.grasp_guard.lost and not release_window(predicted, (x, y)):
    # With high traverse speed the measured wrist may trail the command.
    # Re-attach only after a short settle, never change the release tolerance.
    result["before_slot_correction"] = predicted
    for _ in range(10):
      command(m.qa, m.qh)
      m.grasp_guard.observe(m, m.qa, m.qh)
    predicted = base @ robot.tracked_pose()[0]
    delta = centre_of(predicted) - [x, y, 1.036]
    if (
      not m.grasp_guard.lost
      and not release_window(predicted, (x, y))
      and np.linalg.norm(delta) < 0.030
    ):
      go(
        "correct_slot", goal(sx, sy, 1.011), 0.055, timeout=0.8, fine=True, tol=0.004, rot_tol=0.03
      )
      predicted = base @ robot.tracked_pose()[0]
  result["release_prediction"] = predicted
  log("release check", centre_of(predicted).round(4))
  if m.grasp_guard.lost or not release_window(predicted, (x, y)):
    return result
  slot_eyes = camera("at_slot")
  if supervisor:

    def wait_at_slot():
      command(m.qa, m.qh)
      m.grasp_guard.observe(m, m.qa, m.qh)

    def supported():
      loads = finger_loads(read()[2])
      return bool(loads[0] >= 0.08 and max(loads[1:]) >= 0.08 and not m.grasp_guard.lost)

    error = centre_of(predicted)[:2] - [x, y]
    state = dict(
      inside_window=release_window(predicted, (x, y)),
      opposition=supported(),
      estimated_xy_error_mm=(1000 * error).round(1).tolist(),
      thumb_index_middle=finger_loads(read()[2]).round(3).tolist(),
    )
    if overlap:
      if defer_open:
        supervisor.begin("place", "at_slot", ["OPEN", "STOP"], state)
      action = supervisor.finish(wait_at_slot)
      if supervisor.calls[-1]["end"] > supervisor.calls[-1]["gate"]:
        slot_eyes = camera("slot_recheck")
      supervisor.stage("slot_guard")
      t0 = monotonic()
      check = proximity(*slot_eyes[0], centre_of(base @ robot.tracked_pose()[0]))
      result["compute_s"]["slot_guard"] = monotonic() - t0
      supervisor.elapse(result["compute_s"]["slot_guard"], wait_at_slot)
      result["slot_guard"] = check
      if not check["carton_near_hand"]:
        result["exit"] = "visual_mismatch_slot"
        return result
    else:
      action = supervisor.choose("place", "at_slot", ["OPEN", "STOP"], state, wait_at_slot)
    predicted = base @ robot.tracked_pose()[0]
    result["release_after_wait"] = predicted
    if action != "OPEN" or not supported() or not release_window(predicted, (x, y)):
      result["exit"] = "agent_stop_place" if action != "OPEN" else "unsafe_after_wait"
      return result
    supervisor.stage("release")
  m.release(q_pre, fraction=0.94, seconds=0.48 if sprint.fast() else 0.68, measured_unload_s=0.15)
  pull = m.palm_pose()
  pull[2, 3] += 0.067
  go("withdraw_up", pull, 0.072, tol=0.012, timeout=3.0)
  pull[0, 3] -= 0.17
  go("withdraw", pull, 0.14, tol=0.015, timeout=5.0)
  if supervisor:
    supervisor.stage("settle")
  for _ in range(18 if sprint.lookahead() else 60):
    command(m.qa, m.qh)
  eyes = camera("withdrawn")
  t0 = monotonic()
  result["shelf_observation"] = slot_fix(eyes, (x, y))
  if supervisor:
    duration = monotonic() - t0
    result["compute_s"]["shelf_check"] = duration
    supervisor.stage("verify")
    supervisor.elapse(duration, lambda: command(m.qa, m.qh))
  result["exit"] = "released"
  return result
