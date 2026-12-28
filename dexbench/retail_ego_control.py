"""R1/R2 ego policy. No simulator imports, actor poses or named contact measurements."""

import json
import os
from dataclasses import replace
from time import monotonic

import ego_async as sprint
import numpy as np
import r2_scene
import retail_rb
from dexbench_pick import boxes_in_base
from ego_support import GripReserve, SupportWatch, finger_loads
from rb_lift import payload_margin
from retail_ego_vision import localize

from tpg.deploy.geometry_plan import geometry_plan
from tpg.deploy.move import Mover, pose, yaw_matrix
from tpg.deploy.pipeline import Abort, RunConfig
from tpg.heatmap.runtime import MeshTarget, for_asset
from tpg.objects import ycb
from tpg.reach import posture_pref
from tpg.reach.carry import Box, CarryParams
from tpg.sim import scene


def log(*args):
  print("[ego policy]", *args, flush=True)


class Robot:
  """Static stereo fix until lift, then an explicit kinematic prediction."""

  def __init__(self, read, command, target):
    self.read = read
    self.command = command
    self.target = target
    self.relative = None

  def palm(self):
    p, r = self.fk(*self.read()[:2])
    return pose(r, p)

  def lift(self):
    self.relative = np.linalg.inv(self.palm()) @ self.target

  def tracked_pose(self):
    return (self.target if self.relative is None else self.palm() @ self.relative), 0.0

  def fault(self):
    return None

  def wait_tick(self):
    pass


def prepare(task):
  import r3_three_point

  policy = r3_three_point.load_policy()
  name = "dexbench_tc2" if task == "r2" else "dexbench_apple_v04"
  asset = MeshTarget(ycb.load(name).mesh(), name=name)
  for_asset(asset)
  if task == "r2" and sprint.fast():
    # Geometry only. Never cache measured locations or a plan for a given row.
    from tpg.reach.controller import _neighbour_cloud

    for dims in ((0.0534, 0.1348), (0.0572, 0.1461), (0.066, 0.1242), (0.066, 0.1686)):
      _neighbour_cloud(r2_scene.can_mesh(dims))
    # Prepare both one-sided access configurations as well. Only the
    # current stereo fits decide which configuration to use, or to rebuild.
    bank = {}
    for direction in (0, -1, 1):
      origin = np.eye(4)
      left_or_right = np.eye(4)
      left_or_right[0, 3] = direction * 0.08
      settings = r2_scene.edge_plan(
        json.loads(os.getenv("TPG_PLAN", "{}")), origin, [left_or_right] if direction else [], 0.066
      )
      nominal = geometry_plan(asset, origin, settings, ground_z=0.0, clutter=True)
      cfg = configuration(False, nominal, (), 0.0)
      key = preparation_key(cfg)
      if key not in bank:
        bank[key] = retail_rb.PreparedPipeline(
          asset, policy, cfg, 0.5 * cfg.lift_height, geometry=True
        )
    return asset, policy, asset, bank
  return asset, policy


def preparation_key(cfg):
  # PreparedPipeline.take performs the full configuration check again.
  return (cfg.lift_height, cfg.v2_lift_hand, dict(cfg.reach_overrides).get("via_dist"))


def configuration(apple, plan, limits, height):
  return RunConfig(
    place=False,
    hold_time=0.1,
    end_at_lift=True,
    reach_stuck_time=0.75,
    approach=plan["approach"],
    v2_lift_hand=plan.get("lift_hand", "support" if apple else "policy"),
    rb13_coherent_lead=True,
    rb13_tuck=apple,
    table_z=height,
    lift_height=plan["lift"],
    approach_overrides=tuple(plan.get("approach_overrides", {}).items()),
    select_overrides=tuple(plan.get("select_overrides", {}).items()),
    reach_overrides=(
      ("boxes", limits),
      ("neighbour_fingertips", False),
      ("margin_tip_ground", 0.0),
      ("timeout_tol", 0.020),
      ("joint1_range", 2.6),
      ("wrist_range", 4.2),
      ("via_dist", 0.10),
      *plan.get("reach_overrides", {}).items(),
    ),
  )


def make_pipeline(task, model, bot, base, fixtures, found, idx, stage, report):
  from tpg.select.clutter import Envelope, PadCorridor, nearby_fixtures

  building = monotonic()
  apple = task == "r1"
  asset, policy = model[:2]
  neighbor = model[2] if len(model) > 2 else asset
  bw = np.linalg.inv(base)
  centre = np.mean([asset.bbox_min, asset.bbox_max], axis=0)
  half = (np.array(asset.bbox_max) - asset.bbox_min) * 0.5
  t0 = found[idx]["T"]
  height = float(t0[2, 3] + t0[2, :3] @ centre - abs(t0[2, :3]) @ half)
  static = boxes_in_base(fixtures, bw)
  others = [obs for i, obs in enumerate(found) if i != idx]
  plan = json.loads(os.getenv("TPG_PLAN", "{}"))
  if not apple:
    plan = r2_scene.edge_plan(plan, t0, [o["T"] for o in others], 0.066)
  band = os.getenv("TPG_QP_RAIL") == "1"
  plan = geometry_plan(
    asset, t0, plan, ground_z=height, clutter=True, fixtures=fixtures if band else (), fit_band=band
  )
  if apple and os.getenv("TPG_EGO_TOP_MM"):
    # Top insertion uses the existing controller limit and its 12 mm floor guard.
    plan["reach_overrides"]["top_insert"] = 0.001 * float(os.environ["TPG_EGO_TOP_MM"])
  report["plan"] = plan
  near, far, caps, envelopes = [], [], [], []
  for j, obs in enumerate(others):
    t = bw @ obs["T"]
    h = np.array(obs["half"])
    c = np.array([0, 0, h[2]])
    box = dict(
      centre=t[:3, 3] + t[:3, :3] @ c,
      half=h,
      rot=t[:3, :3],
      name=f"seen_{j}",
      margin=0.006,
      object_margin=0.004,
    )
    if np.linalg.norm(t[:3, 3] - bot.target[:3, 3]) >= 0.25:
      far.append(box)
      continue
    other = neighbor if apple else r2_scene.can_mesh((float(h[0] * 2), float(h[2] * 2)))
    near.append((other, t))
    envelopes.append(Envelope.at(t, c, h, rounded=apple))
    if not apple:
      top = box["centre"][2] + abs(t[2, :3]) @ h
      caps.append(
        dict(
          name=f"cap_{j}",
          centre=np.r_[box["centre"][:2], top + 0.105],
          half=np.r_[h[:2] / 2, 0.1],
          margin=0.006,
        )
      )
  boxes = static + far + caps
  limits = tuple(
    (
      tuple(b["centre"]),
      tuple(b["half"]),
      tuple(np.ravel(b["rot"])) if "rot" in b else None,
      b["margin"],
    )
    for b in boxes
  )
  cfg = configuration(apple, plan, limits, height)
  prepared = model[3].get(preparation_key(cfg)) if len(model) > 3 else None
  if prepared:
    report["preparation"] = prepared.stats
  report["geometry_s"] = monotonic() - building
  building = monotonic()
  pipe = retail_rb.pipeline(bot, asset, policy, cfg, log, stage, prepared=prepared)
  report["construct_s"] = monotonic() - building
  bot.fk = pipe._palm_pose
  pipe.reach.set_anchor(np.array(plan["anchor"]), plan["sigma"])
  pipe.reach.set_neighbours(near, bot.target)
  envelopes.extend(
    nearby_fixtures(
      static, bot.target[:3, 3] + bot.target[:3, :3] @ centre, np.linalg.norm(half) + 0.13
    )
  )
  reach = pipe.reach
  corridor = PadCorridor(reach.heatmap, reach._scores, reach.select_params, bot.target, envelopes)
  if not apple and sprint.fast():
    side = sprint.open_row_side(t0, (o["T"] for o in others), 0.066)
    report["open_row_side"] = side
    if side:
      report["palm_exit"] = plan.get("lift_hand") == "palm"
      corridor = sprint.OpenSide(
        corridor, reach.heatmap.axis, t0[0, :3], side, square=report["palm_exit"]
      )
  reach.select_params = replace(reach.select_params, corridor=corridor)
  carry = [
    Box(
      tuple(b["centre"]),
      tuple(b["half"]),
      b["margin"],
      b.get("object_margin", b["margin"]),
      b["name"],
      tuple(np.ravel(b["rot"])) if "rot" in b else None,
    )
    for b in boxes
  ]
  return pipe, carry, centre, half


def fruit_options(base, found):
  """Score finger access in the robot frame using only fitted surfaces."""
  from tpg.select.clutter import Envelope, round_candidates

  bw = np.linalg.inv(base)
  items = {
    i: Envelope.at(bw @ obs["T"], np.array([0, 0, 0.0352]), np.full(3, obs["radius"]), rounded=True)
    for i, obs in enumerate(found)
  }
  usable = [i for i, obs in enumerate(found) if obs.get("eligible")]
  if not usable:
    return {}
  ranked = round_candidates(items, usable, tray=True, preferred_span=0.073)
  for row in ranked:
    obs = found[row["name"]]
    obs["access_score"] = round(float(row["quality_mm"]), 1)
    obs["pad_clearance_mm"] = row["clearance_mm"]
  return {
    f"P{row['name']}": row["name"]
    for row in ranked
    if row["quality_mm"] > ranked[0]["quality_mm"] - 25
  }


def solve(
  task,
  base,
  fixtures,
  read,
  command,
  wait,
  look_at,
  camera,
  sup,
  report,
  model,
  clear_boxes,
  *,
  study_intent=None,
  neck_feedback=None,
):
  report["exit"] = "scan"
  sup.stage("scan")
  pair = camera("scan00")
  t = monotonic()
  found = localize(task, pair)
  choices = (
    fruit_options(base, found)
    if task == "r1"
    else {f"P{i}": i for i, obs in enumerate(found) if obs.get("eligible")}
  )
  report["detection_s"] = monotonic() - t
  report["detections"] = found
  sup.elapse(report["detection_s"])
  if not choices:
    report["exit"] = "no_detection"
    return
  candidates = {
    key: dict(
      confidence=round(found[i]["confidence"], 3),
      pixel_xy_480=found[i]["pixel"],
      **(
        {
          "finger_access_score": found[i]["access_score"],
          "pad_clearance_mm": found[i]["pad_clearance_mm"],
        }
        if task == "r1"
        else {"lid_score": round(found[i]["lid_score"], 3)}
      ),
    )
    for key, i in choices.items()
  }
  log("candidates", candidates)
  import ego_qp
  from ego_view_study import Menu, attach, preferences

  def stage(label):
    phase = {"Approach": "reach", "Hand-off": "close", "Lift": "lift", "Hold": "hold"}.get(
      label.split(":")[0], label
    )
    sup.stage(phase)
    if phase == "lift" and bot.relative is None:
      bot.lift()

  request = study_intent if study_intent is not None else preferences(os.environ)
  planner = request if isinstance(request, ego_qp.Planner) else None
  preview = planner is not None and planner.preview
  if planner:
    report["planner"] = planner.mode
    report["winner_only"] = planner.winner_only
    request = ego_qp.PROFILES["BASE"]
  menu = isinstance(request, Menu)
  selection = dict(candidates=candidates)
  offered = {k: (k, request) for k in choices}
  if menu:
    offered, selection["motion"] = request.offer(choices)
    report["priority"] = request.priority
    if request.priority == "adaptive" and task == "r2":
      from ego_view_study import lift_context

      for name, index in choices.items():
        candidates[name].update(lift_context(found, index, json.loads(os.getenv("TPG_PLAN", "{}"))))
  if preview:
    start_screen = monotonic()
    rollouts = report["previews"] = {}
    prepared = {}
    inv = np.linalg.inv(base)
    static = boxes_in_base(fixtures, inv)
    qa, qh, _ = read()
    if task == "r1" and os.getenv("TPG_EGO_APPLE_SIZE") == "1":
      raise ValueError("Screening requires the same mesh for preview and execution")
    for key, index in list(choices.items())[:2]:
      probe = Robot(read, command, inv @ found[index]["T"])
      info = {}
      bundle = make_pipeline(task, model, probe, base, fixtures, found, index, stage, info)
      prepared[key] = probe, bundle, info
      rollouts[key] = ego_qp.preview(
        bundle[0],
        np.r_[qa, qh[:12]],
        probe.target,
        bundle[2],
        static,
        info.get("palm_exit", False),
        neck_feedback,
        winner_only=planner.winner_only,
      )
      if rollouts[key]["order"]:
        break
    offered, motion = ego_qp.menu(rollouts, planner.mode == "agent")
    report["screen_s"] = monotonic() - start_screen
    sup.elapse(report["screen_s"])
    if not offered:
      report["exit"] = "no_feasible_motion"
      return
    menu = planner.mode == "agent"
    if menu:
      selection["motion"] = motion
    selection["candidates"] = {k: candidates[k] for k, _ in offered.values()}
  sup.begin("choose", "scan00", [*offered, "STOP"], selection)
  # Distinct styles imply distinct arm commands, so require an explicit
  # decision before the first approach command even with just one object.
  predict = sprint.predict() and task == "r2" and len(offered) == 1 and not menu
  selected = next(iter(offered)) if predict else sup.finish(wait)
  report["choice"] = selected
  if selected == "STOP":
    report["exit"] = "agent_stop_choose"
    return
  item, request = offered[selected]
  idx = choices[item]
  t0 = found[idx]["T"]
  look_at(t0[:3, 3] + np.r_[0.0, 0.0, found[idx]["half"][2]])
  sup.stage("plan")
  start = monotonic()
  if task == "r1" and os.getenv("TPG_EGO_APPLE_SIZE", "0") == "1":
    from retail_ego_apples import size_proxy

    name, t0 = size_proxy(found[idx])
    report["proxy"] = name
    # Leave the raw detections intact for stereo replay and error analysis.
    found = found.copy()
    found[idx] = dict(found[idx], T=t0)
    model = (MeshTarget(ycb.load(name).mesh(), name=name), model[1], model[0])
  if preview:
    bot, (pipe, boxes, c, h), info = prepared[item]
    report.update(info)
    report["motion_selected"] = next(k for k, v in ego_qp.PROFILES.items() if v == request)
  else:
    bot = Robot(read, command, np.linalg.inv(base) @ t0)
    pipe, boxes, c, h = make_pipeline(task, model, bot, base, fixtures, found, idx, stage, report)
  if planner and planner.mode != "carry":
    ego_qp.geometry(pipe.reach, neck_feedback, report, taper=True)
    if planner.wrap_mm is not None:
      report["wrap_mm"] = planner.wrap_mm
      ego_qp.narrow(pipe.reach, planner.wrap_mm)
  if request is not None:
    report["reach_intent"] = vars(request)
    attach(
      pipe.reach,
      request,
      c,
      boxes_in_base(fixtures, np.linalg.inv(base)),
      report,
      instrument=study_intent is not None,
    )
  if os.getenv("TPG_RB_LIFT_QP") == "1":
    from tpg.reach.lift import LiftProjection

    pipe.lift_projection = LiftProjection(pipe.reach, boxes, dt=pipe.dt)
    report["lift_projection"] = pipe.lift_projection.info
  report["planning_s"] = monotonic() - start
  sup.elapse(report["planning_s"])

  def ask_close(early=False):
    frame = "forecast" if early else "above"
    current = camera(frame)
    extra = {}
    candidate = candidates[item].copy()
    if predict or (menu and task == "r2"):
      from retail_ego_vision import pixel, sleeve

      estimate = found[idx]["T"]
      observed = sleeve(current, *estimate[:2, 3])
      red = float(observed[:, 0].mean())
      if predict:
        report["forecast"]["observed_red"] = red
      else:
        report["observed_red"] = red
      if red < 0.09:
        raise Abort("Cannot verify the predicted can in the current head view")
      candidate["pixel_xy_480"] = pixel(current[0], estimate[:3, 3] + h[2] * estimate[:3, 2])
      extra = dict(
        predicted_target_base_mm=(1000 * bot.target[:3, 3]).round(1).tolist(),
        red_fraction=round(red, 3),
      )
    state = dict(candidate=candidate, approach=report["plan"]["approach"], **extra)
    if early:
      sup.predict_close(frame, selected, state)
    else:
      sup.begin("plan_close", frame, ["CLOSE", "STOP"], state)

  close_approved = False
  send = pipe._send

  def gate_palm_approach(phase, extra):
    nonlocal close_approved
    # For a palm-following lift, wait outside contact rather than hold
    # the fingertips still at the (potentially marginal) hand-off.
    if (
      report.get("palm_exit")
      and not close_approved
      and phase == "reach"
      and "tip_error" in extra
      and np.min(extra["tip_error"]) < 0.080
    ):
      report.get("forecast", report)["close_gate_tip_mm"] = (
        (1000 * np.asarray(extra["tip_error"])).round(1).tolist()
      )
      if sup.finish(wait) != "CLOSE":
        raise Abort("Agent declined close")
      close_approved = True

  if predict:
    # Restrict speculative motion to the first part of an open-hand approach.
    # The first of a distance gate, a time gate or a reply ends speculation.
    report["forecast"] = dict(choice=selected)
    speculative_start = sup.tick()
    if sprint.lookahead():
      ask_close(early=True)
      report["forecast"]["parallel_close"] = True

    def authorize_selection():
      actual = sup.finish(wait)
      report["forecast"]["chosen"] = actual
      report["choice"] = actual
      if actual != selected:
        raise Abort("Can selection was vetoed")
      if not sprint.lookahead():
        ask_close()

    def predictive_send(phase, arm, fingers, **extra):
      if "chosen" not in report["forecast"]:
        distances = np.asarray(extra.get("tip_error", [0.0]))
        if "start_phase" not in report["forecast"]:
          report["forecast"].update(
            start_phase=phase,
            start_tip_mm=(1000 * distances).round(1).tolist()
            if np.isfinite(distances).all()
            else None,
          )
        if (
          phase != "reach"
          or not np.isfinite(distances).all()
          or distances.min() < 0.095
          or sup.tick() - speculative_start >= 149
          or sup.ready()
        ):
          report["forecast"].update(
            gate_phase=phase,
            gate_tip_mm=(1000 * distances).round(1).tolist()
            if np.isfinite(distances).all()
            else None,
          )
          authorize_selection()
      if "chosen" in report["forecast"]:
        gate_palm_approach(phase, extra)
      return send(phase, arm, fingers, **extra)

    pipe._send = predictive_send
  else:
    ask_close()
    if menu and task == "r2":

      def selected_send(phase, arm, fingers, **extra):
        gate_palm_approach(phase, extra)
        return send(phase, arm, fingers, **extra)

      pipe._send = selected_send
  reach = pipe._reach

  def authorized_reach():
    target = reach()
    if predict and "chosen" not in report["forecast"]:
      authorize_selection()
    if not close_approved and sup.finish(wait) != "CLOSE":
      raise Abort("Agent declined close")
    if study_intent is not None and task == "r2":
      from retail_ego_vision import sleeve

      at_pre = camera("at_pre")
      report["red_at_pre"] = sleeve(at_pre, *t0[:2, 3])[:, 0]
    elif not (task == "r2" and sprint.fast()):
      camera("at_pre")
    return target

  pipe._reach = authorized_reach
  report["exit"] = "approach"
  result = pipe.run()
  if getattr(pipe.reach, "reach_view", None) is not None:
    report["reach_view"] = pipe.reach.reach_view.summary()
  report.update(pick=result["outcome"], reason=result.get("reason"))
  if sup.pending is not None:
    sup.finish(wait)
  log("pick", report["pick"], report["reason"])
  if report["pick"] != "lifted" or bot.relative is None:
    report["exit"] = "pick_failed"
    return
  params = CarryParams(
    v_const=0.15,
    w_max=0.4,
    arm_vel_max=2.0,
    arm_acc_max=8.0,
    tip_margin=0.0,
    payload_margin=payload_margin(),
  )
  if task == "r2":
    params = sprint.carry(params)
  palm_exit = task == "r2" and report.get("palm_exit", False)
  if palm_exit:
    # The palm-following lift leaves the can with a more compliant grip.
    # Reduce inertial loading when turning from extraction into transit.
    params = replace(params, w_max=0.65, arm_acc_max=4.8)
  m = Mover(bot, pipe.reach, boxes, params, log=log)
  m.hold(None, *pipe._grasp_q, pipe._handoff_q[1], squeeze=0.0)
  m.ctrl._set(m.qa, m.qh)
  m.set_boxes(clear_boxes(m.ctrl, []))
  if task == "r1" and os.getenv("TPG_EGO_GRIP_RESERVE", "1") == "1":
    report["reserve"] = {}
    from retail_ego_fingers import Wrap

    guard = Wrap if os.getenv("TPG_EGO_WRAP", "1") == "1" else GripReserve
    m.grasp_guard = guard(m, pipe.core_v2, report["reserve"])
  elif palm_exit:
    report["reserve"] = {}
    m.grasp_guard = GripReserve(m, pipe.core_v2, report["reserve"])
  else:
    m.grasp_guard = SupportWatch()
  if study_intent is not None:
    ego_qp.instrument_carry(m, report, stable=bool(planner and planner.carry))
  sup.stage("support")
  for _ in range(15):
    m.grasp_guard.observe(m, m.qa, m.qh)
    # Apply each bounded finger update during the stationary hold. Repeating
    # the last command here would accumulate a jump at the first carry tick.
    if task == "r1" or palm_exit:
      command(m.qa, m.qh)
    else:
      wait()
  if not (task == "r2" and sprint.fast()):
    camera("lifted")
  loads = finger_loads(read()[2])
  report["load_after_lift"] = loads
  if m.grasp_guard.lost or min(loads[0], max(loads[1:])) < 0.08:
    report["exit"] = "no_opposition"
    return
  tg = base @ bot.tracked_pose()[0]
  x, y, z = tg[:3, 3]
  if task == "r2":
    goal = np.array([3.2, 1.9, 0.87])
    targets = r2_scene.centre_exit(
      t0,
      tg,
      [
        dict(xyz=[x, y - 0.22, z + 0.01], speed=0.06),
        dict(xyz=[x + 0.15, 2.20, z + 0.03], speed=0.15),
        dict(xyz=goal, speed=0.15, fine=True),
      ],
    )
    if sprint.fast():
      speeds = (0.060, 0.140, 0.26, 0.34) if palm_exit else (0.087, 0.19, 0.35, 0.425)
      for g, velocity in zip(targets, speeds, strict=True):
        g["speed"] = velocity
    window = np.array([0.118, 0.178])
  else:
    goal = np.array([2.6, 0.25, 0.87])
    targets = [
      dict(xyz=[x, y, z + 0.08], speed=0.05),
      dict(xyz=[x - 0.15, y, z + 0.10], speed=0.08),
      dict(xyz=[2.80, 0.45, max(z, 0.98)], speed=0.15),
      dict(xyz=goal, speed=0.12, fine=True),
    ]
    window = np.array([0.177, 0.118])
  bw = np.linalg.inv(base)
  initial = bot.tracked_pose()[0]
  a0 = np.arctan2(initial[1, 3], initial[0, 3])
  prefs = posture_pref.parse(os.getenv("TPG_POSTURE_JSON"))
  report["moves"] = []
  for i, target in enumerate(targets):
    if i == (1 if predict else 2):
      camera("arrived")
      sup.begin(
        "plan_open",
        "arrived",
        ["OPEN", "STOP"],
        dict(
          thumb_index_middle=finger_loads(read()[2]).round(3).tolist(),
          basket_xy=goal[:2].tolist(),
          **(
            dict(
              forecast="after initial extraction",
              goal_m=goal.tolist(),
              basket_half_m=window.tolist(),
            )
            if predict
            else {}
          ),
        ),
      )
    stage_name = ["extract", "clear", "carry", "place"][i]
    sup.stage(stage_name)
    report["exit"] = stage_name
    look_at((base @ bot.tracked_pose()[0])[:3, 3] + np.r_[0, 0, h[2]] if i < 3 else goal)
    p = (bw @ np.r_[target["xyz"], 1])[:3]
    angle = np.arctan2(p[1], p[0]) - a0
    G = pose(yaw_matrix(angle) @ initial[:3, :3], p)
    if i == 2 and prefs:
      with retail_rb.transport_posture(m, prefs, "transport"):
        res = m.move(G, speed=target["speed"], rot_tol=0.6, timeout=12.0)
    else:
      fine = target.get("fine", False)
      previous_hook = m.ctrl.motion_hook
      if fine and task == "r2" and sprint.fast():
        m.ctrl.motion_hook = sprint.braking_cap
        report["braking"] = True
      try:
        res = m.move(
          G, speed=target["speed"], fine=fine, rot_tol=0.3 if fine else 0.6, timeout=12.0
        )
      finally:
        m.ctrl.motion_hook = previous_hook
    report["moves"].append(res.summary())
    log("goal", i, res.reached, res.lost, res.pos_error)
    if res.lost or not (res.reached or res.pos_error < 0.03):
      if sup.pending is not None:
        sup.finish(wait)
      return
  action = sup.finish(wait)
  if not (task == "r2" and sprint.fast()):
    camera("at_basket")
  pred = base @ bot.tracked_pose()[0]
  err = abs((pred[:3, 3] + pred[:3, :3] @ c - goal)[:2])
  loads = finger_loads(read()[2])
  report.update(predicted_at_release=pred, load_at_release=loads)
  if action != "OPEN" or np.any(err + h[:2] > window) or min(loads[0], max(loads[1:])) < 0.08:
    report["exit"] = "release_refused"
    return
  sup.stage("release")
  report["exit"] = "released"
  m.release(
    scene.nominal_hand_pose(),
    fraction=1.0,
    seconds=0.55 if task == "r2" and sprint.fast() else 0.8,
    object_half=tuple(h),
    centre_offset=tuple(c),
    measured_unload_s=0.16,
  )
  sup.stage("withdraw")
  P = m.palm_pose()
  m.move(pose(P[:3, :3], P[:3, 3] + [0, 0, 0.08]), speed=0.1, timeout=3.0)
  sup.stage("settle")
  # A released can can roll to the edge before the strict one-second
  # rest window starts. Keep stepping the live judge through that window.
  # Every tick counts. The simulator stops on the first terminal result.
  for _ in range(270 if task == "r2" and sprint.fast() else 170):
    wait()
