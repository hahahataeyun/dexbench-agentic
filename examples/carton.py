"""Single-carton QP approach, feedback grasp, lift, carry and release in CPU MuJoCo."""
import argparse
import json
from pathlib import Path

from settings import ROOT

import mujoco
import numpy as np

from tpg.deploy import dex_carton_policy as actor
from tpg.deploy import dex_carton_reach as reach
from tpg.deploy.grasp_core import GraspParams, lift_twist
from tpg.deploy.move import Mover
from tpg.reach.carry import Box
from tpg.robot import xarm6_wuji as hand


def close_and_lift(robot, handoff, bank, idx, theta):
  """Same feedback schedule as the carton evaluation. Keep one continuous physics state."""
  world = robot.w
  m, d = world.model, world.data
  qa, qh = handoff["qa_target"].copy(), handoff["qh"].copy()
  pre, grasp, squeeze = (bank[k][idx] for k in ("q_pre", "q_grasp", "q_squeeze"))
  relative = bank["T_grasp"][idx]
  policy = actor.DexCartonPolicy(theta, dt=.05)
  policy.reset(world.object_pose(), robot.palm_world(), relative, pre, grasp, squeeze)
  lo, hi = hand.hand_soft_limits()
  weights = np.array([1.] * 7 + [.1] * 6)
  params = GraspParams(lift_damping=.025)
  jp, jr = np.zeros((2, 3, m.nv))
  for k in range(190):
    if k % 5 == 0:
      _, q, effort = world.read()
      v, omega, s = policy.step(k * world.dt, world.object_pose(), robot.palm_world(), q, effort)
      goal = pre + min(s, 1.) * (grasp - pre) + max(0., s - 1.) * (squeeze - grasp)
      step = (np.clip(goal, lo, hi) - qh) / 5
    qh += step
    if k < 150:
      velocity = v.copy()
      if k >= 80:
        velocity[2] += .18 / (70 * world.dt) * np.sin(np.pi * (k - 80 + .5) / 70) ** 2
      mujoco.mj_jacSite(m, d, jp, jr, world.palm)
      dq = weights * lift_twist(jp[:, world.arm_dof] * weights, jr[:, world.arm_dof] * weights,
                                velocity, omega, params)
      qa = np.clip(qa + world.dt * np.clip(dq, -1.5, 1.5), robot.kin.arm_lower, robot.kin.arm_upper)
    world.command(qa + robot.gravity_ff(), qh)
  return qa, qh


def ask(stage, actions, **measurements):
  """One JSON observation on stdout and one action on stdin. Simulated time pauses here."""
  print(json.dumps(dict(stage=stage, actions=[*actions, "STOP"], **measurements),
                   allow_nan=False, default=lambda x: x.item()), flush=True)
  try:
    reply = input().strip()
  except EOFError:
    return None
  return reply if reply in actions else None


def run(args):
  bank, _, digest = reach.load_candidates()
  theta = actor.load(ROOT / "weights/carton_actor.npz", library_sha256=digest)
  robot = reach.CartonReach()
  w = robot.w
  reach.reset_world(w, reach.carton_pose(args.x, args.y, args.yaw))
  start = w.object_pose()
  ranked = robot.rank(bank, start, top=len(bank["q_pre"]))
  report = dict(success=False, stage="rank", feasible=[row["idx"] for row in ranked])
  if not ranked:
    return report
  idx = args.candidate if args.candidate is not None else ranked[0]["idx"]
  if args.interactive:
    choice = ask("choose", [str(i) for i in report["feasible"]], candidates=ranked)
    if choice is None:
      return dict(report, reason="stopped")
    idx = int(choice)
  if idx not in report["feasible"]:
    return dict(report, reason="candidate is infeasible")
  approach = robot.run(w.snapshot(), start, bank["T_pre"][idx], bank["q_pre"][idx])
  report.update(stage="approach", candidate=idx, approach=approach["reason"],
                approach_error_mm=round(float(approach["pos_err_mm"]), 2),
                contact_ticks=approach["contact_ticks"])
  if not approach["ok"]:
    return report
  if args.interactive and not ask("confirm", ["CLOSE"], candidate=idx,
                                  position_error_mm=report["approach_error_mm"],
                                  rotation_error_deg=approach["rot_err_deg"],
                                  contacts=report["contact_ticks"]):
    return dict(report, reason="stopped")
  qa, qh = close_and_lift(robot, approach, bank, idx, theta)
  raised = w.object_pose()
  rise = float(raised[2, 3] - start[2, 3])
  report.update(stage="lift", rise_mm=round(1000 * rise, 1))
  if rise < .05:
    return report
  # Apply the same gravity compensation on the transition back to the QP.
  command = w.command
  w.command = lambda a, h: command(a + robot.gravity_ff(), h)
  mover = Mover(w, robot.reach, [Box(*reach.SUPPORT, .008, .004, "table")], log=lambda *_: None)
  open_hand = bank["q_pre"][idx]
  mover.hold(None, qa, qh, open_hand, squeeze=0.)
  mover.mark_grip()
  goal = raised.copy()
  goal[:2, 3] = start[:2, 3] + [args.dx, args.dy]
  for stage, speed in (("carry", args.speed), ("lower", .05)):
    if stage == "lower":
      goal[2, 3] = reach.TABLE_TOP + .012
    result = mover.move(goal, fine=True, speed=speed, tol=.003, rot_tol=.025, timeout=6.)
    report.update(stage=stage, **{stage+"_error_mm": round(float(result.object_error)*1e3, 1)})
    if not result.reached or result.lost:
      return dict(report, lost=bool(result.lost), stalled=bool(result.stalled), at_limit=list(result.at_limit))
  if args.interactive and not ask("place", ["OPEN"], object_error_mm=report["lower_error_mm"],
                                  height_mm=1000 * (w.object_pose()[2, 3] - reach.TABLE_TOP),
                                  contacts=w.contacts5().tolist()):
    return dict(report, reason="stopped")
  mover.release(open_hand, fraction=1., seconds=.6)
  mover.open_fully(open_hand, seconds=.5)
  end = w.object_pose()
  delta = float(np.linalg.norm(end[:2, 3] - goal[:2, 3]))
  height = float(end[2, 3] - reach.TABLE_TOP)
  clear = not w.contacts5().any()
  report.update(stage="release", final_xy_error_mm=round(1000 * delta, 1),
                final_height_mm=round(1000 * height, 1), fingers_clear=clear,
                success=bool(delta < .02 and abs(height) < .005 and clear and end[2, 2] > .98))
  return report


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  pick = parser.add_mutually_exclusive_group()
  pick.add_argument("--interactive", action="store_true", help="choose, confirm close and confirm release over stdio")
  pick.add_argument("--candidate", type=int, help="index in the 20-pose library (default: IK rank 1)")
  parser.add_argument("--json", type=Path)
  for name, default in (("x", .45), ("y", -.30), ("yaw", .2), ("dx", .0), ("dy", .10), ("speed", .13)):
    parser.add_argument("--" + name, type=float, default=default)
  args = parser.parse_args()
  if not all(np.isfinite(v) for v in (args.x, args.y, args.yaw, args.dx, args.dy, args.speed)) or args.speed <= 0:
    parser.error("use finite values and a positive speed")
  result = run(args)
  text = json.dumps(result, allow_nan=False, default=lambda x: x.item())
  print(text)
  if args.json:
    args.json.parent.mkdir(exist_ok=True, parents=True)
    args.json.write_text(text+"\n")
