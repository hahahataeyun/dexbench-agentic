"""Read-only timing audit for onboard R2/R3. All supplied attempts remain in the denominator."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read(path):
  return json.loads(path.read_text())


def audit(path):
  data = read(path / "result.json")
  tl = read(path / "timeline.json")
  session = read(path.parent / "agent_session.json")
  if (session["model"], session["reasoningEffort"], session["serviceTier"]) != (
    "gpt-6.3-astra",
    "medium",
    "priority",
  ):
    raise ValueError("Unexpected decision agent")
  hz = tl["tick_hz"]
  if hz != 100:
    raise ValueError("Unknown clock")
  first = data["first"]
  key = min(first, key=lambda k: (first[k], k == "success", k == "time_out"), default=None)
  success = key == "success"
  if success != data.get("slot_success", data.get("success")):
    raise ValueError("Wrong terminal order")
  finish = first.get(key, data["ticks"])
  snap = data["control"]
  task = data.get("task", "r3")
  phases = {e["stage"]: e["tick"] for e in tl["events"]}
  calls = tl["calls"]
  if success:
    if task == "r3":
      obj = snap["selected"]
      chosen = f"G{obj['idx']}_{obj['sym']}"
    else:
      chosen = snap["choice"]
    used = [c for c in calls if not c.get("invalidated")]
    if [c["action"] for c in used] != [chosen, "CLOSE", "OPEN"]:
      raise ValueError("Incorrect action sequence")
    if not (
      used[0]["end"]
      <= used[1]["end"]
      <= phases["close"]
      < used[2]["start"]
      <= used[2]["end"]
      <= phases["release"]
      <= finish
    ):
      raise ValueError("Actuation before approval")
  blocked = 0
  request_paths = sorted(path.glob("request_??.json"))
  requests = [read(p) for p in request_paths]
  if len({r["nonce"] for r in requests}) != len(requests):
    raise ValueError("Reused decision nonce")
  if len(requests) < len(calls) or (success and len(requests) != len(calls)):
    raise ValueError("Incomplete request log")
  gate_s = {}
  issued = 0
  added_delay = 0.0
  last = 0
  use = np.zeros(data["ticks"] + 1, dtype=bool)
  for i, c in enumerate(calls):
    a, b = c["start"], c["end"]
    gate = c.get("gate", a)
    req = requests[i]
    if not (path / req["frame"] / "left.png").is_file():
      raise ValueError("Missing live head frame")
    forecast = req["state"].get("if_chosen")
    if forecast is not None:
      if not (
        session.get("concurrent")
        and i == 1
        and c["phase"] == "plan_close"
        and forecast == c["if_chosen"]
        and forecast in requests[0]["options"]
        and c["invalidated"] == (forecast != calls[0]["action"])
        and req["state"]["selection_nonce"] == requests[0]["nonce"]
        and requests[0]["tick"] <= a <= last
      ):
        raise ValueError("Predictive decision not bound to the selection")
    elif "replaces_nonce" in req["state"]:
      if not (
        i == 2
        and session.get("concurrent")
        and calls[1].get("invalidated")
        and calls[1]["action"] == "CLOSE"
        and req["state"]["replaces_nonce"] == requests[1]["nonce"]
        and req["state"]["chosen"] == calls[0]["action"]
        and req["frame"] == "corrected_above"
        and c["phase"] == "plan_close"
        and not c.get("invalidated")
        and calls[0]["end"] <= a <= last
      ):
        raise ValueError("Invalid overlapping correction")
    elif last > a or c.get("invalidated"):
      raise ValueError("Unexpected overlapping decisions")
    if not (
      last <= gate
      and a == req["tick"] <= gate <= b <= data["ticks"]
      and a <= c["arrival_tick"] <= b
    ):
      raise ValueError("Inconsistent servo timestamps")
    if b < max(gate, a + math.ceil(c["latency_s"] * hz)):
      raise ValueError("Model response consumed too early")
    if c["action"] != "STOP":
      reply = read(path / f"decision_{i:02d}.json")
      if not (
        req["phase"] == c["phase"]
        and req["seq"] == i == reply["seq"]
        and reply["model"] == session["model"] == c["model"]
        and req["nonce"] == reply["nonce"]
        and reply["action"] == c["action"] in req["options"]
        and 0 < reply["client_s"] <= c["latency_s"]
        and reply["tier"] == "priority"
        and reply["bytes"] > 0
        and reply["effort"] == "medium"
        and not c.get("error")
      ):
        raise ValueError("Invalid agent provenance")
      floor = session.get("test_close_min_s", 0.0)
      injected = reply.get("test_delay_s", 0.0)
      if not (0 <= injected <= floor <= 15):
        raise ValueError("Invalid delivery delay")
      if floor and req["frame"] == "forecast" and c["action"] == "CLOSE":
        if c["latency_s"] < floor or c["latency_s"] < reply["client_s"] + injected:
          raise ValueError("Test delivery delay was not charged")
      elif injected:
        raise ValueError("Unexpected delay outside the stress test")
      added_delay += injected
      issued += reply["requests"]
    blocked += b - gate
    gate_s[c["phase"] + ("_discarded" if c.get("invalidated") else "")] = (b - gate) / hz
    use[a : a + math.ceil(hz * c["latency_s"])] = True
    last = b
  moving_s = still_s = longest_still_s = None
  if (path / "trace.npz").exists():
    with np.load(path / "trace.npz") as trace:
      ticks = trace["tick"]
      if not np.array_equal(ticks, np.arange(5, data["ticks"] + 1, 5)):
        raise ValueError("Missing physics samples")
      arm = np.array([str(x).startswith(("torso_", "right_arm_")) for x in trace["joints"]])
      assert arm.sum() == 13
      move = np.abs(np.diff(trace["q"][:, arm], axis=0)).max(1) * 20 > 0.05
      pending = use[ticks[:-1] + 2] & (ticks[1:] <= finish)
      moving_s = float(np.sum(move & pending) / 20)
      still = ~move & pending
      still_s = float(np.sum(still) / 20)
      boundaries = np.flatnonzero(np.diff(np.r_[False, still, False]))
      longest_still_s = float((boundaries[1::2] - boundaries[::2]).max(initial=0) / 20)
  wall = data.get("first_wall_s", {}).get(key)
  scan_s = data.get("setup_until_scan_s") or 0.0
  predicted = "forecast" in snap
  wall_detail = data["wall_s"]
  plant = wall_detail.get("physics", wall_detail.get("actuation_and_step"))
  camera = wall_detail.get("camera", wall_detail.get("cameras"))
  active = plant + wall_detail["judge"]
  gate = snap.get("forecast", {})
  layout = None
  if task == "r3" and (path.parent / "resets.json").exists():
    layout = read(path.parent / "resets.json")[int(path.name[-2:])]
  elif task == "r2":
    args = (path.parent / "command.txt").read_text().split()
    layout = {"lane": int(args[args.index("--r2_target_lane") + 1])}
  return dict(
    run=path.parent.name,
    trial=path.name,
    task=task,
    predicted=predicted,
    layout=layout,
    forecast_matched=gate.get("choice") == gate.get("chosen") if predicted else None,
    correction_mm=gate.get("correction_mm"),
    camera_s=round(camera, 4),
    camera_startup_s=data.get("camera_startup_s", 0),
    physics_startup_s=data.get("physics_startup_s", 0),
    step_and_judge_rtf=round(data["ticks"] / hz / active, 4) if active and task == "r3" else None,
    first_rtf=round(finish / hz / wall, 4) if wall else None,
    setup_until_scan_s=scan_s,
    blocked_by_phase_s=gate_s,
    unconsumed_requests=len(requests) - len(calls),
    model_requests_for_non_veto_replies=issued,
    parallel_close=bool(gate.get("parallel_close")),
    correction_parallel=bool(gate.get("overlap_correction")),
    test_close_min_s=session.get("test_close_min_s", 0.0),
    test_added_delay_s=round(added_delay, 4),
    inference_union_s=float(np.sum(use) / hz),
    success=success,
    reason=key or snap.get("exit"),
    sim_s=finish / hz,
    wall_s=wall,
    scan_to_verdict_s=round(wall - scan_s, 4) if wall else None,
    complete_sim_s=data["ticks"] / hz,
    complete_wall_s=data["seconds"],
    model=session["model"],
    blocked_s=blocked / hz,
    agent_s=round(sum(c["latency_s"] for c in calls), 3),
    moving_during_inference_s=moving_s,
    still_during_inference_s=still_s,
    longest_still_during_inference_s=longest_still_s,
    agent_calls=len(calls),
    first_15s=success and finish <= 15 * hz,
    wall_15s=success and wall is not None and wall <= 15,
    full_15s=success and data["ticks"] <= 15 * hz,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("runs", type=Path, nargs="+")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  trials = []
  for d in args.runs:
    paths = sorted(d.glob("trial??"))
    if len(paths) != read(d / "agent_session.json")["batch"]:
      raise ValueError(f"Incomplete run {d}")
    for p in paths:
      v = audit(p)
      trials.append(v)
      print(
        v["run"],
        p.name,
        v["reason"],
        v["sim_s"],
        v["scan_to_verdict_s"],
        v["blocked_s"],
        v["still_during_inference_s"],
      )
  if args.output:
    args.output.write_text(json.dumps(trials, indent=2) + "\n")


if __name__ == "__main__":
  main()
