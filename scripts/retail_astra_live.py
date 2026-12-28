"""Local Astra Medium sessions for the R1/R2 onboard camera-only trial."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from r3_astra import Astra
from r3_astra_live import DecisionPool, serve

PROMPT = """You supervise a simulated RB-Y1M right Wuji Hand 1. The task is to pick {item} and place it in a shopping basket. Use only the new robot head image and the current stereo or hand measurements. No tools. Reply with ONE listed action. STOP for unsafe or contradictory observations.
choose: choose one visual candidate. Prefer a confident, reachable target with a clear approach. The candidates are sorted by the local grasp planner. Prefer the first unless there is visible evidence against it.
plan_close: during approach, give conditional permission to CLOSE once the grasp planner has reached the target. The fingers are not there yet. STOP for a wrong target or clear hazard.
plan_open: the hand is carrying the item toward a basket. OPEN is conditional permission to release only after the controller has checked that it has reached the basket. The basket may be off-screen and the hand may partially hide the item. STOP if the object is clearly gone or finger support fails.
For this initialization only, reply READY."""


def instructions(item, motion):
  prompt = PROMPT.format(item=item)
  if motion:
    prompt = prompt.replace(
      "plan_close:",
      "When motion options are present, candidate order applies only to distinct objects. "
      "Independently choose the motion style that best fits the current goal and image. "
      "Return the exact combined action.\nplan_close:",
    )
  return prompt


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("folder", type=Path)
  ap.add_argument("task", choices=("r1", "r2"))
  ap.add_argument("--trials", type=int, default=1)
  args = ap.parse_args()
  d = args.folder
  while not (d / "run.log").exists():
    time.sleep(0.4)
  item = (
    "one apple from the fruit tray"
    if args.task == "r1"
    else "the distinctive TC2 beverage can among the other cans in the fridge"
  )

  def start(agent):
    info = agent.new()
    prompt = instructions(
      item,
      bool(
        os.getenv("TPG_REACH_PRIORITY")
        or any(k in os.getenv("TPG_REACH_STUDY", "") for k in ('"agent"', '"planner"'))
      ),
    )
    if agent.query(prompt) != "READY" or info["serviceTier"] != "priority":
      raise ValueError("Wrong robot agent configuration")
    return info

  t = time.monotonic()
  with ExitStack() as stack:
    sessions = [stack.enter_context(Astra(fast=True)) for _ in range(2)]
    pool = stack.enter_context(ThreadPoolExecutor(2))
    info = list(pool.map(start, sessions))
    session = dict(
      **info[0],
      task=args.task,
      setup_s=time.monotonic() - t,
      sessions=2,
      hedge_after_s=3.5,
      inputs="small",
      batch=args.trials,
    )
    serve(DecisionPool(pool, sessions, 3.5), d, args.trials, "small", t + 3600, session)


if __name__ == "__main__":
  main()
