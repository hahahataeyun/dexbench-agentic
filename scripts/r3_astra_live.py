"""Persistent local Astra Medium supervisor for one or more sequential R3 Isaac trials."""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

from r3_astra import Astra
from r3_astra_inputs import ARMS, INSTRUCTIONS, ask

FRAMES = (
  {"choose": "scan00"},
  {"confirm": "at_pre", "plan_close": "above"},
  {"place": "at_slot", "plan_open": "arrived"},
)


def write(path, data):
  if path.exists():
    raise FileExistsError(path)
  tmp = path.with_suffix(".writing")
  tmp.write_text(json.dumps(data, indent=2))
  tmp.replace(path)


def ready(agent):
  info = agent.new()
  if agent.query(INSTRUCTIONS) != "READY":
    raise ValueError("Astra did not initialize")
  return info


class DecisionPool:
  """Allow one duplicate for latency only. A STOP or error is never retried."""

  def __init__(self, pool, agents, delay):
    self.pool = pool
    self.agents = agents
    self.delay = delay
    self.running = {}

  def decide(self, packet, photo, inputs):
    start = time.monotonic()
    free = [i for i in range(len(self.agents)) if i not in self.running or self.running[i].done()]
    if not free:
      raise TimeoutError("Agent busy")
    jobs = {}

    def send(index):
      def query():
        reply = ask(self.agents[index], packet, photo, inputs)
        return time.monotonic(), reply

      f = self.pool.submit(query)
      self.running[index] = f
      jobs[f] = index

    send(free[0])
    if len(free) > 1 and not wait(jobs, timeout=self.delay, return_when=FIRST_COMPLETED).done:
      send(free[1])
    done = wait(
      jobs, timeout=max(0, 30 - (time.monotonic() - start)), return_when=FIRST_COMPLETED
    ).done
    if not done:
      raise TimeoutError("Decision expired")
    # No future from a different request can publish a response to this gate.
    first = min(done, key=lambda f: f.result()[0])
    _, reply = first.result()
    return dict(reply, winner=jobs[first], requests=len(jobs), elapsed_s=time.monotonic() - start)


def serve(agent, root, count, inputs, limit, session):
  concurrent = os.getenv("TPG_EGO_LOOKAHEAD") == "1"
  if concurrent:
    if len(agent.agents) != 2:
      raise ValueError("Concurrent decisions require two live sessions")
    # One independent model thread per question. Neither can see the other
    # answer before responding. Never retry a veto or release on a forecast.
    workers = [DecisionPool(agent.pool, [a], 0) for a in agent.agents]
    session = dict(session, concurrent=True, hedge_after_s=0)
  else:
    workers = [agent, agent]
  # Explicit stress test only. Never shorten a real model call, delay a
  # STOP or alter client_s. The robot measures the entire delivery delay.
  test_floor = float(os.getenv("TPG_EGO_TEST_CLOSE_MIN_S", "0"))
  if not 0 <= test_floor <= 15:
    raise ValueError("Invalid test delivery floor")
  if test_floor:
    session = dict(session, test_close_min_s=test_floor)
  print("Ready", session, flush=True)
  write(root / "agent_session.json", session)

  def decide(index, folder, packet, dest):
    seq = packet["seq"]
    response = dict(seq=seq, nonce=packet.get("nonce"), model=session["model"], effort="medium")
    try:
      # A revised grasp uses the selection session. Its old forecast may
      # still be running on the other session.
      worker = workers[int(seq == 0 or packet["frame"] == "corrected_above")]
      start = time.monotonic()
      response.update(worker.decide(packet, folder / packet["frame"] / "left.png", inputs))
      if test_floor and packet["frame"] == "forecast" and response["action"] == "CLOSE":
        response["test_delay_s"] = max(0.0, test_floor - (time.monotonic() - start))
        time.sleep(response["test_delay_s"])
    except Exception as e:
      response.update(action="STOP", error=type(e).__name__)
    write(dest, response)
    print(index, packet["phase"], response, flush=True)
    return response["action"]

  with ThreadPoolExecutor(2) as dispatcher:
    for trial in range(count):
      folder = root / f"trial{trial:02d}"
      first = forecast = None
      for seq in range(4 if concurrent else 3):
        req = folder / f"request_{seq:02d}.json"
        dest = folder / f"decision_{seq:02d}.json"
        while not req.is_file():
          if (folder / "result.json").exists():
            break
          if time.monotonic() > limit:
            raise TimeoutError(str(req))
          time.sleep(0.004)
        if (folder / "result.json").exists():
          break
        packet = json.loads(req.read_text())
        phase, frame = packet["phase"], packet["frame"]
        valid = seq < 3 and FRAMES[seq].get(phase) == frame
        if concurrent:
          valid |= (seq, phase, frame) in (
            (1, "plan_close", "forecast"),
            (2, "plan_close", "corrected_above"),
          ) or (seq == 3 and FRAMES[2].get(phase) == frame)
        if dest.exists() or packet["seq"] != seq or not valid:
          raise ValueError("Unexpected trial packet")
        if concurrent and seq == 0:
          first = dispatcher.submit(decide, trial, folder, packet, dest)
        elif concurrent and seq == 1 and frame == "forecast":
          forecast = dispatcher.submit(decide, trial, folder, packet, dest)
        else:
          if first is not None and first.result() == "STOP":
            break
          if forecast is not None and (frame != "corrected_above" or forecast.done()):
            if forecast.result() == "STOP":
              # Publish a veto for any correction that was already requested.
              # Do not send a new query or strand a waiting servo.
              write(dest, dict(seq=seq, nonce=packet.get("nonce"), action="STOP", error="veto"))
              break
          if decide(trial, folder, packet, dest) == "STOP" or phase in ("place", "plan_open"):
            break
      for job in (first, forecast):
        if job is not None:
          job.result()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("folder", type=Path)
  ap.add_argument("--trials", type=int, default=1)
  ap.add_argument("--inputs", choices=ARMS, default="small_cues")
  ap.add_argument("--standard", action="store_true")
  ap.add_argument(
    "--hedge-after", type=float, default=3.5, help="Seconds before one duplicate, 0 disables"
  )
  ap.add_argument("--timeout", type=int, default=3600)
  args = ap.parse_args()
  end = time.monotonic() + args.timeout
  if (args.folder / "agent_session.json").exists():
    raise FileExistsError("Use a new tag")
  while not args.folder.exists():
    if time.monotonic() > end:
      raise TimeoutError(str(args.folder))
    time.sleep(0.1)
  t = time.monotonic()
  with ExitStack() as stack:
    agents = [
      stack.enter_context(Astra(fast=not args.standard))
      for _ in range(2 if args.hedge_after > 0 else 1)
    ]
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(agents)))
    info = list(pool.map(ready, agents))
    if any(i != info[0] for i in info):
      raise ValueError("Agent settings differ")
    session = dict(
      **info[0],
      setup_s=time.monotonic() - t,
      inputs=args.inputs,
      batch=args.trials,
      hedge_after_s=args.hedge_after,
      sessions=len(agents),
    )
    serve(
      DecisionPool(pool, agents, args.hedge_after),
      args.folder,
      args.trials,
      args.inputs,
      end,
      session,
    )


if __name__ == "__main__":
  main()
