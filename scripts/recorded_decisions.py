"""Simulation-only fixture. Deliver historical discrete replies to fresh Isaac requests."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from isaac_study import BATCHES


def write(path, value):
  tmp = path.with_suffix(".writing")
  tmp.write_text(json.dumps(value, indent=2))
  tmp.replace(path)


def match(packet, index, decisions):
  if index < len(decisions) and packet["seq"] == index:
    ref = decisions[index]
    if (ref["phase"], ref["frame"]) == (packet["phase"], packet["frame"]) and ref["action"] in packet[
      "options"
    ]:
      return ref["action"], ref["delay_s"]
  return "STOP", 0.0


def respond(folder, index, decisions):
  packet = json.loads((folder / f"request_{index:02d}.json").read_text())
  action, delay = match(packet, index, decisions)
  if not delay:
    print("Diverged from recording:", folder.name, index, packet["phase"], packet["options"], flush=True)
  time.sleep(delay)
  write(
    folder / f"decision_{index:02d}.json",
    dict(model="recorded", seq=index, nonce=packet["nonce"], action=action, reference_delay_s=delay),
  )


def serve(out, name, count):
  rows = BATCHES[name]["trials"][:count]
  if len(rows) != count:
    raise ValueError("Wrong batch size")
  while not (out / "run.log").exists():
    time.sleep(0.1)
  write(out / "agent_session.json", dict(mode="replay", model="recorded", source=name, batch=count))
  # A second request can arrive while the first decision is pending.
  with ThreadPoolExecutor(4) as pool:
    jobs = []
    for i, row in enumerate(rows):
      folder = out / f"trial{i:02d}"
      index = 0
      while not (folder / "result.json").exists():
        if (folder / f"request_{index:02d}.json").exists():
          jobs.append(pool.submit(respond, folder, index, row["decisions"]))
          index += 1
        else:
          time.sleep(0.002)
        for job in jobs:
          if job.done():
            job.result()
        jobs = [job for job in jobs if not job.done()]
    for job in jobs:
      job.result()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  parser.add_argument("name", choices=BATCHES)
  parser.add_argument("count", type=int)
  args = parser.parse_args()
  serve(args.out, args.name, args.count)
