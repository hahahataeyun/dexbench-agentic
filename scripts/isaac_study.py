"""Re-run the retail study in Isaac with recorded replies or a live model."""

import argparse
import hashlib
import shutil
import tempfile
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCHES = json.loads((ROOT / "isaac/study.json").read_text())


def materialize(version, dest):
  """Restore changes made between batches, in an isolated tree outside the checkout."""
  versions = json.loads((ROOT / "isaac/versions.json").read_text())
  for sub in ("src", "dexbench", "scripts"):
    shutil.copytree(ROOT / sub, dest / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
  (dest / "isaac").mkdir()
  for source in (ROOT / "isaac").glob("*.json"):
    shutil.copy2(source, dest / "isaac" / source.name)
  for key in versions["versions"][version]:
    record = versions["files"][key]
    patch = ROOT / "isaac/history" / (key + ".patch")
    subprocess.run(["git", "apply", "--whitespace=nowarn", patch], cwd=dest, check=True)
    if hashlib.sha256((dest / record["file"]).read_bytes()).hexdigest() != record["prepared_hash"]:
      raise ValueError(f"Unexpected source after applying {patch.name}")


def launch(name, mode, prefix, first):
  batch = BATCHES[name]
  task = batch["task"]
  rows = batch["trials"][:1] if first else batch["trials"]
  tag = f"{prefix}_{name}"
  out = ROOT / "outputs/dexbench" / ("ego" if task == "r3" else "") / tag
  if out.exists():
    raise FileExistsError(f"Use a fresh --tag. Existing folder: {out}")
  # Do not inherit local tuning switches, including any from a different task.
  env = {k: v for k, v in os.environ.items() if not k.startswith(("TPG_", "ISAAC_REPLAY", "ISAAC_LIVE"))}
  env.update(batch["settings"])
  env["ISAAC_REPLAY" if mode == "replay" else "ISAAC_LIVE"] = name if mode == "replay" else "1"
  command = ["dexbench/run_ego_sprint.sh", task, tag, str(batch["seed"])]
  if task == "r3":
    command.append(",".join(map(str, range(len(rows)))))
  else:
    env["TPG_REACH_STUDY"] = json.dumps([r["preference"] for r in rows], separators=(",", ":"))
  print(f"{mode}: {len(rows)} trial(s) -> {out}", flush=True)
  with tempfile.TemporaryDirectory(prefix="isaac_study_") as tmp:
    materialize(batch["version"], Path(tmp))
    env["ISAAC_STUDY_SOURCE"] = tmp
    subprocess.run(command, cwd=ROOT, env=env, check=True)
  comparison = compare(out, rows)
  (out / "comparison.json").write_text(
    json.dumps(dict(mode=mode, batch=name, trials=comparison), indent=2) + "\n"
  )
  print(f"Successes: {sum(t['success'] for t in comparison)}/{len(rows)}. See {out}/comparison.json")


def compare(out, rows):
  comparisons = []
  for i, reference in enumerate(rows):
    path = out / f"trial{i:02d}"
    result = json.loads((path / "result.json").read_text())
    timeline = json.loads((path / "timeline.json").read_text())
    expected = reference["decisions"]
    calls = timeline["calls"]
    actions_match = len(calls) == len(expected)
    for j, (call, ref) in enumerate(zip(calls, expected)):
      request = json.loads((path / f"request_{j:02d}.json").read_text())
      actions_match &= (call["phase"], request["frame"], call["action"]) == (
        ref["phase"],
        ref["frame"],
        ref["action"],
      )
    success = result["slot_success"] if "slot_success" in result else result["success"]
    comparisons.append(
      dict(
        trial=i,
        success=success,
        reference_success=reference["success"],
        decisions_match=actions_match,
        first=result["first"],
        measured_delays_s=[c["latency_s"] for c in calls],
        reference_delays_s=[c["delay_s"] for c in expected],
      )
    )
  return comparisons


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=["list", "replay", "live"])
  parser.add_argument("batch", nargs="?", choices=[*BATCHES, "all"])
  parser.add_argument("--first", action="store_true", help="Only trial00 in each requested batch")
  parser.add_argument("--tag", help="New output prefix")
  args = parser.parse_args()
  if args.mode == "list":
    print("Batch            Task  Seed/lane    Original successes / trials")
    for name, batch in BATCHES.items():
      rows = batch["trials"]
      print(
        f"{name:16} {batch['task']:4} {batch['seed']:10}   {sum(r['success'] for r in rows):2} / {len(rows)}"
      )
    return
  if not args.batch or not re.fullmatch("[A-Za-z0-9_-]+", args.tag or ""):
    parser.error("supply a batch and --tag NEW_PREFIX")
  for name in BATCHES if args.batch == "all" else [args.batch]:
    launch(name, args.mode, args.tag, args.first)


if __name__ == "__main__":
  main()
