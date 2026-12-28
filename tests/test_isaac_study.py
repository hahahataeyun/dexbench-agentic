"""The public experiment manifest and recorded mode can be checked without a GPU."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from isaac_study import BATCHES, materialize
from recorded_decisions import match

VERSIONS = json.loads((ROOT / "isaac/versions.json").read_text())


def test_public_data_and_study():
  refs = json.loads((ROOT / "isaac/reference.json").read_text())
  for name, sha in refs["controller"].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
  assert len(BATCHES) == 25
  rows = [t for b in BATCHES.values() for t in b["trials"]]
  assert len(rows) == 162
  assert sum(len(t["decisions"]) for t in rows) == 451
  assert set(b["version"] for b in BATCHES.values()) == set(VERSIONS["versions"])
  for trial in rows:
    for seq, decision in enumerate(trial["decisions"]):
      packet = dict(seq=seq, phase=decision["phase"], frame=decision["frame"], options=[decision["action"]])
      assert match(packet, seq, trial["decisions"]) == (decision["action"], decision["delay_s"])
      assert 0 < decision["delay_s"] < 35
      for field, value in [("options", []), ("seq", -1), ("frame", "stale"), ("phase", "other")]:
        assert match({**packet, field: value}, seq, trial["decisions"]) == ("STOP", 0)
      assert match(packet, seq, []) == ("STOP", 0)


@pytest.mark.parametrize("version", VERSIONS["versions"])
def test_historical_sources(tmp_path, version):
  materialize(version, tmp_path)
  for item in VERSIONS["versions"][version]:
    record = VERSIONS["files"][item]
    source = (tmp_path / record["file"]).read_text()
    compile(source, record["file"], "exec")
    original = source.replace(
      "from tpg.reach.standoff import THUMB_STANDOFF, WRAP_STANDOFF",
      "from tpg.rl.handoff import THUMB_STANDOFF, WRAP_STANDOFF",
    )
    assert hashlib.sha256(original.encode()).hexdigest() == record["original_hash"]


def test_simulation_launchers_parse():
  for folder in ("dexbench", "scripts"):
    for script in (ROOT / folder).glob("*.sh"):
      subprocess.run(["bash", "-n", script], check=True)


def test_isaac_controller_imports():
  pytest.importorskip("cv2", reason="install the isaac extra to exercise stereo and agent adapters")
  env = dict(os.environ, PYTHONPATH=".:src:dexbench:scripts")
  subprocess.run(
    [
      sys.executable,
      "-c",
      """
from pathlib import Path
import ego_control, retail_ego_control, ego_sim, r3_astra_live, retail_astra_live, r3_three_point
r3_three_point.load_policy(Path('weights/v2ED_s2_1499.npz'))
""",
    ],
    cwd=ROOT,
    env=env,
    check=True,
  )
