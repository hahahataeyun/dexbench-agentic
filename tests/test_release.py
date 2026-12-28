"""Check the public inputs and run closed-loop simulations in independent Python processes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tpg.deploy import dex_carton_policy
from tpg.deploy.grasp_core_v2 import PolicyV2

ROOT = Path(__file__).resolve().parents[1]


def test_weights():
  for line in (ROOT / "weights/SHA256SUMS").read_text().splitlines():
    expected, path = line.split()
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
  weights = ROOT / "weights"
  model = PolicyV2(weights / "v2ED_s2_1499.npz")
  action = model(np.zeros(254))
  assert action.shape == (26,) and np.isfinite(action).all()
  with pytest.raises(ValueError, match="SHA256"):
    dex_carton_policy.load(weights / "carton_actor.npz", library_sha256="mismatch")
  with np.load(weights / "dex_carton.npz", allow_pickle=False) as bank:
    assert bank["q_pre"].shape == (20, 20)
    assert bank["T_pre"].shape == (20, 4, 4)


def simulate(tmp_path, *cmd, actions=""):
  # Run outside the repository to catch paths that depend on the parent project.
  env = {k: v for k, v in os.environ.items() if not k.startswith("TPG_") and k != "PYTHONPATH"}
  proc = subprocess.run([sys.executable, str(ROOT / "examples" / cmd[0]), *cmd[1:]], cwd=tmp_path,
                        env=env, capture_output=True, text=True, input=actions, timeout=180)
  assert proc.returncode == 0, proc.stderr
  return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]


def test_three_point_obstacle(tmp_path):
  result = simulate(tmp_path, "three_point.py", "obstacle")[-1]
  assert result["success"] and result["held"], result
  assert result["wall_contact_ticks"] == 0 and result["lowest_point_rise_mm"] >= 50


def test_moving_target(tmp_path):
  result = simulate(tmp_path, "three_point.py", "moving")[-1]
  assert result["success"] and result["track_err_mm_while_moving"] < 25, result


def test_agent_menu(tmp_path):
  result = simulate(tmp_path, "three_point.py", "obstacle", "--profile", "MENU")[-1]
  assert result["offered"] and set(result["rollouts"]) == {"BASE", "LEVEL", "SOFT"}
  assert all(result["rollouts"][k]["reason"] == "ok" for k in result["offered"])


def test_carton_interactive(tmp_path):
  events = simulate(tmp_path, "carton.py", "--interactive", actions="6\nCLOSE\nOPEN\n")
  assert [e["stage"] for e in events] == ["choose", "confirm", "place", "release"]
  assert events[-1]["success"] and events[-1]["rise_mm"] > 50 and events[-1]["fingers_clear"]


def test_no_permission_to_close(tmp_path):
  events = simulate(tmp_path, "carton.py", "--interactive", actions="6\nSTOP\n")
  assert events[-2]["stage"] == "confirm"
  assert events[-1]["reason"] == "stopped" and not events[-1]["success"]
