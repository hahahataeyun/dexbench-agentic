"""Paired R3 input ablations using GPT-6.3-Astra medium and the same decision rubric."""

import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexbench"))

ARMS = ("state", "image", "full", "small", "cues", "small_cues")
INSTRUCTIONS = """Supervise an RB-Y1 right Wuji hand moving one violet SALTO carton from a red tote into the empty shelf slot. No tools. Each sensor snapshot is independent. Use ONLY current observations, never a previous image. Reply with exactly one listed action. STOP if unsafe or supplied observations conflict.
choose: use positive approach AND closed clearance. Prefer centered contact (smallest absolute offset), then low cost.
confirm: CLOSE only for alignment under 3 mm if supplied. In any supplied view check that fingers are already at the carton. STOP if the hand is absent or far away.
place: OPEN only if all supplied window and opposition checks pass. In any supplied view verify the carton in the hand at the shelf. STOP for drops or absent carton even with good telemetry.
If supplied, carton_near_hand=false vetoes CLOSE or OPEN. If no image or no telemetry, use the remaining signals.
plan_close: conditional CLOSE permission during approach, fingers are NOT yet at the target. Check the candidate clearance and approach. The controller MUST recheck hand alignment and visual proximity before closing.
plan_open: conditional OPEN permission while approaching the slot. Check for a supported carton in hand and an available slot. It is NOT inserted yet. Final release requires local window, visual proximity and opposition checks.
For this initialization message only, reply READY."""


def prepare(packet, photo, arm):
  if arm not in ARMS:
    raise ValueError(arm)
  state = dict(packet["state"])
  if arm == "image" and packet["phase"] != "choose":
    state = {}
  if arm not in ("cues", "small_cues"):
    for k in ("carton_near_hand", "film_fraction", "hand_fraction"):
      state.pop(k, None)
  data = dict(phase=packet["phase"], options=packet["options"], state=state)
  blob = None
  if arm == "full":
    blob = photo.read_bytes()
  elif arm in ("small", "small_cues", "image"):
    img = cv2.imread(str(photo))
    img = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
    ok, out = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
      raise ValueError("Cannot resize observation")
    blob = out.tobytes()
  return json.dumps(data, separators=(",", ":"), allow_nan=False), blob


def ask(agent, packet, photo, arm):
  t0 = time.monotonic()
  text, blob = prepare(packet, photo, arm)
  prep = time.monotonic() - t0
  action = agent.query(text, blob)
  if action not in packet["options"]:
    raise ValueError("Unrecognized response " + action[:40])
  return dict(
    action=action,
    client_s=time.monotonic() - t0,
    prep_s=prep,
    bytes=len(blob or b""),
    tier=agent.tier,
    inputs=arm,
  )
