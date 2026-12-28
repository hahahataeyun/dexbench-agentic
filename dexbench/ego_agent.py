"""Event-driven, measured-time supervision. Only the robot side accesses the controller."""

import json
import math
import time
from pathlib import Path


def publish(path, data):
  tmp = path.with_suffix(".part")
  tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
  tmp.replace(path)


class Supervisor:
  """Quantize observed wall delays up to a whole 10 ms robot servo cycle."""

  overlap = False

  def __init__(self, folder, tick, hold, deadline=35.0, clock=time.monotonic, sleep=time.sleep):
    self.folder = Path(folder)
    self.tick = tick
    self.hold = hold
    self.deadline = deadline
    self.clock = clock
    self.sleep = sleep
    self.events = []
    self.calls = []

  def stage(self, name):
    self.events.append(dict(tick=self.tick(), stage=name))

  def elapse(self, seconds, servo=None):
    step = servo or self.hold
    for _ in range(math.ceil(seconds * 100)):
      step()

  def choose(self, phase, frame, options, state, servo=None):
    """Do not stop the plant during inference, or apply a decision before its real arrival."""
    seq = len(self.calls)
    path = self.folder / f"decision_{seq:02d}.json"
    request = self.folder / f"request_{seq:02d}.json"
    if path.exists() or request.exists():
      raise FileExistsError("A fresh trial directory is required")
    start = self.tick()
    self.stage(phase)
    step = servo or self.hold
    packet = dict(seq=seq, phase=phase, frame=frame, options=options, state=state, tick=start)
    t0 = self.clock()
    publish(request, packet)
    response = {}
    while True:
      if path.is_file():
        response = json.loads(path.read_text())
        break
      elapsed = self.clock() - t0
      if elapsed >= self.deadline:
        break
      ahead = (self.tick() - start) / 100 - elapsed
      if ahead > 0:
        self.sleep(min(ahead, 0.005))
      else:
        step()
    latency = self.clock() - t0
    # In a slower-than-real-time simulator only some of the hold has happened by arrival.
    arrived = self.tick()
    while self.tick() - start < math.ceil(latency * 100):
      step()
    action = response.get("action")
    if latency > self.deadline or response.get("seq") != seq or action not in options:
      action = "STOP"
    call = dict(
      phase=phase,
      start=start,
      arrival_tick=arrived,
      end=self.tick(),
      latency_s=latency,
      action=action,
      model=response.get("model"),
      client_s=response.get("client_s"),
      error=response.get("error"),
    )
    self.calls.append(call)
    publish(self.folder / "timeline.json", self.record())
    print("[decision]", call, flush=True)
    return action

  def record(self):
    return dict(tick_hz=100, events=self.events, calls=self.calls)


class OverlapSupervisor(Supervisor):
  """Ask during a shared QP segment. Only consume the reply at the physical gate."""

  overlap = True
  pending = None

  following = None

  def begin(self, phase, frame, options, state):
    if self.pending is not None or self.following is not None:
      raise RuntimeError("Previous request is still pending")
    self.pending = self._issue(len(self.calls), phase, frame, options, state)

  def predict_close(self, frame, expected, state):
    """Only reserve an approval for a specific, still unconfirmed grasp."""
    if self.pending is None or self.following is not None:
      raise RuntimeError("One pending selection required")
    selection = self.pending[0]
    if selection["phase"] != "choose" or expected == "STOP" or expected not in selection["options"]:
      raise ValueError("No such candidate in the preceding selection")
    spec = dict(state, if_chosen=expected, selection_nonce=selection["nonce"])
    self.following = self._issue(len(self.calls) + 1, "plan_close", frame, ["CLOSE", "STOP"], spec)

  def correct_close(self, selected, state):
    """Use the now idle selection session while the old forecast still runs.

    Consume both in issue order at the pregrasp gate. A veto by either
    session is terminal. The obsolete CLOSE can only produce REPLAN.
    """
    if self.pending is None or self.following is not None or len(self.calls) != 1:
      raise RuntimeError("Expected a single open forecast after selection")
    old = self.pending[0]
    expected = old["state"].get("if_chosen")
    if (
      not expected
      or old["phase"] != "plan_close"
      or self.calls[0]["action"] != selected
      or selected in (expected, "STOP")
    ):
      raise ValueError("Expected a different approved candidate")
    correction = dict(state, replaces_nonce=old["nonce"], chosen=selected)
    self.following = self._issue(
      len(self.calls) + 1, "plan_close", "corrected_above", ["CLOSE", "STOP"], correction
    )

  def _issue(self, seq, phase, frame, options, state):
    import threading
    import uuid

    path = self.folder / f"decision_{seq:02d}.json"
    request = self.folder / f"request_{seq:02d}.json"
    if path.exists() or request.exists():
      raise FileExistsError("A fresh trial directory is required")
    packet = dict(
      seq=seq,
      nonce=uuid.uuid4().hex,
      phase=phase,
      frame=frame,
      options=options,
      state=state,
      tick=self.tick(),
    )
    done = threading.Event()
    response = {}
    t0 = self.clock()

    def receive():
      # Wall-clock reception must not wait for the next Isaac or camera callback.
      try:
        while self.clock() - t0 < self.deadline:
          if path.is_file():
            response.update(json.loads(path.read_text()))
            break
          self.sleep(0.002)
      except (OSError, ValueError, TypeError):
        response["error"] = "invalid_response"
      finally:
        response["latency_s"] = self.clock() - t0
        response["arrival_tick"] = self.tick()
        done.set()

    publish(request, packet)
    threading.Thread(target=receive, daemon=True).start()
    return packet, done, response, t0

  def ready(self):
    """A completed reply is usable only after its full delay on both clocks."""
    if self.pending is None:
      return False
    packet, done, response, _ = self.pending
    return done.is_set() and self.tick() >= packet["tick"] + math.ceil(100 * response["latency_s"])

  def finish(self, servo):
    packet, done, response, t0 = self.pending
    start = packet["tick"]
    gate = self.tick()
    phase = packet["phase"]
    self.stage(phase)
    while not done.is_set():
      ahead = (self.tick() - start) / 100 - (self.clock() - t0)
      if ahead > 0:
        done.wait(min(0.005, ahead))
      else:
        servo()
    latency = response["latency_s"]
    while self.tick() < start + math.ceil(latency * 100):
      servo()
    action = response.get("action")
    valid = (
      response.get("seq") == packet["seq"]
      and response.get("nonce") == packet["nonce"]
      and action in packet["options"]
      and latency <= self.deadline
      and not response.get("error")
    )
    if not valid:
      action = "STOP"
    call = dict(
      phase=phase,
      start=start,
      gate=gate,
      arrival_tick=response["arrival_tick"],
      end=self.tick(),
      latency_s=latency,
      action=action,
      model=response.get("model"),
      client_s=response.get("client_s"),
      error=response.get("error") if valid else response.get("error", "invalid_or_late_reply"),
    )
    # The second reply can arrive first. Never apply it to a different choice.
    guard = packet.get("state", {}).get("if_chosen")
    if guard is not None:
      matched = bool(self.calls and self.calls[-1]["action"] == guard)
      call.update(if_chosen=guard, invalidated=not matched)
      if not matched and action == "CLOSE":
        action = "REPLAN"
    self.pending = self.following
    self.following = None
    self.calls.append(call)
    publish(self.folder / "timeline.json", self.record())
    print("[decision]", call, flush=True)
    return action
