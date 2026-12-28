"""Local, persistent Codex stdio transport for bounded R3 action decisions."""

import base64
import json
import queue
import subprocess
import tempfile
import threading
import time

MODEL = "gpt-6.3-astra"


class Astra:
  def __init__(self, fast=False):
    self.fast = fast
    self.work = tempfile.TemporaryDirectory(prefix="r3_astra_")
    self.inbox = queue.Queue()
    self.seq = 0
    self.thread = None
    self.proc = subprocess.Popen(
      ["codex", "app-server", "--stdio"],
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
      cwd=self.work.name,
      text=True,
      bufsize=1,
    )
    threading.Thread(target=self._receive, daemon=True).start()
    try:
      self.until = time.monotonic() + 30
      self._rpc(
        "initialize", dict(clientInfo=dict(name="r3_astra", title="R3 supervisor", version="1"))
      )
      self._send(dict(method="initialized"))
    except Exception:
      self.close()
      raise

  def _receive(self):
    try:
      for line in self.proc.stdout:
        self.inbox.put(json.loads(line))
    finally:
      self.inbox.put(None)

  def _send(self, message):
    print(json.dumps(message, separators=(",", ":")), file=self.proc.stdin, flush=True)

  def _next(self):
    ev = self.inbox.get(timeout=max(0.0, self.until - time.monotonic()))
    if ev is None:
      raise OSError("app-server closed")
    if "method" in ev and "id" in ev:
      self._send(dict(id=ev["id"], error=dict(code=-32601, message="Tools unavailable")))
      raise ValueError("Unexpected server request")
    return ev

  def _rpc(self, method, params):
    self.seq += 1
    self._send(dict(method=method, params=params, id=self.seq))
    while True:
      msg = self._next()
      if msg.get("id") == self.seq:
        if "error" in msg:
          raise RuntimeError(str(msg["error"])[:250])
        return msg["result"]

  def new(self):
    self.until = time.monotonic() + 30
    data = self._rpc(
      "thread/start",
      dict(
        ephemeral=True,
        model=MODEL,
        cwd=self.work.name,
        sandbox="read-only",
        approvalPolicy="never",
        serviceTier="priority" if self.fast else None,
        config=dict(model_reasoning_effort="medium", web_search="disabled"),
        developerInstructions="Robot decision interface. Never use tools. Return only one action from the current list.",
      ),
    )
    self.thread = data["thread"]["id"]
    self.tier = data.get("serviceTier")
    if data["model"] != MODEL or data.get("reasoningEffort") != "medium":
      raise ValueError("Unexpected agent settings")
    return {k: data.get(k) for k in ("model", "reasoningEffort", "serviceTier")}

  def query(self, text, photo=None, timeout=30):
    self.until = time.monotonic() + timeout
    items = [dict(type="text", text=text)]
    if photo is not None:
      mime = "png" if photo.startswith(b"\x89PNG") else "jpeg"
      items.append(
        dict(type="image", url="data:image/" + mime + ";base64," + base64.b64encode(photo).decode())
      )
    turn = self._rpc("turn/start", dict(threadId=self.thread, input=items, effort="medium"))[
      "turn"
    ]["id"]
    messages = []
    while True:
      ev = self._next()
      p = ev.get("params", {})
      if p.get("threadId") != self.thread or p.get("turnId", turn) != turn:
        continue
      if ev["method"] == "item/completed":
        item = p["item"]
        if item["type"] == "agentMessage":
          messages.append(item["text"].strip())
        elif item["type"] not in ("userMessage", "reasoning"):
          raise ValueError("Unexpected tool or item " + item["type"])
      if ev["method"] == "turn/completed" and p["turn"]["id"] == turn:
        if p["turn"]["status"] != "completed" or len(messages) != 1:
          raise RuntimeError("Turn failed: " + str(p["turn"].get("error"))[:180])
        return messages[0]

  def close(self):
    self.proc.stdin.close()
    try:
      self.proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
      self.proc.kill()
      self.proc.wait()
    self.work.cleanup()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()
