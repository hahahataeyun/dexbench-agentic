"""Isaac Lab control adapter for the head stereo trials."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/workspaces/dexbench_arena/scripts/imitation_learning")
sys.path.insert(0, "/workspaces/tpg_repo/src")
sys.path.insert(0, "/workspaces/tpg_repo/scripts")


RIM_Z = 1.08  # top tote rim, world [m]
# DB-R3 slot (dexbench_arena.layouts.e1_retail_fc_layout, carton R3-T2): world frame
SLOT_XY = (0.9555, 0.7365)
SHELF_Z = 1.0
SLOT_HALF = (0.025 + 0.020, 0.090)  # depth (x) window, along-shelf (y) half width of the facing
NEIGHBOR_UP = {"r3e2": (0.0, 1.0, 0.0), "r3t2": (0.0, 0.0, 1.0)}  # local up axes (Choco Chip stands on +y)


class IsaacBackend:
  dt = 0.01

  def __init__(self, env, T_bw, table, hand_lowpass_hz: float = 10.0):
    import numpy as np

    from tpg.robot import xarm6_wuji as rw

    self.env, self.u = env, env.unwrapped
    self.robot = self.u.scene["robot"]
    self.carton = self.u.scene["target_carton"] if "target_carton" in self.u.scene.keys() else None  # (set by the caller)
    # TPG_ROBOT=rb7|rb8|rb13: RB-Y1M + Wuji1 (embodiment tpg_rby1m_wuji1); arm = its active joints in
    # tpg.robot.rby1_wuji order (right_arm_0..6, then torso). Unset / xarm6: the xArm's joint1..6, as before.
    self.arm_joints = tuple(rw.ARM_JOINTS)
    if os.environ.get("TPG_ROBOT", "xarm6") != "xarm6":
      from tpg.robot import rby1_wuji as rb

      self.arm_joints = tuple(rb.spec().arm_joints)
    self.na = len(self.arm_joints)
    names = list(self.arm_joints) + list(rw.HAND_JOINTS)
    self.idx = np.array([self.robot.joint_names.index(n) for n in names])
    self.n = len(self.robot.joint_names)
    self.default = self.robot.data.default_joint_pos.torch[0].cpu().numpy().copy()
    self.kp = np.array([table[n]["stiffness"] for n in rw.HAND_JOINTS])
    self.kd = np.array([table[n]["damping"] for n in rw.HAND_JOINTS])
    self.fr = np.array([table[n]["effort"] for n in rw.HAND_JOINTS])
    self.T_bw = T_bw
    self._alpha = 1.0 - float(np.exp(-2.0 * np.pi * hand_lowpass_hz * self.dt))
    self.on_tick = None
    self.fast = False  # see _physics
    self.native_arm_ramp = False  # stage gate, read only when the experimental native bridge installs a ramp
    self._arm_interpolator = None
    if os.getenv("TPG_NATIVE_ARM_RAMP") == "1" and not (
        os.getenv("TPG_ROBOT") == "rb13" and os.getenv("TPG_RB_NATIVE") == "1" and os.getenv("TPG_NATIVE_FAST") == "1"):
      raise ValueError("TPG_NATIVE_ARM_RAMP requires RB13 and FAST native physics")
    self.native_decimation = os.getenv("TPG_NATIVE_DECIMATION", "0") == "1"
    self._pipelined = False  # see _physics: needs fast (the ``pipelined`` property)
    self.tracked = []  # object names whose poses the snapshot carries
    self._snap = None
    self.t = 0.0
    self.trace = None  # list of (t, q (arm + 20 hand, our joint order), carton world pose 7) while recording

  # -- state -------------------------------------------------------------------------------------
  @property
  def pipelined(self) -> bool:
    return self._pipelined

  @pipelined.setter
  def pipelined(self, on: bool) -> None:
    # Switching drops the snapshot: it holds the state of the last pipelined step, and the steps in between (taken
    # without snapshots) moved on. Until the next step takes one, reads go to the simulation directly. (Kept, it
    # read the carton where it was before the lift: every grasp was judged a failure.)
    if bool(on) != self._pipelined:
      self._snap = None
    self._pipelined = bool(on)

  def _q(self):
    if self.pipelined and self._snap is not None:
      return self._snap["q"][self.idx], self._snap["qd"][self.idx]
    d = self.robot.data
    return d.joint_pos.torch[0].cpu().numpy()[self.idx], d.joint_vel.torch[0].cpu().numpy()[self.idx]

  def _snapshot(self) -> None:
    """Everything the controllers and the trace read, copied from the GPU in one transfer (which waits for the
    physics step in flight): joint positions and velocities, and the root pose of the carton and of each object
    in ``self.tracked``."""
    import torch

    d = self.robot.data
    parts = [d.joint_pos.torch[0], d.joint_vel.torch[0], self.carton.data.root_pose_w.torch[0]]
    parts += [self.u.scene[n].data.root_pose_w.torch[0] for n in self.tracked]
    flat = torch.cat([t.reshape(-1).float() for t in parts]).cpu().numpy()
    n = self.n
    self._snap = dict(q=flat[:n].copy(), qd=flat[n : 2 * n].copy(), carton=flat[2 * n : 2 * n + 7].copy(),
                      poses={name: flat[2 * n + 7 * (k + 1) : 2 * n + 7 * (k + 2)].copy() for k, name in enumerate(self.tracked)},
                      t=self.u._sim_step_counter * self.u.physics_dt)

  def object_pose7(self, name):
    """World pose (xyz, quat) of a tracked object: from the snapshot when pipelined."""
    if self.pipelined and self._snap is not None and name in self._snap["poses"]:
      return self._snap["poses"][name]
    return self.u.scene[name].data.root_pose_w.torch[0].cpu().numpy()

  def set_state(self, q_arm, q_hand, carton_pose7, settle_ticks: int = 60) -> None:
    import numpy as np
    import torch

    dev = self.u.device
    self._snap = None  # (written state: read it fresh until the next step's snapshot)
    full = self.default.copy()
    full[self.idx] = np.concatenate([q_arm, q_hand])
    qt = torch.tensor(full[None], dtype=torch.float32, device=dev)
    self.robot.write_joint_position_to_sim_index(position=qt)
    self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qt))
    self.carton.write_root_pose_to_sim_index(root_pose=torch.tensor(np.asarray(carton_pose7)[None], dtype=torch.float32, device=dev))
    self.carton.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev))
    self._target = full.copy()
    self._hand_filtered = np.asarray(q_hand, float).copy()
    for _ in range(settle_ticks):
      self._step()
    self.t = 0.0

  def carton_world(self):
    from dexbench_pick import pose_matrix

    if self.pipelined and self._snap is not None:
      return pose_matrix(self._snap["carton"])
    return pose_matrix(self.carton.data.root_pose_w.torch[0].cpu().numpy())

  # -- pipeline interface ------------------------------------------------------------------------
  def read(self):
    import numpy as np

    q, qd = self._q()
    hand_target = self._hand_filtered
    na = self.na
    force = np.clip(self.kp * (hand_target - q[na:]) - self.kd * qd[na:], -self.fr, self.fr)
    return q[:na].copy(), q[na:].copy(), force / self.fr

  def tracked_pose(self):
    return self.T_bw @ self.carton_world(), 0.0

  def command(self, q_arm_target, q_hand_target, *, during_physics=None) -> None:
    import numpy as np

    self._hand_filtered = self._hand_filtered + self._alpha * (np.asarray(q_hand_target, float) - self._hand_filtered)
    self._target[self.idx] = np.concatenate([q_arm_target, self._hand_filtered])
    if during_physics is None:
      self._step()
    else:
      self._step(during_physics)
    self.t += self.dt
    if self.trace is not None:
      from dexbench_pick import pose7

      q, _ = self._q()
      self.trace.append((self.t, q.copy(), pose7(self.carton_world())))

  def _physics(self) -> None:
    """One control tick of physics. ``fast``: write the joint targets and step the simulation directly, without
    env.step's action, observation, reward and termination managers (0.6 ms of a 3-4 ms tick; nothing here uses
    them). Only without camera rendering, which env.step schedules. ``pipelined`` (with ``fast``): read the state
    the last step left (``_snapshot``, which waits for it), then launch the next step and return while the GPU runs
    it: the controllers compute the next command from that state meanwhile (one tick of latency, as on the robot,
    where control and the plant run at the same time)."""
    import torch

    if self.fast:
      if self.pipelined:
        self._snapshot()
      self._launch()
    else:
      action = torch.tensor((self._target - self.default)[None], dtype=torch.float32, device=self.u.device)
      self.env.step(action)

  def _launch(self) -> None:
    import torch

    u = self.u
    self.robot.set_joint_position_target_index(target=torch.tensor(self._target[None], dtype=torch.float32, device=u.device))
    # Match ManagerBasedEnv.step when Newton executes the decimation loop inside sim.step.
    native = self.native_decimation and getattr(u, "_physics_handles_decimation", False)
    ramp = self._arm_interpolator
    if ramp is not None:
      ramp.begin(self.native_arm_ramp)
    for _ in range(1 if native else u.cfg.decimation):
      u._sim_step_counter += u.cfg.decimation if native else 1
      u.scene.write_data_to_sim()
      u.sim.step(render=False)
      u.scene.update(dt=u.step_dt if native else u.physics_dt)
    if ramp is not None:
      ramp.finish()

  def _step(self, during_physics=None) -> None:
    self._physics()
    if during_physics is not None:
      # No Isaac reads here: keep the GPU busy until the recording callback's first CPU transfer.
      during_physics()
    if self.on_tick is not None:
      self.on_tick()

  def wait_tick(self) -> None:
    pass

  def fault(self):
    return None

  def contacts(self):
    import numpy as np

    return np.zeros(3, dtype=bool)


AGENT_DIR = os.environ.get("TPG_AGENT_DIR")  # per-episode agent decisions (dexbench/README: scripts/astra_bridge.py)
