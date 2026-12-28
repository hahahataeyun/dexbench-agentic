"""Collision-aware QP reach + three-point grasp policy on RB-Y1M (rb13) + Wuji Hand 1, in CPU MuJoCo.

Two demos, one episode each, rendered to mp4:
  obstacle  walls stand next to the object, in the straight path of the hand. The QP gets them as obstacles and the
            hand reaches over them; with ``--unaware`` the QP is not told about the walls (same scene, same start)
            for comparison. The overlay shows the smallest robot-wall distance and robot-wall contacts.
  moving    the object is pushed across the table (moved kinematically) while the QP reaches; it follows the tracked
            pose and the policy grasps once the object stops.

Rendering runs on the CPU (Mesa llvmpipe):
  MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_PLATFORM=surfaceless \
  LIBGL_ALWAYS_SOFTWARE=1 uv run python examples/three_point.py obstacle --video outputs/demo_rb/obstacle.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from settings import ROOT

import numpy as np


RB_OFFSET = np.array((0.05, -0.30, 0.80))  # Local table coordinates to the RB base frame
RB_TABLE_X = 0.30
MARGIN = 0.10  # [m] robot-wall distances below this are measured (mj_geomDistance; the walls' physics is untouched)


def table_box():
  return ((RB_TABLE_X + 0.40, RB_OFFSET[1], RB_OFFSET[2] - 0.02), (0.40, 0.45, 0.02))


class Recorder:
  """Backend proxy: forwards commands to the world, measures robot-wall clearance every tick and renders every other
  tick (half speed at 25 fps) with the three-point interface drawn in."""

  def __init__(self, world, writer, title, z0, lookat, walls, moving=None, cam=(1.25, -28.0, 205.0), verts=None, render=False):
    import mujoco
    from PIL import ImageFont

    self.w, self.writer, self.title, self.z0, self.moving, self.verts = world, writer, title, z0, moving, verts
    m = world.model
    self.walls = [m.geom(f"obstacle_{k}").id for k in range(1, 1 + walls)]
    for g in self.walls:
      m.geom_rgba[g] = (0.95, 0.55, 0.15, 0.75)
    from tpg.sim import scene

    obj = m.jnt_bodyid[m.joint(scene.OBJECT_JOINT).id]
    self.robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, obj)}
    # Distances: collision geoms of the right arm and hand (the only parts that come near the walls).
    self.near = [g for g in self.robot_geoms if m.geom_contype[g] and
                 m.body(m.geom_bodyid[g]).name.startswith(("link_right_arm", "right_"))]
    # mj_geomDistance is wrong for some mesh pairs (see the project README): mesh geoms are measured by their vertices against
    # the (axis-aligned) wall boxes instead.
    self.mesh_verts = {}
    for g in self.near:
      if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        self.mesh_verts[g] = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]].copy()
    self.clear, self.min_clear, self.touch_ticks, self.closest = MARGIN, MARGIN, 0, None
    self.phase, self.k, self.last, self.pipe = "", 0, None, None
    if writer is not None or render:
      m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
      self.renderer = mujoco.Renderer(m, 720, 960)
      self.cam = mujoco.MjvCamera()
      self.cam.lookat[:] = lookat
      self.cam.distance, self.cam.elevation, self.cam.azimuth = cam
      font = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
      self.font = ImageFont.truetype(font, 20) if Path(font).exists() else ImageFont.load_default()
      self.big = ImageFont.truetype(font, 40) if Path(font).exists() else ImageFont.load_default()

  def __getattr__(self, name):
    return getattr(self.w, name)

  def _measure(self):
    import mujoco

    m, d = self.w.model, self.w.data
    touch = False
    for i in range(d.ncon):  # the simulator's own contacts (no margin): an actual touch
      con = d.contact[i]
      g1, g2 = int(con.geom1), int(con.geom2)
      if (g1 in self.walls and g2 in self.robot_geoms) or (g2 in self.walls and g1 in self.robot_geoms):
        touch = True
    c = MARGIN
    if self.walls and self.k % 5 == 0:  # distances at 20 Hz
      for wg in self.walls:
        centre, half = m.geom_pos[wg], m.geom_size[wg]
        for g in self.near:
          if g in self.mesh_verts:
            pts = d.geom_xpos[g] + self.mesh_verts[g] @ d.geom_xmat[g].reshape(3, 3).T
            q = np.abs(pts - centre) - half
            out = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
            dist = float(out.min())
          else:
            dist = mujoco.mj_geomDistance(m, d, g, wg, MARGIN, None)
          if dist < c:
            c = dist
            if dist < self.min_clear:
              self.closest = (m.geom(g).name or m.body(m.geom_bodyid[g]).name, m.geom(wg).name, round(self.w.t, 2),
                              int(m.geom_type[g]))
    else:
      c = self.clear
    self.clear = c
    self.min_clear = min(self.min_clear, c)
    self.touch_ticks += int(touch)

  def _lines(self):
    T = self.w.object_pose()
    rise = 1e3 * ((self.verts @ T[:3, :3].T + T[:3, 3])[:, 2].min() - self.z0)
    lines = [self.title, f"t = {self.w.t:5.2f} s   phase: {self.phase}", f"object lowest point above table = {rise:5.0f} mm"]
    if self.walls:
      now = f"{1e3 * self.clear:5.0f} mm" if self.clear < MARGIN else f">{1e3 * MARGIN:.0f} mm"
      lines.append(f"robot-wall distance {now}   min {1e3 * self.min_clear:4.0f} mm")
      lines.append(f"robot-wall contact: {'YES' if self.touch_ticks else 'none'}")
    if self.moving is not None:
      lines.append("object: " + ("MOVING" if self.w.t < self.moving else "stopped"))
    return lines

  def _draw(self, banner=None):
    from PIL import Image, ImageDraw

    img = Image.fromarray(self.last)
    draw = ImageDraw.Draw(img, "RGBA")
    lines = self._lines()
    draw.rectangle((0, 0, 600, 8 + 26 * len(lines)), fill=(0, 0, 0, 150))
    for i, line in enumerate(lines):
      color = (255, 90, 90) if ("contact: YES" in line) else (255, 255, 255)
      draw.text((10, 6 + 26 * i), line, fill=color, font=self.font)
    if banner:
      text, color = banner
      w = draw.textlength(text, font=self.big)
      x, y = (img.width - w) / 2, img.height - 90
      draw.rectangle((x - 20, y - 10, x + w + 20, y + 56), fill=(0, 0, 0, 190))
      draw.text((x, y), text, fill=color, font=self.big)
    return np.asarray(img)

  def _interface(self) -> None:
    """Three-point interface: thumb (red), index (green), middle (blue) targets and the
    triangle between them, drawn into the scene."""
    import mujoco

    pts = None if self.pipe is None else self.pipe.target_points
    if pts is None:
      return
    scn = self.renderer.scene
    colors = ((1.0, 0.15, 0.15, 1.0), (0.1, 0.85, 0.2, 1.0), (0.2, 0.4, 1.0, 1.0))
    for p, rgba in zip(pts, colors, strict=True):
      if scn.ngeom >= scn.maxgeom:
        return
      mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.007),
                          np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
      scn.ngeom += 1
    for a, b in ((0, 1), (1, 2), (2, 0)):
      if scn.ngeom >= scn.maxgeom:
        return
      g = scn.geoms[scn.ngeom]
      mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                          np.asarray((1.0, 0.9, 0.1, 1.0), np.float32))
      mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, np.asarray(pts[a], float), np.asarray(pts[b], float))
      scn.ngeom += 1

  def _frame(self):
    self.renderer.update_scene(self.w.data, self.cam)
    self._interface()
    self.last = self.renderer.render()

  def command(self, qa, qh):
    self.w.command(qa, qh)
    self._measure()
    if self.writer is not None and self.k % 2 == 0:
      self._frame()
      self.writer.append_data(self._draw())
    self.k += 1

  def finish(self, text, ok):
    if self.writer is None:
      return
    if self.last is None:
      self._frame()
    frame = self._draw((text, (40, 200, 80) if ok else (230, 60, 60)))
    for _ in range(40):
      self.writer.append_data(frame)


def run(o) -> dict:
  import imageio.v2 as imageio
  import mujoco

  from tpg.deploy.grasp_core_v2 import PolicyV2
  from tpg.deploy.pipeline import Pipeline, RunConfig
  from tpg.deploy.sim_backend import SimWorld
  from tpg.objects import ycb
  from tpg.robot import rby1_wuji as rb
  from tpg.sim import scene

  asset = ycb.load(o.object)
  xy = np.array([o.x, o.y]) + RB_OFFSET[:2]
  walls = []
  if o.demo == "obstacle":
    h = o.wall_height
    # A wall between the hand's start and the object, and one beside the object on the robot's right.
    walls.append(((xy[0] - o.wall_gap, xy[1], RB_OFFSET[2] + h / 2), (0.01, 0.14, h / 2)))
    walls.append(((xy[0] + 0.02, xy[1] - o.wall_gap - 0.02, RB_OFFSET[2] + h / 2), (0.08, 0.01, h / 2)))
  boxes = (table_box(), *walls)
  world = SimWorld(asset, seed=o.seed, boxes=boxes)
  start_xy = xy.copy()
  if o.demo == "moving":
    start_xy[1] -= o.side * 0.5 * o.speed * o.move_time
  T = scene.resting_pose(asset, start_xy - RB_OFFSET[:2], o.yaw)
  T[:3, 3] += RB_OFFSET
  q_arm = np.asarray(rb.spec(mode="rb13").ready_arm, float).copy()
  world.set_state(q_arm, scene.nominal_hand_pose(), T)
  world.settle()
  base = world.object_pose()
  z0 = float(RB_OFFSET[2])
  verts = np.asarray(asset.mesh().vertices)

  writer = None
  if o.video and not o.preview:
    o.video.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(o.video, fps=25, codec="libx264", quality=7, macro_block_size=1)
  if o.demo == "obstacle":
    title = f"RB-Y1M + Wuji: {o.object} behind walls, QP {'NOT told about' if o.unaware else 'avoids'} the walls"
  else:
    title = f"RB-Y1M + Wuji: {o.object} pushed {100 * o.speed:.0f} cm/s for {o.move_time:.0f} s, QP follows"
  lookat = (xy[0] - 0.08, xy[1], RB_OFFSET[2] + 0.12)
  rec = Recorder(world, writer, title, z0, lookat, len(walls), moving=o.move_time if o.demo == "moving" else None,
                 cam=(o.cam_dist, o.cam_elev, o.cam_azim), verts=verts, render=o.preview is not None)
  if o.preview:
    import imageio.v2 as iio

    rec._frame()
    o.preview.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(o.preview, rec._draw())
    rec.renderer.close()
    return {}
  backend = rec
  if o.demo == "moving":
    m = world.model
    adr = m.jnt_qposadr[m.joint(scene.OBJECT_JOINT).id]
    vadr = m.jnt_dofadr[m.joint(scene.OBJECT_JOINT).id]

    class Moving:
      """Carries the object until ``move_time``, then leaves it to the physics."""

      def __getattr__(self, key):
        return getattr(rec, key)

      def command(self, qa, qh):
        t = world.t
        if t < o.move_time:
          Tm = base.copy()
          Tm[1, 3] += o.side * o.speed * t
          a = o.yaw_rate * t
          Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
          Tm[:3, :3] = Rz @ base[:3, :3]
          quat = np.zeros(4)
          mujoco.mju_mat2Quat(quat, np.ascontiguousarray(Tm[:3, :3]).ravel())
          world.data.qpos[adr : adr + 3], world.data.qpos[adr + 3 : adr + 7] = Tm[:3, 3], quat
          world.data.qvel[vadr : vadr + 6] = 0.0
        rec.command(qa, qh)

    backend = Moving()

  reach_boxes = (table_box(),) if o.unaware else boxes
  cfg = RunConfig(place=False, table_z=float(RB_OFFSET[2]), reach_overrides=(("boxes", reach_boxes),),
                  hold_time=o.hold, grip=o.grip, arm_residual=False,
                  reach_timeout=(o.move_time + 15.0) if o.demo == "moving" else 25.0)
  pipe = Pipeline(backend, asset, None, cfg, policy_v2=PolicyV2(o.policy), robot="rb13",
                  log=(print if o.verbose else (lambda *_: None)))
  if o.anchor is not None:
    pipe.reach.set_anchor(np.asarray(o.anchor), sigma=.05)
  selected = o.profile
  decision = {}
  if selected != "BASE":
    from tpg.reach.preview import PROFILES, plan_reach, rank
    from tpg.reach.view import ReachView

    fixtures = [dict(centre=c, half=h) for c, h in reach_boxes]
    if selected in ("MENU", "AUTO"):
      arm, hand, _ = world.read()
      rows = plan_reach(pipe.reach, asset, base, np.r_[arm, hand[:12]], asset.com, fixtures,
                        approach=cfg.approach, overrides=cfg.approach_overrides)
      offered = rank(rows)
      decision = dict(rollouts=rows, offered=offered)
      if selected == "MENU" or not offered:
        return dict(**decision, outcome="preview" if offered else "no_feasible_reach")
      selected = offered[0]
    if selected != "BASE":
      pipe.reach.reach_view = ReachView(pipe.reach, PROFILES[selected], asset.com, fixtures)
  rec.pipe = pipe
  send = pipe._send

  def tracked(phase, qa, qh, **extra):
    rec.phase = phase
    return send(phase, qa, qh, **extra)

  pipe._send = tracked
  res = pipe.run()
  Tn = world.object_pose()
  clear = float((verts @ Tn[:3, :3].T + Tn[:3, 3])[:, 2].min() - RB_OFFSET[2])
  held = clear >= 0.05
  touched = rec.touch_ticks > 0
  if held and not touched:
    text, ok = "HELD, NO WALL CONTACT" if walls else "HELD", True
  elif touched:
    text, ok = ("HELD, " if held else "") + "HIT THE WALL", False
  else:
    text, ok = ("NOT HELD: " + res.get("reason", res["outcome"]))[:34].upper(), False
  rec.finish(text, ok)
  if writer is not None:
    writer.close()
    rec.renderer.close()
  out = dict(demo=o.demo, object=o.object, unaware=o.unaware, outcome=res["outcome"], reason=res.get("reason", ""),
             held=held, lowest_point_rise_mm=round(1e3 * clear, 1),
             min_robot_wall_mm=round(1e3 * rec.min_clear, 1) if walls else None,
             wall_contact_ticks=rec.touch_ticks if walls else None, closest=rec.closest, sim_time_s=round(world.t, 2))
  if o.demo == "moving":
    err = [r["tip_error"].max() for r in pipe.rows if r["phase"] == "reach"]
    k0, k1 = 200, int(o.move_time * 100)
    out["track_err_mm_while_moving"] = round(float(1e3 * np.median(err[k0:k1])), 1) if len(err) > k0 else None
  return dict(out, profile=selected, success=bool(ok), **decision)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("demo", choices=("obstacle", "moving"))
  ap.add_argument("--object", default="cube")
  ap.add_argument("--policy", type=Path, default=ROOT / "weights" / "v2ED_s2_1499.npz")
  ap.add_argument("--x", type=float, default=0.45, help="local table X, plus 0.05 m in the RB base frame")
  ap.add_argument("--y", type=float, default=0.0, help="local table Y, minus 0.30 m in the RB base frame")
  ap.add_argument("--yaw", type=float, default=None)
  ap.add_argument("--wall-height", type=float, default=0.12)
  ap.add_argument("--wall-gap", type=float, default=0.15, help="[m] from the object centre to each wall")
  ap.add_argument("--unaware", action="store_true", help="obstacle: do not give the walls to the QP")
  ap.add_argument("--speed", type=float, default=0.04, help="moving: [m/s]")
  ap.add_argument("--yaw-rate", type=float, default=0.3, help="moving: [rad/s]")
  ap.add_argument("--move-time", type=float, default=5.0, help="moving: [s]")
  ap.add_argument("--side", type=float, default=1.0, help="moving: +1 slides towards +y, -1 towards -y")
  ap.add_argument("--hold", type=float, default=1.5)
  ap.add_argument("--grip", type=float, default=.7, help="grip command in [0.15, 1]")
  ap.add_argument("--anchor", nargs=3, type=float, help="rough contact anchor in the object frame (metres)")
  ap.add_argument("--profile", choices=("BASE", "LEVEL", "SOFT", "MENU", "AUTO"), default="BASE",
                  help="MENU lists feasible reach profiles, AUTO executes the top ranked profile")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video", type=Path, default=None)
  ap.add_argument("--preview", type=Path, default=None, help="write the first frame to this png and stop")
  ap.add_argument("--cam-dist", type=float, default=1.2)
  ap.add_argument("--cam-elev", type=float, default=-30.0)
  ap.add_argument("--cam-azim", type=float, default=230.0)
  ap.add_argument("--json", type=Path, default=None)
  ap.add_argument("--verbose", action="store_true")
  o = ap.parse_args()
  if not .15 <= o.grip <= 1 or (o.anchor is not None and not np.isfinite(o.anchor).all()):
    ap.error("use a finite anchor and a grip in [0.15, 1]")
  if o.profile in ("MENU", "AUTO") and (o.demo == "moving" or o.preview or o.video):
    ap.error("MENU/AUTO preview a static obstacle scene without rendering")
  if o.yaw is None:
    o.yaw = 0.0 if o.demo == "obstacle" else 0.3
  out = run(o)
  print(json.dumps(out))
  if o.json:
    o.json.parent.mkdir(parents=True, exist_ok=True)
    o.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
