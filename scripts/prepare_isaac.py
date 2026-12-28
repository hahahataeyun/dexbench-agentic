"""Build Isaac planner inputs locally from a pinned, external DexBench checkout."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import coacd
import numpy as np
import trimesh
from pxr import Usd, UsdGeom
from rby1_isaac_asset import REPO, build, check

from tpg.heatmap.affordance import compute_heatmap

ROOT = Path(os.environ.get("DEXBENCH_ROOT", Path.home() / "DexBench")).resolve()
OUT = REPO / "outputs/dexbench"
ROBOT = REPO / "assets/robot_urdf"
OBJECTS = REPO / "outputs/isaac/objects/probe"
PINS = json.loads((REPO / "isaac/reference.json").read_text())
MASSES = {"apple_v01": 0.1387, "apple_v04": 0.1788, "apple_v05": 0.2472, "tc2": 0.372, "r3t2": 0.146}


def verify(path, expected):
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  if digest != expected:
    raise ValueError(
      f"{path}: expected {expected}, got {digest}. Check revisions and use the frozen environment."
    )


def check_inputs():
  for folder, expected in PINS["git"].items():
    path = ROOT / folder
    rev = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if rev != expected:
      raise ValueError(f"{path}: expected {expected}, got {rev}. See docs/isaac.md")
  for rel, expected in PINS["inputs"].items():
    verify(ROOT / rel, expected)
  for rel, expected in PINS["controller"].items():
    verify(REPO / rel, expected)


def extract(name, path):
  if name == "tc2":
    # Calibration cylinder, centred on the can's base, in metres.
    can = trimesh.creation.cylinder(radius=0.033, height=0.1242, sections=96)
    can.apply_translation((0.0, 0.0, 0.0621))
    v, f = trimesh.remesh.subdivide_to_size(can.vertices, can.faces, max_edge=0.004)
    trimesh.Trimesh(v, f, process=False).export(path)
    return
  stage = Usd.Stage.Open(str(ROOT / PINS["usd"][name]))
  (mesh,) = [UsdGeom.Mesh(q) for q in stage.Traverse() if q.IsA(UsdGeom.Mesh)]
  if set(mesh.GetFaceVertexCountsAttr().Get()) != {3}:
    raise ValueError(f"{name} is not a triangle mesh")
  triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
  with path.open("w") as stream:
    for x, y, z in mesh.GetPointsAttr().Get():
      # Preserve the signed zero of the original carton OBJ export on its centre plane.
      if name == "r3t2" and abs(x) < 5e-7:
        x = -0.0
      stream.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
    for a, b, c in triangles + 1:
      stream.write(f"f {a} {b} {c}\n")


def prepare_object(name, mass):
  folder = OBJECTS / f"dexbench_{name}"
  folder.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "raw.obj"
    extract(name, raw)
    source = trimesh.load(raw, process=False, force="mesh")
  mesh = trimesh.Trimesh(np.asarray(source.vertices), np.asarray(source.faces), process=False)
  mesh.merge_vertices()
  mesh.update_faces(mesh.nondegenerate_faces())
  mesh.update_faces(mesh.unique_faces())
  mesh.remove_unreferenced_vertices()
  trimesh.repair.fix_normals(mesh)
  if len(mesh.faces) <= 16000 and len(mesh.vertices) < 3000:
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.005)
    mesh = trimesh.Trimesh(v, f, process=False)
    mesh.merge_vertices()
  if len(mesh.faces) > 16000:
    mesh = mesh.simplify_quadric_decimation(face_count=16000)
  trimesh.repair.fix_normals(mesh)
  path = folder / "mesh.obj"
  mesh.export(path)
  verify(path, PINS["mesh"][name])
  com = mesh.center_mass if mesh.is_watertight else mesh.convex_hull.center_mass
  meta = dict(mass=mass, com=com.tolist(), bbox_min=mesh.bounds[0].tolist(), bbox_max=mesh.bounds[1].tolist())
  (folder / "meta.json").write_text(json.dumps(meta, indent=2))
  if name == "r3t2":
    coacd.set_log_level("error")
    ((v, f),) = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.05, max_convex_hull=16)
    (folder / "collision").mkdir(exist_ok=True)
    trimesh.Trimesh(v, f).export(folder / "collision/00.obj")
    verify(folder / "collision/00.obj", PINS["carton_hull"])
    heatmap = compute_heatmap(trimesh.load(path, process=False, force="mesh"), com)
    heatmap.save(folder / "heatmap.npz")
    verify(folder / "heatmap.npz", PINS["carton_heatmap"])
  print(f"Verified {name}: {len(mesh.vertices)} vertices", flush=True)


def main():
  check_inputs()
  path = build(ROBOT / "rby1m_dual_wuji1", dual=True)
  check(path)
  verify(path, PINS["robot"])
  shutil.copyfile(REPO / "isaac/wuji/actuators.json", ROBOT / "actuators.json")
  for name, mass in MASSES.items():
    prepare_object(name, mass)
  for source, dest in [
    ("weights/carton_actor.npz", "dex_carton/inputs/policy.npz"),
    ("weights/dex_carton.npz", "dex_carton/inputs/dex_carton.npz"),
    ("isaac/maps/r1.json", "r1/scene_boxes.json"),
    ("isaac/maps/r2.json", "r2/fixtures.json"),
  ]:
    (OUT / dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / source, OUT / dest)


if __name__ == "__main__":
  main()
