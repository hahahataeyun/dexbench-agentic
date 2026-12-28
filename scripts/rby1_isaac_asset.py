"""Build the URDF of the simulated RB-Y1M with a Wuji Hand 1 on the right arm, for conversion to USD (Isaac).

Source: the original DexBench RB-Y1M + Wuji2 robot (``~/DexBench/assets/embodiments/simready/rby1m_wujihand2_beta2/
source``, read-only). Changes:

* the right Wuji2 hand (``right_wrist`` and everything below it) is removed and the Wuji1 right hand of
  ``isaac/wuji/right.urdf`` (``right_palm_link`` + 20 finger joints, same names, meshes and limits as
  on the xArm) is attached to ``link_right_arm_6`` with the mount of ``outputs/rby1/model_notes.md``
  (translation (0, 0, -0.1546), rotation 180 deg about Y);
* the left arm, the left Wuji2 hand, the head and the wheels become fixed joints at the parked pose (``retail_ready``,
  left fingers 0), so the articulation has torso_0..5, right_arm_0..6 and the 20 Wuji1 joints (33);
* meshes are copied next to the URDF, so the container only needs the repo mount.

Output: ``assets/robot_urdf/rby1m_wuji1/rby1m_wuji1.urdf`` (+ ``meshes/``). Convert with ``dexbench/rby1_convert.sh``.

    uv run python scripts/rby1_isaac_asset.py

With --dual, the left hand is also replaced by Wuji1, the left arm folds
beside the torso, and 20 left finger joints and two neck axes are also
articulated. Convert that variant with dexbench/rby1_convert.sh --dual.
"""

from __future__ import annotations

import argparse
import os
import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("DEXBENCH_ROOT", Path.home() / "DexBench")) / "assets/embodiments/simready/rby1m_wujihand2_beta2/source"
WUJI1_URDF = REPO / "isaac/wuji/right.urdf"
OUT = REPO / "assets/robot_urdf/rby1m_wuji1"

# outputs/rby1/model_notes.md: T_link_right_arm_6_from_right_palm_link.
MOUNT_XYZ = (0.0, 0.0, -0.1546)
MOUNT_RPY = (0.0, np.pi, 0.0)

# Parked pose (outputs/rby1/model_notes.md == DexBench RBY1M_RETAIL_READY_JOINT_POS; left Wuji2 fingers 0).
PARKED = {
  **{f"wheel_{w}": 0.0 for w in ("fl", "fr", "rl", "rr")},
  "head_0": 0.0, "head_1": 0.9,
  **dict(zip((f"left_arm_{i}" for i in range(7)), (0.45, 0.425, 0.0, -2.01, 0.0, -0.175, 0.3), strict=True)),
}
TORSO_READY = (0.0, 0.5236, -1.0472, 0.5236, 0.0, 0.0)
RIGHT_ARM_READY = (0.45, -0.425, 0.0, -2.01, 0.0, -0.175, -0.3)


def _tf(origin: ET.Element | None) -> np.ndarray:
  T = np.eye(4)
  if origin is not None:
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
    T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
  return T


def _set_origin(joint: ET.Element, T: np.ndarray) -> None:
  o = joint.find("origin")
  if o is None:
    o = ET.SubElement(joint, "origin")
  o.set("xyz", " ".join(f"{v:.10g}" for v in T[:3, 3]))
  o.set("rpy", " ".join(f"{v:.10g}" for v in Rotation.from_matrix(T[:3, :3]).as_euler("xyz")))


def _bake(joint: ET.Element, q: float) -> None:
  """Turn a revolute/continuous joint into a fixed one at angle q."""
  axis = np.array([float(v) for v in (joint.find("axis").get("xyz") if joint.find("axis") is not None else "1 0 0").split()])
  R = np.eye(4)
  R[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * q).as_matrix()
  _set_origin(joint, _tf(joint.find("origin")) @ R)
  joint.set("type", "fixed")
  for tag in ("axis", "limit", "dynamics", "mimic", "safety_controller"):
    for e in joint.findall(tag):
      joint.remove(e)


def build(out: Path = OUT, *, dual: bool = False) -> Path:
  root = ET.parse(SOURCE / "rby1m_wujihand2_beta2.urdf").getroot()
  for e in [e for e in root if e.tag not in ("link", "joint")]:
    root.remove(e)  # <mujoco> compiler block
  joints = root.findall("joint")
  kids: dict[str, list[ET.Element]] = {}
  for j in joints:
    kids.setdefault(j.find("parent").get("link"), []).append(j)

  def subtree(link: str) -> list[str]:
    out_ = [link]
    for j in kids.get(link, []):
      out_ += subtree(j.find("child").get("link"))
    return out_

  # Drop the right Wuji2 hand.
  drop = set(subtree("right_wrist"))
  if dual:
    drop.update(subtree("left_wrist"))
  for j in joints:
    if j.find("child").get("link") in drop:
      root.remove(j)
  for link in root.findall("link"):
    if link.get("name") in drop:
      root.remove(link)

  # Park the left arm and hand, head and wheels.
  left_hand = set(subtree("left_wrist")) if any(lk.get("name") == "left_wrist" for lk in root.findall("link")) else set()
  for j in root.findall("joint"):
    name = j.get("name")
    if j.get("type") == "fixed":
      continue
    if dual and name in ("head_0", "head_1"):
      continue
    if name in PARKED:
      folded = {"left_arm_0": 1.18, "left_arm_1": .245, "left_arm_3": -2.50} if dual else {}
      _bake(j, folded.get(name, PARKED[name]))
    elif j.find("child").get("link") in left_hand:
      _bake(j, 0.0)
  # Torso and right arm stay; their start pose is set by the Isaac embodiment.

  # Attach Wuji1.
  w1 = ET.parse(WUJI1_URDF).getroot()
  w1_links = {lk.get("name"): lk for lk in w1.findall("link")}
  w1_kids: dict[str, list[ET.Element]] = {}
  for j in w1.findall("joint"):
    w1_kids.setdefault(j.find("parent").get("link"), []).append(j)
  mount = ET.SubElement(root, "joint", name="right_wuji1_mount", type="fixed")
  ET.SubElement(mount, "parent", link="link_right_arm_6")
  ET.SubElement(mount, "child", link="right_palm_link")
  ET.SubElement(mount, "origin", xyz=" ".join(map(str, MOUNT_XYZ)), rpy=" ".join(f"{v:.17g}" for v in MOUNT_RPY))
  stack = ["right_palm_link"]
  while stack:
    name = stack.pop()
    root.append(copy.deepcopy(w1_links[name]))
    for j in w1_kids.get(name, []):
      root.append(copy.deepcopy(j))
      stack.append(j.find("child").get("link"))

  if dual:
    # wuji-technology/wuji-description 21af8a04, hand/body-with-soft. Vendor left
    # already mirrors the palm Y axis. Keep all 20 joints for the left hand.
    left_path = REPO / "src/tpg/robot/assets/wuji/urdf/left_simplified.urdf"
    left = ET.parse(left_path).getroot()
    for node in left:
      if node.tag in ("link", "joint"):
        root.append(node)
    left_mount = copy.deepcopy(mount)
    left_mount.set("name", "left_wuji1_mount")
    left_mount.find("parent").set("link", "link_left_arm_6")
    left_mount.find("child").set("link", "left_palm_link")
    root.append(left_mount)

  # Copy meshes next to the URDF; Wuji1 meshes under meshes/wuji1/, source meshes keep their relative paths.
  mesh_dir = out / "meshes"
  if mesh_dir.exists():
    shutil.rmtree(mesh_dir)
  for m in root.iter("mesh"):
    fn = m.get("filename")
    if dual and fn.startswith("../meshes/left/"):
      src, rel = left_path.parent / fn, Path("meshes/wuji1") / Path(fn).name
    elif fn.startswith("meshes/") and (WUJI1_URDF.parent / fn).exists() and fn.endswith(".obj") and "parts/" not in fn:
      src, rel = WUJI1_URDF.parent / fn, Path("meshes/wuji1") / Path(fn).name
    else:
      src, rel = SOURCE / fn, Path("meshes") / fn
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
      shutil.copy2(src, dst)
    m.set("filename", str(rel))

  model = "rby1m_dual_wuji1" if dual else "rby1m_wuji1"
  root.set("name", model)
  ET.indent(root)
  path = out / f"{model}.urdf"
  out.mkdir(parents=True, exist_ok=True)
  ET.ElementTree(root).write(path, xml_declaration=True, encoding="utf-8")
  return path


def check(path: Path) -> None:
  r = ET.parse(path).getroot()
  movable = [j.get("name") for j in r.findall("joint") if j.get("type") != "fixed"]
  links = {lk.get("name") for lk in r.findall("link")}
  children = [j.find("child").get("link") for j in r.findall("joint")]
  assert len(children) == len(set(children)), "a link has two parents"
  assert links - set(children) == {"base"}, links - set(children)
  for m in r.iter("mesh"):
    assert (path.parent / m.get("filename")).exists(), m.get("filename")
  print(f"{path}: {len(links)} links, {len(movable)} movable joints")
  print(" ", movable)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path)
  ap.add_argument("--dual", action="store_true")
  args = ap.parse_args()
  out = OUT.with_name("rby1m_dual_wuji1") if args.dual else OUT
  check(build(args.out or out, dual=args.dual))


if __name__ == "__main__":
  main()
