"""Object assets in metres. The examples use two procedural boxes under assets/objects/probe."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3] / "assets" / "objects"
OUT_DIR = ROOT / "probe"


@dataclass(frozen=True, eq=False)  # identity hash: fields hold arrays
class ObjectAsset:
  name: str
  dir: Path
  mass: float
  com: np.ndarray
  bbox_min: np.ndarray
  bbox_max: np.ndarray
  # True centre of mass when it differs from ``com`` (the centre the grasp heatmap assumes): an
  # object whose mass distribution cannot be seen from outside. None: mass follows the geometry.
  physical_com: np.ndarray | None = None

  @property
  def mesh_path(self) -> Path:
    return self.dir / "mesh.obj"

  @property
  def collision_paths(self) -> list[Path]:
    return sorted((self.dir / "collision").glob("*.obj"))

  @lru_cache(maxsize=None)  # noqa: B019 - assets are few and immutable
  def mesh(self) -> trimesh.Trimesh:
    return trimesh.load(self.mesh_path, process=False, force="mesh")


def available() -> list[str]:
  return sorted(p.parent.name for p in OUT_DIR.glob("*/meta.json"))


def load(name: str) -> ObjectAsset:
  """Read a processed local object by directory name."""
  if name not in available():
    raise ValueError(f"Unknown object {name!r}. Available: {available()}")
  d = OUT_DIR / name
  meta = json.loads((d / "meta.json").read_text())
  return ObjectAsset(
    name=name,
    dir=d,
    mass=meta["mass"],
    com=np.array(meta["com"]),
    bbox_min=np.array(meta["bbox_min"]),
    bbox_max=np.array(meta["bbox_max"]),
    physical_com=np.array(meta["physical_com"]) if meta.get("physical_com") is not None else None,
  )
