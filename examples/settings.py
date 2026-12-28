"""Defaults for the two reproducible CPU examples. Import before NumPy."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(TPG_ROBOT="rb13", TPG_SUPERVISOR="off", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
for key, value in {"TPG_QP_SOLVER": "daqp", "TPG_QP_BACKEND": "bvh", "TPG_QP_RATE": "50"}.items():
  os.environ.setdefault(key, value)
