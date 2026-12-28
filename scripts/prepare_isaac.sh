#!/usr/bin/env bash
# Run on the Linux host, from a checkout of dexbench-agentic.
set -euo pipefail
cd "$(dirname "$0")/.."
export DEXBENCH_ROOT="${DEXBENCH_ROOT:-$HOME/DexBench}"
uv sync --frozen --extra isaac
sha256sum -c weights/SHA256SUMS
.venv/bin/python scripts/prepare_isaac.py
out=outputs/dexbench
mkdir -p "$out/ego/kitcache"
g++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC src/tpg/reach/geometry.cpp -o "$out/qpnight_geometry_v2.so"
# ISAAC uses CPython 3.12. These wheels must never replace the host Python packages.
uv pip install --only-binary :all: --no-deps --python-version 3.12 --target "$out/qpnight_daqp" daqp==0.12.0
uv pip install --only-binary :all: --no-deps --python-version 3.12 --target "$out/isaac_embree" embreex==4.4.0.post1
test -f "$out/qpnight_daqp/daqp.cpython-312-x86_64-linux-gnu.so"
echo "Host inputs ready. Convert the URDF with dexbench/rby1_convert.sh --dual."
