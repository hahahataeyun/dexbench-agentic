#!/usr/bin/env bash
# Convert assets/robot_urdf/rby1m_wuji1/rby1m_wuji1.urdf (scripts/rby1_isaac_asset.py) to USD inside the DexBench
# container: fixed base, fixed joints kept (link names stay), convex-hull collisions, no self collision.
#   ACCEPT_EULA=Y TPG_DOCKER_GPUS=device=0 dexbench/rby1_convert.sh
set -euo pipefail
cd "$(dirname "$0")/.."
model=rby1m_wuji1
if [[ ${1:-} == --dual ]]; then model=rby1m_dual_wuji1; fi
exec dexbench/run_in_arena.sh "/isaac-sim/python.sh /workspaces/isaaclab_arena/submodules/IsaacLab/scripts/tools/convert_urdf.py \
  /workspaces/tpg_robot/$model/$model.urdf /workspaces/tpg_robot/usd/$model.usd \
  --fix-base --joint-stiffness 400 --joint-damping 20 --kit_args '--/crashreporter/enabled=false'"
