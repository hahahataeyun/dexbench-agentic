#!/usr/bin/env bash
# Run a command inside the DexBench (IsaacLab-Arena) container with this repo's dexbench/ and assets/robot_urdf mounted.
#   ACCEPT_EULA=Y dexbench/run_in_arena.sh '<command>'
set -euo pipefail
memory_args=()
if [[ -v TPG_ARENA_MEMORY_GIB ]]; then
  if [[ ! $TPG_ARENA_MEMORY_GIB =~ ^[1-9][0-9]*$ ]]; then
    echo "TPG_ARENA_MEMORY_GIB must be a positive integer" >&2
    exit 2
  fi
  memory_args=("--memory=${TPG_ARENA_MEMORY_GIB}g" "--memory-swap=${TPG_ARENA_MEMORY_GIB}g")
fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
source_tree="${ISAAC_STUDY_SOURCE:-$repo}"
dexbench="${DEXBENCH_ROOT:-$HOME/DexBench}"
[[ ${ACCEPT_EULA:-} == Y ]] || { echo "Review the Isaac Sim license and set ACCEPT_EULA=Y if accepted." >&2; exit 2; }
sim_home="$HOME/.cache/dexbench_arena/external/home"
mkdir -p "$sim_home" "$repo/outputs/dexbench"
# The robot base in the DB-R3 scene (all our scripts assume it; a render without it drew the arm off its boxes).
export TPG_BASE_XYZ="${TPG_BASE_XYZ:-1.45,0.80,0.0}"
# Optional CPython 3.12 DAQP wheel in the existing outputs mount, e.g.
# TPG_DAQP_PATH=/workspaces/tpg_out/qpnight_daqp TPG_QP_SOLVER=daqp
pinch_mount=()
if [[ ${TPG_R3_EGO:-} == 1 && -d "$repo/outputs/dexbench/ego/kitcache" ]]; then
  pinch_mount+=(--mount "type=bind,src=$repo/outputs/dexbench/ego/kitcache,dst=/isaac-sim/kit/cache")
fi
if [[ -f "$repo/assets/pinch_templates.npz" ]]; then
  pinch_mount+=(--mount "type=bind,src=$repo/assets/pinch_templates.npz,dst=/workspaces/tpg_repo/assets/pinch_templates.npz,readonly")
fi
arena_pythonpath="/workspaces/tpg:/workspaces/tpg_repo/src${TPG_DAQP_PATH:+:$TPG_DAQP_PATH}"
docker run --rm "${memory_args[@]}" --gpus "${TPG_DOCKER_GPUS:-all}" --network host --ipc host \
  -e ACCEPT_EULA -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONPATH="$arena_pythonpath" -e OMP_NUM_THREADS=1 $(env | sed -n 's/^\(TPG_[A-Z0-9_]*\)=.*/-e \1/p') \
  -e DOCKER_RUN_USER_NAME="$(id -un)" -e DOCKER_RUN_USER_ID="$(id -u)" \
  -e DOCKER_RUN_GROUP_NAME="$(id -gn)" -e DOCKER_RUN_GROUP_ID="$(id -g)" \
  --mount "type=bind,src=$sim_home,dst=/home/$(id -un)" \
  --mount "type=bind,src=$dexbench/assets,dst=/workspaces/dexbench_arena/assets,readonly" \
  --mount "type=bind,src=$dexbench/outputs/db_conditions,dst=/workspaces/dexbench_arena/outputs/db_conditions,readonly" \
  --mount "type=bind,src=$source_tree/dexbench,dst=/workspaces/tpg,readonly" \
  --mount "type=bind,src=$repo/assets/robot_urdf,dst=/workspaces/tpg_robot" \
  --mount "type=bind,src=$source_tree/src,dst=/workspaces/tpg_repo/src,readonly" \
  --mount "type=bind,src=$repo/outputs/isaac/objects,dst=/workspaces/tpg_repo/assets/objects,readonly" \
  "${pinch_mount[@]}" \
  --mount "type=bind,src=$repo/weights,dst=/workspaces/tpg_repo/deploy/policy,readonly" \
  --mount "type=bind,src=$source_tree/scripts,dst=/workspaces/tpg_repo/scripts,readonly" \
  --mount "type=bind,src=$repo/outputs/dexbench,dst=/workspaces/tpg_out" \
  dexbench_arena:external "$1"
