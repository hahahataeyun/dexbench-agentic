#!/usr/bin/env bash
# Full live trial in the Arena container, with separate on-board observations
# and offline judge traces. A new tag creates a new independent result folder.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:?tag} seed=${2:?seed}; shift 2
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $seed =~ ^[0-9]+$ ]] || exit 2
out=outputs/dexbench/ego/$tag
mkdir -p outputs/dexbench/ego
mkdir "$out"
export TPG_EGO_SCALE=1.5 TPG_DOCKER_GPUS=device=0 TPG_ROBOT=rb13 TPG_BASE_XYZ=1.53,0.70,0.0 TPG_SUBSTEPS=6 \
  TPG_MUJOCO_CONTACTS=0 TPG_NO_RENDER=1 TPG_SUPERVISOR=off TPG_QP_BACKEND=bvh TPG_QP_SOLVER=daqp TPG_QP_REDUCE=0 \
  TPG_QP_RATE=50 TPG_DAQP_PATH=/workspaces/tpg_out/qpnight_daqp TPG_GEOMETRY_LIB=/workspaces/tpg_out/qpnight_geometry_v2.so \
  TPG_PILE_SENSORS=0 TPG_PILE_SEED=$seed TPG_MAX_ATTEMPTS=10 TPG_OUT=/workspaces/tpg_out/ego/$tag \
  TPG_RB_USD=/workspaces/tpg_robot/usd/rby1m_dual_wuji1.usd/rby1m_dual_wuji1/rby1m_dual_wuji1.usda \
  TPG_R3_CLEAR_READY=1 TPG_FAST_SELF=1 TPG_R3_EGO=1 TPG_RB_DUAL=1 TPG_R3_WALL=1 TPG_SOLVER_NCONMAX=512 TPG_SOLVER_NJMAX=768
export TPG_RB_NATIVE=1 TPG_NATIVE_FAST=1 TPG_NATIVE_PACK=1 TPG_NATIVE_ARM_RAMP=1 TPG_NATIVE_LS_ITERATIONS=50
for kv in "$@"; do
  [[ $kv =~ ^TPG_[A-Z0-9_]+= ]] || exit 2
  export "$kv"
done
[[ ${TPG_EGO_TASK:-slot} == slot ]] || exit 2
if [[ $TPG_RB_NATIVE != 1 ]]; then export TPG_NATIVE_ARM_RAMP=0; fi
(
  cd "${ISAAC_STUDY_SOURCE:-$PWD}"
  sha256sum dexbench/*.py dexbench/tpg_arena/*.py dexbench/run_ego.sh src/tpg/{robot/rby1_wuji,deploy/move,reach/carry}.py
) >"$out/source.sha256"
sha256sum outputs/dexbench/dex_carton/inputs/{policy,dex_carton}.npz >>"$out/source.sha256"
task=none
if [[ ${TPG_EGO_TASK:-slot} == slot ]]; then
  task=place_box_in_slot
  export TPG_CONTACT_SENSORS=1
fi
env | grep '^TPG_' | sort > "$out/env.txt"
exec flock /tmp/r3-ego-isaac.lock dexbench/run_in_arena.sh '/isaac-sim/python.sh -c "import dexbench_arena; dexbench_arena.register_components()" && /isaac-sim/python.sh /workspaces/tpg/dex_carton_front3.py --viz none --kit_args "--/crashreporter/enabled=false" dexbench_retail_v1_environment --scene_layout fc_260821 --task '"$task"' --with_r3_items --anchor Gondola --embodiment tpg_rby1m_wuji1' > "$out/run.log" 2>&1
