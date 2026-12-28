#!/usr/bin/env bash
# RB13 + Wuji1, fixed DB-R1/R2 recipes from outputs/dexbench/run_r{1,2}.sh.
# ACCEPT_EULA=Y dexbench/run_rb_retail.sh r1 my_run [apple evaluation seed, default 60000]
# ACCEPT_EULA=Y dexbench/run_rb_retail.sh r2 my_run [target lane, default 4]
# R1 has one tier. R2 uses strict scoring with the DB-R2 benchmark +65 mm Shelf3 setting.
set -euo pipefail
cd "$(dirname "$0")/.."
# Training exports in deploy/policy require both TPG_POLICY_V2 and TPG_POLICY_V2_SHA256.
export TPG_POLICY_V2="${TPG_POLICY_V2-v2ED_s2_1499.npz}"
if (( $# < 2 || $# > 3 )) || [[ ! $2 =~ ^[a-zA-Z0-9_-]+$ || ! ${3:-0} =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 r1|r2 TAG [SEED_OR_LANE]" >&2
  exit 2
fi
: "${ACCEPT_EULA:?Set ACCEPT_EULA=Y after accepting the NVIDIA Isaac Sim terms}"
export TPG_TASK=$1 TPG_OUT="/workspaces/tpg_out/$2" TPG_ROBOT=rb13 TPG_CONTACT_SENSORS=1
export TPG_NO_RENDER="${TPG_NO_RENDER:-1}" TPG_DOCKER_GPUS="${TPG_DOCKER_GPUS:-device=0}"
case "${TPG_RB_STABLE-0}" in
  0) ;;
  1) source dexbench/rb_stable.sh ;;
  *) echo "TPG_RB_STABLE must be 0 or 1" >&2; exit 2 ;;
esac
# Keep six substeps by default. Lower values are experiments, with a different integration timestep.
export TPG_SUBSTEPS="${TPG_SUBSTEPS:-6}" TPG_MUJOCO_CONTACTS=0
case "$TPG_SUBSTEPS" in
  3|4|5|6) ;;
  *) echo "TPG_SUBSTEPS must be 3, 4, 5 or 6" >&2; exit 2 ;;
esac
export TPG_QP_BACKEND=bvh TPG_QP_SOLVER=daqp TPG_QP_REDUCE=0 TPG_QP_RATE=50
export TPG_DAQP_PATH=/workspaces/tpg_out/qpnight_daqp TPG_GEOMETRY_LIB=/workspaces/tpg_out/qpnight_geometry_v2.so
case "$1" in
  r1)
    recipe="db_r1_layouts/eval/apple_pile_evaluation_s${3:-60000}.json"
    host="${DEXBENCH_ROOT:-$HOME/DexBench}/outputs/db_conditions/$recipe"
    if [[ ! -r $host ]]; then echo "Missing DB-R1 recipe: $host" >&2; exit 1; fi
    args=(--task pick_fruit_from_display --anchor Fruit --r1_target_sku apple_pile
          --r1_clutter_file "/workspaces/dexbench_arena/outputs/db_conditions/$recipe")
    ;;
  r2)
    args=(--task retrieve_beverage_from_clutter --anchor Fridge --fridge_shelf3_raise_m 0.065
          --r2_stock_rule unique_target --r2_stock_fillers TC2,TC1 --r2_target_lane "${3:-4}" --success_tier strict)
    ;;
  *) echo "Expected r1 or r2" >&2; exit 2 ;;
esac
out="outputs/dexbench/$2"
mkdir "$out"
cmd='/isaac-sim/python.sh -c "import dexbench_arena; dexbench_arena.register_components()" && /isaac-sim/python.sh /workspaces/tpg/retail_pick.py --viz none --kit_args "--/crashreporter/enabled=false"'
cmd+=" dexbench_retail_v1_environment --scene_layout fc_260821 --embodiment tpg_rby1m_wuji1 --with_full_items ${args[*]}"
printf '%s\n' "$cmd" > "$out/command.txt"
env | grep '^TPG_' | sort > "$out/env.txt"
echo "RB13 $1 output: $out/run.log"
exec dexbench/run_in_arena.sh "$cmd" > "$out/run.log" 2>&1
