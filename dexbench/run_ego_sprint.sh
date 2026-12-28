#!/usr/bin/env bash
# One live Astra Medium Fast session pool, one foreground Isaac job.
# R1: dexbench/run_ego_sprint.sh r1 TAG SEED
# R2: dexbench/run_ego_sprint.sh r2 TAG LANE
# R3: dexbench/run_ego_sprint.sh r3 TAG SEED [RESET_INDICES]
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:?expected r1, r2 or r3}
tag=${2:?new tag}
seed=${3:?lane or seed}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $seed =~ ^[0-9]+$ ]] || exit 2
export TPG_EGO_SPRINT=1 TPG_EGO_RENDER_PASSES=${TPG_EGO_RENDER_PASSES:-2}
export TPG_EGO_PREDICT=${TPG_EGO_PREDICT:-1}
export TPG_EGO_LOOKAHEAD=${TPG_EGO_LOOKAHEAD:-$TPG_EGO_PREDICT} TPG_EGO_PRIME=${TPG_EGO_PRIME:-1}
[[ $TPG_EGO_PREDICT =~ ^[01]$ && $TPG_EGO_LOOKAHEAD =~ ^[01]$ ]] || exit 2
[[ $TPG_EGO_RENDER_PASSES =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ $TPG_EGO_PREDICT == 0 ]]; then export TPG_EGO_LOOKAHEAD=0; fi
case $task in
  r1|r2)
    [[ $# == 3 && ( $task == r1 || $seed =~ ^[1-6]$ ) ]] || exit 2
    out=outputs/dexbench/$tag
    if [[ $task == r2 ]]; then export TPG_RB_R2_PLACEMENT=1; else
      export TPG_EGO_PREDICT=0 TPG_EGO_LOOKAHEAD=0
    fi
    export TPG_EGO_PRIME_PHYSICS=${TPG_EGO_PRIME_PHYSICS:-1}
    trials=1
    if [[ -n ${TPG_REACH_STUDY:-}${TPG_REACH_INTENT:-}${TPG_REACH_PRIORITY:-} ]]; then
      trials=$(PYTHONPATH=src:dexbench .venv/bin/python -c 'import os, ego_view_study
request = ego_view_study.preferences(os.environ)
print(len(request) if isinstance(request, list) else 1)')
    fi
    agent=(scripts/retail_astra_live.py "$out" "$task" --trials "$trials")
    run=(dexbench/run_ego_retail.sh "$task" "$tag" "$seed" solve)
    ;;
  r3)
    [[ $# -le 4 ]] || exit 2
    out=outputs/dexbench/ego/$tag
    rows=${4:-0,1,2,3,4,5,6,7,8,9,10,11}
    [[ $rows =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
    IFS=, read -ra group <<< "$rows"
    export TPG_EGO_SLOT_JUDGE=${TPG_EGO_SLOT_JUDGE:-fused}
    export TPG_NATIVE_FUSED_CONVEX=${TPG_NATIVE_FUSED_CONVEX:-1} TPG_NATIVE_CONVEX_BLOCK=${TPG_NATIVE_CONVEX_BLOCK:-32}
    scale=${TPG_EGO_SCALE:-1}
    [[ $scale == 1 || $scale == 1.25 || $scale == 1.5 ]] || exit 2
    trials=${#group[@]}
    agent=(scripts/r3_astra_live.py "$out" --trials "${#group[@]}")
    run=(dexbench/run_ego.sh "$tag" "$seed" TPG_EGO_AGENT=1 TPG_EGO_OVERLAP=1
      TPG_EGO_RANDOM_RESETS=1 "TPG_EGO_SCALE=$scale" "TPG_EGO_RANDOM_ROWS=$rows" TPG_CARRY_NATIVE_SELF=1)
    ;;
  *) exit 2 ;;
esac
if [[ -e $out ]]; then echo "Existing output: $out" >&2; exit 2; fi
if [[ ${ACCEPT_EULA:-} != Y ]]; then echo "See docs/isaac.md for Isaac Sim license setup." >&2; exit 2; fi
if [[ -n ${ISAAC_REPLAY:-} ]]; then
  agent=(scripts/recorded_decisions.py "$out" "$ISAAC_REPLAY" "$trials")
elif [[ ${ISAAC_LIVE:-} != 1 ]] || ! command -v codex >/dev/null; then
  echo "Use scripts/isaac_study.py replay, or set ISAAC_LIVE=1 with Codex installed for model calls." >&2
  exit 2
fi
sources=(dexbench/{ego_*,retail_ego_*,retail_gpu,retail_pick,retail_judge,rb_native,rb_native_step}.py
  scripts/*.py isaac/{study,reference,versions}.json dexbench/run_ego*.sh
  src/tpg/{deploy/move,reach/carry,reach/controller,reach/view,reach/preview,reach/neck,reach/lift}.py)
source_tree="${ISAAC_STUDY_SOURCE:-$PWD}"
agent[0]="$source_tree/${agent[0]}"
hash_sources() {
  (cd "$source_tree" && sha256sum "${sources[@]}")
}
scratch=$(mktemp -d)
hash_sources > "$scratch/start.sha256"
.venv/bin/python -u "${agent[@]}" >"$scratch/agent.log" 2>&1 &
pid=$!
finish() {
  if kill -0 "$pid" 2>/dev/null; then kill "$pid" || true; fi
  wait "$pid" 2>/dev/null || true
  if [[ -d $out ]]; then
    hash_sources > "$scratch/end.sha256"
    mv "$scratch"/{agent.log,start.sha256,end.sha256} "$out/"
    rmdir "$scratch"
    if ! cmp -s "$out/start.sha256" "$out/end.sha256"; then
      echo "Source files changed during scheduling or execution. Check the hashes in $out." >&2
    fi
  else
    echo "No trial folder created. See $scratch/agent.log" >&2
  fi
}
trap finish EXIT
"${run[@]}"
if [[ -z ${ISAAC_REPLAY:-} ]]; then
  .venv/bin/python scripts/ego_sprint_audit.py "$out" --output "$out/audit_sprint.json"
fi
