#!/usr/bin/env bash
# No model account or network requests to a model provider. One task per process.
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:?expected r1, r2 or r3}
tag=${2:?new tag}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export TPG_EGO_SPRINT=1 TPG_EGO_RENDER_PASSES=2 TPG_EGO_PRIME=1
case "$task" in
  r1|r2)
    seed=60017
    if [[ $task == r2 ]]; then seed=3; export TPG_RB_R2_PLACEMENT=1; fi
    dexbench/run_ego_retail.sh "$task" "$tag" "$seed" probe
    out="outputs/dexbench/$tag"
    test -s "$out/scan00/calib.npz"
    test -s "$out/scan00/left.png"
    test -s "$out/scan00/right.png"
    echo "Stereo capture complete: $out/scan00" ;;
  r3)
    export TPG_EGO_QP=guarded TPG_EGO_SLOT_JUDGE=fused TPG_NATIVE_FUSED_CONVEX=1 TPG_NATIVE_CONVEX_BLOCK=32
    dexbench/run_ego.sh "$tag" 20261230 TPG_EGO_AGENT=0 TPG_EGO_RANDOM_RESETS=1 TPG_EGO_SCALE=1 \
      TPG_EGO_RANDOM_ROWS=0 TPG_CARRY_NATIVE_SELF=1
    out="outputs/dexbench/ego/$tag/trial00"
    test -s "$out/result.json"
    echo "Local controller trial complete: $out/result.json" ;;
  *) exit 2 ;;
esac
