#!/usr/bin/env bash
# Old policy, slots and judge. Only ego RGB, arm & hand feedback for control.
set -euo pipefail
cd "$(dirname "$0")/.."
export TPG_RB_DUAL=1 TPG_R3_EGO=1 TPG_EGO_SCALE=1.5
if [[ ${TPG_EGO_SPRINT:-0} == 1 && $1 == r2 ]]; then
  export TPG_EGO_SCALE=${TPG_EGO_R2_SCALE:-1}
  [[ $TPG_EGO_SCALE == 1 || $TPG_EGO_SCALE == 1.25 || $TPG_EGO_SCALE == 1.5 ]] || exit 2
fi
export TPG_RB_USD=/workspaces/tpg_robot/usd/rby1m_dual_wuji1.usd/rby1m_dual_wuji1/rby1m_dual_wuji1.usda
export TPG_RB_STABLE=1 TPG_SUPERVISOR=off TPG_NO_RENDER=1 TPG_RETAIL_EGO="${4:-solve}"
exec flock /tmp/r3-ego-isaac.lock dexbench/run_rb_retail.sh "$1" "$2" "$3"
