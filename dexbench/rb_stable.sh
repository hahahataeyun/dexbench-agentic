# Source only from run_rb_retail.sh. The original launcher stays unchanged
# when TPG_RB_STABLE is unset. Never change the integration step or judge.
if [[ $TPG_NO_RENDER != 1 || ${TPG_RB_NATIVE-1} != 1 ]]; then
  echo "TPG_RB_STABLE uses the native headless RB13 simulation" >&2
  exit 2
fi
export TPG_RB_NATIVE=1 TPG_RB_MESH_ONLY=1 TPG_RB_PREPARE=geometry TPG_RB_GEOMETRY_PLAN=1
export TPG_RB_COHERENT_LEAD=1 TPG_RB_STRICT_CARRY=1
export TPG_RB_CLUTTER="${TPG_RB_CLUTTER-1}" TPG_RB_PAYLOAD_MARGIN_MM="${TPG_RB_PAYLOAD_MARGIN_MM-26}"
export TPG_RB_SAFE_RELEASE="${TPG_RB_SAFE_RELEASE-1}" TPG_RB_PROOF_LIFT="${TPG_RB_PROOF_LIFT-1}"
export TPG_RB_CARRY_SMOOTH="${TPG_RB_CARRY_SMOOTH-1}" TPG_RB_CARRY_TRACK="${TPG_RB_CARRY_TRACK-1}"
export TPG_CARRY_NATIVE_SELF=1 TPG_NATIVE_ARM_RAMP=1 TPG_NATIVE_FAST=1 TPG_NATIVE_PACK=1
export TPG_NATIVE_CONVEX_BLOCK=32 TPG_NATIVE_FUSED_CONVEX=1 TPG_NATIVE_LS_ITERATIONS=50
export TPG_NATIVE_NCONMAX=768 TPG_NATIVE_NJMAX=2048
export TPG_FAST_ACCESS=1 TPG_FAST_SELECT=1 TPG_FAST_SELF=1 TPG_RB_BATCH_READS=1
export TPG_RB_JUDGE="${TPG_RB_JUDGE-cache}" TPG_RB_JUDGE_GPU="${TPG_RB_JUDGE_GPU-1}"
if [[ $TPG_TASK == r1 ]]; then
  export TPG_RB_ROUND_HANDOFF="${TPG_RB_ROUND_HANDOFF-1}"
  export TPG_RB_PREFERRED_SPAN_MM="${TPG_RB_PREFERRED_SPAN_MM-73}" TPG_RB_LOAD_WATCH="${TPG_RB_LOAD_WATCH-1}"
  export TPG_RB_SPREAD_RELEASE="${TPG_RB_SPREAD_RELEASE-1}"
  export TPG_RB_UNLOAD_S="${TPG_RB_UNLOAD_S-.16}"
  export TPG_RB_TUCK="${TPG_RB_TUCK-1}" TPG_RB_WORKSPACE="${TPG_RB_WORKSPACE-tray}"
  export TPG_RB_RETENTION="${TPG_RB_RETENTION-paired}" TPG_RB_TIGHT_BOUNDS="${TPG_RB_TIGHT_BOUNDS-1}"
  if [[ -z ${TPG_PLAN-} && -z ${TPG_AGENT_DIR-} ]]; then
    export TPG_PLAN='{"approach":"top","reach_stuck_time":0.75,"select_overrides":{"w_vertical":0.35},"reach_overrides":{"far_speed_scale":1.25,"top_insert":0.006}}'
  fi
  if [[ -d outputs/dexbench/isaac_embree ]]; then
    export TPG_EMBREEX_PATH="${TPG_EMBREEX_PATH-/workspaces/tpg_out/isaac_embree}"
  fi
  if [[ ! -v TPG_POSTURE_JSON ]]; then
    export TPG_POSTURE_JSON='{"natural":true,"elbow_above_shoulder_cm":14,"shoulder_drop_cm":2,"scope":"transport_only"}'
  fi
elif [[ $TPG_TASK == r2 ]]; then
  export TPG_NATIVE_THREADS="${TPG_NATIVE_THREADS-3}" TPG_RB_R2_GRAPH=1 TPG_RB_R2_PROGRESS=1
  export TPG_RB_RETENTION="${TPG_RB_RETENTION-reserve}" TPG_RB_LIFT_SETTLE_S="${TPG_RB_LIFT_SETTLE_S-.25}"
  export TPG_RB_LIFT_HANDOFF="${TPG_RB_LIFT_HANDOFF-adaptive}"
  export TPG_RB_CURRENT_STOCK="${TPG_RB_CURRENT_STOCK-1}" TPG_RB_CENTRE_EXIT="${TPG_RB_CENTRE_EXIT-1}"
  export TPG_RB_PINCH_CLEARANCE="${TPG_RB_PINCH_CLEARANCE-1}"
  if [[ $TPG_RB_CURRENT_STOCK == 1 && $TPG_RB_CLUTTER == 1 ]]; then
    export TPG_RB_EDGE_ACCESS="${TPG_RB_EDGE_ACCESS-1}"
  fi
  if [[ -z ${TPG_PLAN-} && -z ${TPG_AGENT_DIR-} ]]; then
    export TPG_PLAN='{"approach":"side","reach_stuck_time":0.75,"reach_overrides":{"far_speed_scale":1.25}}'
  fi
  if [[ ! -v TPG_POSTURE_JSON ]]; then
    export TPG_POSTURE_JSON='{"elbow_above_shoulder_cm":16,"shoulder_drop_cm":2,"wrist_flex_deg":55,"wrist_return_deg_s":9,"torso_roll_deg":18,"scope":"transport_only"}'
  fi
fi
