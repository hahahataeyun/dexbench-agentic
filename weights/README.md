# Inference weights

Verify the four numerical artifacts with `sha256sum -c weights/SHA256SUMS` from the repository root. All use NumPy arrays and load without pickle. The policy files contain the weights needed for inference. They omit optimizer state and training rollouts.

| File | Role | Loader |
|---|---|---|
| [v2ED_s2_1499.npz](v2ED_s2_1499.npz) | PPO hand controller trained in mjlab on xArm6 with Wuji 1, transferred to RB13 | `PolicyV2` |
| [carton_actor.npz](carton_actor.npz) | Nine fitted parameters for a carton-specific feedback controller selected by validation after CEM search | `dex_carton_policy.load` |
| [dex_carton.npz](dex_carton.npz) | Twenty carton-frame candidates with palm transforms and three 20-joint hand postures each | `dex_carton_reach.load_candidates` |
| [pinch_templates.npz](../assets/pinch_templates.npz) | Cached hand geometry for contact selection | `tpg.select.pinch.library` |

## Three-point V2

The input consists of two 127-value observations stacked by term, oldest first. Each observation includes 20 hand positions, 20 velocities, 26 previous actions, a five-finger mask, one grip command, 45 contact-goal features, five contact flags and five effort features. The MLP produces 20 hand outputs and six arm residuals. The RB port disables the xArm-specific residuals and uses its own Jacobian for the lift. Raw network outputs are not robot commands. Use the controller to manage history, limits and transitions.

The deployed checkpoint was exported at iteration 1499. Its metadata records the training settings. The original internal NPZ had SHA-256 `cd16443c3e0d6fa3b6a299fa19a3a84e2592366ad34b03805b0cb69cb4236f16`. The public export replaces the absolute checkpoint location with its basename. All numerical arrays are unchanged. The two newer training candidates are excluded.

## Carton policy

The policy runs at 20 Hz and produces linear and angular palm velocity corrections and a hand interpolation coordinate. The 100 Hz adapter smoothly applies hand targets and adds the vertical lift. The policy file references the SHA-256 of its candidate library. Use the matching pair. The actor and library were developed for a 140 × 50 × 50 mm carton. Read [component notices](../NOTICE.md) before reuse.
