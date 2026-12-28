# RB-Y1M simulation assets

Derived from DexBench `assets/embodiments/simready/rby1m_wujihand2_beta2/source`.
The included asset_manifest.json describes the original, unmodified inputs.
The source MJCF was filtered to remove the right_wrist subtree and its associated
actuators, exclusions and unused meshes. The redundant base weld was removed
because the base has no joint. All referenced meshes are copied unchanged.
See the per-part metadata for provenance. The simulator attaches the right
Wuji1 at runtime and freezes the inactive joints in the retail-ready pose.
