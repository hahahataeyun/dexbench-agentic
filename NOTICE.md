# Sources and component notices

No blanket license is assigned to the original project code or learned weights in this snapshot. Third-party materials retain their own terms.

* **Robot assembly and mounts** — RLWRLD, [DexBench](https://github.com/RLWRLD/DexBench/tree/dd7630f87bf8ab34a16ee1ab12bf738836060ff8), asset `rby1m_wujihand2_beta2` v0.5.0, assembly and SimReady conversion under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The assembly was filtered to remove the right wrist subtree and redundant base weld, attach a right Wuji Hand 1 and freeze inactive joints. See the [assembly notes](src/tpg/robot/assets/rby1/README.md), [input manifest](src/tpg/robot/assets/rby1/asset_manifest.json) and per-part metadata.
* **RB-Y1M** — Rainbow Robotics, [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk), Apache-2.0. The [bundled DexBench license texts](notices/DexBench-third-party.md) include Rainbow Robotics' upstream NOTICE, Apache-2.0 and Wuji MIT notices.
* **Wuji hands** — Wuji Technology, [wuji-description](https://github.com/wuji-technology/wuji-description), [MIT notice](notices/Wuji-MIT.txt). The right hand uses calibrated joint offsets and fitted gains, with a simulation-specific RB mount and pad sites. The parked left hand in the default assembly is the original Wuji 2. The dual Wuji 1 configuration is used for a neck geometry test.
* **ZED Mini shape** — Stereolabs, [zed-ros2-description](https://github.com/stereolabs/zed-ros2-description), [component notice](src/tpg/robot/assets/rby1/parts/cameras/zed_mini/LICENSE.zed-ros2-description). The mesh is used for robot geometry.
* **Carton candidate generation** — Jiayi Chen and collaborators, [Dexonomy](https://github.com/JYChen18/Dexonomy/tree/d561ff9df8545deef7a3f9e7cfb4045ef66f6913), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The candidate synthesis used upstream ContactQP with custom Wuji 1 alignment, local optimization and carton templates. The numerical candidates and fitted feedback actor are included for research. The upstream repository and dataset are not bundled.
* **Objects** — the cube and carton are plain box meshes generated for these examples. No retail textures, scanned object collections, third-party training archives or proprietary simulator binaries are distributed.

References identify the source projects. They do not imply endorsement.
