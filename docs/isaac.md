# Reproduce the Isaac retail experiments

This is the full simulator path for **our three retail experiments**. It loads the official DexBench retail scene in Isaac Lab Arena and runs camera perception, hand control, arm planning, physics and task checks. Each trial transfers one target. We use a modified robot and resets. These results cover DB-R1, DB-R2 and DB-R3 only and are independent of the official leaderboard.

| Mode | How decisions are supplied | What runs again |
|---|---|---|
| [Smoke test](#4-check-the-installation) | No model | R1/R2 stereo capture or one local R3 controller trial |
| [Replay](#5-replay-the-recorded-decisions) | Published discrete actions and measured response delays | Fresh sensing, control, Newton physics and scoring |
| [Live](#6-run-the-live-model) | Two persistent Codex sessions | The same experiment with new model judgments and real network delays |

**Start with `replay r3_guarded --first`.** No model credentials are needed. Replay is a controller regression test. Action IDs come from the old trial and can refer to a different physical candidate if detection changes. Live mode tests the decision agent. Neither mode guarantees identical contact dynamics, choices or timings.

## 1. Prepare a Linux host

The reference host used an RTX 3090 (24 GB), driver 595.112.07, Python 3.11.13, uv 0.8.24 and Docker. Use Linux x86-64, an RTX-capable NVIDIA GPU, NVIDIA Container Toolkit, Docker, Git, Bash, `flock`, g++ with C++17 support, Python 3 and [uv](https://docs.astral.sh/uv/). See the [upstream GPU requirements](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docs/Getting_Started.md#1-install). The launchers select GPU 0. Use a regular user with Docker access. Allow disk space for the Isaac image, its build cache, downloaded data, generated robot and output traces.

All commands below run **on the host in one Bash session**. Keep the two repositories separate. Update the paths if needed. A fresh clone avoids mixing releases.

```bash
mkdir -p "$HOME/robot-repro"
cd "$HOME/robot-repro"
git clone https://github.com/hahahataeyun/dexbench-agentic.git
export AGENTIC_ROOT="$PWD/dexbench-agentic"
export DEXBENCH_ROOT="$PWD/DexBench"
git -C "$AGENTIC_ROOT" rev-parse HEAD
nvidia-smi
docker info >/dev/null
```

For comparisons across machines, record the agentic commit printed above and check out that same commit on every machine. In a new shell, restore the two absolute paths and the license setting in step 3.

## 2. Download DexBench separately and build its image

Review the terms and get access to [RLWRLD/DexBench-assets](https://huggingface.co/datasets/RLWRLD/DexBench-assets) and [RLWRLD/DexBench-eval](https://huggingface.co/datasets/RLWRLD/DexBench-eval). Log in with a Hugging Face account that can read both. Only assets and evaluation conditions are needed. The upstream evaluation download includes R3 reset rows under `db_r3_train` and some additional evaluation inputs. Training demonstration archives are unnecessary.

```bash
uv tool install huggingface_hub
export PATH="$(uv tool dir --bin):$PATH"
hf auth login
git clone https://github.com/RLWRLD/DexBench.git "$DEXBENCH_ROOT"
cd "$DEXBENCH_ROOT"
git checkout --detach dd7630f87bf8ab34a16ee1ab12bf738836060ff8
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init submodule/isaaclab_arena
GIT_LFS_SKIP_SMUDGE=1 git -C submodule/isaaclab_arena submodule update --init submodules/IsaacLab
unset DEXBENCH_DATA_REVISION
./scripts/download_assets.sh
./scripts/download_datasets.sh --eval-conditions
python3 docker/build.py
python3 scripts/verify_reproducibility.py --check image --image dexbench_arena:external
```

If `hf` is already installed, skip `uv tool install`. Use a clean DexBench checkout and its builder. The builder records the upstream revisions in the image. You need access to the pinned NVIDIA base image. See the [upstream download guide](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docs/Getting_Started.md) and [Docker instructions](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docker/README.md).

| Input | Revision selected by this checkout |
|---|---|
| IsaacLab-Arena | `59d95cc9b9adbd8560661c1fd3e0487aac4273af` |
| Isaac Lab | `2d3ae03ede6be38d71af5698509fe8116b6b7216` |
| HF assets | `4302f7312b1338f875c656eba583fafd19dbc495` |
| HF evaluation conditions | `efc9aa12b849bd320a55b56a439930452588150c` |

## 3. Build our robot and planner inputs

Read the [NVIDIA Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/common/license-faq.html) and the license information in the [DexBench Docker guide](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docker/README.md#licenses). Set `ACCEPT_EULA=Y` only if you accept the applicable terms. The launchers do not set this for you.

```bash
cd "$AGENTIC_ROOT"
uv python install 3.11.13
uv sync --frozen --extra isaac --python 3.11.13
scripts/prepare_isaac.sh
export ACCEPT_EULA=Y
TPG_DOCKER_GPUS=device=0 dexbench/rby1_convert.sh --dual
test -s assets/robot_urdf/usd/rby1m_dual_wuji1.usd/rby1m_dual_wuji1/rby1m_dual_wuji1.usda
.venv/bin/python scripts/isaac_study.py list
```

- The [preparation script](../scripts/prepare_isaac.py) verifies the pinned checkout, reset files, meshes, maps and weights against [reference hashes](../isaac/reference.json). It rebuilds the dual Wuji 1 URDF from the external RB-Y1M source. Expect 84 links, 55 movable joints and five verified object meshes.
- Object surfaces for the apples and carton come from the downloaded USDs. The can uses the original 33 mm radius, 124.2 mm high proxy. The carton convex hull and grasp heatmap are generated locally. The collision boxes in this repository are controller inputs tied to the FC layout. Isaac still loads the real scene from the external assets.
- The host environment uses Python 3.11. The build also compiles the BVH library and installs separate Python 3.12 wheels for DAQP 0.12.0 and Embreex 4.4.0.post1 into `outputs/dexbench` for the simulator. Host DAQP 0.12.1 stays in the host venv. Keep the `isaac` extra installed when switching between guides.
- The converter uses Isaac Lab inside the image. All generated robot files go under `assets/robot_urdf/`. Other generated inputs and logs live in `outputs/`. Docker mounts external assets and evaluation conditions read-only. No external benchmark data belongs in a commit.

## 4. Check the installation

Run from `$AGENTIC_ROOT`. Each invocation requires a fresh tag. First launch can spend several minutes compiling shaders and physics kernels. The GPU jobs run one at a time.

```bash
dexbench/smoke_isaac.sh r2 camera_can
dexbench/smoke_isaac.sh r1 camera_apple
dexbench/smoke_isaac.sh r3 local_carton
```

For R1/R2, inspect `outputs/dexbench/camera_{apple,can}/scan00/` for `left.png`, `right.png` and `calib.npz`. The R3 test runs the local planner without agent approval gates. Check `outputs/dexbench/ego/local_carton/trial00/result.json` for `slot_success`. Finishing a script only confirms that it produced its outputs.

## 5. Replay the recorded decisions

These examples run one trial apiece. The tag is a **prefix**. The runner appends the batch name. Use a new prefix for repeats. Remove `--first` to run all trials in the given batch and preserve their original reset order.

```bash
.venv/bin/python scripts/isaac_study.py replay r3_guarded --first --tag demo
.venv/bin/python scripts/isaac_study.py replay ab3 --first --tag demo
.venv/bin/python scripts/isaac_study.py replay r1_60017 --first --tag demo
cat outputs/dexbench/ego/demo_r3_guarded/comparison.json
cat outputs/dexbench/demo_ab3/comparison.json
cat outputs/dexbench/demo_r1_60017/comparison.json
```

These are the expected outcomes of the three commands above. The local verification used the existing pinned Docker image and external downloads. We reran one recorded trial per task, checked all historical records offline and did not rerun the full live matrix.

| First trial | Recorded actions | Original and replay outcome |
|---|---|---|
| `r3_guarded` | `G11_0` → `CLOSE` → `OPEN` | Carton placed in the slot |
| `ab3` | `P6` → `CLOSE` → `OPEN` | Can placed in the basket |
| `r1_60017` | `P0` → `CLOSE` | Stopped after lift with `control.exit = no_opposition` |

Look for `decisions_match: true` and compare `success` with `reference_success`. R1 illustrates why a matching replay can still be an unsuccessful manipulation.

The [study manifest](../isaac/study.json) records 25 batches, 162 trials and 451 consumed replies. It includes failures. [The replay worker](../scripts/recorded_decisions.py) waits for fresh requests, checks the sequence, phase, frame name and available action, then waits the recorded response delay. Forecast and selection can overlap. A mismatch returns `STOP`. Replies carry the current request nonce. Measured delays can be slightly longer due to polling and scheduling. Unconsumed requests at episode termination are outside the recorded action stream. The worker supplies no object poses or stored trajectories.

Run the complete recorded study with one command. Budget several hours on a single GPU. To resume after an interruption, use `list` and run remaining batches individually with new tags.

```bash
.venv/bin/python scripts/isaac_study.py replay all --tag repeat
```

## 6. Run the live model

Use this mode only when you intend to send simulated camera images and task observations to the model provider and consume account quota. The reference used Codex CLI 0.180.0 on the host, `gpt-6.3-astra`, medium reasoning, priority service and two persistent sessions. This requires access to that model, tier and CLI protocol. Install the reference CLI using npm if available for your environment, then authenticate on the host.

```bash
npm install -g @openai/codex@0.180.0
codex --version
codex login
.venv/bin/python scripts/isaac_study.py live r3_guarded --first --tag fresh
.venv/bin/python scripts/isaac_study.py live r2_3 --first --tag fresh
.venv/bin/python scripts/isaac_study.py live r1_60017 --first --tag fresh
```

Use `live all --tag fresh_full` for the full matrix. A full live run can issue hundreds of requests. The host starts `codex app-server --stdio` in temporary directories. Login files are kept outside the simulator mounts. If your account lacks the requested configuration, use replay. Changing the model, reasoning or service tier produces a different experiment.

The [R1/R2 supervisor](../scripts/retail_astra_live.py) and [R3 supervisor](../scripts/r3_astra_live.py) send a 480 × 270 left-camera JPEG and structured options. R3 adds visual proximity cues. Local stereo processing uses both images. The agent selects a candidate and grants conditional close and release permissions. The local controller checks the current state before acting. The R2 agent-choice arm also offers motion profiles. R2 and R3 allow a predicted close request in parallel with selection. R1 keeps selection and close sequential. The robot continues stepping while waiting.

## 7. Match a batch to the original study

| Batch names | Reference configuration | Original successes / trials |
|---|---|---:|
| `r1_60017` through `r1_60020` | Four apple piles, baseline and adaptive reach | 0 / 16 |
| `lift_60017` | R1 lift QP ablation | 0 / 4 |
| `pilot1`, `pilot6` | R2 exploratory reach profiles | 7 / 8 |
| `ab1` through `ab6` | R2 baseline and fixed level-view posture | 33 / 36 |
| `r2_1` through `r2_6` | R2 adaptive, agent, approach, carry and baseline | 53 / 54 |
| `edge1`, `rail1` | Lane 1 wrap depths, then rail correction | 6 / 6 and 0 / 6 |
| `prune1`, `prune3` | R2 full and winner-only preview | 8 / 8 |
| `r3_baseline`, `r3_guarded` | Same 12 randomized slot resets in each arm | 12 / 12 and 12 / 12 |

The table reports **historical live runs**. Different batches test different interventions. The R2 placement metric permits contact with neighbouring cans. In the main R2 comparison, physical contact was recorded before closing in all 54 trials. The R1 failures are expected reference outcomes. Successful R3 trials move a single carton into an empty slot. This setup does not measure five-carton pile clearance.

- All tasks use `fc_260821`, a fixed RB-Y1M base, a parked left arm, two Wuji 1 hands, a 7-axis right arm plus 6 torso joints in the QP, and separate neck control. The control period is 10 ms, QP rate 50 Hz, with BVH collision queries and DAQP. Two 5 ms physics intervals per tick each use six substeps. Isaac Lab Arena runs the Newton backend with the native stepping adapter.
- DB-R1 uses `pick_fruit_from_display`, apple pile evaluation seeds 60017–60020. DB-R2 uses `retrieve_beverage_from_clutter`, lanes 1–6, unique target, TC2/TC1 fillers, shelf 3 raised 65 mm and strict scoring. Both use [three-point V2](../weights/v2ED_s2_1499.npz).
- DB-R3 uses `place_box_in_slot`, the [carton actor](../weights/carton_actor.npz) and [Dexonomy-based candidates](../weights/dex_carton.npz). Seed 20261230 selects four T2 training offsets and produces four wider translations plus four matched translations with yaw. The [reset generator](../dexbench/ego_sim.py) shuffles the twelve cases. `--first` runs shuffled index 0. See `resets.json` for actual offsets.
- Development continued across batches. The study runner copies the public sources into a temporary directory, applies the [batch-specific differences](../isaac/history) and validates [module hashes](../isaac/versions.json). This restores the recorded versions of changed controller modules and prompts without editing the checkout. The public launchers, paths, asset preparation and packaging differ from the development tree. The original handoff constants now live in `tpg.reach.standoff`. The V2 weight export omits local checkpoint metadata.

## 8. Read the results

Use `outputs/dexbench/<tag>_<batch>/` for R1/R2 and `outputs/dexbench/ego/<tag>_<batch>/` for R3.

| File | What to check |
|---|---|
| `comparison.json` | Mode, reference and current success, whether consumed decisions match, and observed versus recorded delays |
| `trial00/result.json` | `success` for R1/R2 or `slot_success` for R3, first terminal ticks and controller exit |
| `trial00/timeline.json` | Stage changes, requests and response times at 100 Hz |
| `trial00/request_*.json`, `decision_*.json` | Options, phase, chosen action and provenance |
| `agent_session.json` | `recorded` for replay, or the actual model configuration for live runs |
| `audit_sprint.json` | Live-only validation of settings, response order, timing, and first terminal outcome |
| `env.txt`, `start.sha256`, `end.sha256` | Runtime configuration and source stability |
| `run.log`, `agent.log` | Simulator and supervisor diagnostics. The launcher moves the agent log into the output folder on exit |

A success requires the benchmark success term to win the first terminal event. A completed grasp or a successful process exit is insufficient. `sim_s` counts servo ticks. `scan_to_verdict_s` is wall time from the scan to the first verdict and can be absent when the controller exits early. Calls overlap each other and motion, so summing model response times overstates the blocking delay. Keep initialization, cold shader compilation and model setup separate from task timing.

### Troubleshooting

- **Download or hash error** — confirm the exact external checkout, submodules, HF permissions and lock files. Re-run the pinned download scripts. Re-run preparation using the frozen extra. Avoid substituting the CPU demo objects.
- **Missing robot, DAQP or stereo imports** — run step 3 again and check `DEXBENCH_ROOT`. Use `.venv/bin/python` after syncing the Isaac extra. A plain CPU-only sync can remove optional dependencies.
- **Slow startup** — follow the correct `run.log` with `tail -f`. First-launch shader compilation and graph capture can be slow. The launchers reuse local caches. Inspect the last traceback if the process exits.
- **Different result** — compare the two source lists, `env.txt`, `resets.json` for R3, the first stereo pair and the earliest differing request. Replay never substitutes a different candidate if the recorded action is unavailable.
- **Agent stalls** — check the host CLI version, authentication and model access. Inspect `agent.log` after shutdown. For an offline check, run the same batch in replay mode under a new prefix.

See [component credits and terms](../NOTICE.md) before redistributing any output. The repository contains the experiment integration, controller inputs and recorded decisions. Obtain DexBench, its source assets, evaluation files and the Isaac runtime from their publishers.
