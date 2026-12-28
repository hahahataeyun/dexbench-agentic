# DexBench Agentic

**Choose a grasp, reach around obstacles, and transfer control between a learned hand policy and a velocity QP.** Run the robot locally with the supplied weights. The CPU examples use MuJoCo, RB-Y1M's right arm and torso, and a right Wuji Hand 1.

**[Run the full Isaac DexBench retail experiments →](docs/isaac.md)** Download the pinned benchmark separately, build the dual Wuji 1 robot, then replay recorded decisions or run the live agent. The [study manifest](isaac/study.json) covers 162 original trials across DB-R1, DB-R2 and DB-R3, including failures.

![RB-Y1M reaching over two walls to grasp and lift a cube in MuJoCo](docs/obstacle.gif)

The animation shows the default obstacle run. The controller receives both wall boxes. Try the same scene with `--unaware` to see what happens when those constraints are missing.

## Run the CPU examples from a clean checkout

Tested on Linux x86-64 with Python 3.11, [uv](https://docs.astral.sh/uv/), and g++ with C++17 support. The geometry backend compiles a shared library on first use in each process. The headless examples require no display, GPU, Isaac installation or model account.

```bash
git clone https://github.com/hahahataeyun/dexbench-agentic.git
cd dexbench-agentic
uv sync --frozen
sha256sum -c weights/SHA256SUMS
uv run --frozen python examples/three_point.py obstacle
uv run --frozen python examples/three_point.py moving
uv run --frozen python examples/carton.py
```

Each command prints a JSON result. Check `success` for the physical outcome. A completed controller phase can still end with an empty hand. Add `--json outputs/result.json` to save a run.

| Run | Controller | Local reference run |
|---|---|---|
| [Obstacle](docs/runs/obstacle.json) | Three-point V2 with both walls in the QP | 208.8 mm lift, 0 wall contact ticks |
| [Obstacle without wall constraints](docs/runs/unaware.json) | Same physics and start, `--unaware` | Lifted, 751 wall contact ticks, failed |
| [Moving target](docs/runs/moving.json) | V2 with pose updates during approach | 138.9 mm lift |
| [Automatic posture](docs/runs/auto.json) | QP preview chose LEVEL | 220.0 mm lift, 0 wall contact ticks |
| [Carton](docs/runs/carton.json) | Carton actor, carry QP and release | 91.6 mm lift, 100 mm requested transfer, 6.4 mm final XY error |

These are single, selected runs with simple objects and known poses. The physical step is 10 ms and the default QP period is 20 ms. Results can change across platforms. The cube metric is the rise of the lowest mesh point. The carton metric uses its bottom-centre frame. [Reproduction notes and failure cases](docs/reproduction.md) explain the checks.

## Let an agent decide

For a three-point approach, request the feasible profiles and predicted movements, then select a profile or use the local ranking.

```bash
uv run --frozen python examples/three_point.py obstacle --profile MENU
uv run --frozen python examples/three_point.py obstacle --profile LEVEL --grip 0.7
uv run --frozen python examples/three_point.py obstacle --profile AUTO
```

The carton example accepts an action at each of three gates. It prints one JSON observation per decision. A human or a process can reply on stdin. Try the following sequence on the default pose.

```bash
printf '6\nCLOSE\nOPEN\n' | uv run --frozen python examples/carton.py --interactive
```

Use `STOP` to end an episode. The example pauses simulation while waiting. [Agent and controller interfaces](docs/interfaces.md) cover frames, entry points, the action protocol and how to adapt the examples.

## What is included

| Module | Purpose |
|---|---|
| [Weights and model notes](weights/README.md) | NumPy V2 actor and normalizer, carton actor and 20 pre-grasp candidates |
| [Heatmaps](src/tpg/heatmap) and [contact selection](src/tpg/select) | Turn mesh geometry and an optional anchor into contact targets |
| [Reach](src/tpg/reach/controller.py) and [preview](src/tpg/reach/preview.py) | Solve constrained joint velocities and compare candidate postures |
| [V2 controller](src/tpg/deploy/grasp_core_v2.py) and [carton controller](src/tpg/deploy/dex_carton_policy.py) | Close the hand and maintain a grip |
| [Carry](src/tpg/reach/carry.py) and [Mover](src/tpg/deploy/move.py) | Control the object frame, monitor drift, move to a goal and release |
| [Isaac retail pipeline](dexbench) | Stereo sensing, agent menus, view preferences, control and task checks |
| [Study runner](scripts/isaac_study.py) | Restore batch-specific settings and run recorded or live decisions |
| [Tests](tests) | QP checks, model integrity, physical rollouts and stop handling |

The original R1/R2 retail trials used the V2 policy. R3 used a separate Dexonomy-based candidate library and carton controller. The CPU demos park the left arm and head. The [Isaac setup](docs/isaac.md) uses moving head stereo, a parked left arm and task-specific placement checks. The repository contains simulation code and controller inputs. Download the upstream assets and evaluation files separately. Our modified robot and reset suite have no official leaderboard score.

## Verify and render

```bash
uv run --frozen python -m pytest -q
MUJOCO_GL=egl uv run --frozen python examples/three_point.py obstacle --video outputs/obstacle.mp4
```

Rendering requires an EGL implementation. The tests run headless and include physics rollouts. Run the examples from the checkout using the editable environment created by uv. Robot models, object files and weights are versioned with the code.

## Credits

The three-point implementation builds on [Steerable and Reactive Grasping Through Modular Design with a Three-Point Interface](https://arxiv.org/abs/2609.24896) and the [reaching controller](https://arxiv.org/abs/2509.01044). Carton candidate synthesis used [Dexonomy](https://github.com/JYChen18/Dexonomy). The robot assembly comes from [DexBench](https://github.com/RLWRLD/DexBench) with modifications for Wuji 1. This is an independent research implementation. See [component credits and terms](NOTICE.md), including the Dexonomy non-commercial terms.
