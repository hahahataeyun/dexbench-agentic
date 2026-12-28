# Reproduction scope

For the complete DB-R1, DB-R2 and DB-R3 simulator workflow, use the [Isaac guide](isaac.md).

The CPU examples exercise the original QP, policy inference, and robot dynamics with known object geometry and poses. No recorded joint trajectory drives the examples. The two table objects are procedural meshes with a single convex collision shape. The moving example prescribes the cube pose during the first five seconds, then releases it to physics.

## Reference checks

Use Python 3.11 on Linux x86-64, run `uv sync --frozen`, and leave TPG environment overrides unset. The reference environment used CPython 3.11.13, MuJoCo 3.11.0, DAQP 0.12.1 and OSQP 1.1.3. Run `uv run --frozen python -m pytest -q` to verify numerical input integrity, closed-loop outcomes and the stop path from an independent working directory. The source checkout supplies data files outside the Python package.

| Command after `uv run --frozen python` | Check |
|---|---|
| `examples/three_point.py obstacle` | Lowest mesh point at least 50 mm above the table at the end, zero robot-wall contact ticks |
| `examples/three_point.py obstacle --unaware` | Negative control. The physical walls remain present while the QP receives just the table |
| `examples/three_point.py moving` | Lift after tracking a translating and rotating cube |
| `examples/three_point.py obstacle --profile MENU` | Read-only profile ranking from the initial observation |
| `examples/three_point.py obstacle --profile AUTO` | Execute the highest ranked admissible profile |
| `examples/carton.py` | Raise the carton frame at least 50 mm, carry and lower successfully, open, then check XY error below 20 mm, bottom height within 5 mm of the table, upright orientation and no fingertip contacts |

A contact tick is a sampled simulation step containing any robot-wall contact. The minimum distance shown in the video is an approximate sample at 20 Hz. Simulated times exclude model decisions and initialization. Examples report a structured failure if motion stalls or grip is lost. The release check follows a 0.6 s opening and another 0.5 s at the open hand target.

## Known sensitivity

The reference runs use selected starts. Changing the carton yaw from 0.2 to 0 radians caused candidate 6 to stall at the standoff in the local build. IK alone cannot certify a path. Candidate 0 finished from the same zero-yaw start.

```bash
uv run --frozen python examples/carton.py --yaw 0 --candidate 6
uv run --frozen python examples/carton.py --yaw 0 --candidate 0
```

The solver uses DAQP with residual checks and OSQP fallback. The native BVH compiles with g++ on demand. Without a working compiler the box queries can fall back to the reference implementation. To request the reference path explicitly, run the following command. Small solver differences can change contact outcomes.

```bash
TPG_QP_BACKEND=legacy TPG_QP_SOLVER=osqp uv run --frozen python examples/three_point.py obstacle
```

These runs evaluate a controller on a table. They do not reproduce a complete DexBench score, RGB-D tracking errors, decision latency or physical robot operation. For the original benchmark, consult [RLWRLD/DexBench](https://github.com/RLWRLD/DexBench).
