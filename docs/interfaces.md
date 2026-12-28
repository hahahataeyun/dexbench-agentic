# Control interfaces

## Coordinates and timing

The controller works in the fixed RB base frame. Transforms are 4 × 4 homogeneous matrices. Positions are metres, angles radians and time seconds unless a suffix specifies otherwise. The active joint order is right_arm_0 through right_arm_6 followed by torso_0 through torso_5. The hand is thumb to little finger with four joints per finger. The simulation uses a 10 ms step. QP solutions are held over two ticks by default.

The cube example uses local table offsets for `--x` and `--y`, with the RB base position equal to `(x + 0.05, y - 0.30)`. The carton example takes base-frame XY directly. Both tables have a top at 0.80 m. The two mesh origins are at the centre of the bottom face.

## Three-point control

[three_point.py](../examples/three_point.py) builds the robot and scene, initializes a [Pipeline](../src/tpg/deploy/pipeline.py), and passes live poses to the reach controller. The default target is a 58 mm cube. To try an object-frame anchor, add `--anchor 0 0 .029`. The three contacts are selected locally. The example uses thumb, index and middle. The V2 actor also supports thumb plus two other ordered fingers if the caller supplies compatible targets. The grip command accepts 0.15 through 1.0.

| Profile | Request |
|---|---|
| BASE | Retain the baseline reach objective |
| LEVEL | Prefer quiet torso motion, 10° side lean and a 6 cm sightline gap |
| SOFT | Reduce the torso penalty while retaining lean and sightline preferences |
| MENU | Simulate the profiles from the initial observed state and return their ranking |
| AUTO | Execute the top ranked feasible preview, or return `no_feasible_reach` |

[Preview output](runs/menu.json) shows the predicted arm and torso travel, minimum sampled gap and reach status. Only `offered` profiles passed the rollout filters. A direct profile request bypasses preview. The preview assumes ideal tracking and a static scene. It does not simulate grasp stability. Its sightline estimate considers fixture boxes and can miss occlusion by the robot.

At a lower level, use `Pipeline.from_mesh` with a triangle mesh and backend, or instantiate `ReachController` with an object asset and its heatmap. `ReachController.step(q, T_object)` returns velocities and reach status. For the default hand, the QP state concatenates the 13 active arm/torso angles with 12 grasp-finger angles. After handoff, `GraspCoreV2.reset` receives the three point targets, normals, finger IDs and grip. Its 100 Hz step takes measured angles, five contact flags and twenty effort fractions.

## Carton decisions

[carton.py](../examples/carton.py) ranks pre-grasps by IK and joint margin, uses a QP for both standoff and final approach, and evaluates the feedback actor on the latest object pose. After lift, `Mover.hold` keeps the final hand targets. `Mover.mark_grip` establishes a reference for slip checks. Each `Mover.move` takes a goal for the held object's frame. The same API controls the palm when empty.

In `--interactive` mode read one JSON line from stdout, select an entry from `actions` and write its exact text followed by a newline. Diagnostics go to stderr. Do not send arbitrary commands. The last line reports the result and has no action list.

| Observation | Available action | Information |
|---|---|---|
| choose | Candidate index as plain text, or STOP | IK-feasible IDs, ranking costs, joint travel and joint-limit room |
| confirm | CLOSE or STOP | Candidate, actual position and rotation error, contact counts |
| place | OPEN or STOP | Object error, height above table, fingertip contact flags |

A missing, invalid or STOP response ends the simulation without executing that request. A failed approach can end the episode before the next question. The CPU protocol pauses physics for input. The original live system overlapped observations and decisions with motion and checked conditions again at actuation. This CLI only reproduces the order of decisions.

```bash
uv run --frozen python examples/carton.py --candidate 6 --dx 0 --dy .10 --speed .13
printf '6\nSTOP\n' | uv run --frozen python examples/carton.py --interactive
```

The [retail helpers](../dexbench) retain experimental ranking, stability and contact logic for integration. Functions that consume a native sensor backend or fixture files require those inputs from the caller. The two portable examples use the MuJoCo backend.
