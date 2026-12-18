# PushT environment

The project uses `gym_pusht/PushT-v0` from gym-pusht 0.1.8 (gymnasium 1.4.0, pymunk 6.11.1). Line references below
are to `gym_pusht/envs/pusht.py` in that version. The helpers in
[`pwg/data/env_utils.py`](../pwg/data/env_utils.py) and [`pwg/reader/coverage.py`](../pwg/reader/coverage.py) mirror
the facts listed here.

## Coordinates and geometry

- World coordinates are pixels of a 512x512 canvas: origin at the top left, x right, y down. Positive angles rotate
  clockwise on screen.
- Static walls sit at x = 5, x = 506, y = 5 and y = 506. There is no gravity, and space damping is 0, so the block
  stops as soon as contact ends.
- The block is a T made of two rectangles in body-local coordinates: a bar `[-60, 60] x [0, 30]` and a stem
  `[-15, 15] x [30, 120]`, total area 6300. The body origin is the top centre of the bar.
- The block's centre of gravity is at local (0, 45). `block.position` is the body origin, not the centre of gravity.
- The goal pose is (256, 256, pi/4): the same T with its origin at (256, 256), rotated by 45 degrees.
- The agent is a kinematic disc of radius 15.

## Actions

An action is the absolute target position of the agent, `Box(0, 512, shape=(2,))`, in world coordinates. The env does
not clip it. Each env step runs 10 physics substeps of 0.01 s (control at 10 Hz). In every substep a PD controller
sets the agent's velocity:

```
acc = 100 * (target - pos) + 20 * (0 - vel)
vel += acc * dt
```

A target equal to the current position therefore holds the agent still. This is the convention the dataset loader
uses to pad actions before the start of an episode.

## Coverage, success and episode length

| quantity | definition |
|---|---|
| coverage | `area(goal_T ∩ block_T) / area(goal_T)` |
| success | `coverage > 0.95`, strict (pusht.py:258) |
| reward | `clip(coverage / 0.95, 0, 1)` (pusht.py:257); saturates at coverage 0.95 |
| `terminated` | equal to success |
| episode length | 300 steps (30 s), from the `TimeLimit` wrapper set at registration |

`info["coverage"]` and `info["is_success"]` are set by `step`. The info returned by `reset` has no coverage key.
`pwg.reader.coverage.coverage_from_pose` computes coverage analytically from a block pose and matches the env to
within 1e-6 (`tests/test_coverage.py`).

## Seeding and initial state

`reset(seed=s)` reseeds the env's numpy generator and rebuilds the physics space. It then samples the agent position
from `integers(50, 450)`, the block position from `integers(100, 400)` and the block angle from `uniform(-pi, pi)`.
The initial state is therefore a deterministic function of the seed, and repeated runs with the same seed and
actions are bit-identical. Evaluation seeds are fixed in [`configs/eval_seeds.yaml`](../configs/eval_seeds.yaml).

`reset(options={"reset_to_state": [ax, ay, bx, by, theta]})` sets an explicit state, but the block origin only ends up
at `(bx, by)` when `theta == 0`. The env sets the position before the angle, and pymunk rotates about the centre of
gravity, so the origin moves to `(bx, by) + c - R(theta) c` with `c = (0, 45)`. Use the compensated helper instead:

```python
from pwg.data.env_utils import make_env, get_state, set_state

env = make_env("pixels_agent_pos")
obs, info = set_state(env, {"agent_xy": (100, 100), "block_xy": (256, 256), "block_theta": 0.785})
```

After setting the state the env runs one 0.01 s substep. If the agent overlaps the block, the block can move.

## Reading the state

- Agent: `env.unwrapped.agent.position` and `.velocity`.
- Block: `env.unwrapped.block.position` (origin) and `env.unwrapped.block.angle` (radians, not wrapped).
- Every step's info also contains `pos_agent`, `vel_agent`, `block_pose = [x, y, angle]` and `goal_pose`.
- The `state` observation is `[agent_x, agent_y, block_x, block_y, angle mod 2*pi]`. Only this observation wraps the
  angle.
- `get_state(env)` returns `agent_xy`, `block_xy`, `block_theta` and `coverage` in one call.

Do not pass `info["block_pose"]` directly to `reset_to_state`; the result is shifted unless the angle is 0.

## Rendering

Observations are drawn on a 512x512 pygame surface (white background, goal T in light green, then walls, agent and
block) and resized to 96x96 with `cv2.resize` (bilinear). The goal T is part of every observation; the action marker
is drawn only by `render()`, never in observations. The `pixels_agent_pos` observation is a 96x96x3 uint8 image plus
the agent position.

A world point (x, y) maps to continuous pixel coordinates in the 96x96 frame as

```
col = x * 96 / 512 - 0.5
row = y * 96 / 512 - 0.5
```

where integer coordinates are pixel centres (`pose_to_pixels` in `pwg/reader/coverage.py`). The naive `x * 96 / 512`
is off by half a pixel.
