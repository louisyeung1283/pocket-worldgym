# Dataset

The world model is trained on two datasets of 96x96 PushT frames with actions, agent positions and block poses.
All frames are rendered by gym-pusht itself, so they match what a policy sees in the environment.

| dataset | contents | episodes | transitions | frames | disk |
|---|---|---|---|---|---|
| `data/pusht_pert_v1` | demo replays with perturbations, scripted pushes | 1,702 | 251,855 | 253,557 | 7.02 GB |
| `data/pusht_pert_v2_policy` | noisy closed-loop VQ-BeT rollouts | 400 | 102,590 | 102,990 | 2.85 GB |

## v1: demos, perturbations and scripted pushes

**Initial states.** The `lerobot/pusht` demos (206 episodes, 25,650 frames) record agent position and actions but
not the block pose. For each demo the block pose (x, y, theta) is recovered from frame 0 by render-and-compare with
the gym-pusht renderer: a coarse search over 72 angles and a 3x3 position grid, then Nelder-Mead on image MSE. The
median fit PSNR is 37.9 dB. Replaying the demo actions from the fitted state reproduces every recorded agent
position, and the replayed coverage matches the dataset reward (`next.reward = coverage / 0.95`) with median
per-episode MAE 0.002. Five demos (3, 43, 78, 107, 149) diverge under open-loop replay, typically because the agent
overlaps the block at frame 0. They are kept, since they are still valid gym-pusht physics.

**Episodes.** Demo-based episodes start at the fitted state and run open loop. Actions are clipped to [0, 512].
Episodes never stop on success; the length is fixed per episode with a cap of 300 steps. Several sources append a
random-walk tail of 0-20 steps (std 20 px).

| source | recipe | episodes | transitions |
|---|---|---|---|
| `exact` | demo actions unchanged | 206 | 25,650 |
| `gauss` | demo actions + i.i.d. N(0, sigma^2) noise, one episode per sigma in {5, 10, 20, 40} px, + tail | 824 | 110,919 |
| `offset` | constant offsets on windows (about 2.5 per 100 steps, length 5-30, magnitude up to 60 px, random direction), + tail | 206 | 27,671 |
| `randseg` | 1-3 segments of 10-30 steps replaced by a fixed random point (p = 0.5) or a random walk (std 25), + tail | 206 | 27,693 |
| `scripted` | random reset seed, noisy scripted pusher, 150-300 steps | 260 | 59,922 |

The scripted pusher (`ScriptedPusher` in [`pwg/data/generate.py`](../pwg/data/generate.py)) moves to a point 90 px
behind the block's centre of gravity, relative to the direction to the goal, with a lateral offset of up to 30 px,
then pushes toward the goal. It replans every 5-15 steps, adds N(0, 8^2) noise to every action, and with p = 0.05
takes a uniformly random action. It rarely solves the task (median max coverage 0.43); its purpose is diverse starts,
wall contacts and block motion across the workspace.

Median max coverage per source: exact 0.89, gauss 0.89 / 0.81 / 0.52 / 0.36 (sigma 5 / 10 / 20 / 40), offset 0.44,
randseg 0.29, scripted 0.43. The demos end at about 0.9 coverage, so only 3.4% of exact replays exceed the 0.95
success threshold.

## v2: policy rollouts

v1 contains few states near the goal. v2 adds closed-loop rollouts of `lerobot/vqbet_pusht` from 400 random reset
seeds (disjoint from the v1 seeds and from the evaluation seeds):

| source | recipe | episodes |
|---|---|---|
| `policy_clean` | unmodified policy actions | 159 |
| `policy_gauss` | N(0, sigma^2) added to every action, one sigma per episode from {5, 10, 20} px | 181 |
| `policy_randseg` | 1-2 segments of 5-15 steps starting at t in [5, 150], replaced by a random point or a random walk (std 25) | 60 |

Actions are clipped to [0, 512] and episodes last up to 300 steps. When coverage first exceeds 0.95 the episode runs
10-20 more steps and then ends. During those steps the agent repeats its last action (p = 0.34), holds its current
position (p = 0.33), or keeps following the policy (p = 0.33). 46% of episodes reach success; 1.59% of frames have
coverage above 0.95, and 20.9% above 0.8.

## Schema

Both datasets share one layout. Rows are observations: episode `e` occupies rows `obs_from[e]` to
`obs_from[e] + length[e]` inclusive (`length + 1` rows). The last row is the state after the final action.

| file | contents |
|---|---|
| `frames.u8`, `frames.json` | raw uint8 memmap, shape `[N, 96, 96, 3]`, RGB, C order; row `i` is the observation before action `i` |
| `steps.npz` | `agent_pos` f32 `[N, 2]`, `block_pose` f32 `[N, 3]` (body origin x, y, unwrapped angle), `coverage` f32 `[N]`, `action` f32 `[N, 2]` (NaN on each episode's final row) |
| `episodes.npz` | `obs_from`, `length` (number of actions), `source` (int8 index into `source_names`), `demo_id` (-1 if none), `reset_seed` (-1 for demo starts), `sigma`, `params_json`; v1 adds `tail`, v2 adds `policy` and `success_step` (first row with coverage > 0.95, or -1) |
| `seeds.npy` | reset seeds used by the dataset |
| `splits.json` | `demo_ids`, `reset_seeds` and `episodes` for each split |

v1 also stores the pose-fit results (`demo_fit.npz`, `fit_report.json`) and run records (`gen_info.json`,
`check_report.json`, `config_used.yaml`, `montage.png`). World coordinates and the block pose convention are described
in [environment.md](environment.md).

## Loading

```python
from pwg.data.dataset import PushTPertDataset

ds = PushTPertDataset("data/pusht_pert_v1", split="train", n_context=4)
```

Each sample is one transition `(e, t)` and contains `context_frames` uint8 `[4, 3, 96, 96]` (frames t-3..t),
`context_actions` f32 `[4, 2]`, `context_agent_pos` f32 `[4, 2]`, `next_frame` uint8 `[3, 96, 96]`,
`next_agent_pos` f32 `[2]`, `pad_mask` bool `[4]`, `episode` and `t`. Context slots before the episode start repeat
frame 0. Their action is set by `action_pad`: `"hold"` (default) uses the agent position at frame 0, a PD target that
keeps the agent still; `"first"` uses the first action; `"zero"` uses (0, 0). The memmap is opened lazily, so the
dataset is safe to use with `DataLoader` workers.

## Splits and evaluation seeds

Splits are deterministic (seed 7): 10% test, 5% val, the rest train. Demo-based episodes are split by demo id, so
all perturbations of a demo land in the same split. Seeded episodes are split by reset seed.

| split | v1 demo ids | v1 reset seeds | v1 episodes | v1 transitions | v2 episodes | v2 transitions |
|---|---|---|---|---|---|---|
| train | 175 | 221 | 1,446 | 212,348 | 340 | 87,419 |
| val | 10 | 13 | 83 | 13,434 | 20 | 5,238 |
| test | 21 | 26 | 173 | 26,073 | 40 | 9,933 |

[`configs/eval_seeds.yaml`](../configs/eval_seeds.yaml) fixes the seed ranges. Policy evaluation uses seeds
100000-100499; all training data is drawn from [0, 99999]. Reader data uses [200000, 209999] and sanity checks use
[300000, 300999]. Since the initial state is a deterministic function of the reset seed, no evaluation start state
appears in training.

## Regenerating

Generation runs on CPU and needs the `lerobot/pusht` dataset (revision v3.0) in the local LeRobot cache. Output is a
pure function of the config: each episode depends only on the master seed and its index, so results do not depend
on the number of workers.

```bash
python scripts/gen_data.py --config configs/data_v1.yaml --stage all     # fit, gen, split
python scripts/check_data.py --n-verify 20
python scripts/gen_policy_data.py --config configs/data_v2_policy.yaml  # needs v1 seeds.npy
```

v2 output is deterministic for a fixed config, including `batch_size` and `torch_threads`; changing the batch size
can change policy numerics.

## Validation

- `scripts/check_data.py` re-simulates random episodes through the public gym API with
  `obs_type="pixels_agent_pos"`, checks that frames are byte-identical and coverage matches to 1e-5, checks seed
  disjointness, and writes per-source statistics to `check_report.json`.
- `tests/test_data.py` generates a small run with 1 and 2 workers and checks they are bit-identical, checks the layout,
  pixel equality, loader shapes and padding, split disjointness, and the v1/v2 seed sets.
- `tests/test_seeds.py` checks that the seed ranges are disjoint and that no generated `seeds.npy` contains an
  evaluation seed.
