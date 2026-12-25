# Rollout-free baselines

Two scores rank policies without environment rollouts and without the world model. Each scores a policy from its
sampled action chunks on held-out `lerobot/pusht` demonstrations. Code: [`pwg/eval/baselines.py`](../pwg/eval/baselines.py),
[`scripts/run_baselines.py`](../scripts/run_baselines.py). Settings: [`configs/baselines.yaml`](../configs/baselines.yaml).

```bash
python scripts/run_baselines.py --policy-config configs/policies/<policy>.yaml --device cuda \
    [--episodes N] [--pool-episodes N] [--stride S] [--samples M] [--feature policy|pixels] [--tag T]
```

Output: `results/baselines/<policy>[_<tag>].json` with the summary, per-episode records and the config.

## Held-out demos

The reference set is the 31 demos listed in `configs/baselines.yaml` (the validation and test episodes of the
data split), which the evaluated policies were not trained on. The public `lerobot/diffusion_pusht` and
`lerobot/vqbet_pusht` checkpoints were trained on all 206 demos, so their scores on this set are training-set
scores. `lerobot/pusht` has no reliable success flag, so all held-out demos are treated as successful.

## Shared sampling

Both scores use the same samples.

- **Query timesteps.** Every `stride`-th timestep $t$ with a full demo chunk available.
- **Observations.** The demo's own frames $t - n_\text{obs} + 1, \dots, t$ (teacher forcing); the first frame is
  repeated at the start of an episode.
- **Sampler.** Chunks are drawn through the same preprocessor, action generator and postprocessor as in closed-loop
  rollouts, with the policy's own sampler and internal sampling noise (excluding downstream execution noise
  `action_noise_sigma`, which is applied at actuation time in `PolicyWrapper.act`). Each (episode, $t$, sample) row
  has its own noise seed. A test checks that for zero execution noise the teacher-forced chunk equals the actions
  the rollout wrapper returns for the same observation and seed.
- **Chunk.** The executed chunk ($H = 8$ for diffusion, $H = 5$ for VQ-BeT) is compared with demo actions
  $a_t, \dots, a_{t+H-1}$. Because $H$ differs across policies, every score is also reported at a common horizon
  of $\min(5, H)$ steps (`H_common`); the `_common_h` values are used for cross-policy comparison. Note that when
  a policy's executed chunk is shorter than 5 (e.g. `knob_chunk01`, `knob_chunk04`), `H_common` is capped at $H$,
  and query timesteps run up to $T - H$.

Defaults: $M = 4$ samples per timestep, stride 1.

## Action MSE

Squared error between sampled and demo actions, averaged over chunk steps, x/y coordinates and all
(timestep, sample) rows. Reported in env pixels (`action_mse_px`, `action_mse_px_common_h`), in the policy's
normalized action space (`action_mse_norm`), and for the first action only (`action_mse_first_px`). Lower is
better; the analysis uses the negated common-horizon pixel MSE.

## Cumulative deviation score (RACE-inspired)

This score is a labelled simplification of RACE ([arXiv 2611.05838](https://arxiv.org/abs/2611.05838)), not a
reproduction.

- **Deviation.** $\delta_t = D(\hat a_t, a_t)$, where $D$ is the mean of the largest 50% of per-step Euclidean
  distances (pixels) within the chunk.
- **Calibration.** $\eta(o_t)$ is the $q$-quantile of $D$ over all pairs of demo chunks at the $k$ nearest
  reference observations under a feature map $\psi$, floored at 1 px. Neighbours from the query's own episode are
  excluded.
- **Step score.** $p_t = \exp(-[\delta_t/\eta_t - 1]_+)$, averaged over the $M$ samples (one action group).
- **Episode score.** $C_t = \prod_{u \le t} p_u$, $S_j = \frac{1}{T}\sum_t C_t$, and $S(\pi)$ is the mean of $S_j$
  over episodes. Higher is better.
- **Feature $\psi$.** `policy`: the policy's frozen RGB encoder on the current frame plus normalized state, each
  dimension z-scored, image and state blocks weighted equally. `pixels`: a 24x24 grayscale image plus state,
  independent of the policy. Default `policy`.

Settings: $k = 8$, $q = 0.9$, $M = 4$, top fraction 0.5.

### Differences from RACE

| | This implementation |
|---|---|
| Hyperparameters $k$, $q$, $M$, $H$ | Not specified in the paper; chosen here |
| Reference set | All held-out demos, assumed successful (the paper uses successful trajectories) |
| Same-episode exclusion, $\eta$ floor | Added here |
| Feature $\psi$ | Policy encoder or downsampled pixels |
| Action groups | One group (2-D xy target), so the group aggregation reduces to $p_t = w_t$ |
| Stride | With stride > 1 the product runs over strided timesteps, so scores are not comparable across strides |

## Results

Spearman correlation with real max coverage at $H = 300$ (12 policies, 95% seed-cluster bootstrap intervals), from
[`results/summary/ranking_results.csv`](../results/summary/ranking_results.csv):

| Score | Spearman | Pairwise accuracy (54 sig. pairs) |
|---|---|---|
| Action MSE | 0.825 [0.818, 0.902] | 0.926 |
| Cumulative deviation | 0.888 [0.874, 0.951] | 0.963 |
| World model only | 0.937 [0.902, 0.986] | 1.000 |
