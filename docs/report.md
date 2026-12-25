# Report: ranking robot policies with a small world model

## Question

Given a set of robot policies and a limited budget of real rollouts, can a small learned world model

1. rank the policies on its own, and
2. reduce the number of real rollouts needed for a given ranking accuracy?

PushT is used as a testbed because its simulator gives exact ground truth cheaply.

## Setup

**World model.** A 4.6M-parameter U-Net adapted from DIAMOND, trained with flow matching to sample the next
96×96 frame from the previous four frames and actions (Euler sampler, 2 steps per frame). A small head also
predicts the agent position. Actions enter in two ways: as a global embedding and as a heatmap channel at the
target pixel. The heatmap was the decisive change. Without it the model largely ignored where the pusher was told
to go (push-direction cosine with the simulator 0.67; with it, 0.997).

**Data.** 2,102 simulated episodes: demonstration replays with action perturbations, scripted pushes, and noisy
rollouts of a pretrained VQ-BeT policy that is not among the ranked policies. Evaluation seeds are disjoint from
all training data. See [data.md](data.md).

**Reading outcomes.** A small CNN reads block pose and agent position from a frame; coverage and success are then
computed analytically with the environment's own geometry. It misjudges success on 0.47% of real frames and
0.57% of generated ones.

**Policies.** Twelve checkpoints from three LeRobot training runs (two Diffusion Policy, one VQ-BeT), all trained
on the training split only. Real success rates range from 0.2% to 58%. With 500 real episodes each, 54 of the 66
policy pairs differ significantly.

**Pairing.** For each seed, the real and imagined episodes start from the same frame and use the same policy
sampling noise; the world model's own noise is shared across policies. This pairing is what makes per-seed
prediction possible. For a diffusion policy, two real runs with different noise correlate at only 0.27, while the
world model given the same noise predicts the real run at 0.55.

**Estimators.** Real-only means, world-model-only means, prediction-powered inference (PPI), and a control
variate with one weight shared across policies and fitted on held-out halves of the seeds. For ranking, the
savings are governed by $\rho_\Delta$, the correlation between imagined and real per-seed *differences* between
policies: $1/(1-\rho_\Delta^2)$ fewer real rollouts for the same error. Uncertainty comes from a bootstrap over
seeds. See [estimator.md](estimator.md).

## Results

### World-model accuracy

On 213 held-out episodes run open loop, the median block-position error is 0.9 px after 10 steps, 2.1 px after
25, 6.0 px after 50 and 9.6 px after 100, in the environment's 512×512 coordinates. Errors are bimodal rather than
a slow drift: most rollouts track the real block closely, and a minority diverge after a push goes the other way.
Fast, unusual pushes are the main failure case.

### Ranking with no real rollouts

Scoring each policy by maximum coverage over a 300-step episode:

| Evaluator | Real rollouts per policy | Spearman | Pairs ordered correctly (all 66) | Regret |
|---|---:|---:|---:|---:|
| World model | 0 | 0.937 | 90.9% | 0.000 |
| RACE-style deviation score | 0 | 0.888 | 87.9% | 0.005 |
| Action MSE | 0 | 0.825 | 83.3% | 0.005 |
| Real rollouts | 10 | 0.884 | | |
| Real rollouts | 20 | 0.930 | | |
| Real rollouts | 50 | 0.957 | | |

The world model's only ordering mistakes are between policies whose real scores do not differ significantly; it
orders all 54 significantly different pairs correctly and selects the best policy. Real rollouts need about 25
episodes per policy to match its Spearman.

### Combining the world model with real rollouts

With 10 real episodes per policy, the control-variate estimator saves real rollouts as follows:

| Outcome horizon | $\rho_\Delta$ | Measured savings | Predicted $1/(1-\rho_\Delta^2)$ |
|---|---:|---:|---:|
| 50 steps | 0.87 | 3.6× | 3.9× |
| 100 steps | 0.80 | 2.6× | 2.6× |
| 200 steps | 0.66 | 1.7× | 1.8× |
| 300 steps | 0.62 | 1.5× (95% CI 1.4–1.7) | 1.6× |

The measured savings follow the theory closely. Binary success as the outcome gives no savings (0.96–1.08×);
maximum coverage is the outcome that works.

### Known-order check

To test whether evaluators notice deliberate degradation, one good policy (`diff_m_s0_100k`) was degraded in two
ways and each variant was scored on 200 seeds:

- Gaussian noise added to every executed action, σ ∈ {0, 5, 10, 20, 40} px;
- the number of actions executed before replanning, k ∈ {1, 4, 8, 15}, where 8 is the default.

| Variant | Real coverage | World-model coverage | Action MSE (px²) | RACE-style score |
|---|---:|---:|---:|---:|
| σ = 0, k = 8 (base) | 0.896 | 0.878 | 341 | 0.48 |
| σ = 5 | 0.897 | 0.900 | 341 | 0.48 |
| σ = 10 | 0.861 | 0.867 | 341 | 0.48 |
| σ = 20 | 0.782 | 0.797 | 341 | 0.48 |
| σ = 40 | 0.584 | 0.551 | 341 | 0.48 |
| k = 1 | 0.819 | 0.832 | 73 | 0.74 |
| k = 4 | 0.879 | 0.880 | 260 | 0.50 |
| k = 15 | 0.874 | 0.861 | 354 | 0.50 |

The world model ranks the eight variants with Spearman 0.95 against the real results and orders every
significantly different pair correctly. The two rollout-free baselines cannot see downstream execution noise
(`action_noise_sigma` is applied at actuation time and not passed to the teacher-forced chunk sampler), so they
give all five noise levels the same score. They also rank the replanning variants the wrong way round: replanning
at every step (k = 1) is scored over only its 1-step executed chunk (min(5, k) = 1), which matches the
demonstrations most closely, yet it performs worst in closed loop. The hybrid estimator (`cv_shared_xf` in
`results/summary/sanity_ranking_results.csv`) gains little over real rollouts here (1.1× at 300 steps), because
these variants differ mainly through noise that no model can predict seed by seed.

### Can long-horizon accuracy be improved cheaply?

Two continuations of the world model were trained for the same compute: fine-tuning on its own 8-step
predictions (rollout training), and plain continued training as a control. Both were compared with the original
on the same 200 seeds and 12 policies.

| Outcome horizon | Original $\rho_\Delta$ | Rollout training | Plain extra training |
|---|---:|---:|---:|
| 50 steps | 0.852 | 0.844 | 0.861 |
| 100 steps | 0.736 | 0.737 | 0.759 |
| 300 steps | 0.544 | 0.509 | 0.568 |

None of the differences is statistically significant: rollout training did not help, and extra training helped
slightly at best. Ranking quality barely changed (Spearman 0.958, 0.958 and 0.965). These values use one
world-model sample per seed, so they sit slightly below the two-sample $\rho_\Delta = 0.62$ above.

### The ceiling: closed-loop PushT is chaotic

Rerunning the real simulator on the same seeds with the same policy noise, changing only the batch size, changes
individual episodes: floating-point differences of about $10^{-7}$ grow into different outcomes within about 100
steps. On 3 policies × 100 seeds, the per-seed correlation between two such real runs is 0.71–0.93, and
$\rho_\Delta$ between them is 0.84. Even a perfect copy of the simulator could therefore predict policy
differences only to about $\rho_\Delta \approx \sqrt{0.84} \approx 0.92$, which caps the savings at 300 steps
near 6× for any world model. This is a rough estimate from a small sample; the current model reaches
$\rho_\Delta \approx 0.51$ on the same subset.

## Limitations

- In PushT the real simulator is cheaper to run than the world model, so the method only pays off where real
  rollouts are expensive, such as on physical robots.
- Nine of the twelve policies are checkpoints from two training runs. Correlated checkpoints are easier to rank
  than independent policies.
- Part of the world model's training data comes from a pretrained VQ-BeT, which may make it more familiar with
  VQ-BeT-like behaviour.
- One environment, low-dimensional and fully observed.

## Related work

The world model adapts DIAMOND (arXiv 2405.12399). GPC (arXiv 2502.00622) and DriftWorld (arXiv 2607.15065) build
PushT world models for policy improvement and ranking; BWM (arXiv 2610.26903), WorldGym (arXiv 2506.00613) and
ProWorld (arXiv 2610.15294) use world models as policy evaluators more broadly. SureSim (arXiv 2510.04354)
combines a few real and many simulated rollouts with prediction-powered inference, using a physics simulator as
the predictor. This project applies the same statistical idea with a learned pixel world model, measures the
savings and identifies their ceiling. See [prior_work.md](prior_work.md).
