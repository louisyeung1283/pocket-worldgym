# Related work

## World models for policy evaluation

- **DIAMOND** (Alonso et al., [arXiv 2405.12399](https://arxiv.org/abs/2405.12399)). An EDM diffusion world model
  trained in pixel space. The denoiser U-Net in [`pwg/wm`](../pwg/wm) is adapted from its released code (MIT).
- **GPC** (Qi et al., [arXiv 2502.00622](https://arxiv.org/abs/2502.00622)). Pairs a frozen diffusion policy with a
  DIAMOND-style world model on PushT (4 context frames, 96x96), trained on demonstrations plus perturbed episodes.
- **DriftWorld** (Lu et al., [arXiv 2607.15065](https://arxiv.org/abs/2607.15065)). A one-pass drifting world model,
  not flow matching. It ranks 7 epoch checkpoints of one diffusion policy on PushT with max clipped coverage over
  100 seeds, pairing real and imagined trials with shared sampling noise. This project uses the same pairing idea
  and coverage metric, but with its own policy set in gym-pusht; DriftWorld's checkpoints use a different renderer.
- **BWM** (Lee et al., [arXiv 2610.26903](https://arxiv.org/abs/2610.26903)). Follows the DriftWorld protocol with
  300 paired trials.
- **WorldGym** (Quevedo et al., [arXiv 2506.00613](https://arxiv.org/abs/2506.00613)). A large latent diffusion
  transformer world model with a vision-language reward, used for Monte Carlo evaluation of VLA policies. This
  project is a small-scale, single-task counterpart.
- **ProWorld** (Wang et al., [arXiv 2610.15294](https://arxiv.org/abs/2610.15294)). A multi-view world model using
  proprioception and failure data for policy evaluation.

These methods report how well world-model scores correlate with real performance. Here the world model is used
instead as a predictor inside an unbiased estimator, and the result is stated as real rollouts saved.

## Combining real and simulated rollouts

- **SureSim** ([arXiv 2510.04354](https://arxiv.org/abs/2510.04354)). Frames evaluation with a few real and many
  simulated paired rollouts as prediction-powered inference. Its predictor is a physics simulator; here it is a
  learned pixel world model.
- **arXiv 2611.01139**, "World Models Need Not Be Right to Rank Policies Right". Reports that world models are weak
  control variates for auditing because paired error correlations are low. This project measures that quantity
  directly as $\rho_\Delta$ (see [estimator.md](estimator.md)).

## Rollout-free evaluation

- **RACE** (Kim et al., [arXiv 2611.05838](https://arxiv.org/abs/2611.05838)). A calibrated cumulative open-loop
  action-deviation score on held-out successful trajectories, with no world model and no PushT results. A
  simplified version is implemented as a baseline; see [baselines.md](baselines.md).
