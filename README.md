# Pocket WorldGym

A small action-conditioned world model of the PushT task, used to rank robot policies with few or no real
rollouts.

The model is a 4.6M-parameter flow-matching U-Net that predicts the next 96×96 frame from the last four frames
and actions. A pose reader turns generated frames into block coverage, so
any policy can be scored inside the model, alone or combined with a handful of real rollouts.

| Pushing the T inside the world model | Real (left) vs. predicted (right), 100 steps open loop |
|:---:|:---:|
| ![controllability](docs/media/controllability.gif) | ![real vs predicted](docs/media/real_vs_imagined.gif) |

## Results

Twelve policies (Diffusion Policy and VQ-BeT checkpoints, trained on the training split only) are ranked
against ground truth from 500 real episodes each. The outcome is maximum coverage over a 300-step episode.

![ranking accuracy vs. number of real rollouts](docs/media/headline.png)

- **World model only, no real rollouts.** Spearman 0.94 with the true ranking, every significantly different
  pair ordered correctly, and the best policy selected. That is about as good as 25 real episodes per policy,
  and better than two rollout-free baselines (RACE-style deviation score 0.89, action MSE 0.83).
- **World model plus real rollouts.** Used as a control variate, the model cuts the real rollouts needed for the
  same accuracy by 3.6× when scoring the first 50 steps, 2.6× at 100 steps and 1.5× at 300 steps. These match
  the theoretical savings $1/(1-\rho_\Delta^2)$ to within about 10%.
- **What limits it.** Prediction errors grow with horizon. On top of that, closed-loop PushT is chaotic: rerunning
  the real simulator with only a different floating-point batch size changes individual episodes. This caps the
  achievable savings at about 6× over 300 steps, for any world model.

- **Known-order check.** Degrading one policy on purpose (noise on executed actions, less frequent replanning),
  the world model ranks the variants with Spearman 0.95 against the real results. The rollout-free baselines give
  every noise level the same score and rank the replanning variants backwards.

### World-model accuracy

Open-loop rollouts on 213 held-out episodes (2 Euler steps per frame):

| Steps ahead | Mean PSNR (dB) | Mean SSIM | Median block error (px) | Mean angle error (°) | Mean agent error (px) | Mean max-coverage error |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45.4 | 0.995 | 0.8 | 0.7 | 1.0 | 0.001 |
| 10 | 39.8 | 0.988 | 0.9 | 4.9 | 2.2 | 0.003 |
| 25 | 34.1 | 0.975 | 2.1 | 10.2 | 4.0 | 0.010 |
| 50 | 29.5 | 0.956 | 6.0 | 16.8 | 4.3 | 0.038 |
| 100 | 28.3 | 0.946 | 9.6 | 25.5 | 7.7 | 0.076 |

Positions are in the environment's 512×512 coordinates. The model follows actions closely: compared with the
simulator, predicted pushes move the block in the same direction (cosine 0.997) by the same amount (ratio 0.99).
Interactive play runs at about 28 frames per second.

The full write-up, including what did not work, is in [docs/report.md](docs/report.md).

## Installation

Python 3.12 and a CUDA 12.8 build of PyTorch.

```bash
git clone https://github.com/louisyeung1283/pocket-worldgym.git
cd pocket-worldgym
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install -e . --no-deps
```

## Quick start

Download the trained world model and pose reader:

```bash
hf download Louis1283/pocket-worldgym --local-dir checkpoints
```

Push the T around inside the world model with the mouse:

```bash
python play.py --ckpt checkpoints/wm_v2/ema_0100000.pt
```

Score a policy inside the world model and in the real simulator, from the same start states:

```bash
python scripts/run_imagined.py     --set configs/policy_train/policy_set_v1.yaml --only diff_m_s0_100k --n-episodes 50
python scripts/run_ground_truth.py --set configs/policy_train/policy_set_v1.yaml --only diff_m_s0_100k --n-episodes 50
```

## Reproducing the results

Every run is driven by a file in `configs/` and uses fixed seeds.

```bash
# 1. Dataset (CPU)
python scripts/gen_data.py --config configs/data_v1.yaml
python scripts/gen_policy_data.py --config configs/data_v2_policy.yaml

# 2. World model and pose reader
python scripts/train_wm.py --config configs/wm_v2.yaml
python -m pwg.reader.data
python scripts/train_reader.py --config configs/reader_v1.yaml

# 3. World-model accuracy
python scripts/eval_wm_fidelity.py --device cuda
python scripts/eval_wm_control.py --device cuda

# 4. Policies and 500-episode ground truth
for c in diff_s_s1 diff_m_s0 vqbet_s0; do
    python scripts/train_policy.py --config configs/policy_train/$c.yaml
done
python scripts/run_ground_truth.py --set configs/policy_train/policy_set_v1.yaml

# 5. Imagined rollouts, baselines and analysis
python scripts/run_imagined.py --set configs/policy_train/policy_set_v1.yaml
python scripts/run_imagined.py --combine --set configs/policy_train/policy_set_v1.yaml \
    --real-dir results/ground_truth --imag-dir results/imagined/wm_v2
for c in $(grep -o 'configs/policies/[a-z0-9_]*\.yaml' configs/policy_train/policy_set_v1.yaml); do
    python scripts/run_baselines.py --policy-config $c --device cuda --tag heldout31
done
python scripts/collect_baselines.py
python scripts/analyze_evaluators.py
python -m pwg.viz.plots

# 6. Known-order check (degraded variants of one policy)
python scripts/run_ground_truth.py --set configs/policy_train/sanity_set_v1.yaml --n-episodes 200 --out-dir results/sanity/ground_truth
python scripts/run_imagined.py --set configs/policy_train/sanity_set_v1.yaml --n-episodes 200 --m 1 --out-dir results/sanity/imagined
for c in configs/policies/sanity/*.yaml; do python scripts/run_baselines.py --policy-config $c --device cuda --tag heldout31; done
python scripts/analyze_sanity.py
```

Summaries of every result reported here are in [results/summary](results/summary).

`python scripts/repro_check.py` runs the test suite and checks that a 50-episode subset reproduces the stored
results exactly. Results are bit-exact for a fixed batch size; changing the batch size changes floating-point
rounding and, because the task is chaotic, individual episodes.

## Repository layout

```
pwg/
  data/       dataset generation and loading
  wm/         world model: U-Net, flow matching, sampler
  reader/     pose-reader CNN and analytic coverage
  policies/   LeRobot policy wrapper with per-episode noise
  eval/       estimators, metrics, baselines, world-model quality
  viz/        figures
scripts/      command-line entry points
configs/      one YAML file per run
tests/        unit tests
docs/         report and technical notes
play.py       interactive demo
```

## Documentation

- [Report](docs/report.md): setup, results, limitations
- [Estimators](docs/estimator.md): the hybrid estimator and how savings are measured
- [Dataset](docs/data.md): contents, schema, regeneration
- [Environment](docs/environment.md): PushT details the project relies on
- [Baselines](docs/baselines.md): action MSE and the RACE-style score
- [Related work](docs/prior_work.md)

## Acknowledgements

The world-model U-Net is adapted from [DIAMOND](https://github.com/eloialonso/diamond) (MIT). The environment
is [gym-pusht](https://github.com/huggingface/gym-pusht) and the policies are trained with
[LeRobot](https://github.com/huggingface/lerobot) (both Apache-2.0). Third-party licences for DIAMOND and
gym-pusht are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

[MIT](LICENSE)
