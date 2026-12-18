# Estimators and metrics

This page describes how policy values are estimated from real and world-model rollouts, how many real
rollouts the world model saves, and how rankings are scored. Code: [`pwg/eval/estimators.py`](../pwg/eval/estimators.py),
[`pwg/eval/metrics.py`](../pwg/eval/metrics.py), [`pwg/eval/analysis.py`](../pwg/eval/analysis.py).
Settings: [`configs/analysis.yaml`](../configs/analysis.yaml).

## Setup

There are $P$ policies and a fixed set $U$ of $N = 500$ evaluation seeds. For policy $i$ and seed $s$:

- $y_i(s)$ is the real outcome (max coverage, or success = coverage above 0.95, within a horizon $H$);
- $g_i(s)$ is the imagined outcome from the world model on the same seed, averaged over $m$ samples if present.

The target is the finite-population mean $\theta_i = \bar y_{i,U}$, which is also the ground truth (GT).
An estimator sees real outcomes only on a subset $L \subset U$ of $k$ seeds, drawn by simple random sampling
without replacement. Write $f = k/N$.

## Estimators

| Method (`METHODS`) | Estimate of $\theta_i$ |
|---|---|
| `real` | $\bar y_{i,L}$ |
| `wm` | $\bar g_{i,U}$ (no real rollouts) |
| `ppi` | $\bar g_{i,U} + \bar y_{i,L} - \bar g_{i,L}$ |
| `cv_shared_xf` (primary) | $\bar y_{i,L} - \hat\lambda\,(\bar g_{i,L} - \bar g_{i,U})$, one cross-fitted $\hat\lambda$ for all policies |
| `cv_shared_in` | as above, $\hat\lambda$ fitted in-sample on $L$ |
| `cv_pp_in` | as above, a separate in-sample $\hat\lambda_i$ per policy |

All hybrid estimators have the control-variate form

$$\hat\theta_i(\lambda) = \bar y_{i,L} - \lambda\,(\bar g_{i,L} - \bar g_{i,U}),$$

which is design-unbiased for any fixed $\lambda$ and any world-model bias, because $L$ is a random sample of $U$.
PPI is the case $\lambda = 1$. Its variance ratio to real-only is $1 + r^2 - 2\rho r$ with $r = S_g/S_y$; for
$r = 1$ this is $2(1-\rho)$, so plain PPI is worse than real-only when $\rho < 0.5$.
The variance-optimal coefficient is $\lambda^* = S_{yg}/S_g^2$, which gives variance $(1-f)(1-\rho^2)S_y^2/k$.

**Shared, two-way-centred $\lambda$.** `cv_shared_xf` fits one $\lambda$ by least squares on the seed- and
policy-centred outcomes in $L$:

$$\hat\lambda = \frac{\sum_{s \in L,\,i} \tilde y_i(s)\,\tilde g_i(s)}{\sum_{s \in L,\,i} \tilde g_i(s)^2},
\qquad \tilde x_i(s) = x_i(s) - \bar x_{\cdot}(s) - \bar x_i + \bar x_{\cdot\cdot}.$$

Centring removes the seed-difficulty and policy-level terms, so $\hat\lambda$ targets the coefficient that is
optimal for differences between policies. It is cross-fitted: $L$ is split into two halves and each half uses
the $\lambda$ fitted on the other. $\lambda$ is clipped to $[0, 1.5]$. A per-policy $\lambda$ fitted on $k$
points inflates variance by about $1 + 1/(k-3)$ and adds $O(1/k)$ bias; a shared $\lambda$ uses $P \cdot k$
points and avoids most of this cost.

## Why $\rho_\Delta$ governs ranking

Ranking depends on differences $\theta_i - \theta_j$. For a pair, let $D(s) = y_i(s) - y_j(s)$ and
$G(s) = g_i(s) - g_j(s)$. With $\lambda_\Delta = \mathrm{Cov}(D,G)/\mathrm{Var}(G)$, the difference estimator has

$$\mathrm{Var}(\hat\Delta_{ij}) = (1-f)\,(1-\rho_\Delta^2)\,\frac{\mathrm{Var}(D)}{k}, \qquad \rho_\Delta = \mathrm{corr}(D, G).$$

The per-seed correlation $\rho_s = \mathrm{corr}(y_i, g_i)$ overstates the useful signal. A world model that
only predicts which seeds are hard has high $\rho_s$, but that component is shared by all policies and cancels
in $D$ and $G$; in the extreme it has $\rho_\Delta = 0$ and no ranking benefit. The analysis therefore reports
$\rho_\Delta$ as the pooled correlation of two-way-centred $y$ and $g$ over all (seed, policy) cells
(`rho_delta_pooled_twoway` in `diagnostics.json`), together with per-pair and adjacent-pair averages.

## Common random numbers

Every policy is evaluated on the same seeds, and each seed fixes both the initial state and the policy's
sampling noise (one noise seed shared by all policies). The imagined rollout for a seed starts from the same
reset frame and uses the same policy noise stream as the real one; world-model noise is seeded per
(seed, sample, step), so it is also common across policies. This matters in two ways:

- **Between policies.** With between-policy seed correlation $w$, paired seeds reduce the variance of real-only
  differences by $1/(1-w)$. In simulation at $w = 0.5$ the measured ratio was 1.95–1.98 against a theoretical 2.00.
- **Between real and imagined.** Policy noise that differs between the real and imagined rollout is noise the
  world model cannot predict, which lowers $\rho_\Delta$ directly.

For a fair comparison, the real-only baseline uses the same subset $L$ for every policy, and so does each hybrid.
Otherwise the hybrid would be credited with the pairing gain $1/(1-w)$, which has nothing to do with the world model.
`scripts/analyze_evaluators.py` refuses to run if the real and imagined seed lists differ.

## Rollouts saved

The rollouts-saved factor at budget $k$ is $k'/k$, where $k'$ is the smallest paired real-only budget that
matches the hybrid's metric at $k$. The primary basis is diff-MSE, the mean over pairs of
$(\hat\Delta_{ij} - \Delta_{ij})^2$. For real-only it has the exact form

$$\mathbb{E}[\text{diff-MSE}_{\text{real}}(k)] = \overline{S_D^2}\left(\frac1k - \frac1N\right),$$

evaluated on $k = 1, \dots, N$ and inverted by log-linear interpolation (`real_only_diff_mse_curve`,
`k_equivalent`). Savings on pairwise accuracy and Spearman use a Monte Carlo real-only curve on a log grid of
30 budgets. Solving $(1-k'/N)/k' = (1-\rho_\Delta^2)(1-k/N)/k$ gives the predicted saving

$$S(\rho_\Delta, k) = \frac{1}{1 - (1 - k/N)\,\rho_\Delta^2},$$

which tends to $1/(1-\rho_\Delta^2)$ as $k/N \to 0$ (`predicted_savings`). Because $k' = N$ gives zero error,
savings are capped at $N/k$; values with $k' > N/3$ are flagged as unreliable.

| Savings | $\rho_\Delta$ needed ($k \ll N$) | at $k = 20$, $N = 500$ |
|---|---|---|
| 2x | 0.707 | 0.722 |
| 5x | 0.894 | 0.913 |
| 10x | 0.949 | 0.968 |

In simulation ([`scripts/sim_estimators.py`](../scripts/sim_estimators.py), output in
[`results/sim_estimators.txt`](../results/sim_estimators.txt)) the shared-$\lambda$ estimator matches
$1/(1-\rho_\Delta^2)$ to within a few percent for $k$ from 5 to 100.

## Seed-cluster bootstrap

Seeds are shared across policies, so the seed is the resampling unit. Each of $B = 200$ replicates draws $N$
seed indices with replacement and takes whole rows $(y_1..y_P, g_1..g_P)$. Within a replicate the GT, the set of
significant pairs and $\bar g_U$ are recomputed, then $M = 200$ subsets $L$ are drawn and every method is scored
on the same subsets, with $\lambda$ refitted per subset. Intervals are 95% percentiles over replicates. Paired
"hybrid minus real" differences are bootstrapped the same way and are much tighter than the separate intervals.

Resampling each policy independently breaks the pairing. In simulation (hybrid, $\rho_s = 0.8$, $k = 20$) the
seed-cluster bootstrap covered the true Spearman 98% of the time, while a per-policy bootstrap covered it 0%.
The intervals condition on the fixed policy set and the fixed trained world model.

## Metrics

All metrics compare an estimate vector with the GT over $N$ seeds and are averaged over 2000 subsets $L$.

| Metric | Definition |
|---|---|
| Spearman | Rank correlation between estimates and GT |
| Pairwise accuracy | Fraction of significantly different GT pairs ordered correctly; ties count 0.5 |
| Regret | $\max_i \theta_i - \theta_{\hat\imath}$ with $\hat\imath$ the top-ranked policy |
| Top-1 | Whether the top-ranked policy is the GT best |
| Diff-MSE | Mean squared error of all pairwise differences |

A GT pair is significant if a two-sided paired t-test on the per-seed differences over all $N$ seeds rejects at
$\alpha = 0.05$ after Holm correction over all pairs. The set is fixed once from the full data and shared by all
methods.
