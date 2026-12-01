# Local learning

[Русский](../ru/LOCAL_LEARNING.md) · [Mathematics](MATHEMATICS.md)

## Local error and credit

Each observed group sees its final-iteration input `q`, activation `h = tanh(Wq+b)`, target code `z`, decoder `P ∈ R^(d×r)` and decoder bias `c`. Let `e = z − Pᵀh − c`, `g = Pe` and `s = 1 − h²`. The group uses the old parameters throughout the proposal.

| Rule | Direction before the tanh derivative |
|---|---|
| Code SGD | `u = g`. This is the local squared-decoder-error direction in activation space. |
| LCE 0.1 | `u = v = P solve(PᵀP + λI,e)`. For positive λ this is the ridge solution in activation space for `min_u ‖Pᵀu−e‖² + λ‖u‖²`. |
| LCE 0.2 | `u = (1−α) g + α v ‖g‖ / (‖v‖+ε)`. Defaults are α = 0.25 and λ = 0.5. An exact zero-α path uses `g`. |
| LCE 0.3 | Define `a = g ⊙ s`, `b_line = Pᵀ(s ⊙ a)`. Set `t = min(4, ‖a‖² / (‖b_line‖² + λ‖a‖²))` with zero for a zero denominator, then `u = t g`. Default λ = 0.5. |

For LCE 0.3 this is a clipped one-dimensional minimum of the local linearized regularized squared error along `a`. It can be checked by differentiating `‖e−t b_line‖²+λ t² ‖a‖²` and using `eᵀb_line = ‖a‖²`. The minimum on `[0,4]` bounds only that surrogate, before the subsequent clipping, normalization, batch averaging and decoder update. For LCE 0.1, `PᵀP(PᵀP+λI)⁻¹` has nonnegative eigenvalues. This establishes nonnegative alignment with the local decoder error in the corresponding linear expression. It gives no general descent theorem for the recurrent network.

Set `δ = u ⊙ s`. LCE 0.2 and 0.3 first clip `u` at norm 1 by default. For those rules, the effective weight/bias credit is `δ_eff = δ / max(1,‖q‖²/len(q))` when input normalization is enabled. In the other cases `δ_eff=δ`. The update over the group's selected valid rows is

```text
ΔW = η mean(δ_eff qᵀ)      Δb = η mean(δ_eff)
ΔP = μ mean(h eᵀ)          Δc = μ mean(e)
```

Default η is 0.03 and default μ is 0.03 except for LCE 0.2, where μ is 0.1. Empty groups receive no model update. Equalizing μ and turning off clipping and input normalization makes LCE 0.2 at α = 0 agree with Code SGD for all four arrays. For embedding credit, the first layer sums `W_jkᵀ δ_j` into each input slice `k` using the old weights and the pre-input-normalization `δ`. For a repeated input token, average the concatenated row credits and add `0.01 clipnorm(mean_credit,1)` to its embedding. Credit does not traverse previous time indices or earlier blocks.

## Target codes

The binary table has `r_b = max(1,ceil(log₂ V))` columns. Bit `j` of ID `i` becomes `2((i >> j) & 1)−1`, least-significant bit first. A control mode assigns the rows using permutation seed 43. An optional context tail is `0.5 tanh(Rᵀx₀)` with fixed Gaussian projection `R`, where `x₀` is the current input embedding. Context and semantic tails are mutually exclusive.

The semantic variants append `0.5 m_y` for EMA or `0.5 m_y n_y/(n_y+16)` for adaptive semantic, where `m_y` is the old centroid and `n_y` its committed count. After the forward pass the proposal groups observations of `tanh(Rᵀ x_context)` by target. Here `x_context` is the pre-memory final-block feature of the current input. With group mean `a_y` and group count `k_y`, EMA uses `m'_y = 0.95 m_y + 0.05 a_y`. Adaptive semantic uses `m'_y = clip(m_y + [k_y/(n_y+k_y)] (a_y−m_y),−1,1)`. Both advance counts by `k_y`. The first observation uses the old zero tail. The table updates only on commit. Centroids describe observed model features, and the count factor is a heuristic.

## Topology and commits

Unfrozen groups compute an edge score `mean(|δᵀW_jk x_k|/d)` and a candidate score `‖mean(δ x_kᵀ)‖_F/d` for at most one missing source per group observation batch, cycling candidates in index order. Each score uses an EMA with 0.02 weight on the new measurement. A rewire requires at least 128 row observations since initialization and since the last change. The best candidate must exceed 10⁻⁵ and 1.5 times the maximum of the comparison score and epsilon. Eligible growth, pruning and swapping preserve the self edge and a degree of 1 to `min(4,G)`. Swaps and growth initialize the added weight block to zero. Proposals must match the current model version and topology epoch.

The training API stages candidates, validates ownership, versions, shapes and finite values, and commits under a lock. Streaming releases each layer trace after collecting its candidates. Native Torch keeps the parameter arithmetic on its selected device and still transfers some metadata and uses synchronizations. Historical Local CE, DFA, DRTP and BP in the comparison harnesses use different objectives and controls. Their measurements are indexed in [Benchmarks](BENCHMARKS.md).

Sources: [LocalRule](../../src/vectra/learning/local_credit.py), [Torch updates](../../src/vectra/learning/native.py), [codebook](../../src/vectra/learning/codes.py), [topology](../../src/vectra/network/topology.py), [proposal and commit](../../src/vectra/model.py).
