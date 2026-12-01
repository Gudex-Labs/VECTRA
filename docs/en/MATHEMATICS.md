# Mathematics

[Русский](../ru/MATHEMATICS.md) · [Local learning](LOCAL_LEARNING.md) · [Memory](MEMORY.md)

## Notation and numerical conventions

Vectors below are columns. The implementation stores batch rows, so a matrix-vector product `Wq` is written as `q @ W.T`. Let `B` be the batch size, `T` the sequence length, `L` the number of blocks, `D` the model width, `G` the number of groups, `d = D/G` the group width, `K` the number of selected groups, `V` the vocabulary size and `r` the target-code width. Indices inside a block are zero-based. `N(j)` is the sorted set of input-group neighbours of group `j`, and `p_j = (|N(j)|+1)d` is its input width including recurrence.

`normalize(x) = x / max(‖x‖₂, ε)` and `clipnorm(x,C) = x min(1,C/max(‖x‖₂,ε))`. The SDK uses ε = 10⁻⁸ for FP32 and 10⁻¹² for FP64. Norms scale by the maximum absolute component before squaring. Operations such as the router's direct mean of squares and projections can still exceed representable range. Finite checks reject invalid intermediates and candidates. Softmax subtracts the maximum logit for each row. Linear systems use a solve.

## Linear ComputeCell and group recurrence

The standalone `ComputeCell` predicts `ŷ = wᵀx + b`, with a fixed bias. Its candidate is `w' = w + η clip(y−ŷ, −C, C) x / (xᵀx+ε)`, with defaults `η=0.1` and `C=2`. The language model uses recurrent groups whose transitions are below.

For valid token `i_t`, set `x₀ = E[i_t]`. Initially `N(j) = {j,(j−1) mod G}` with duplicates removed. If not using all groups or a fixed route, the router scores each group before the block:

```text
score_j = sqrt(mean(x_j²)+ε) + 0.25 sqrt(mean((x_j−h_old,j)²)+ε)
          + 0.1 clip(K/G−usage_j,−1,1)                   [if balancing]
usage'_j = 0.99 usage_j + 0.01 1[j selected]              [if balancing]
```

Stable descending ranking selects `K` groups with index order breaking ties. Usage starts at `K/G`. Given the current within-block hidden vector and the fixed input of this block, one iteration for each selected group is

```text
q_j = concat(x_k for k in sorted N(j), h_j)
a_j = W_j q_j + b_j                   W_j ∈ R^(d×p_j)
h'_j = tanh(a_j)
ρ = max over selected j of ‖h'_j−h_j‖₂ / sqrt(d)
```

Repeat for each pending batch row while `ρ > 0.05` and the configured cap (1–8) has not been reached. The route is held fixed inside the block. The output is `x'_j = x_j + 0.5 h'_j` for selected groups and `x_j` otherwise. Unselected hidden vectors are carried through. The final iteration supplies the pair `(q_j,h'_j)` used by training.

The incoming blocks of `W_j` are initialized with Gaussian standard deviation `1/sqrt(|N(j)|d)` and the recurrent block with `0.5/sqrt(d)`. The group decoder entries use `1/sqrt(d)`. Embedding and head entries use `1/sqrt(D)`. Biases and initial hidden vectors are zero. After the final block, associative recall optionally modifies the head input `f`. With head `O ∈ R^(D×V)`, logits are `ℓ = Oᵀf + b_out`. [Group initialization](../../src/vectra/network/group.py) · [Runtime ordering](../../src/vectra/model.py)

## Head, targets and sequence processing

Prediction uses the current token and carried state. The target ID affects the learning proposal. PAD is always invalid, and optional Boolean masks are intersected with non-PAD status. An invalid input returns zero logits and preserves that row's runtime state. An invalid target can leave forward state advancement enabled while excluding the row from the learning update. Chunking keeps the state across chunk boundaries. Requesting all logits stores `B×T×V` values.

On selected valid rows, let `e_out = onehot(y) − softmax(ℓ)`. The head adds `0.03 mean(f e_outᵀ)` to `O` and `0.03 mean(e_out)` to its bias. This is an explicit step for the head cross-entropy. Group updates, compact codes, the embedding credit and topology rules are specified in [Local learning](LOCAL_LEARNING.md). APMU equations and the conditions for the same-key residual bound are in [Memory](MEMORY.md).

## Work and storage

Let `B_v` be the valid-row count and sum over actual selected groups and executed iterations. A group multiply uses roughly `2 d p_j` operations per executing row. The head uses roughly `2 B_v D V` per step. Under top-k routing with full stable sort, routing adds `O(B_v(D + G log G))` per block, plus possible synchronization and indexing costs. With bounded iterations, the recurrence is linear in sequence length for fixed architecture and batch.

For `n` valid observations of a group, decoder evaluation and credit are `O(ndr)` for Code SGD and LCE 0.3, with an extra projection for LCE 0.3. LCE 0.1 and 0.2 also form an `r×r` Gram matrix and solve for `n` right-hand sides, adding `O(dr² + r³ + nr²)`. Local weight products cost `O(ndp_j)`. Dynamic topology can require an additional candidate correlation `O(nd²)` per observed group. APMU adds a matrix read and rank-one write at `O(d_k d_v)) per valid row, plus the optional bank solve described in [Memory](MEMORY.md).

Per batch, the runtime state contains `B L D` floats for hidden vectors, optionally `B L G` for usage, `B d_v d_k` for associative matrices and `B(d_k+1) r_p` for the protection bank and usage. State bytes are 4 or 8 times that element count. Parameters include `2DV+V` for embedding and head and `d p_j + d + dr + r` per group. Code tables and statistics use additional storage. Buffered learning holds traces across layers. Streaming retains the current layer's trace during proposal generation and keeps the full candidate update for atomic application. These counts describe logical storage. The implementation's [allocation estimate](../../src/vectra/config.py) adds conservative reserves for work buffers, copies and initialization.
