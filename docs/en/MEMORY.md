# Memory and persistence

[Русский](../ru/MEMORY.md) · [Mathematics](MATHEMATICS.md) · [SDK](SDK.md)

## APMU in the recurrent model

Each valid row owns an associative matrix `S ∈ R^(d_v×d_k)`. Split the last block's pre-memory representation `x` into a key slice, a value slice and any remainder. With `k = normalize(x_key)` and `v = tanh(x_value)`, the model reads `r = S k` from the old matrix. It adds `gain · clipnorm(r,2)` to the value slice going into the output head. The write uses the original value slice. Invalid inputs neither read nor update memory.

For occupied protection columns `a_i`, strengths `s_i ≥ 0` and release `R ∈ [0,1]`, the direction uses

```text
λ_i = s_i (1 − R clip(|a_iᵀk|,0,1))
Q = [a_i sqrt(λ_i)]_i
u = (I + Q Qᵀ)⁻¹ k = k − Q solve(I + QᵀQ,Qᵀk)
z = u / max(τ + kᵀu, ‖u‖₂ / g_max)
S' = S + β (v − S k) zᵀ
```

Without a protection bank `u = k`. The integrated model uses release zero and full configured strength for occupied slots. The standalone functions accept an explicit release factor. Delta mode uses `z=k` and has no bank. Defaults are β = 0.5, τ = 0.1, `g_max=2`, strength 9 and recall gain 0.25 when the respective mechanisms are active.

In exact arithmetic for an APMU write, positive τ and a positive-semidefinite `Q Qᵀ` give `0 ≤ β zᵀk < 1` when `0 ≤ β ≤ 1`. Thus `v−S'k = (1−β zᵀk)(v−S k)` bounds the immediate error at the same key. The chosen denominator also bounds `‖z‖₂` by `g_max`. These statements concern one normalized input and a single write. Other keys can be disturbed by the update. The SDK compares the Woodbury solve with a dense reference and tests the same-key bound numerically.

## Protection bank

The bank holds up to `r_p` unit columns and a usage score for each. A new key uses the old bank for its write. For a key whose norm lies within eight machine epsilons of one, the bank decays usage by 0.99. If the largest absolute alignment is at least 0.8, update that anchor using the normalized blend `0.95 a_i + 0.05 sign(a_iᵀk) k` and increment its score by 1. Otherwise it fills the first empty slot or replaces the least-used slot, assigning usage 1. Tie resolution follows index order. Zero and sufficiently subunit keys leave the bank unchanged. A materially superunit key is rejected.

With a bank, building the small Gram matrix and solving costs approximately `O(d_k r_p² + r_p³)` per valid row, in addition to the read and rank-one write. The bank is a bounded heuristic for suppressing writes along selected directions. It provides neither indefinite retention nor access control.

## Beyond per-sequence memory

| Component | Where it lives and how to use it |
|---|---|
| Hidden vectors, route usage, APMU and bank | `ModelState` belongs to the caller. Use `clone()`, `reset(mask)` or `to(...)` for explicit state management. |
| Checkpoint | Schema 1 stores the model, topology, codebook and optionally the runtime state. JSON/NPY metadata, shape, size and SHA-256 checks guard integrity. Writes use a temporary archive and an atomic replacement. The container limit is 1 GiB, subject to the configuration's analytical memory budget. |
| SnapshotBank | Bounded explicit weight snapshots. A model snapshot restore produces a proposal that must be committed. |
| StabilityAnchor and ReplayBuffer | An optional single-matrix importance/reference update and a bounded FIFO or seeded reservoir of immutable byte payloads. Applications choose when to invoke them. |
| KnowledgeStore | A local SQLite text store. Search ranks admitted candidates using BM25, with optional FTS5 and an SQL fallback. Its results are independent of the recurrent model unless an application explicitly uses them. |

Sources: [APMU](../../src/vectra/memory/apmu.py), [protection](../../src/vectra/memory/protection.py), [integration](../../src/vectra/model.py), [checkpoint](../../src/vectra/checkpoint.py) and [replay](../../src/vectra/memory/replay.py).
