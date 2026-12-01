# Architecture

[Русский](../ru/ARCHITECTURE.md) · [Mathematics](MATHEMATICS.md) · [SDK](SDK.md) · [Research report](RESEARCH_REPORT.md)

VECTRA is an experimental recurrent network for studying local learning. The SDK pairs a causal forward pass with explicit, per-step update proposals. A separate commit applies updates to the model. The same architecture runs on NumPy and eager Torch. The C++ and AVX2 libraries replace selected operations when explicitly configured.

## Data path

1. **Input.** The byte tokenizer maps each UTF-8 byte to IDs 4–259 and reserves IDs 0–3 for PAD, BOS, EOS and UNK. Each token ID selects one row of the input embedding.
2. **Recurrent blocks.** Every block has a separate hidden vector per group. A causal router chooses groups using current block input, previous hidden state and optionally a running usage estimate. Selected groups concatenate sorted input-neighbour slices with their own previous hidden vector, compute a tanh update, and add half their new hidden vector to the corresponding input slice. Unselected groups retain their previous hidden vectors.
3. **Optional repeated computation.** The selected groups can repeat the recurrent update with the same block input and the latest within-block hidden values. Each batch row stops independently when its largest selected-group residual reaches the threshold or the iteration cap. The final iteration supplies the local training observation.
4. **Optional associative memory.** The final block output supplies key and value slices. The old memory contributes a bounded recall to the input of the output head. The current token then writes its value into memory and can update the protection bank. A write affects later tokens.
5. **Output.** A dense head produces one logit per vocabulary entry. PAD and rows excluded by the input mask produce zero logits and leave their runtime state intact. A separate target mask can exclude a training target while preserving the forward transition.

## Learning path

The forward pass can return a step trace. A group decoder predicts a compact code for the next-token target from the group's own activation. Code SGD and LCE 0.1, 0.2 and 0.3 transform the decoder error into a local direction. The first block supplies local embedding credit and the dense head uses its own softmax cross-entropy error. The trainer uses one causal state transition per step, with detached manual arithmetic and no global backpropagation through layers or time. [Local learning](LOCAL_LEARNING.md)

The buffered API collects the trace and then builds a proposal. Streaming collects the current block's candidates while the block trace is live. Both retain candidate values until a version-checked commit. Compact NumPy uses a tighter analytical allocation guard for a sequential streaming loop, with the same staging and checks.

## Adaptation and ownership

| State | Owner and update |
|---|---|
| Embedding, group weights and decoders, dense head | Model parameters. Updated by explicit proposals. |
| Recurrent hidden vectors and routing usage | Caller-owned `ModelState`. Each forward call returns a new state. |
| Associative matrix, protection columns and bank usage | Also in `ModelState` when enabled. The mask gates both read/write effects and state updates. |
| Semantic centroids and token counts | Model codebook. Proposals use the committed table and stage the next table from causal pre-memory features. |
| Topology and edge/candidate statistics | Model. Unfrozen mode collects local scores during training. A separate versioned `propose_rewire` / `apply_rewire` call can grow, prune or swap an input edge. New input blocks start at zero. |

Checkpoints include the model and optionally a particular runtime state. A new session typically starts with `initial_state()`. `forward_sequence` carries state across chunks and can store logits for every physical step. The default returns logits for the final physical step, including zeros if that step is padded.

## Coverage

The archived million-byte Nano run used sparse routing on a fixed graph, binary codes, Code SGD and streaming. APMU, adaptive codes, usage balancing, multiple iterations and rewire actions were disabled for that run. Unit and short synthetic tests exercised those mechanisms under dedicated configurations. The separate SQLite text store, replay, stability anchors and snapshots require explicit calls from an application or experiment. [Benchmarks](BENCHMARKS.md) · [Memory](MEMORY.md) · [Limitations](LIMITATIONS.md)

Implementation anchors are [model.py](../../src/vectra/model.py), [block.py](../../src/vectra/network/block.py), [router.py](../../src/vectra/network/router.py) and [topology.py](../../src/vectra/network/topology.py).
