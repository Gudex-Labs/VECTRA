# Limitations

[Русский](../ru/LIMITATIONS.md) · [Benchmark evidence](BENCHMARKS.md) · [Research plan](ROADMAP.md)

## Language and comparisons

- VECTRA is an experimental SDK. The single reported literary comparison supports next-byte prediction on its validation set. Coherent sentences, dialogue, instructions, long-context retention and domain transfer have no validated result.
- The Nano validation file comes from a different author. Repeated evaluation on this file makes it a validation set. Cross-document similarity and sensitivity to corpus selection have not been quantified beyond the recorded exact-paragraph check.
- Transformer, GPT, GRU, RWKV and Mamba comparisons require a common task, corpus, metrics and documented resource conditions. Historical BP/DFA numbers are synthetic classification results. Token rates cannot be compared directly across byte and BPE tokenization.

## Mechanisms and compute

- APMU retention beyond an immediate same-key write is unmeasured in a matched long language run. Protection, adaptive codes, rewiring and adaptive iteration have individual or synthetic checks. Semantic centroids estimate features and their historical counts can slow adaptation under drift.
- Topology mutation is explicit. The trainer collects statistics when enabled but has no automatic rewire schedule. The last 256 structural events are retained in the model.
- Runtime state can remain constant in sequence length for fixed batch and profile. Sequence inputs, all-logits output, parameter candidates and application-held states incur separate costs. Compact and streaming address analytical storage and live traces respectively. Actual process RSS must be measured.
- The 103.86M full and 172.97M Nano-like capacities each reflect three synthetic commits and checkpoint restoration. Fused, Recurrent and AVX2 measurements use short matched runs within each series. They give no bound on sustainable language-training throughput.
- The verified hardware combination is Windows x64, Ryzen 7 1700 and GTX 1050 Ti with Torch 2.7.1+cu118. A separate Fused CUDA build remains unverified because NVCC was unavailable. Linux, ARM and other GPU or BLAS combinations need their own checks.

## Data and persistence

- The text trainer uses whole local UTF-8 files up to 16 MiB each and a byte vocabulary with four control IDs. The loader has no dataset sharding. State resets at epoch starts and validation.
- Checkpoints use schema 1 with shape, finite-value and integrity checks, capped at 1 GiB and bounded by the configuration. Integrity checks do not authenticate authorship. Resume assumes the same inputs, settings and NumPy build.
- Rights for historical code and particular digital corpus editions require separate confirmation. Corpus, checkpoints, local traces and archive materials are workspace artifacts. Review them before selecting any public distribution. [License notes](../../THIRD_PARTY_NOTICES.md)
