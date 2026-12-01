# Research roadmap

[Русский](../ru/ROADMAP.md) · [Limitations](LIMITATIONS.md)

The following milestones describe research proposals. The existing SDK provides the controlled implementation for these experiments.

1. **Reproducibility.** Freeze a baseline configuration and reproducible run manifests with dataset hashes, seeds, backend, dependency versions and resource settings. Verify installation and parity on another platform. Keep the published scope tied to the tested subset and confirmed rights.
2. **Matched byte prediction.** Select distributable, document-split train, validation and untouched test sets. Compare smoothed n-grams, GRU and a small Transformer with VECTRA on the same bytes. Publish multiple seeds, bits per byte, accuracy, wall time, FLOPs where measurable, and peak RSS/VRAM. Report matched-parameter and matched-resource comparisons independently.
3. **Local and temporal credit.** Compare Code SGD, LCE variants and a temporal-credit baseline using the same representation sizes and data order. Vary sequence delay and measure convergence, memory and compute. Preserve separate results from historical feed-forward exercises.
4. **Architectural ablations.** Add protected memory, semantic code tails, route balance, explicit rewiring and adaptive iterations one at a time. Match decoder dimensions across encoding controls and include Delta alongside APMU. Report age, interference, route utilization and executed iterations. A long sequence alone does not test retention.
5. **Native and capacity validation.** Run longer repeated C++/AVX2 measurements with paired conditions. Validate Fused CUDA when a compatible toolchain is available. Repeat scale tests with actual text, sustained memory monitoring and checkpoint recovery. Report failures alongside the largest completed configuration.

Record hypotheses and decision criteria before comparing experiments. [Existing protocols](BENCHMARKS.md)
