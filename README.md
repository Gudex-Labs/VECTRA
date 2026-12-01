# VECTRA Research SDK

An experimental recurrent neural architecture exploring local learning, adaptive topology, and protected associative memory without global backpropagation.

[Русский](README.ru.md) · [SDK guide](docs/en/SDK.md) · [Research report](docs/en/RESEARCH_REPORT.md) · [Benchmarks](docs/en/BENCHMARKS.md)

VECTRA studies whether locally computed updates can train a causal sequence model. Each group learns from its own compact target-code decoder. A dense head learns next-byte prediction, and a separate commit applies the proposed updates. The research SDK is in alpha.

## Architecture

```mermaid
flowchart LR
    Byte["Current UTF-8 byte"] --> Embed["Embedding"]
    Embed --> Blocks["Routed recurrent groups"]
    State["Carried state"] --> Blocks
    Blocks --> Mem["Optional APMU recall"]
    Mem --> Head["Dense next-byte head"]
    Blocks --> Next["Next state"]
    Mem --> Next
    Target["Target byte"] --> Code["Compact target code"]
    Code --> Local["Group-local update proposals"]
    Blocks --> Local
    Head --> Proposal["Head update proposal"]
    Target --> Proposal
    Local --> Commit["Validated parameter commit"]
    Proposal --> Commit
```

The reference backend is NumPy CPU in FP32 or FP64. Optional paths include eager Torch CPU/CUDA and C++ kernels for FP32 candidate updates, recurrent data movement and AVX2 validation. Configurations can enable a protected associative matrix, code centroids, routing balance, explicit rewiring and repeated computation. [Architecture and coverage](docs/en/ARCHITECTURE.md) · [Equations](docs/en/MATHEMATICS.md)

## Quick start

From a checkout, use Python 3.11 or later in a virtual environment:

```text
python -m pip install .
vectra smoke --profile debug
python examples/quickstart.py
python examples/apmu.py
python examples/tiny_byte_training.py
python examples/benchmark.py
```

The examples perform two local updates with a checkpoint round trip, one APMU transition, a short synthetic text run and a small timing check. The project requires NumPy for its base installation. [Installation, training and native kernels](docs/en/SDK.md)

## Results and platform coverage

The preserved Nano run learned from **1,000,000 UTF-8 target bytes** in **31,250 updates**. On 8,192 validation targets from a different author it reached **1.587045 nats/byte**, **4.889281 perplexity** and **47.4487% accuracy**. Bigram and unigram loss on the same positions were 1.750078 and 2.856071. The **103.86M** full configuration completed a separate three-update synthetic test and a checkpoint round trip with about **1.21 GiB** peak process RSS. [Methods and measurements](docs/en/BENCHMARKS.md)

Windows x64 validation covers the CPU and eager Torch CUDA paths on GTX 1050 Ti with cu118. The workflow targets Windows and Linux CPU jobs. Fused C++/CUDA requires a separate compatible Toolkit and remains unverified. Language capability beyond next-byte prediction, dialogue, long-term retention and matched comparisons with Transformer, GRU, RWKV or Mamba remain open. [Limitations](docs/en/LIMITATIONS.md) · [Roadmap](docs/en/ROADMAP.md)

## Author and citation

**Gudex** is the pseudonym of an individual developer from the Republic of Belarus. VECTRA Research is a research direction of **Gudex Labs**, an independent research project with no separate legal status or institutional affiliation.

For citation, use **Gudex. VECTRA Research SDK, v0.1.0-alpha.** The machine-readable record is in [CITATION.cff](CITATION.cff).

Contact `help@gudex.ru`. [Project website](https://labs.gudex.ru) · [Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
