<p align="center">
  <img src="assets/vectra-icon.png" width="112" height="112" alt="VECTRA logo">
</p>

<h1 align="center">VECTRA Research SDK</h1>

<p align="center">
  <strong>An experimental recurrent architecture for local learning.</strong><br>
  Adaptive topology, protected associative memory, and explicit updates without global backpropagation.
</p>

<p align="center">
  <a href="https://github.com/Gudex-Labs/VECTRA/releases/tag/v0.1.0-alpha"><img src="https://img.shields.io/badge/release-v0.1.0--alpha-087F65" alt="Release v0.1.0-alpha"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.11%2B-14224C" alt="Python 3.11 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-14224C" alt="Apache 2.0 license"></a>
  <a href="https://github.com/Gudex-Labs/VECTRA/actions/workflows/checks.yml"><img src="https://github.com/Gudex-Labs/VECTRA/actions/workflows/checks.yml/badge.svg?branch=main&amp;event=push" alt="SDK checks on main"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#research-results">Research results</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="README.ru.md">Русский</a>
</p>

VECTRA studies whether group-local learning rules can train a causal sequence model. Each active recurrent group learns from its own compact target-code decoder. A dense output head learns to predict the next byte. The SDK exposes state, update proposals, and commits separately so experiments can inspect each step.

## Quick start

From a checkout, install the SDK into a Python 3.11+ virtual environment and run the CPU smoke check. The base install needs NumPy.

```sh
python -m pip install .
vectra smoke --profile debug
```

Perform one local update and carry the returned recurrent state into the next step.

```python
from dataclasses import replace

from vectra import ByteTokenizer, VectraConfig, VectraModel

config = replace(VectraConfig.profile("debug"), allow_updates=True)
model = VectraModel.initialize(config)
current, target = ByteTokenizer().encode("ab")

logits, state, proposal = model.propose_streaming_step(
    [current], model.initial_state(), [target]
)
model.apply_update(proposal)
print(logits.shape, model.version)  # (1, 260) 1
```

| Example | What it runs |
|---|---|
| [Quick start](examples/quickstart.py) | Two local updates with a checkpoint round trip |
| [Associative memory](examples/apmu.py) | A forward step with a protected APMU state |
| [Byte training](examples/tiny_byte_training.py) | A short training run on temporary synthetic text |
| [CPU benchmark](examples/benchmark.py) | Timing for synthetic updates, with opt-in native kernels |

## Architecture

```mermaid
flowchart TB
    Input["Current UTF-8 byte"] --> Embed["Embedding"]
    Prev["Previous state"] --> Groups["Routed recurrent groups"]
    Embed --> Groups
    Groups --> Recall["Optional associative recall"]
    Recall --> Head["Dense next-byte head"]
    Groups --> State["Next runtime state"]
    Recall --> State
    Groups --> Local["Group-local update proposals"]
    Target["Target byte"] --> Code["Compact target code"] --> Local
    Target --> Output["Head update proposal"]
    Head --> Output
    Local --> Commit["Validate and commit"]
    Output --> Commit
```

Sparse routing selects active groups. Optional mechanisms include explicit rewiring, repeated within-block computation, and adaptive target codes. The APMU can recall from a per-sequence associative matrix and maintain a bounded bank of protected directions. [Architecture](docs/en/ARCHITECTURE.md) · [Mathematics](docs/en/MATHEMATICS.md) · [Local learning](docs/en/LOCAL_LEARNING.md)

| Backend | Scope and validation |
|---|---|
| NumPy CPU | FP32 and FP64 reference paths. CPU checks on Windows and Linux. |
| Eager Torch | Optional CPU/CUDA. Verified on Windows, including GTX 1050 Ti with cu118. |
| C++ CPU and AVX2 | Optional kernels for FP32 candidate updates and recurrent packing, plus AVX2 validation. Native CPU builds checked on Windows and Linux. |
| Fused C++/CUDA | Separate optional kernel. Build and runtime validation remain open. |

## Research results

**Nano** processed **1,000,000 UTF-8 target bytes** in **31,250 updates**. Validation used **8,192 transitions** from a work by a different author. All three models below were measured on the same positions.

| Model | Cross-entropy ↓ (nats/byte) | Perplexity ↓ | Byte accuracy ↑ |
|:--|--:|--:|--:|
| **VECTRA Nano** | **1.587045** | **4.889281** | **47.4487%** |
| Bigram | 1.750078 | 5.755053 | 41.6382% |
| Unigram | 2.856071 | 17.393062 | 31.2866% |

A separate **103.86M-parameter** configuration, including local decoders, completed three synthetic updates and a checkpoint round trip at about **1.21 GiB** peak process RSS. The timing and quality of full language training at this scale remain open.

> [!NOTE]
> This is an alpha research SDK. Coherent generation, dialogue, long-context retention, and matched language-model comparisons remain open. APIs and checkpoint formats may change.

[Experimental protocol and metrics](docs/en/BENCHMARKS.md) · [Aggregate results](benchmarks/reference_results.json) · [Limitations](docs/en/LIMITATIONS.md)

## Documentation

| If you want to… | Read |
|---|---|
| Run the SDK or compile optional kernels | [SDK guide](docs/en/SDK.md) · [Native builds](docs/en/NATIVE.md) |
| Understand state, updates, and checkpoints | [Local learning](docs/en/LOCAL_LEARNING.md) · [Memory](docs/en/MEMORY.md) |
| Reproduce byte-training experiments | [Corpora and checkpoints](docs/en/CORPORA.md) · [Research drivers](research/README.md) |
| Read the scientific report or see what's next | [Research report](docs/en/RESEARCH_REPORT.md) · [Roadmap](docs/en/ROADMAP.md) |

## Project and citation

**Gudex** is the pseudonym of an individual developer from the Republic of Belarus. VECTRA Research is part of **Gudex Labs**, an independent research project. Parts of the project are developed with AI assistance.

For research citation, use **Gudex. VECTRA Research SDK, v0.1.0-alpha.** [Citation metadata](CITATION.cff)

[Project website](https://labs.gudex.ru) · [Contact](mailto:help@gudex.ru) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
