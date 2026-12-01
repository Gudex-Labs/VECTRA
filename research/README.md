# Research drivers

Run drivers from the repository root with the SDK installed. New reports go under `build/research/` or to the destination passed via `--out`.

| Study | Driver |
|---|---|
| Streaming trace storage | [verify_streaming.py](stage02_2_2/verify_streaming.py) |
| Torch proposal transfers | [verify_native.py](stage02_2_3/verify_native.py) |
| Isolated resource measurements | [benchmark.py](stage02_2_4/benchmark.py) |
| Adaptive code comparisons | [benchmark.py](stage02_3/benchmark.py) |
| Causal byte training | [train.py](stage02_3_1/train.py) |
| Capacity and checkpoint round trip | [probe.py](stage02_4_scale/probe.py) |
| Fused candidate arithmetic, recurrent packing, AVX2 | [Fused](stage02_4_speed/benchmark.py) · [Recurrent](stage02_4_recurrent/benchmark.py) · [AVX2](stage02_4_avx2/benchmark.py) |

See [benchmark conditions](../docs/en/BENCHMARKS.md) and the [CPU build guide](../docs/en/NATIVE.md). Historical code, raw laboratory records and their original comparison harnesses remain in the research workspace pending provenance review.
