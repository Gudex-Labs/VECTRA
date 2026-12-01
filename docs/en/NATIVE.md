# Optional native backends

NumPy CPU works without a native build. Fused CPU replaces FP32 candidate arithmetic after the existing matrix product. Recurrent CPU packs inputs and applies the residual. AVX2 accelerates eligible FP32 and FP64 finite-value checks, and FP32 candidates when Fused CPU is selected.

## CPU build and test

With CMake and a C++17 compiler available, run `python -B scripts/check_native.py`. Use a Visual Studio developer shell on Windows. To use Ninja, add `--generator Ninja`, and if needed pass its executable path with `--make-program`. The script builds and tests the libraries and asks the AVX2 dispatcher whether the CPU and OS support AVX2 before enabling it.

To use the libraries in another process, set the variables below to the corresponding shared libraries. Single-configuration builds place them under `build/native/<target>/`. Visual Studio generators place them in the target's `Release` subdirectory.

| Target | Variable | Library stem |
|---|---|---|
| fused | `VECTRA_FUSED_CPU_LIB` | `vectra_fused_cpu` |
| recurrent | `VECTRA_RECURRENT_CPU_LIB` | `vectra_recurrent_cpu` |
| avx2 | `VECTRA_AVX2_CPU_LIB` | `vectra_avx2_cpu` |

Run `python -B examples/benchmark.py` with the selected paths. Linux builds prepend `lib` and use `.so`. For a paired reference run, keep the same settings and unset the variables.

## Fused CUDA

The eager Torch CUDA path uses the runtime supplied by its wheel. The separate CUDA kernel requires `nvcc`, a Toolkit targeting SM 6.1 and a supported host compiler. Configure `research/stage02_4_speed/native` with `-DVECTRA_CUDA=ON` in a new build directory. Point `VECTRA_FUSED_CUDA_LIB` at the result when using Torch FP32 CUDA proposals with `native=True`. The integration has a test in [test_fused_candidate.py](../../tests/future_research/test_fused_candidate.py). NVCC was unavailable on the validation host. [PyTorch versions](https://pytorch.org/get-started/previous-versions/)
