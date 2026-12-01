# SDK guide

[Русский](../ru/SDK.md) · [Architecture](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md)

## Install and inspect

Use a local checkout and Python 3.11 or newer. NumPy is the only required third-party dependency. These PowerShell commands assume a standard per-user Python 3.14 installation. Set `$pythonBase` to the path of your interpreter if different. Run commands from the repository root.

```powershell
$pythonBase = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python314/python.exe'
& $pythonBase -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install .
& ./.venv/Scripts/vectra.exe doctor
& ./.venv/Scripts/vectra.exe inspect-config --profile nano --tokens 32
& ./.venv/Scripts/vectra.exe smoke --profile debug
```

For offline installation, pass an existing local wheelhouse through `--no-index --find-links`. The `torch` and `research` extras each declare Torch. Use an environment with a Torch wheel matched to the intended CPU or GPU. Windows Pascal validation used Python 3.11 and Torch 2.7.1+cu118. The official selector for archived versions provides compatible wheel indexes by build. [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)

## Forward pass and local training

`VectraConfig.profile` supports `debug`, `small` and `nano`. Use `from_json` for a strict configuration file, or `dataclasses.replace(...).validate()` to adjust an existing profile. Width must be divisible by the number of groups. `allow_updates=True` enables commits. The default CPU dtype is FP32. Set `dtype="float64"` for the reference FP64 path.

```python
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vectra import ByteTokenizer, VectraConfig, VectraModel

config = replace(VectraConfig.profile("debug"), allow_updates=True).validate()
model = VectraModel.initialize(config)
tokenizer = ByteTokenizer()
first, second, third = tokenizer.encode("abc")
state = model.initial_state(1)
logits, preview = model.forward_sequence([[first, second]], state, return_all_logits=True)
assert logits.shape == (1, 2, 260)
assert model.version == 0 and not state.hidden.any()

logits, state, proposal = model.propose_streaming_step([first], state, [second])
model.apply_update(proposal)
with TemporaryDirectory() as folder:
    checkpoint = Path(folder) / "example.vectra"
    model.save_checkpoint(checkpoint, include_state=True, state=state)
    restored, restored_state = VectraModel.load_checkpoint(checkpoint, return_state=True)
    np.testing.assert_array_equal(state.hidden, restored_state.hidden)
    logits, restored_state, proposal = restored.propose_streaming_step(
        [second], restored_state, [third]
    )
    restored.apply_update(proposal)
    assert restored.version == 2 and np.isfinite(logits).all()
```

Input IDs are shaped `[B]` for a step or `[B,T]` for a sequence. Use matching Boolean masks. PAD is always excluded. Streaming supports a separate `target_mask`. For an explicit trace, pass `return_trace=True` to `forward_step` and submit it immediately to `propose_update` before any intervening commit. Each proposal is tied to its owner and version. Create a new state to reset a session, or call `state.reset(mask)` to reset selected rows in place.

To enable model-integrated APMU, fit the two slices within the model width. Small standalone calls to `vectra.memory.apmu.write` and `read` also allow isolated experiments.

```python
from dataclasses import replace

from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig

memory = MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True)
model = VectraModel.initialize(replace(VectraConfig.profile("debug"), memory=memory))
before = model.initial_state()
_, after, _ = model.forward_step([65], before)
assert after.memory.shape == (1, 4, 4)
assert not before.memory.any() and after.memory.any()
```

## Torch CPU and CUDA

Use `VectraModel.initialize(config, backend="torch", device="cpu")` or `device="cuda:0"`. For compatible tensors, `native=True` uses eager Torch arithmetic for update proposals. Set `backend`, `device` and `return_state=True` explicitly when restoring a checkpoint on Torch. For an existing Torch environment, set `$torchPython` to its executable. The source checkout can be used with its installed Torch dependency as follows.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& $torchPython -m vectra.cli smoke --profile debug --backend torch --device cpu
& $torchPython -m vectra.cli smoke --profile debug --backend torch --device cuda:0
```

The fused C++/CUDA extension is an additional opt-in path. It requires a compatible CUDA Toolkit with NVCC and the SM 6.1 architecture targeted by the current CMake source. Eager Torch CUDA was verified separately. [CUDA build details](NATIVE.md#fused-cuda)

## Build native CPU and AVX2 libraries

Use CMake, Visual Studio C++ Build Tools and Ninja. This is the Windows x64 build used in the verification. The AVX2 dispatch requires processor and operating-system support.

```powershell
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
& (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$ninja = Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$native = [ordered]@{fused = 'stage02_4_speed'; recurrent = 'stage02_4_recurrent'; avx2 = 'stage02_4_avx2'}
foreach ($name in $native.Keys) {
    cmake -S "research/$($native[$name])/native" -B "build/native/$name" -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { throw "Configure failed for $name" }
    cmake --build "build/native/$name"
    if ($LASTEXITCODE) { throw "Build failed for $name" }
}
$env:VECTRA_FUSED_CPU_LIB = (Resolve-Path build/native/fused/vectra_fused_cpu.dll).Path
$env:VECTRA_RECURRENT_CPU_LIB = (Resolve-Path build/native/recurrent/vectra_recurrent_cpu.dll).Path
$env:VECTRA_AVX2_CPU_LIB = (Resolve-Path build/native/avx2/vectra_avx2_cpu.dll).Path
& $python -B scripts/check_release.py --torch-device none
```

C++ Fused and Recurrent use NumPy FP32, while AVX2 also supports eligible FP64 finiteness scans. AVX2 uses the fused path for accelerating FP32 candidates. Remove the corresponding variables to return to the reference operations. Select only libraries built from trusted sources.

## Prepare data and run the byte trainer

Create separate UTF-8 training and validation files with at least twice the batch size in bytes each. Split permitted source material by document, keep a third untouched test set for scientific evaluation, and check duplicate and near-duplicate content across splits. Each input file is limited to 16 MiB. The example creates temporary synthetic files and carries state for 16 real updates of four targets each.

```powershell
& $python -B examples/tiny_byte_training.py
```

Use the command in the corpus guide for your own UTF-8 files. For an interrupted job, repeat it with the same run directory and add `--resume`. Preserve the corpus hashes, full training budget, configuration, NumPy version and thread count. `--stop-after` can simulate an interruption at an absolute step. `--compact` is an opt-in NumPy allocation mode for the sequential trainer. See [corpus notes](CORPORA.md) and [benchmark commands](BENCHMARKS.md).

## Public entry points

| Object | Methods and behavior |
|---|---|
| `VectraConfig`, `MemoryConfig` | Profiles, strict JSON, validation, analytical `estimate` and `preflight`. Import `MemoryConfig` from `vectra.config`. |
| `VectraModel` | `initialize`, `initial_state`, `forward_step`, `forward_sequence`, `extract_features`, `generate`. Generation returns newly generated IDs and a new state. |
| Updates | `propose_update`, `propose_streaming_step`, `apply_update`, `propose_rewire`, `apply_rewire`. |
| Persistence and inspection | `save_checkpoint`, `load_checkpoint`, `parameter_arrays`, `parameter_inventory`, `state_inventory`, `estimate_work`. `load_checkpoint` returns the model by default and optionally the saved state. |
| `ModelState` | `clone`, `reset`, `to`, `arrays`, `nbytes`. Arrays exposed by state belong to the caller. |
| `ByteTokenizer` | `encode`, `decode`, `incremental`, `metadata`. External tokenizers need the configured vocabulary SHA-256 and matching special IDs. |

## Troubleshooting and extending

- **Import fails.** Run `python -m pip show vectra-sdk` with the interpreter used by the example. After moving a script, use its new path under `scripts/`.
- **Wrong device or missing DLL.** Run `doctor` and `scripts/check_release.py` in that interpreter. Check the Torch build and the paths of explicit native libraries. CUDA eager support and NVCC are reported independently.
- **Allocation guard.** Run `inspect-config` for the target profile, device and token count. Use a smaller profile or batch for a smoke test. Budget for retained proposals and explicitly requested logits.
- **Resume fails.** Use the settings recorded in `latest.json` and the same input files. Give new experiments an empty output directory.
- **New research mechanism.** Add it as an explicit configuration or research driver. Compare against the NumPy path with the same masks, inputs and state. Test causal ordering, rejected candidates, atomicity and checkpoint restoration before enabling the mechanism for language experiments.
