"""Verify the SDK and research tests using the current Python environment."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TORCH_DEVICE = "VECTRA_TORCH_SMOKE_DEVICE"


class TestResult(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def native_libraries():
    from vectra.avx2_cpu import KEY as avx2_key, load as load_avx2
    from vectra.learning.fused_candidate import _load as load_fused
    from vectra.network.native_recurrent import KEY as recurrent_key, load as load_recurrent

    loaders = {
        "VECTRA_FUSED_CPU_LIB": lambda path: load_fused("cpu", path),
        recurrent_key: load_recurrent,
        avx2_key: load_avx2,
        "VECTRA_FUSED_CUDA_LIB": lambda path: load_fused("cuda", path),
    }
    result = {}
    for name, load in loaders.items():
        path = os.environ.get(name)
        if not path:
            result[name] = {"status": "not_selected"}
            continue
        try:
            load(path)
        except (AttributeError, OSError, RuntimeError, ValueError) as error:
            result[name] = {"status": "error", "reason": str(error)}
        else:
            result[name] = {"status": "loaded"}
    return result


def avx2_support():
    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            features = import_module(name).__cpu_features__
        except (ImportError, AttributeError):
            continue
        return features.get("AVX2")
    return None


def smoke(backend, device, dtype):
    from vectra import VectraConfig, VectraModel

    config = replace(VectraConfig.profile("debug"), dtype=dtype, allow_updates=True)
    model = VectraModel.initialize(config, backend=backend, device=device)
    logits, state, proposal = model.propose_streaming_step([4], model.initial_state(), [5])
    model.apply_update(proposal)
    if tuple(logits.shape) != (1, config.vocab_size) or model.version != 1 or not model.backend.finite(logits):
        raise RuntimeError("Unexpected shape, numerical output or commit version")
    return {"status": "passed", "shape": list(logits.shape), "state_bytes": state.nbytes(),
            "updates": model.version}


def run_tests(verbose):
    # Historical comparison tests import repository-local research modules.
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestSuite()
    for directory, pattern in (("tests/smoke", "test*.py"),
                               ("tests/future_research", "test*.py"),
                               ("tests/corpus", "test*.py")):
        suite.addTests(unittest.TestLoader().discover(str(ROOT / directory), pattern))
    with redirect_stdout(sys.stderr):
        result = unittest.TextTestRunner(verbosity=2 if verbose else 1, resultclass=TestResult).run(suite)
    return {
        "total": result.testsRun,
        "passed": result.passed,
        "failures": len(result.failures), "errors": len(result.errors),
        "skipped": len(result.skipped),
        "skip_reasons": dict(Counter(reason for _, reason in result.skipped)),
        "skipped_tests": [{"test": test.id(), "reason": reason} for test, reason in result.skipped],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-device", default="auto",
                        help="auto, none, cpu, cuda or cuda:<index>")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"auto|none|cpu|cuda(?::[0-9]+)?", args.torch_device):
        parser.error("invalid Torch device")

    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    report = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import numpy
        from vectra.backend.torch_backend import torch_info
    except ImportError as error:
        report.update(status="FAILED", errors=[str(error)])
        print(json.dumps(report, indent=2))
        return 1

    torch = torch_info()
    try:
        torch_installed_version = version("torch")
    except PackageNotFoundError:
        torch_installed_version = None
    selected = args.torch_device
    if selected == "auto":
        selected = "cuda:0" if torch.get("cuda_available") else "cpu" if torch["available"] else "none"
    if selected == "none":
        os.environ.pop(TORCH_DEVICE, None)
    elif selected == "cuda":
        selected = "cuda:0"
    if selected != "none":
        os.environ[TORCH_DEVICE] = selected

    nvcc = shutil.which("nvcc")
    if not nvcc and "CUDA_PATH" in os.environ:
        compiler = Path(os.environ["CUDA_PATH"]) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        nvcc = str(compiler) if compiler.is_file() else None
    libraries = native_libraries()
    report.update(numpy=numpy.__version__, torch=torch, torch_installed_version=torch_installed_version,
                  torch_cuda_available=bool(torch.get("cuda_available")), torch_test_device=selected,
                  nvcc_available=bool(nvcc), avx2_reported_by_numpy=avx2_support(), native=libraries)
    report["smoke"] = {}
    modes = [("numpy", "cpu", dtype) for dtype in ("float32", "float64")]
    if selected != "none":
        modes.append(("torch", selected, "float32"))
    for backend, device, dtype in modes:
        try:
            outcome = smoke(backend, device, dtype)
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
            outcome = {"status": "error", "reason": str(error)}
        report["smoke"][f"{backend}/{device}/{dtype}"] = outcome

    report["tests"] = tests = run_tests(args.verbose)
    failed = (not tests["passed"] or tests["failures"] or tests["errors"] or
              any(item["status"] == "error" for item in (*libraries.values(), *report["smoke"].values())))
    report["status"] = "FAILED" if failed else "READY_WITH_SKIPS" if tests["skipped"] else "READY"
    print(json.dumps(report, indent=2))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
