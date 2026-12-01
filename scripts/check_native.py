"""Build the optional CPU libraries and run the SDK checks."""
import argparse
import ctypes
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "fused": ("stage02_4_speed", "VECTRA_FUSED_CPU_LIB"),
    "recurrent": ("stage02_4_recurrent", "VECTRA_RECURRENT_CPU_LIB"),
    "avx2": ("stage02_4_avx2", "VECTRA_AVX2_CPU_LIB"),
}


def build(name, stage, args):
    directory = ROOT / "build" / "native" / name
    source = ROOT / "research" / stage / "native"
    configure = ["cmake", "-S", str(source), "-B", str(directory), "-DCMAKE_BUILD_TYPE=Release"]
    if args.generator:
        configure.extend(["-G", args.generator])
    if args.make_program:
        configure.append(f"-DCMAKE_MAKE_PROGRAM={args.make_program}")
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", str(directory), "--config", "Release"], check=True)
    if os.name == "nt":
        filename = f"vectra_{name}_cpu.dll"
    else:
        suffix = "dylib" if sys.platform == "darwin" else "so"
        filename = f"libvectra_{name}_cpu.{suffix}"
    for library in (directory / "Release" / filename, directory / filename):
        if library.is_file():
            return library
    raise FileNotFoundError(f"Build succeeded but {filename} is missing in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", help="CMake generator, for example Ninja")
    parser.add_argument("--make-program", help="Optional path to the generator executable")
    parser.add_argument("--torch-device", default="none")
    args = parser.parse_args()
    env = os.environ.copy()
    for name, (stage, variable) in TARGETS.items():
        env.pop(variable, None)
        if name == "avx2" and platform.machine().lower() not in {"amd64", "x86_64", "i386", "i686", "x86"}:
            print("AVX2 skipped: architecture is outside x86", flush=True)
            continue
        library = build(name, stage, args)
        if name == "avx2" and ctypes.CDLL(str(library)).vectra_avx2_available() != 1:
            print("AVX2 skipped: CPU or operating system support is unavailable", flush=True)
            continue
        env[variable] = str(library)
    check = ROOT / "scripts" / "check_release.py"
    result = subprocess.run([sys.executable, "-B", str(check), "--torch-device", args.torch_device], env=env)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
