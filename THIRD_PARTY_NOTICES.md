# Third-party notices

VECTRA uses independently installed dependencies. Their copyright, license and notice files are supplied by their respective distributions.

| Component | Used for | Upstream license or notice |
|---|---|---|
| NumPy | Required array and numerical operations | [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt). Wheel license files also cover components bundled by the wheel vendor. |
| PyTorch | Optional CPU and CUDA execution | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE). See the chosen distribution's LICENSE and NOTICE. |
| CPython and SQLite | Python runtime and local store using the standard `sqlite3` module | [CPython license](https://github.com/python/cpython/blob/main/LICENSE) · [SQLite copyright](https://sqlite.org/copyright.html) |
| NVIDIA CUDA Toolkit | Optional CUDA extension build and runtime | [CUDA Toolkit license](https://docs.nvidia.com/cuda/eula/index.html) |
| GitHub Actions | CI checkout and Python setup | [actions/checkout](https://github.com/actions/checkout/blob/v7.0.1/LICENSE) · [actions/setup-python](https://github.com/actions/setup-python/blob/v7.1.0/LICENSE) |

The CUDA extension uses headers and runtime from a separately installed NVIDIA CUDA Toolkit. Native Windows binaries built locally rely on the compiler runtime. Distribution terms for those tools and binaries must be reviewed when shipping separately built artifacts.

Historical source archives have unconfirmed redistribution terms. They and the historical filter implementation derived from them are held outside this candidate. The research report cites published works for scientific context.
