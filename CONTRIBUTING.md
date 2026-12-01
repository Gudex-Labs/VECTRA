# Contributing

VECTRA is a research SDK maintained by Gudex. For questions about the experiments, use the issue templates. For security reports, use the contact in [SECURITY.md](SECURITY.md).

1. Install the SDK locally with `python -m pip install -e .`.
2. Run `python -B scripts/check_release.py --torch-device none`.
3. In a proposed change, describe the mechanism, exact reproduction steps, expected and actual behavior, and tests run. For benchmarks, include configuration, dataset or generator, seed, backend, device, dtype, timed scope and repetitions.

Keep numerical guards and atomic update semantics intact. For changes to math or an optional backend, demonstrate agreement with the NumPy reference within appropriate tolerances. Use synthetic fixtures or cite how independently obtainable data was prepared. Keep secrets, personal data, checkpoints and local reports out of contributions. Include attribution and license terms for any third-party content you are authorized to share.
