"""Time a short synthetic training loop with optional native CPU libraries."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from dataclasses import replace
from time import perf_counter

import numpy as np
from vectra import VectraConfig, VectraModel


def main():
    config = replace(VectraConfig.profile("small"), width=320, batch_size=4, allow_updates=True)
    model = VectraModel.initialize(config)
    state = model.initial_state()
    ids = np.random.default_rng(43).integers(4, config.vocab_size, size=(10, config.batch_size))
    elapsed = 0
    for step, (current, targets) in enumerate(zip(ids[:-1], ids[1:])):
        start = perf_counter()
        logits, state, proposal = model.propose_streaming_step(current, state, targets)
        model.apply_update(proposal)
        if step:
            elapsed += perf_counter() - start
        assert np.isfinite(logits).all()
    assert model.version == 9
    print(f"{8 * config.batch_size / elapsed:.2f} synthetic IDs/s across eight timed updates")
    selected = [name for name in ("VECTRA_FUSED_CPU_LIB", "VECTRA_RECURRENT_CPU_LIB",
                                  "VECTRA_AVX2_CPU_LIB") if os.environ.get(name)]
    if selected:
        print("Selected native libraries:", ", ".join(selected))


if __name__ == "__main__":
    main()
