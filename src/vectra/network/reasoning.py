"""Per-row stopping for repeated computations inside a block."""


def next_iteration(active_rows, residual, iteration, maximum, backend):
    if iteration >= maximum:
        return backend.zeros(active_rows.shape, backend.boolean)
    return active_rows & (residual > 0.05)
