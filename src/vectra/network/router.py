"""Causal top-k group selection."""
from ..numerics import epsilon


def route(x, old_state, usage, active, backend, fixed=None):
    """Return [B,G] activation mask and updated usage for valid rows."""
    xp = backend.xp
    groups = x.shape[1]
    if fixed is not None:
        mask = backend.zeros((len(x), groups), backend.boolean)
        mask[:, list(fixed)] = True
    elif active == groups:
        mask = backend.full((len(x), groups), True, backend.boolean)
    else:
        eps = epsilon(x.dtype)
        difference = x - old_state
        energy = xp.sqrt((x*x).mean(axis=-1) + eps)
        novelty = xp.sqrt((difference*difference).mean(axis=-1) + eps)
        score = energy + 0.25*novelty
        if usage is not None:
            score = score + 0.1*xp.clip(active/groups-usage, -1, 1)
        if not backend.finite(score):
            raise ValueError("Non-finite routing score")
        order = backend.stable_top_k(score, active)
        mask = backend.zeros(score.shape, backend.boolean)
        if backend.name == "numpy":
            xp.put_along_axis(mask, order, True, axis=-1)
        else:
            mask.scatter_(1, order, True)
    return mask, None if usage is None else 0.99*usage + 0.01*mask
