"""Causal deterministic bank updated after the current APMU write."""
from ..numerics import epsilon, normalize, stable_norm


class ProtectionDomainError(ValueError):
    """A query exceeds the normalized input domain."""


def update_bank(anchors, usage, query, backend):
    """Return new [B,d_k,r_p] anchors and [B,r_p] usage for valid queries."""
    xp = backend.xp
    result = backend.clone(anchors)
    next_usage = backend.clone(usage)
    norms = stable_norm(query, backend)
    eps = epsilon(query.dtype)
    tolerance = 8*xp.finfo(query.dtype).eps
    # Subunit queries arise when the raw input norm is below epsilon.
    # Do not promote weak directions to protected unit anchors.
    if bool((norms > 1+tolerance).any()):
        raise ProtectionDomainError("Protection query exceeds unit norm")
    eligible = (norms >= 1-tolerance) & (norms > eps)
    if not bool(eligible.any()):
        return result, next_usage
    for row in range(len(query)):
        if not bool(eligible[row]):
            continue
        next_usage[row] *= 0.99
        a, q = result[row], query[row]
        similarity = q @ a
        best = int(xp.argmax(xp.abs(similarity)))
        if bool(xp.abs(similarity[best]) >= 0.8):
            a[:, best] = normalize(0.95*a[:, best] + 0.05*xp.sign(similarity[best])*q, backend)
            next_usage[row, best] += 1
        else:
            empty = backend.indices(~(a != 0).any(axis=0))
            slot = int(empty[0]) if len(empty) else int(xp.argmin(usage[row]))
            a[:, slot] = q
            next_usage[row, slot] = 1
    return result, next_usage
