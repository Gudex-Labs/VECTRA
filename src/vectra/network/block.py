"""One recurrent block with structured execution and optional trace."""
from dataclasses import dataclass
import math

from .reasoning import next_iteration
from .router import route
from . import native_recurrent
from ..numerics import stable_norm


@dataclass(frozen=True)
class GroupTrace:
    rows: object
    inputs: object
    activation: object


@dataclass(frozen=True)
class BlockTrace:
    groups: tuple
    steps: object
    residual_norm: object


@dataclass
class Work:
    executed_group_rows: int = 0
    active_edges: int = 0
    logical_matmul_flops: int = 0


def block_forward(x, old, usage, groups, neighbors, config, backend, fixed, trace, work):
    """Evaluate valid rows only. All first-iteration recurrent inputs come from old."""
    d = config.d
    batch = len(x)
    shape = (batch, config.groups, d)
    x, old = x.reshape(shape), old.reshape(shape)
    active, usage = route(x, old, usage, config.active_groups, backend, fixed)
    h = backend.clone(old)
    kernel = native_recurrent.selected(backend)
    pending = backend.full((batch,), True, backend.boolean)
    if trace:
        steps = backend.zeros((batch,), backend.int64)
        last_residual = backend.zeros((batch,))
        inputs = [backend.zeros((batch, (len(edges)+1)*d)) if edges else None for edges in neighbors]
    for iteration in range(1, config.max_reason_steps+1):
        residual = backend.zeros((batch,))
        for group_id, (group, edges) in enumerate(zip(groups, neighbors)):
            rows = backend.indices(active[:, group_id] & pending)
            count = len(rows)
            if not count:
                continue
            if kernel is None:
                previous = h[rows, group_id]
                q = backend.concatenate([x[rows, edge] for edge in edges] + [previous], axis=-1)
            else:
                q = native_recurrent.gather(kernel, x, h, rows, edges, group_id)
                previous = q[:, -d:]
            a = q @ group.weight.T + group.bias
            if not backend.finite(a):
                raise ValueError("Non-finite group preactivation")
            updated = backend.xp.tanh(a)
            h[rows, group_id] = updated
            if trace or config.max_reason_steps > 1:
                norm = stable_norm(updated-previous, backend)/math.sqrt(d)
                residual[rows] = backend.xp.maximum(residual[rows], norm)
            if trace:
                inputs[group_id][rows] = q
            if work is not None:
                work.executed_group_rows += count
                work.active_edges += count*len(edges)
                work.logical_matmul_flops += 2*count*d*q.shape[-1]
        if trace:
            steps[pending] = iteration
            last_residual[pending] = residual[pending]
        pending = next_iteration(pending, residual, iteration, config.max_reason_steps, backend)
        if not bool(pending.any()):
            break
    if kernel is None:
        output = backend.clone(x)
        output[active] = x[active] + 0.5*h[active]
    else:
        output = native_recurrent.residual(kernel, x, h, active)
    if trace:
        traces = []
        for group_id in range(config.groups):
            rows = backend.indices(active[:, group_id])
            traces.append(GroupTrace(rows, inputs[group_id][rows], h[rows, group_id]) if len(rows) else None)
        trace = BlockTrace(tuple(traces), steps, last_residual)
    else:
        trace = None
    return output.reshape(batch, config.width), h.reshape(batch, config.width), usage, trace
