"""Bounded topology statistics and validated explicit mutation plans."""
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np

from ..numerics import epsilon, finite, floats


@dataclass(frozen=True)
class GroupStatistics:
    observations: int = 0
    last_rewire: int = 0
    cursor: int = 0
    edges: tuple = ()
    candidates: tuple = ()
    candidate_rows: int = 0
    candidate_products: int = 0


@dataclass(frozen=True)
class RewirePlan:
    owner: object
    version: int
    epoch: int
    layer: int
    group: int
    remove: int | None
    add: int | None


class Topology:
    def __init__(self, config):
        self.config = config.validate()
        self._lock = RLock()
        self.version = self.epoch = 0
        self.events = ()
        groups = config.groups
        self.neighbors = tuple(
            tuple(tuple(sorted({j, (j-1) % groups})) for j in range(groups))
            for _ in range(config.layers)
        )
        self.statistics = {}  # allocated lazily on explicitly observed groups

    def observe(self, layer, group, x, delta, weight, previous=None):
        """Propose EMA statistics from [B,G,d] inputs and [B,d] local deltas."""
        self._address(layer, group)
        if self.config.frozen_topology:
            raise ValueError("Topology is frozen")
        edges = self.neighbors[layer][group]
        c = self.config
        dtype = np.dtype(c.dtype)
        floats("x", x, dtype=dtype)
        if x.ndim != 3 or x.shape[1:] != (c.groups, c.d):
            raise ValueError("x must have shape [B,G,d]")
        floats("delta", delta, (len(x), c.d), dtype)
        floats("weight", weight, (c.d, c.d*(len(edges)+1)), dtype)
        old = self.statistics.get((layer, group), GroupStatistics()) if previous is None else previous
        if not len(x):
            return old
        scores, candidates = dict(old.edges), dict(old.candidates)
        for position, source in enumerate(edges):
            block = weight[:, position*c.d:(position+1)*c.d]
            measured = np.abs((delta*(x[:, source] @ block.T)).sum(axis=1)/c.d).mean()
            finite("edge score", measured)
            scores[source] = 0.98*scores.get(source, 0.) + 0.02*float(measured)
        cursor = old.cursor
        measured_rows = products = 0
        for offset in range(c.groups):
            source = (cursor+offset) % c.groups
            if source in edges:
                continue
            measured = np.linalg.norm((delta.T @ x[:, source])/len(x))/c.d
            finite("candidate score", measured)
            candidates[source] = 0.98*candidates.get(source, 0.) + 0.02*float(measured)
            cursor = (source+1) % c.groups
            measured_rows = len(x)
            products = 2*len(x)*c.d*c.d
            break
        return GroupStatistics(old.observations+len(x), old.last_rewire, cursor, tuple(sorted(scores.items())),
                               tuple(sorted(candidates.items())), old.candidate_rows+measured_rows,
                               old.candidate_products+products)

    def _address(self, layer, group):
        if (type(layer) is not int or type(group) is not int or
                not (0 <= layer < self.config.layers and 0 <= group < self.config.groups)):
            raise ValueError("Invalid layer or group")

    def _validate_statistics(self, statistics, neighbors=None):
        """Validate a replacement map before an atomic commit."""
        if not isinstance(statistics, dict) or (self.config.frozen_topology and statistics):
            raise ValueError("Invalid topology statistics map")
        neighbors = self.neighbors if neighbors is None else neighbors
        for (layer, group), stats in statistics.items():
            self._address(layer, group)
            if not isinstance(stats, GroupStatistics):
                raise ValueError("Invalid topology statistic")
            integer_values = (stats.observations, stats.last_rewire, stats.cursor,
                              stats.candidate_rows, stats.candidate_products)
            if (any(type(value) is not int or value < 0 for value in integer_values)
                    or stats.last_rewire > stats.observations
                    or stats.cursor >= self.config.groups or stats.candidate_rows > stats.observations
                    or stats.candidate_products != 2*stats.candidate_rows*self.config.d**2):
                raise ValueError("Invalid topology observation counters")
            edges = set(neighbors[layer][group])
            for pairs, allowed in ((stats.edges, edges),
                                   (stats.candidates, set(range(self.config.groups)) - edges)):
                seen = set()
                for source, value in pairs:
                    if (type(source) is not int or source not in allowed or source in seen
                            or type(value) not in (int, float) or not np.isfinite(value) or value < 0):
                        raise ValueError("Invalid topology score")
                    seen.add(source)

    def record_observations(self, layer, group, x, delta, weight):
        """Standalone manual statistics update. Model users use a model proposal."""
        with self._lock:
            stats = self.observe(layer, group, x, delta, weight)
            self.statistics[(layer, group)] = stats
            self.epoch += 1
            return stats

    def propose_rewire(self, layer, group, action="swap"):
        """Return a plan if the target qualifies under the specified heuristic."""
        with self._lock:
            self._address(layer, group)
            if action not in ("swap", "grow", "prune"):
                raise ValueError("Unknown rewire action")
            if self.config.frozen_topology:
                return None
            edges = self.neighbors[layer][group]
            stats = self.statistics.get((layer, group), GroupStatistics())
            if stats.observations < 128 or stats.observations-stats.last_rewire < 128:
                return None
            removable = [source for source in edges if source != group]
            scores = dict(stats.edges)
            weak = min(removable, key=lambda k: (scores.get(k, 0.), k)) if removable else None
            candidates = dict(stats.candidates)
            best = min(candidates, key=lambda k: (-candidates[k], k)) if candidates else None
            if action == "swap" and weak is None:
                return None
            if action == "grow" and len(edges) >= min(4, self.config.groups):
                return None
            if action == "prune" and weak is None:
                return None
            # All three optional actions require evidence from the same candidate test.
            baseline = scores.get(weak, 0.)
            if (best is None or candidates[best] <= 1e-5
                    or candidates[best] <= 1.5*max(baseline, epsilon(self.config.dtype))):
                return None
            return RewirePlan(self, self.version, self.epoch, layer, group,
                              weak if action != "grow" else None, best if action != "prune" else None)

    def _validate_plan(self, plan):
        if (not isinstance(plan, RewirePlan) or plan.owner is not self or plan.version != self.version
                or plan.epoch != self.epoch or self.config.frozen_topology
                or (plan.remove is None and plan.add is None)):
            raise ValueError("Disabled, foreign or stale rewire plan")
        self._address(plan.layer, plan.group)
        old = self.neighbors[plan.layer][plan.group]
        action = "grow" if plan.remove is None else ("prune" if plan.add is None else "swap")
        if plan != self.propose_rewire(plan.layer, plan.group, action):
            raise ValueError("Rewire plan no longer qualifies")
        edges = set(old)
        if plan.remove is not None:
            if plan.remove == plan.group or plan.remove not in edges:
                raise ValueError("Cannot remove diagonal or missing edge")
            edges.remove(plan.remove)
        if plan.add is not None:
            if not 0 <= plan.add < self.config.groups or plan.add in old:
                raise ValueError("Cannot add duplicate or invalid edge")
            edges.add(plan.add)
        if not 1 <= len(edges) <= min(4, self.config.groups):
            raise ValueError("Invalid degree")
        return tuple(sorted(edges))

    def apply_rewire(self, plan):
        with self._lock:
            edges = self._validate_plan(plan)
            layer = list(self.neighbors[plan.layer])
            layer[plan.group] = edges
            rows = list(self.neighbors)
            rows[plan.layer] = tuple(layer)
            key = (plan.layer, plan.group)
            previous = self.statistics[key]
            edge_scores = dict(previous.edges)
            stats = replace(previous, last_rewire=previous.observations,
                            edges=tuple((source, edge_scores.get(source, 0.)) for source in edges),
                            candidates=tuple(pair for pair in previous.candidates if pair[0] not in edges))
            events = (*self.events[-255:], (self.version+1, plan.layer, plan.group, plan.remove, plan.add))
            self.statistics[key] = stats
            self.neighbors = tuple(rows)
            self.version += 1
            self.epoch += 1
            self.events = events
            return edges
