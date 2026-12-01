"""Bounded explicit FIFO or seeded reservoir for opaque local payloads."""
from threading import RLock
import random


class ReplayBuffer:
    def __init__(self, max_examples=256, *, max_item_bytes=65536, max_bytes=16 << 20,
                 mode="fifo", seed=42):
        if (any(type(value) is not int or value <= 0
                for value in (max_examples, max_item_bytes, max_bytes))
                or max_item_bytes > max_bytes or mode not in ("fifo", "reservoir")):
            raise ValueError("Invalid replay limits or mode")
        if mode == "reservoir" and max_item_bytes*max_examples > max_bytes:
            raise ValueError("Reservoir budget must fit K maximum-sized entries")
        self.max_examples = max_examples
        self.max_item_bytes = max_item_bytes
        self.max_bytes = max_bytes
        self.mode = mode
        self._rng = random.Random(seed)
        self._lock = RLock()
        self._examples = []
        self.seen = self.nbytes = 0

    def put(self, payload):
        if not isinstance(payload, bytes) or len(payload) > self.max_item_bytes:
            raise ValueError("Replay payload must be bounded immutable bytes")
        with self._lock:
            self.seen += 1
            if self.mode == "fifo":
                while (len(self._examples) >= self.max_examples
                       or self.nbytes+len(payload) > self.max_bytes):
                    self.nbytes -= len(self._examples.pop(0))
            elif self.seen > self.max_examples:
                index = self._rng.randrange(self.seen)
                if index < self.max_examples:
                    self.nbytes += len(payload)-len(self._examples[index])
                    self._examples[index] = payload
                return
            self._examples.append(payload)
            self.nbytes += len(payload)

    def get(self):
        with self._lock:
            return tuple(self._examples)
