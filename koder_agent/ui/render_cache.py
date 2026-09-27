"""An in-process, two-budget LRU cache of inert styled-text fragment snapshots."""

from __future__ import annotations

import sys
from collections import OrderedDict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

__all__ = ["RenderCache"]

Fragment = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Entry:
    fragments: tuple[Fragment, ...]
    byte_size: int


def _key_bytes(key: Hashable) -> int:
    """Count builtin composite keys without following arbitrary object graphs."""
    pending = [key]
    seen: set[int] = set()
    size = 0
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        size += sys.getsizeof(value)
        if isinstance(value, (tuple, frozenset)):
            pending.extend(value)
    return size


def _snapshot(fragments: Iterable[Fragment]) -> tuple[Fragment, ...]:
    result = []
    for fragment in fragments:
        if not isinstance(fragment, (tuple, list)) or len(fragment) != 2:
            raise TypeError("Each fragment must be a (style, text) pair")
        style, text = fragment
        if not isinstance(style, str) or not isinstance(text, str):
            raise TypeError("Fragment style and text must be strings")
        result.append((str(style), str(text)))
    return tuple(result)


class RenderCache:
    """Cache fragment lists by a caller-owned, stable hashable key.

    The caller supplies all identity/revision/width/capability dimensions. This
    helper does not infer rendering validity or manage section/session lifetime.
    ``get`` returns a fresh list or ``None``; mutating inputs or retrieved lists
    cannot mutate stored tuples of string pairs. ``put``, ``discard`` and
    ``clear`` return ``None``. A put and a successful get promote LRU recency.

    ``byte_size`` conservatively accounts for snapshot tuples, string storage,
    entry records, and keys via ``sys.getsizeof``. Tuple/frozenset keys are walked;
    opaque hashable objects count shallowly. Repeated strings in fragments are
    charged separately, so even empty fragments cost space. This is an explicit
    retained-payload budget, not a process-RSS guarantee; mapping/allocator
    overhead and arbitrary opaque-key referents are outside it. Prefer small,
    immutable keys. Both budgets accept zero to disable retention.

    Oversized entries bypass caching without evicting other keys. An oversized
    replacement removes its old value, never leaving a stale hit. Invalid input
    fails before modifying the cache. This synchronous helper is not a lock or a
    cross-thread coordination mechanism.
    """

    def __init__(self, max_entries: int = 256, max_bytes: int = 2 * 1024 * 1024) -> None:
        for name, value in (("max_entries", max_entries), ("max_bytes", max_bytes)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._byte_size = 0

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def byte_size(self) -> int:
        return self._byte_size

    def get(self, key: Hashable) -> list[Fragment] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return list(entry.fragments)

    def put(self, key: Hashable, fragments: Iterable[Fragment]) -> None:
        hash(key)
        snapshot = _snapshot(fragments)
        size = (
            _key_bytes(key)
            + sys.getsizeof(snapshot)
            + sys.getsizeof(_Entry(snapshot, 0))
            + sys.getsizeof(0)
            + sum(
                sys.getsizeof(fragment) + sum(sys.getsizeof(part) for part in fragment)
                for fragment in snapshot
            )
        )
        self.discard(key)
        if self._max_entries == 0 or size > self._max_bytes:
            return
        self._entries[key] = _Entry(snapshot, size)
        self._byte_size += size
        while len(self._entries) > self._max_entries or self._byte_size > self._max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._byte_size -= evicted.byte_size

    def discard(self, key: Hashable) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._byte_size -= entry.byte_size

    def clear(self) -> None:
        self._entries.clear()
        self._byte_size = 0
