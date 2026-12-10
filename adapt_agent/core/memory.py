"""Memory systems for LLM agents."""

from __future__ import annotations

import heapq
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
from typing import Any, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])


def _locked(method: _F) -> _F:
    """Run a :class:`MemorySystem` method under the instance lock."""

    @wraps(method)
    def wrapper(self: MemorySystem, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return cast(_F, wrapper)


class MemorySystem:
    """Manages memory and context for LLM agents.

    Provides short-term and long-term memory storage, retrieval,
    and management for agent interactions.
    """

    def __init__(
        self,
        short_term_capacity: int = 100,
        long_term_capacity: int = 10000,
    ):
        """Initialize the MemorySystem.

        Args:
            short_term_capacity: Maximum items in short-term memory
            long_term_capacity: Maximum items in long-term memory
        """
        if short_term_capacity < 0 or long_term_capacity < 0:
            raise ValueError("Memory capacities must not be negative")
        self.short_term_capacity = short_term_capacity
        self.long_term_capacity = long_term_capacity
        # Guards both stores: a search iterating while another thread stores
        # raises ``RuntimeError: deque mutated during iteration``.
        self._lock = threading.RLock()

        # Short-term memory is a FIFO ring buffer: a deque with maxlen evicts
        # the oldest item in O(1) on append instead of the O(N) ``list.pop(0)``.
        self._short_term_memory: deque[dict[str, Any]] = deque(maxlen=short_term_capacity)
        # Long-term memory is keyed, so an upsert or a retrieve is one dict
        # lookup rather than a scan of up to ``long_term_capacity`` items.
        # Insertion order is the order the keys were first stored.
        self._long_term: dict[str, dict[str, Any]] = {}
        # Eviction candidates as ``(access_count, sequence, key)``. Entries are
        # never updated in place: a bumped count pushes a fresh entry and the
        # old one is recognised as stale (and dropped) when it surfaces.
        self._eviction_heap: list[tuple[int, int, str]] = []
        self._sequence = 0
        self._metadata: dict[str, Any] = {}

    @property
    def _long_term_memory(self) -> list[dict[str, Any]]:
        """The long-term items in insertion order (a snapshot list)."""
        return list(self._long_term.values())

    def _bump(self, item: dict[str, Any], *, long_term: bool) -> None:
        """Count one access of ``item``."""
        item["access_count"] += 1
        if long_term:
            self._note_count(item)

    def _note_count(self, item: dict[str, Any]) -> None:
        """Record a long-term item's current count as an eviction candidate."""
        heapq.heappush(self._eviction_heap, (item["access_count"], item["_seq"], item["key"]))
        # Stale entries are only shed as they surface; rebuild before they can
        # outnumber the live ones by more than a constant factor.
        if len(self._eviction_heap) > 4 * len(self._long_term) + 64:
            self._eviction_heap = [
                (entry["access_count"], entry["_seq"], key)
                for key, entry in self._long_term.items()
            ]
            heapq.heapify(self._eviction_heap)

    def _evict_least_accessed(self) -> None:
        """Drop the least-accessed long-term item (the oldest such, on a tie)."""
        while self._eviction_heap:
            count, seq, key = heapq.heappop(self._eviction_heap)
            item = self._long_term.get(key)
            if item is not None and item["_seq"] == seq and item["access_count"] == count:
                del self._long_term[key]
                return

    @_locked
    def store_short_term(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store an item in short-term memory.

        Args:
            key: Key for the memory item
            value: Value to store
            metadata: Optional metadata
        """
        memory_item = {
            "key": key,
            "value": value,
            "search_value": str(value).lower(),  # ⚡ Bolt: Pre-compute for faster search
            "metadata": metadata or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "access_count": 0,
        }

        # deque(maxlen=...) evicts the oldest item automatically on overflow.
        self._short_term_memory.append(memory_item)

    @_locked
    def store_long_term(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
        access_count: int = 0,
    ) -> None:
        """Store an item in long-term memory.

        Long-term storage is upsert-by-key: storing an existing key updates
        the stored value/metadata in place (and keeps the higher access count)
        rather than appending a duplicate entry. This prevents the same key
        accumulating across repeated consolidations.

        Args:
            key: Key for the memory item
            value: Value to store
            metadata: Optional metadata
            access_count: Initial access count to seed the item with. Used when
                consolidating a short-term item so the count that earned
                consolidation is carried over instead of reset to 0.
        """
        # Upsert: if the key already exists, update it in place.
        existing = self._long_term.get(key)
        if existing is not None:
            existing["value"] = value
            existing["search_value"] = str(value).lower()  # ⚡ Bolt: Update pre-computed string
            if metadata is not None:
                existing["metadata"] = metadata
            # Preserve the strongest signal of importance.
            if access_count > existing["access_count"]:
                existing["access_count"] = access_count
                self._note_count(existing)
            existing["timestamp"] = datetime.now(timezone.utc).isoformat()
            return

        memory_item = {
            "key": key,
            "value": value,
            "search_value": str(value).lower(),  # ⚡ Bolt: Pre-compute for faster search
            "metadata": metadata or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "access_count": access_count,
            "_seq": self._sequence,
        }
        self._sequence += 1

        self._long_term[key] = memory_item
        self._note_count(memory_item)

        # Maintain capacity by evicting the least-accessed item.
        if len(self._long_term) > self.long_term_capacity:
            self._evict_least_accessed()

    @_locked
    def retrieve(
        self,
        key: str,
        from_long_term: bool = False,
    ) -> Any | None:
        """Retrieve an item from memory.

        Args:
            key: Key of the item to retrieve
            from_long_term: Whether to search long-term memory

        Returns:
            Retrieved value or None if not found
        """
        if from_long_term:
            found = self._long_term.get(key)
            if found is None:
                return None
            self._bump(found, long_term=True)
            found["last_accessed"] = datetime.now(timezone.utc).isoformat()
            return found["value"]

        for item in reversed(self._short_term_memory):
            if item["key"] == key:
                item["access_count"] += 1
                item["last_accessed"] = datetime.now(timezone.utc).isoformat()
                return item["value"]

        return None

    @_locked
    def search(
        self,
        query: str,
        from_long_term: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memory for items matching a query.

        Args:
            query: Search query
            from_long_term: Whether to search long-term memory
            limit: Maximum number of results

        Returns:
            Matching memory items, newest first. Each is a *copy* of the stored
            record (the ``value`` and ``metadata`` objects themselves are
            shared), so editing a result does not edit the memory.

            A match counts as an access (it is what earns an item
            consolidation and spares it eviction) -- except under an empty or
            whitespace-only ``query``. The empty query matches every item and
            is a listing; a whitespace-only one is matched like any other
            substring, so it returns the items whose text contains that exact
            whitespace (a single space matches most prose, a tab very
            little). Neither is evidence that any one item was wanted, so
            neither counts as an access.
        """
        memory: Any = self._long_term.values() if from_long_term else self._short_term_memory
        if limit <= 0:
            return []

        results = []
        counts = bool(query.strip())
        # ⚡ Bolt: Cache query.lower() outside the loop to avoid redundant string allocations and conversions
        query_lower = query.lower()
        for item in reversed(memory):
            # Simple substring search (can be enhanced with semantic search)
            search_target = item.get("search_value", str(item["value"]).lower())
            if query_lower in search_target:
                if counts:
                    self._bump(item, long_term=from_long_term)
                results.append({k: v for k, v in item.items() if k != "_seq"})
                if len(results) >= limit:
                    break

        return results

    @_locked
    def consolidate(self) -> int:
        """Consolidate short-term memory into long-term memory.

        Moves frequently accessed short-term memories to long-term storage,
        carrying over each item's access count so the signal that earned
        consolidation is preserved (and upsert-by-key avoids duplicates).

        Returns:
            Number of items consolidated
        """
        # Find frequently accessed items
        threshold = 3  # Access count threshold
        consolidated = 0
        new_short_term: deque[dict[str, Any]] = deque(maxlen=self.short_term_capacity)

        # ⚡ Bolt: Replace O(N²) list.remove() in a loop with O(N) list comprehension/rebuilding
        for item in self._short_term_memory:
            if item["access_count"] >= threshold:
                # SECURITY: Use store_long_term instead of append to enforce capacity limits (DoS prevention)
                self.store_long_term(
                    item["key"],
                    item["value"],
                    item.get("metadata"),
                    access_count=item["access_count"],
                )
                consolidated += 1
            else:
                new_short_term.append(item)

        self._short_term_memory = new_short_term

        return consolidated

    @_locked
    def clear_short_term(self) -> None:
        """Clear all short-term memory."""
        self._short_term_memory.clear()

    @_locked
    def clear_long_term(self) -> None:
        """Clear all long-term memory."""
        self._long_term.clear()
        self._eviction_heap.clear()

    @_locked
    def get_stats(self) -> dict[str, Any]:
        """Get memory statistics.

        Returns:
            Dictionary of memory statistics
        """
        return {
            "short_term_count": len(self._short_term_memory),
            "short_term_capacity": self.short_term_capacity,
            "long_term_count": len(self._long_term),
            "long_term_capacity": self.long_term_capacity,
            "total_items": len(self._short_term_memory) + len(self._long_term),
        }
