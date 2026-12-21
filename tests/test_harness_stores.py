"""Stores: the Store protocol, key checks and MemoryStore."""

from __future__ import annotations

import math
import threading

import pytest

from adapt_agent.harness import MemoryStore, Store
from adapt_agent.harness.stores import MAX_KEY_LENGTH, check_key, decode, encode


def test_a_record_comes_back_as_a_fresh_copy() -> None:
    store = MemoryStore()
    record = {"messages": [{"role": "user", "content": "hi"}], "turns": 1}
    store.put("sessions/a", record)
    record["turns"] = 2  # changing what was put changes nothing kept
    first = store.get("sessions/a")
    assert first == {"messages": [{"role": "user", "content": "hi"}], "turns": 1}
    assert first is not None
    first["messages"].clear()  # nor does changing a copy that came back
    assert store.get("sessions/a") == {"messages": [{"role": "user", "content": "hi"}], "turns": 1}


def test_put_replaces_and_delete_forgets() -> None:
    store = MemoryStore()
    store.put("k", {"v": 1})
    store.put("k", {"v": 2})
    assert store.get("k") == {"v": 2}
    store.delete("k")
    assert store.get("k") is None
    store.delete("k")  # deleting what is not kept is not an error


def test_keys_are_sorted_and_filtered_by_prefix() -> None:
    store = MemoryStore()
    for key in ("sessions/b", "checkpoints/x", "sessions/a"):
        store.put(key, {})
    assert store.keys() == ["checkpoints/x", "sessions/a", "sessions/b"]
    assert store.keys("sessions/") == ["sessions/a", "sessions/b"]


@pytest.mark.parametrize(
    "key",
    [
        "",
        "/abs",
        "trailing/",
        "a//b",
        "../escape",
        "a/../b",
        "a/./b",
        ".",
        "back\\slash",
        "spa ce",
        "nul\x00",
        "x" * (MAX_KEY_LENGTH + 1),
        None,
        3,
    ],
)
def test_a_key_that_could_leave_the_store_is_refused(key: object) -> None:
    with pytest.raises(ValueError):
        check_key(key)
    store = MemoryStore()
    with pytest.raises(ValueError):
        store.put(key, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.get(key)  # type: ignore[arg-type]


def test_ordinary_keys_are_accepted() -> None:
    for key in ("a", "sessions/support-1042", "checkpoints/run_1.v2", "ns:x/y"):
        assert check_key(key) == key


@pytest.mark.parametrize("record", [{"x": {1, 2}}, {"x": object()}, {"x": math.nan}, ["no"]])
def test_a_record_json_cannot_hold_is_refused_when_put(record: object) -> None:
    store = MemoryStore()
    with pytest.raises((TypeError, ValueError)):
        store.put("k", record)  # type: ignore[arg-type]
    assert store.get("k") is None


def test_encode_and_decode_round_trip() -> None:
    record = {"b": [1, "two", None, True], "a": {"nested": 1.5}, "text": "caf\u00e9"}
    assert decode(encode(record)) == record
    with pytest.raises(ValueError):
        decode("[1, 2]")


def test_memory_store_satisfies_the_protocol() -> None:
    assert isinstance(MemoryStore(), Store)


def test_memory_store_is_safe_across_threads() -> None:
    store = MemoryStore()

    def write(n: int) -> None:
        for i in range(50):
            store.put(f"t{n}/{i}", {"i": i})

    threads = [threading.Thread(target=write, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.keys()) == 200
