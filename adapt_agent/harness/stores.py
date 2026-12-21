"""Stores: where the harness keeps what outlasts a run.

A store keeps JSON-safe records by key, such as saved sessions and
checkpoints. Anything with the four methods of :class:`Store` will do.
:class:`MemoryStore` keeps them in this process only, for tests and short
jobs.

Every store keeps a record as JSON text and gives back a fresh copy, so a
record is checked to be JSON-safe when it is put, and changing a copy you got
changes nothing kept.

**What a store holds is trusted input.** A saved session's messages go back to
the model as history, and a checkpoint carries a run on from where it stopped.
So keep a store where only your application can write to it.

Keys are short paths such as ``"sessions/support-1042"``: letters, digits and
``. _ - :``, in segments joined by ``/``. A segment cannot be empty, ``.`` or
``..``, so a key can never name a place outside the store. See
:func:`check_key`.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

#: The longest key a store accepts.
MAX_KEY_LENGTH = 200

_SEGMENT = re.compile(r"[A-Za-z0-9._:-]+")


@runtime_checkable
class Store(Protocol):
    """Where records are kept, by key.

    A record is a JSON-safe mapping. :meth:`get` returns a fresh copy each
    time. Implementations check keys with :func:`check_key`, and records with
    :func:`encode`.
    """

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        """Keep ``record`` under ``key``, replacing what was there."""
        ...

    def get(self, key: str) -> dict[str, Any] | None:
        """The record kept under ``key`` (a fresh copy), or ``None``."""
        ...

    def delete(self, key: str) -> None:
        """Forget ``key``. Nothing happens if it is not kept."""
        ...

    def keys(self, prefix: str = "") -> list[str]:
        """The keys kept that start with ``prefix``, sorted."""
        ...


def check_key(key: Any) -> str:
    """Return ``key`` if a store may use it; otherwise raise ``ValueError``.

    A key is one or more segments joined by ``/``. Each segment is made of
    letters, digits and ``. _ - :``, and is not ``.`` or ``..``. So a key
    cannot start or end with ``/``, or climb out of a directory.
    """
    if not isinstance(key, str) or not key:
        raise ValueError(f"a store key must be a non-empty string, not {key!r}")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError(f"a store key must be at most {MAX_KEY_LENGTH} characters long")
    for segment in key.split("/"):
        if not _SEGMENT.fullmatch(segment) or segment in {".", ".."}:
            raise ValueError(
                f"store key {key!r} is not allowed: use letters, digits and '. _ - :' "
                "in segments joined by '/', with no empty, '.' or '..' segment"
            )
    return key


def encode(record: Mapping[str, Any]) -> str:
    """``record`` as the JSON text a store keeps.

    Raises ``TypeError`` for anything but a mapping, and ``TypeError`` or
    ``ValueError`` for a value JSON cannot hold (an object, a set, ``NaN``).
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"a store record must be a mapping, not {type(record).__name__}")
    return json.dumps(dict(record), ensure_ascii=False, allow_nan=False, sort_keys=True)


def decode(text: str) -> dict[str, Any]:
    """A record from the JSON text :func:`encode` wrote."""
    record = json.loads(text)
    if not isinstance(record, dict):
        raise ValueError("a stored record must be a JSON object")
    return record


class MemoryStore:
    """A store in this process's memory, gone when the process ends.

    For tests and short jobs. Safe to use from several threads.
    """

    def __init__(self) -> None:
        self._records: dict[str, str] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"MemoryStore(records={len(self._records)})"

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        text = encode(record)
        with self._lock:
            self._records[check_key(key)] = text

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            text = self._records.get(check_key(key))
        return None if text is None else decode(text)

    def delete(self, key: str) -> None:
        with self._lock:
            self._records.pop(check_key(key), None)

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(key for key in self._records if key.startswith(prefix))


__all__ = ["MAX_KEY_LENGTH", "MemoryStore", "Store", "check_key", "decode", "encode"]
