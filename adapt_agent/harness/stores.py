"""Stores: where the harness keeps what outlasts a run.

A store keeps JSON-safe records by key, such as saved sessions and
checkpoints. Anything with the four methods of :class:`Store` will do.
:class:`MemoryStore` keeps them in this process only, for tests and short
jobs; :class:`FileStore` keeps each in a JSON file under a directory, and
:class:`SQLiteStore` in a table of an SQLite database.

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

import contextlib
import json
import math
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import sqlite3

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


def json_copy(value: Any, where: str = "value") -> Any:
    """A fresh copy of ``value``, which must be exactly what JSON holds.

    That is ``None``, ``bool``, ``int``, a finite ``float``, ``str``, and
    lists and dicts (with string keys) of those, so the copy comes back from a
    save and a load unchanged. Anything else -- an object, a tuple, a set, a
    subclass of one of these types -- raises ``TypeError``, and ``NaN`` or an
    infinity raises ``ValueError``. ``where`` names ``value`` in the message,
    which gives the place and the type of what was refused, never its value.

    Each list and dict is read from a snapshot (one copy, made at once), so
    another thread changing it meanwhile cannot break the copy part-way.
    """
    kind = type(value)
    if value is None or kind is bool or kind is int or kind is str:
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError(f"{where} is not a finite number, which JSON cannot hold")
        return value
    if kind is list:
        return [json_copy(item, f"{where}[{place}]") for place, item in enumerate(list(value))]
    if kind is dict:
        copied: dict[str, Any] = {}
        for name, item in dict(value).items():
            if type(name) is not str:
                raise TypeError(f"{where} has a {type(name).__name__} key; JSON keys are strings")
            copied[name] = json_copy(item, f"{where}[{name!r}]")
        return copied
    raise TypeError(f"{where} is a {kind.__name__}, which JSON cannot hold")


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


# -- FileStore ------------------------------------------------------------------------

#: The characters a key segment keeps as they are in a file name. Every other
#: character a key may hold (capitals, ``.`` and ``:``) is written as ``~`` and
#: its two hex digits, so names differ on file systems that ignore case, no
#: name is hidden or ends in a dot, and none holds a colon (which Windows
#: reads as a stream).
_PLAIN = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
_HEX = frozenset("0123456789abcdef")
#: Names Windows keeps for devices, whatever follows them.
_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(10)), *(f"lpt{n}" for n in range(10))}
)
_SUFFIX = ".json"
#: The longest file name the common file systems allow.
_MAX_NAME = 255
#: Opening a record never follows a link (where the system can refuse one).
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _is_junction(entry: os.DirEntry[str]) -> bool:
    """Whether ``entry`` is a Windows junction (Python 3.12 and later can tell)."""
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction()) if is_junction is not None else False


def _file_name(segment: str) -> str:
    """The file or directory name for one key segment (see :data:`_PLAIN`)."""
    name = "".join(c if c in _PLAIN else f"~{ord(c):02x}" for c in segment)
    if name in _DEVICES:
        name = f"~{ord(name[0]):02x}{name[1:]}"
    return name


def _segment(name: str) -> str | None:
    """The key segment :func:`_file_name` turns into ``name``; ``None`` for a
    name it never writes (a temporary file, or anything else in the directory)."""
    out: list[str] = []
    place = 0
    while place < len(name):
        char = name[place]
        if char == "~":
            code = name[place + 1 : place + 3]
            if len(code) != 2 or not set(code) <= _HEX:
                return None
            out.append(chr(int(code, 16)))
            place += 3
        elif char in _PLAIN:
            out.append(char)
            place += 1
        else:
            return None
    segment = "".join(out)
    return segment if segment and _file_name(segment) == name else None


class FileStore:
    """A store that keeps each record as a JSON file under ``directory``.

    The directory is made if it does not exist, readable by its owner only, as
    is every directory and file the store makes: a record can hold personal
    data. A key's segments are its path: ``"sessions/support-1042"`` is
    ``sessions/support-1042.json``. Capitals, ``.`` and ``:`` are written as
    ``~`` and two hex digits (``Desk.v2`` is ``~44esk~2ev2.json``), so keys
    that differ only in case stay apart where the file system ignores case.

    A key can never reach outside the directory. It is checked with
    :func:`check_key`, and its path must resolve to itself: a path that passes
    through a link (a symbolic link or a junction) inside the directory is
    refused with ``ValueError``, whether to read, write or delete. A key whose
    file name would be too long for the file system (only a long key with many
    capitals, dots or colons) is refused the same way.

    A record is written in full to a temporary file beside its own, flushed to
    disk and then moved into place, so a write that fails part-way leaves the
    record as it was, and a reader never sees half of one. :meth:`keys` lists
    only the records the store wrote. Safe to use from several threads and
    processes; when two write the same key at once, the last to finish wins.
    """

    def __init__(self, directory: str | os.PathLike[str]):
        self._directory = os.fspath(directory)
        os.makedirs(self._directory, mode=0o700, exist_ok=True)
        #: The directory, resolved once: every path the store uses is under it.
        self._root = os.path.realpath(self._directory)

    def __repr__(self) -> str:
        return f"FileStore({self._directory!r})"

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        text = encode(record)
        path = self._path(key)
        parent = os.path.dirname(path)
        self._make_directories(parent)
        self._check(key, path)  # again, now that its directories exist
        handle, temporary = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=parent)  # mode 0o600
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        try:
            # No link is followed here either, should one appear after the check.
            handle = os.open(path, os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_BINARY", 0))
        except (FileNotFoundError, NotADirectoryError):
            return None
        with os.fdopen(handle, encoding="utf-8") as file:
            return decode(file.read())

    def delete(self, key: str) -> None:
        path = self._path(key)
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            os.unlink(path)

    def keys(self, prefix: str = "") -> list[str]:
        head = prefix.rpartition("/")[0]
        parts: list[str] = []
        start = self._root
        if head:
            # Only the directory the prefix names can hold its keys.
            try:
                check_key(head)
            except ValueError:
                return []  # no key starts with it
            parts = head.split("/")
            start = os.path.join(self._root, *(_file_name(part) for part in parts))
            if os.path.realpath(start) != start:
                return []  # through a link: not this store's
        found: list[str] = []
        self._walk(start, parts, found)
        return sorted(key for key in found if key.startswith(prefix))

    # -- paths ------------------------------------------------------------------------

    def _path(self, key: str) -> str:
        """The file for ``key``, checked (see the class docs)."""
        names = [_file_name(segment) for segment in check_key(key).split("/")]
        names[-1] += _SUFFIX
        if any(len(name) > _MAX_NAME for name in names):
            raise ValueError(f"store key {key!r} is too long for a file name in {self!r}")
        path = os.path.join(self._root, *names)
        self._check(key, path)
        return path

    def _check(self, key: str, path: str) -> None:
        """Refuse ``path`` unless it resolves to itself, inside the directory."""
        resolved = os.path.realpath(path)
        if resolved != path or os.path.commonpath([self._root, resolved]) != self._root:
            raise ValueError(
                f"store key {key!r} leads outside {self!r}'s directory, or through a link in it"
            )

    def _make_directories(self, directory: str) -> None:
        """Make ``directory`` and those above it, up to the store's, owner-only.

        Each that exists already must be a directory, not a link to one, so
        nothing is made outside the store's directory.
        """
        relative = os.path.relpath(directory, self._root)
        current = self._root
        for name in [] if relative == os.curdir else relative.split(os.sep):
            current = os.path.join(current, name)
            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                if os.path.islink(current) or not os.path.isdir(current):
                    raise ValueError(f"{current!r} is not a directory of {self!r}") from None

    def _walk(self, directory: str, parts: list[str], found: list[str]) -> None:
        """Add to ``found`` the keys of the records under ``directory``, whose
        key segments are ``parts``. Links are not followed, and a name the
        store never writes is passed over."""
        try:
            entries = list(os.scandir(directory))
        except (FileNotFoundError, NotADirectoryError):
            return
        for entry in entries:
            if entry.is_symlink() or _is_junction(entry):
                continue
            if entry.is_dir(follow_symlinks=False):
                segment = _segment(entry.name)
                if segment is not None and len("/".join(parts)) < MAX_KEY_LENGTH:
                    self._walk(entry.path, [*parts, segment], found)
            elif entry.is_file(follow_symlinks=False) and entry.name.endswith(_SUFFIX):
                segment = _segment(entry.name[: -len(_SUFFIX)])
                if segment is not None:
                    key = "/".join([*parts, segment])
                    if len(key) <= MAX_KEY_LENGTH:
                        found.append(key)


# -- SQLiteStore ----------------------------------------------------------------------

#: The one table an :class:`SQLiteStore` keeps its records in.
TABLE = "adapt_agent_records"


class SQLiteStore:
    """A store that keeps records in one table of an SQLite database at ``path``.

    It uses the standard library's :mod:`sqlite3`. A new database file is made
    readable by its owner only (SQLite gives its journal the same mode). The
    records are in the table ``adapt_agent_records``, made if it is not there,
    so the database may hold tables of your own too. ``":memory:"`` keeps the
    records in this process only.

    Each write is its own transaction, so it is kept whole or not at all. One
    store is safe to use from several threads, and several processes may open
    the same file (SQLite locks it while a write is made). Call :meth:`close`
    when done, or use the store as a context manager.
    """

    def __init__(self, path: str | os.PathLike[str]):
        import sqlite3  # here, so importing the harness stays light

        self._path = os.fspath(path)
        if self._path != ":memory:":
            _make_owner_only(self._path)
        self._lock = threading.Lock()
        # One connection, used under the lock, from whichever thread calls.
        self._connection: sqlite3.Connection = sqlite3.connect(
            self._path, check_same_thread=False, isolation_level=None
        )
        with self._lock:
            self._connection.execute(
                f"CREATE TABLE IF NOT EXISTS {TABLE} "
                "(key TEXT PRIMARY KEY NOT NULL, record TEXT NOT NULL) WITHOUT ROWID"
            )

    def __repr__(self) -> str:
        return f"SQLiteStore({self._path!r})"

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the database. The store cannot be used afterwards."""
        with self._lock:
            self._connection.close()

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        text = encode(record)
        key = check_key(key)
        with self._lock:
            self._connection.execute(
                f"INSERT OR REPLACE INTO {TABLE} (key, record) VALUES (?, ?)", (key, text)
            )

    def get(self, key: str) -> dict[str, Any] | None:
        key = check_key(key)
        with self._lock:
            row = self._connection.execute(
                f"SELECT record FROM {TABLE} WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else decode(row[0])

    def delete(self, key: str) -> None:
        key = check_key(key)
        with self._lock:
            self._connection.execute(f"DELETE FROM {TABLE} WHERE key = ?", (key,))

    def keys(self, prefix: str = "") -> list[str]:
        # Compared as text, never with LIKE or GLOB: "_" and "%" may be in a
        # prefix, and are not wildcards here.
        with self._lock:
            rows = self._connection.execute(
                f"SELECT key FROM {TABLE} WHERE key >= ? AND substr(key, 1, ?) = ?",
                (prefix, len(prefix), prefix),
            ).fetchall()
        return sorted(key for (key,) in rows if key.startswith(prefix))


def _make_owner_only(path: str) -> None:
    """Make an empty file at ``path``, readable by its owner only, unless there
    is one already: SQLite takes an empty file as a new database."""
    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    os.close(handle)


__all__ = [
    "MAX_KEY_LENGTH",
    "FileStore",
    "MemoryStore",
    "SQLiteStore",
    "Store",
    "check_key",
    "decode",
    "encode",
    "json_copy",
]
