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

**Replacing a record only if it is unchanged.** The three stores here also
have ``swap(key, expected, record)``: it replaces what is kept under ``key``
with ``record`` only if what is kept is still ``expected``, and says whether it
did. A resume uses it to take up a checkpoint once (see
:mod:`adapt_agent.harness.resume`). Of two swaps from the same ``expected`` at
once, at most one succeeds: within one process for a :class:`MemoryStore`, and
across processes too for a :class:`FileStore` on a local file system and an
:class:`SQLiteStore` (see :func:`swap`). A store of your own may offer it too;
without it, :func:`swap` reads, compares and writes, which is not atomic.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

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


def swap(store: Store, key: str, expected: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Replace the record ``store`` keeps under ``key`` with ``record``, only
    if what it keeps there is still ``expected``; return whether it did.

    Records are compared as the JSON text :func:`encode` makes of them. A store
    with a ``swap(key, expected, record)`` method of its own is asked to do it,
    and it succeeds only if that returns ``True``:

    * :class:`MemoryStore`: under its lock, so of two swaps from the same
      ``expected`` at once, one succeeds (it keeps records in one process only).
    * :class:`FileStore`: under the store's write lock, which every write
      takes, so of two swaps at once, in one process or several on the same
      local file system, one succeeds, and a put or delete of the record
      meanwhile waits for it.
    * :class:`SQLiteStore`: one ``UPDATE`` that matches the record kept, so of
      two swaps at once, in one process or several using the same database
      file, one succeeds.

    Any other store is read, compared and written, which is not atomic: two
    swaps at the same moment may both succeed.
    """
    method = getattr(store, "swap", None)
    if callable(method):
        return method(key, expected, record) is True
    kept = store.get(key)
    if kept is None or encode(kept) != encode(expected):
        return False
    store.put(key, record)
    return True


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

    def swap(self, key: str, expected: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
        """Replace the record under ``key`` with ``record`` only if it is still
        ``expected``, under the store's lock; return whether it did (see
        :func:`swap`)."""
        want, text = encode(expected), encode(record)
        key = check_key(key)
        with self._lock:
            if self._records.get(key) != want:
                return False
            self._records[key] = text
        return True


# -- FileStore ------------------------------------------------------------------------

#: The characters a key segment keeps as they are in a file name (see :func:`file_name`).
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


#: Whether the system refuses to move, remove or open a file another thread or process has open.
_SHARING_VIOLATIONS = sys.platform == "win32"
#: How long, in seconds, a file operation tries again (see :func:`patiently`).
_PATIENCE = 5.0
#: The file a :class:`FileStore` locks for each write; no record's file name starts with a dot.
_LOCK = ".lock"

_T = TypeVar("_T")


def patiently(action: Callable[..., _T], *args: Any) -> _T:
    """``action(*args)``; where the system refuses it with ``PermissionError``
    because another thread or process has the file open (Windows), tried
    again for up to :data:`_PATIENCE` seconds. A reader holds a record only
    briefly, so one of the tries succeeds."""
    if not _SHARING_VIOLATIONS:
        return action(*args)
    delay = 0.001
    deadline = time.monotonic() + _PATIENCE
    while True:
        try:
            return action(*args)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 0.05)


if sys.platform == "win32":
    import errno
    import msvcrt

    def lock_file(handle: int) -> None:
        """Wait for the system's lock on the file ``handle`` is open on."""
        delay = 0.001
        while True:
            try:
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EDEADLOCK):
                    raise
            time.sleep(delay)  # another handle holds it
            delay = min(delay * 2, 0.05)

    def unlock(handle: int) -> None:
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def lock_file(handle: int) -> None:
        """Wait for the system's lock on the file ``handle`` is open on."""
        fcntl.flock(handle, fcntl.LOCK_EX)

    def unlock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


def read(path: str) -> str | None:
    """The text of the file at ``path``, or ``None`` if there is none. A link
    is never followed (where the system can refuse one)."""
    try:
        handle = patiently(os.open, path, os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_BINARY", 0))
    except (FileNotFoundError, NotADirectoryError):
        return None
    with os.fdopen(handle, encoding="utf-8") as file:
        return file.read()


def write(path: str, text: str) -> None:
    """Write ``text`` to ``path`` whole: to a temporary file beside it
    (readable by its owner only), flushed to disk, then moved into place."""
    handle, temporary = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        patiently(os.replace, temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def is_junction(entry: os.DirEntry[str]) -> bool:
    """Whether ``entry`` is a Windows junction (Python 3.12 and later can tell)."""
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction()) if is_junction is not None else False


def file_name(segment: str) -> str:
    """The file or directory name for one key segment.

    The characters in :data:`_PLAIN` are kept. Every other character a key may
    hold (capitals, ``.`` and ``:``) is written as ``~`` and its two hex
    digits, so names differ on file systems that ignore case, no name is
    hidden or ends in a dot, and none holds a colon (which Windows reads as a
    stream). A name Windows keeps for a device has its first character written
    the same way.
    """
    name = "".join(c if c in _PLAIN else f"~{ord(c):02x}" for c in segment)
    if name in _DEVICES:
        name = f"~{ord(name[0]):02x}{name[1:]}"
    return name


def key_segment(name: str) -> str | None:
    """The key segment :func:`file_name` turns into ``name``; ``None`` for a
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
    return segment if segment and file_name(segment) == name else None


def entries_not_links(directory: str) -> Iterator[os.DirEntry[str]]:
    """What ``directory`` holds, but for links (symbolic or junctions); nothing if it has gone."""
    try:
        entries = list(os.scandir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return
    for entry in entries:
        if not (entry.is_symlink() or is_junction(entry)):
            yield entry


def record_key(parts: list[str], name: str) -> str | None:
    """The key of the record file ``name`` in the directory whose key segments
    are ``parts``; ``None`` for a file the store never writes."""
    segment = key_segment(name[: -len(_SUFFIX)])
    if segment is None:
        return None
    key = "/".join([*parts, segment])
    return key if len(key) <= MAX_KEY_LENGTH else None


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
    only the records the store wrote.

    Safe to use from several threads and processes. Every write (a put, a
    delete or a swap) takes the store's write lock: the system's lock
    (``flock``, or ``LockFile`` on Windows) on a ``.lock`` file in its
    directory, which the system lets go of if the process ends. When two put
    the same key at once, the last to finish wins; :meth:`swap` compares and
    replaces under the lock, so it is atomic wherever those locks hold: on a
    local file system, not on every network file system. On Windows, which
    will not move or remove a file another thread or process has open, a
    file operation that finds one open tries again for a few seconds.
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
        with self._writing():
            write(path, text)

    def get(self, key: str) -> dict[str, Any] | None:
        text = read(self._path(key))
        return None if text is None else decode(text)

    def delete(self, key: str) -> None:
        path = self._path(key)
        with self._writing(), contextlib.suppress(FileNotFoundError, NotADirectoryError):
            patiently(os.unlink, path)

    def swap(self, key: str, expected: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
        """Replace the record under ``key`` with ``record`` only if it is still
        ``expected``; return whether it did (see :func:`swap`).

        The record is compared and replaced under the store's write lock (see
        the class docs), which every write takes, so nothing is written under
        ``key`` between the two: of two swaps at once one succeeds, and a put
        or delete meanwhile waits for it.
        """
        want, text = encode(expected), encode(record)
        path = self._path(key)
        with self._writing():
            if read(path) != want:
                return False
            write(path, text)
        return True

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
            start = os.path.join(self._root, *(file_name(part) for part in parts))
            if os.path.realpath(start) != start:
                return []  # through a link: not this store's
        found: list[str] = []
        self._walk(start, parts, found)
        return sorted(key for key in found if key.startswith(prefix))

    @contextlib.contextmanager
    def _writing(self) -> Iterator[None]:
        """Hold the store's write lock (see the class docs) while the block
        runs. Each write opens the lock file afresh, so the system's lock
        keeps threads of one process apart as well as processes."""
        lock = os.path.join(self._root, _LOCK)
        flags = os.O_RDWR | os.O_CREAT | _NO_FOLLOW | getattr(os, "O_BINARY", 0)
        try:
            handle = os.open(lock, flags, 0o600)
        except FileNotFoundError:  # the store's directory has been removed: make it again
            os.makedirs(self._root, mode=0o700, exist_ok=True)
            handle = os.open(lock, flags, 0o600)
        try:
            lock_file(handle)
            try:
                yield
            finally:
                unlock(handle)
        finally:
            os.close(handle)

    # -- paths ------------------------------------------------------------------------

    def _path(self, key: str) -> str:
        """The file for ``key``, checked (see the class docs)."""
        names = [file_name(segment) for segment in check_key(key).split("/")]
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
        for entry in entries_not_links(directory):
            if entry.is_dir(follow_symlinks=False):
                segment = key_segment(entry.name)
                if segment is not None and len("/".join(parts)) < MAX_KEY_LENGTH:
                    self._walk(entry.path, [*parts, segment], found)
            elif entry.is_file(follow_symlinks=False) and entry.name.endswith(_SUFFIX):
                key = record_key(parts, entry.name)
                if key is not None:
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
    the same file (SQLite locks it while a write is made; SQLite's own
    documentation warns that its locks are unreliable on some network file
    systems). :meth:`swap` replaces a record only if it is unchanged, in one
    statement. Call :meth:`close` when done, or use the store as a context
    manager.
    """

    def __init__(self, path: str | os.PathLike[str]):
        import sqlite3  # here, so importing the harness stays light

        self._path = os.fspath(path)
        if self._path != ":memory:":
            make_owner_only(self._path)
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
        # Compared as text, never with LIKE or GLOB, so "_" and "%" in a prefix are not wildcards.
        with self._lock:
            rows = self._connection.execute(
                f"SELECT key FROM {TABLE} WHERE key >= ? AND substr(key, 1, ?) = ?",
                (prefix, len(prefix), prefix),
            ).fetchall()
        return sorted(key for (key,) in rows if key.startswith(prefix))

    def swap(self, key: str, expected: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
        """Replace the record under ``key`` with ``record`` only if it is still
        ``expected``, in one ``UPDATE`` (atomic across processes that use the
        same database file); return whether it did (see :func:`swap`)."""
        want, text = encode(expected), encode(record)
        key = check_key(key)
        with self._lock:
            changed = self._connection.execute(
                f"UPDATE {TABLE} SET record = ? WHERE key = ? AND record = ?", (text, key, want)
            ).rowcount
        return changed == 1


def make_owner_only(path: str) -> None:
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
    "swap",
]
