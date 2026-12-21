"""Stores: the Store protocol, key checks, and MemoryStore, FileStore and SQLiteStore."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import stat
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.harness import FileStore, MemoryStore, SQLiteStore, Store
from adapt_agent.harness.stores import MAX_KEY_LENGTH, check_key, decode, encode, json_copy

KINDS = ("memory", "file", "sqlite")

#: Owner-only modes are a POSIX matter: Windows keeps access in ACLs.
posix_only = pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX")


@pytest.fixture
def make_store(tmp_path: Path) -> Iterator[Callable[[str], Store]]:
    """Makes a store of each kind; the same kind twice opens the same place."""
    opened: list[SQLiteStore] = []

    def make(kind: str) -> Store:
        if kind == "memory":
            return MemoryStore()
        if kind == "file":
            return FileStore(tmp_path / "files")
        store = SQLiteStore(tmp_path / "records.db")
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


@pytest.fixture(params=KINDS)
def store(request: pytest.FixtureRequest, make_store: Callable[[str], Store]) -> Store:
    return make_store(request.param)


def _link(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):  # Windows without the privilege
        pytest.skip("this system cannot make symbolic links here")


# -- the protocol, for every store ------------------------------------------------------


def test_a_record_comes_back_as_a_fresh_copy(store: Store) -> None:
    record = {"messages": [{"role": "user", "content": "hi"}], "turns": 1}
    store.put("sessions/a", record)
    record["turns"] = 2  # changing what was put changes nothing kept
    first = store.get("sessions/a")
    assert first == {"messages": [{"role": "user", "content": "hi"}], "turns": 1}
    assert first is not None
    first["messages"].clear()  # nor does changing a copy that came back
    assert store.get("sessions/a") == {"messages": [{"role": "user", "content": "hi"}], "turns": 1}


def test_put_replaces_and_delete_forgets(store: Store) -> None:
    store.put("k", {"v": 1})
    store.put("k", {"v": 2})
    assert store.get("k") == {"v": 2}
    store.delete("k")
    assert store.get("k") is None
    assert store.keys() == []
    store.delete("k")  # deleting what is not kept is not an error
    store.delete("never/was")


def test_keys_are_sorted_and_filtered_by_prefix(store: Store) -> None:
    for key in ("sessions/b", "checkpoints/x", "sessions/a", "sessions", "sessionsx/c", "s/t/u"):
        store.put(key, {})
    assert store.keys() == [
        "checkpoints/x",
        "s/t/u",
        "sessions",
        "sessions/a",
        "sessions/b",
        "sessionsx/c",
    ]
    assert store.keys("sessions/") == ["sessions/a", "sessions/b"]
    assert store.keys("sessions") == ["sessions", "sessions/a", "sessions/b", "sessionsx/c"]
    assert store.keys("s/t") == ["s/t/u"]
    assert store.keys("nothing/") == [] and store.keys("x//") == []


@pytest.mark.parametrize("prefix", ["a_", "a%", "a_b", "%", "_"])
def test_a_prefix_is_matched_as_text_never_as_a_pattern(store: Store, prefix: str) -> None:
    # "_" is allowed in keys, and is a wildcard to SQL's LIKE; so is "%".
    for key in ("a_b", "axb", "a_bc", "abc", "_x"):
        store.put(key, {})
    expected = sorted(key for key in ("a_b", "axb", "a_bc", "abc", "_x") if key.startswith(prefix))
    assert store.keys(prefix) == expected


def test_keys_that_differ_only_in_case_are_two_records(store: Store) -> None:
    # Two records where the file system ignores case, too.
    store.put("Desk", {"v": "upper"})
    store.put("desk", {"v": "lower"})
    store.put("ns:Desk.v2", {"v": "dotted"})
    assert store.get("Desk") == {"v": "upper"} and store.get("desk") == {"v": "lower"}
    assert store.keys() == ["Desk", "desk", "ns:Desk.v2"]


def test_every_character_a_key_may_hold_round_trips(store: Store) -> None:
    keys = [
        "a",
        "sessions/support-1042",
        "checkpoints/run_1.v2",
        "ns:x/y",
        "con",  # a device name on Windows
        "LPT1/aux",
        "x" * MAX_KEY_LENGTH,
        "a.b/c..d/...",
        "/".join("abcdefghij"),
    ]
    for place, key in enumerate(keys):
        store.put(key, {"place": place})
    assert store.keys() == sorted(keys)
    for place, key in enumerate(keys):
        assert store.get(key) == {"place": place}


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
def test_a_key_that_could_leave_the_store_is_refused(store: Store, key: object) -> None:
    with pytest.raises(ValueError):
        check_key(key)
    with pytest.raises(ValueError):
        store.put(key, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.get(key)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.delete(key)  # type: ignore[arg-type]
    assert store.keys() == []


def test_ordinary_keys_are_accepted() -> None:
    for key in ("a", "sessions/support-1042", "checkpoints/run_1.v2", "ns:x/y"):
        assert check_key(key) == key


@pytest.mark.parametrize("record", [{"x": {1, 2}}, {"x": object()}, {"x": math.nan}, ["no"]])
def test_a_record_json_cannot_hold_is_refused_when_put(store: Store, record: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        store.put("k", record)  # type: ignore[arg-type]
    assert store.get("k") is None and store.keys() == []


def test_a_record_with_any_text_round_trips(store: Store) -> None:
    record = {"text": "caf\u00e9 \u2603 \U0001f600 \x00 \n \u2028", "n": [1, 2.5, None, True]}
    store.put("k", record)
    assert store.get("k") == record


def test_encode_and_decode_round_trip() -> None:
    record = {"b": [1, "two", None, True], "a": {"nested": 1.5}, "text": "caf\u00e9"}
    assert decode(encode(record)) == record
    with pytest.raises(ValueError):
        decode("[1, 2]")


def test_every_store_satisfies_the_protocol(store: Store) -> None:
    assert isinstance(store, Store)


def test_a_store_is_safe_across_threads(store: Store) -> None:
    def write(n: int) -> None:
        for i in range(50):
            store.put(f"t{n}/{i}", {"i": i})
            assert store.get(f"t{n}/{i}") == {"i": i}

    threads = [threading.Thread(target=write, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.keys()) == 200
    assert store.keys("t2/") == sorted(f"t2/{i}" for i in range(50))


@pytest.mark.parametrize("kind", ["file", "sqlite"])
def test_what_one_store_writes_another_on_the_same_place_reads(
    make_store: Callable[[str], Store], kind: str
) -> None:
    first = make_store(kind)
    first.put("sessions/a", {"v": 1})
    second = make_store(kind)
    assert second.get("sessions/a") == {"v": 1} and second.keys() == ["sessions/a"]
    second.put("sessions/a", {"v": 2})
    assert first.get("sessions/a") == {"v": 2}


# -- json_copy ------------------------------------------------------------------------


def test_json_copy_gives_a_fresh_copy_of_what_json_holds() -> None:
    value = {"a": [1, 2.5, None, True, {"b": "c"}], "d": {}}
    copied = json_copy(value)
    assert copied == value and copied is not value
    assert copied["a"] is not value["a"] and copied["a"][4] is not value["a"][4]


@pytest.mark.parametrize(
    "value, error, where",
    [
        ({"a": (1, 2)}, TypeError, "value['a'] is a tuple"),
        ({"a": [object()]}, TypeError, "value['a'][0] is a object"),
        ({"a": {1: "x"}}, TypeError, "value['a'] has a int key"),
        ({"a": math.inf}, ValueError, "value['a'] is not a finite number"),
        ({"a": {"b"}}, TypeError, "is a set"),
        ({"a": b"x"}, TypeError, "is a bytes"),
    ],
)
def test_json_copy_refuses_what_json_cannot_hold(value: object, error: type, where: str) -> None:
    with pytest.raises(error, match=where.replace("[", r"\[").replace("]", r"\]")):
        json_copy(value)


def test_json_copy_refuses_a_subclass_whose_type_would_be_lost() -> None:
    class Name(str):
        pass

    with pytest.raises(TypeError, match="is a Name"):
        json_copy({"a": Name("x")})


# -- FileStore ------------------------------------------------------------------------


def test_a_file_store_keeps_each_record_as_a_json_file(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    store.put("sessions/support-1042", {"turns": 1, "text": "caf\u00e9"})
    path = tmp_path / "store" / "sessions" / "support-1042.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"turns": 1, "text": "caf\u00e9"}
    assert repr(store) == f"FileStore({str(tmp_path / 'store')!r})"


def test_a_file_store_names_its_files_apart_on_any_file_system(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    for key in ("Desk", "desk", "con", "ns:x.v2"):
        store.put(key, {})
    # Capitals, dots and colons are escaped; a device name is not used as it is.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".lock",  # the store's write lock, never a record's name
        "desk.json",
        "ns~3ax~2ev2.json",
        "~44esk.json",
        "~63on.json",
    ]


def test_a_key_too_long_for_a_file_name_is_refused(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    key = "A" * 100  # 300 characters once escaped
    with pytest.raises(ValueError, match="too long"):
        store.put(key, {})
    with pytest.raises(ValueError, match="too long"):
        store.get(key)
    assert list(tmp_path.iterdir()) == []


@posix_only
def test_a_file_store_makes_owner_only_directories_and_files(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "new")
    store.put("a/b/c", {})
    assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "new" / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "new" / "a" / "b").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "new" / "a" / "b" / "c.json").stat().st_mode) == 0o600


def test_a_file_store_writes_through_a_file_beside_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileStore(tmp_path)
    store.put("a/b", {"v": 1})
    moves: list[tuple[Path, Path]] = []
    replace = os.replace

    def spy(source: str, target: str) -> None:
        moves.append((Path(source), Path(target)))
        replace(source, target)

    monkeypatch.setattr(os, "replace", spy)
    store.put("a/b", {"v": 2})
    [(source, target)] = moves
    assert source.parent == target.parent == tmp_path.resolve() / "a"
    assert target.name == "b.json" and source.name.startswith(".")


def test_a_write_that_fails_leaves_the_record_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileStore(tmp_path)
    store.put("a/b", {"v": 1})

    def fail(source: str, target: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        store.put("a/b", {"v": 2})
    monkeypatch.undo()
    assert store.get("a/b") == {"v": 1}
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["b.json"]  # no file left behind


def test_a_file_stores_lock_is_never_listed_as_a_record(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("a", {"v": 1})
    assert (tmp_path / ".lock").is_file() and store.keys() == ["a"]
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / ".lock").stat().st_mode) == 0o600


def test_a_file_store_whose_directory_was_removed_still_answers(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    store.put("a", {"v": 1})
    for path in (tmp_path / "store").iterdir():
        path.unlink()
    (tmp_path / "store").rmdir()
    assert store.get("a") is None
    store.delete("a")
    assert store.swap("a", {"v": 1}, {"v": 2}) is False
    store.put("a", {"v": 3})
    assert store.get("a") == {"v": 3}


def test_where_an_open_file_cannot_be_moved_the_store_tries_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adapt_agent.harness import stores

    monkeypatch.setattr(stores, "_SHARING_VIOLATIONS", True)  # as on Windows
    store = FileStore(tmp_path)
    store.put("a", {"v": 1})
    busy = {"replace": 2, "open": 2, "unlink": 2}
    real = {name: getattr(os, name) for name in busy}

    def held_open(name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            record = args[1] if name == "replace" else args[0]
            if str(record).endswith(".json") and busy[name]:
                busy[name] -= 1
                raise PermissionError(13, "The process cannot access the file")
            return real[name](*args, **kwargs)

        return call

    for name in busy:
        monkeypatch.setattr(os, name, held_open(name))
    store.put("a", {"v": 2})
    assert store.get("a") == {"v": 2}
    store.delete("a")
    assert busy == {"replace": 0, "open": 0, "unlink": 0}
    assert store.get("a") is None


def test_elsewhere_a_refused_file_operation_is_not_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from adapt_agent.harness import stores

    tries: list[str] = []

    def refuse(path: str) -> None:
        tries.append(path)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(stores, "_SHARING_VIOLATIONS", False)
    with pytest.raises(PermissionError):
        stores._patiently(refuse, "a.json")
    assert tries == ["a.json"]
    # Where it is tried again, it is not tried for ever.
    monkeypatch.setattr(stores, "_SHARING_VIOLATIONS", True)
    monkeypatch.setattr(stores, "_PATIENCE", 0.05)
    with pytest.raises(PermissionError):
        stores._patiently(refuse, "a.json")
    assert len(tries) > 2


def test_keys_list_only_what_the_file_store_wrote(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("sessions/a", {})
    # What else might be in the directory: an editor's leftovers, a temporary
    # file from a write cut off, names the store would never write.
    (tmp_path / "sessions" / ".a.json.x1y2.tmp").write_text("{}")
    (tmp_path / "sessions" / "notes.txt").write_text("x")
    (tmp_path / "sessions" / "Upper.json").write_text("{}")  # capitals are escaped
    (tmp_path / "sessions" / "~61.json").write_text("{}")  # "a", written another way
    (tmp_path / "sessions" / "~zz.json").write_text("{}")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "b.json").write_text("{}")
    (tmp_path / "dir.json").mkdir()
    assert store.keys() == ["sessions/a"]
    assert store.keys("sessions/") == ["sessions/a"]


def test_a_link_inside_a_file_store_cannot_lead_a_key_outside(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text(json.dumps({"secret": "s3cr3t"}))
    store = FileStore(tmp_path / "store")
    store.put("own", {"v": 1})
    _link(outside, tmp_path / "store" / "elsewhere")  # a directory link
    _link(outside / "secret.json", tmp_path / "store" / "secret.json")  # a file link

    for key in ("elsewhere/secret", "secret"):
        with pytest.raises(ValueError, match="outside"):
            store.get(key)
        with pytest.raises(ValueError, match="outside"):
            store.put(key, {"overwritten": True})
        with pytest.raises(ValueError, match="outside"):
            store.delete(key)
    with pytest.raises(ValueError, match="outside"):
        store.put("elsewhere/new/deeper", {})

    assert sorted(p.name for p in outside.iterdir()) == ["secret.json"]
    assert json.loads((outside / "secret.json").read_text()) == {"secret": "s3cr3t"}
    assert store.keys() == ["own"]
    assert store.keys("elsewhere/") == []


def test_a_link_inside_a_file_store_to_its_own_records_is_refused_too(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("real/a", {"v": 1})
    _link(tmp_path / "real", tmp_path / "alias")
    with pytest.raises(ValueError, match="link"):
        store.get("alias/a")
    assert store.keys() == ["real/a"]


def test_a_file_store_on_a_linked_directory_uses_where_it_leads(tmp_path: Path) -> None:
    # The store's own directory may be a link; it is resolved once, at the start.
    (tmp_path / "real").mkdir()
    _link(tmp_path / "real", tmp_path / "link")
    store = FileStore(tmp_path / "link")
    store.put("a", {"v": 1})
    assert (tmp_path / "real" / "a.json").exists()
    assert store.get("a") == {"v": 1} and store.keys() == ["a"]


def test_a_file_in_the_way_of_a_key_reads_as_not_kept(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    (tmp_path / "a").write_text("not a directory")
    assert store.get("a/b") is None
    store.delete("a/b")
    with pytest.raises(ValueError, match="not a directory"):
        store.put("a/b", {})


# -- SQLiteStore ----------------------------------------------------------------------


@posix_only
def test_a_new_sqlite_database_is_owner_only(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path / "new.db") as store:
        store.put("a", {})
    assert stat.S_IMODE((tmp_path / "new.db").stat().st_mode) == 0o600


@posix_only
def test_an_existing_sqlite_database_keeps_its_mode(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    sqlite3.connect(path).close()
    path.chmod(0o640)
    with SQLiteStore(path) as store:
        store.put("a", {})
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_an_sqlite_store_keeps_to_its_own_table(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE orders (id TEXT)")
        connection.execute("INSERT INTO orders VALUES ('1042')")
    connection.close()
    with SQLiteStore(path) as store:
        store.put("sessions/a", {"v": 1})
        assert repr(store) == f"SQLiteStore({str(path)!r})"
    connection = sqlite3.connect(path)
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
        assert {"orders", "adapt_agent_records"} <= tables
        assert connection.execute("SELECT id FROM orders").fetchall() == [("1042",)]
    finally:
        connection.close()


def test_an_sqlite_store_in_memory_keeps_records_for_this_process() -> None:
    with SQLiteStore(":memory:") as store:
        store.put("a", {"v": 1})
        assert store.get("a") == {"v": 1} and store.keys() == ["a"]


def test_a_closed_sqlite_store_cannot_be_used(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "s.db")
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        store.get("a")
