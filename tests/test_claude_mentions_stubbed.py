"""Files that a prompt names with ``@``, judged without the Claude Agent SDK installed.

The CLI reads such a file by itself and puts its text in front of the model. No
tool is called, so no tool hook sees it, and a policy that refuses every tool
used to let it through. ``tests/test_real_claude_mentions.py`` runs the real CLI.
"""

from __future__ import annotations

import asyncio
import errno
import ntpath
import os
import sys
import time
import types
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import PolicyEnforcer, ToolPolicy
from adapt_agent.observability import AgentObserver


@pytest.fixture
def ca(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The integration module, with a stand-in ``claude_agent_sdk`` importable."""
    stub = types.ModuleType("claude_agent_sdk")
    stub.HookMatcher = lambda **fields: types.SimpleNamespace(**fields)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", stub)
    from adapt_agent.integrations import claude_agent

    return claude_agent


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The agent's working folder, with a few files in it."""
    home = tmp_path / "work"
    (home / "a folder").mkdir(parents=True)
    for name in ("app.env", "notes.txt", "a folder/list.txt", "plus+"):
        (home / name).write_text("text")
    return home


def submit(ca: Any, prompt: Any, cwd: Any, **controls: Any) -> dict[str, Any]:
    """What the prompt hook answers."""
    hook = ca.governance_hooks(agent_id="desk", **controls)["UserPromptSubmit"][0].hooks[0]
    given = {"prompt": prompt, "cwd": None if cwd is None else str(cwd), "session_id": "s"}
    answer: dict[str, Any] = asyncio.run(hook(given, None, None))
    return answer


REFUSING = [
    ToolPolicy(allow=[]),
    ToolPolicy(allow=["Grep"]),
    ToolPolicy(deny=["Read"]),
    ToolPolicy(require_approval=["Read"]),
]


@pytest.mark.parametrize("policy", REFUSING, ids=repr)
def test_a_file_is_refused_when_its_read_would_be(ca: Any, folder: Path, policy: Any) -> None:
    answer = submit(ca, "What does @app.env say?", folder, tool_policy=policy)
    assert answer["decision"] == "block"
    assert "[desk]" in answer["reason"] and ":Read" in answer["reason"]
    assert "names a file with @" in answer["reason"] and "app.env" not in answer["reason"]
    assert submit(ca, "What does app.env say?", folder, tool_policy=policy) == {}


@pytest.mark.parametrize("policy", [None, ToolPolicy(allow=["Read"]), ToolPolicy(deny=["Bash"])])
def test_a_file_is_let_through_when_its_read_would_be(ca: Any, folder: Path, policy: Any) -> None:
    assert submit(ca, "What does @app.env say?", folder, tool_policy=policy) == {}


def test_a_rule_about_paths_covers_every_way_to_write_one(ca: Any, folder: Path) -> None:
    rules = PolicyEnforcer()
    secret = str(folder / "app.env")
    rules.add_rule(
        "no_env",
        "Secrets stay where they are",
        f"tool['name'] == 'Read' and tool['arguments']['file_path'] == {secret!r}"
        " and state['tool_name'] == 'Read' and state['event'] == 'PreToolUse'",
        action="block",
    )
    ways = ["app.env", "./x/../app.env", '"a folder/../app.env"', secret]
    if os.name == "posix":
        ways.append(f"/{secret}#L1")  # two slashes at the front are one
    for name in ways:
        blocked = submit(ca, f"See @{name}", folder, policy_enforcer=rules)
        assert "no_env" in blocked["reason"], name
    assert submit(ca, "See @notes.txt", folder, policy_enforcer=rules) == {}


def names(ca: Any, prompt: Any, cwd: Any) -> list[str]:
    """The files found, relative to the working folder where they lie in it.

    Windows also finds ``app.env`` as ``app.env.``, and macOS a name with an
    accent under both ways to write it; each counts once.
    """
    found = ca.mentioned_files(prompt, None if cwd is None else str(cwd))
    inside = f"{cwd}{os.sep}"
    given = [path.removeprefix(inside).replace(os.sep, "/") for path in found]
    return sorted({unicodedata.normalize("NFC", name).rstrip(".") for name in given})


@pytest.mark.parametrize(
    "prompt",
    [
        "@app.env",
        "read @app.env.",
        "read\n@./app.env, please",
        "(see @app.env)",
        "**see @app.env**",
        "@app.env#L1-2",
        "@app.env#top",
        "@app.env@[x]",
        'read @"app.env"',
        'read @"app.env"#L1',
        'read @" app.env #L1"',
        "read\u3000@app.env",
        "read\ufeff@app.env\ufeffnow",
        "@alice and @app.env",
        "/review @app.env",
        "/review '@app.env'",
        '/review "@app.env"',
        "/review \\@app.env",
        "/review '@app'.env",
        "/review it's '@app.env'",
        "/review x '@app.env",
    ],
)
def test_each_way_to_name_a_file(ca: Any, folder: Path, prompt: str) -> None:
    assert names(ca, prompt, folder) == ["app.env"]


@pytest.mark.parametrize(
    ("prompt", "file"),
    [
        ('see @"a folder/list.txt"', "a folder/list.txt"),
        ('see @"a folder"', "a folder"),
        ('see @"a folder/"', "a folder"),
        ("/review '@\"a folder\"'", "a folder"),
        ("see @plus+", "plus+"),
        ("see @caf\u00e9.", "caf\u00e9"),
        ('see @"cafe\u0301"', "caf\u00e9"),
        ('see @"5.00 PM.png"', "5.00\u202fPM.png"),
        ('see @"!!!"', "!!!"),
        ("see @~bob", "~bob"),
    ],
)
def test_names_that_are_not_plain_words(ca: Any, folder: Path, prompt: str, file: str) -> None:
    if file != "a folder/list.txt" and file != "a folder":
        (folder / file).write_text("text")
    assert names(ca, prompt, folder) == [file]


@pytest.mark.parametrize("name", ['"."', '"./"', '" "', "./#L1", '".#L1"', '"x/.."'])
def test_the_working_folder_itself_can_be_named(ca: Any, folder: Path, name: str) -> None:
    assert ca.mentioned_files(f"list @{name}", str(folder)) == [str(folder)]


@pytest.mark.parametrize(
    "prompt",
    [
        "thanks @alice, and see @types/node",
        "write to me@app.env",
        "`@app.env`",
        '"@app.env"',
        "@ app.env",
        "the @/ alias, or @\u00e9, @.. and @.",
        "at @10:30 in @#general",
        "@" + "x" * 5000,
        "@app\0.env",
        '@"app.env and no closing quote',
        "/review me@app.env",
        "",
        None,
        ["@app.env"],
    ],
)
def test_text_that_names_no_file(ca: Any, folder: Path, prompt: Any) -> None:
    assert names(ca, prompt, folder) == []


@pytest.mark.parametrize("prompt", ["@" * 200_000, "'@" * 100_000, ' @"' * 60_000, "\\" * 200_001])
def test_a_long_prompt_does_not_take_long(ca: Any, folder: Path, prompt: str) -> None:
    started = time.process_time()
    assert names(ca, f"/review {prompt}", folder) == []
    assert time.process_time() - started < 20  # about 1 s; it was hours when names could overlap


def test_a_path_out_of_the_folder_is_refused_whether_or_not_it_exists(
    ca: Any, folder: Path
) -> None:
    """Otherwise a refusal would tell the user what there is on the machine."""
    (folder.parent / "there.txt").write_text("text")
    for name in ("there.txt", "missing.txt"):
        for prompt in (f"@../{name}", f"@{folder.parent / name}", f"@~/{name}"):
            answer = submit(ca, prompt, folder, tool_policy=ToolPolicy(allow=[]))
            assert answer["decision"] == "block", prompt


@pytest.mark.parametrize("cwd", [None, "", "no-such-folder"])
def test_a_name_that_cannot_be_looked_up_counts_as_a_file(ca: Any, cwd: Any) -> None:
    assert submit(ca, "hi @alice", cwd, tool_policy=ToolPolicy(allow=[]))["decision"] == "block"


def test_a_folder_that_may_not_be_read_counts_as_holding_the_file(
    ca: Any, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Any) -> Any:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(ca.os, "lstat", refuse)
    assert names(ca, "hi @alice", folder) == ["alice"]


@pytest.mark.parametrize(
    ("prompt", "paths"),
    [
        ("see @app.env", ["C:\\work\\app.env"]),
        ("see @sub\\notes.txt", ["C:\\work\\sub\\notes.txt"]),
        ("see @C:\\Users\\me\\.env", ["C:\\Users\\me\\.env"]),
        ("see @/c/Users/me/.env", ["C:\\Users\\me\\.env"]),
        ("see @D:/x.txt", ["D:\\x.txt"]),
        ("see @..\\x.txt", ["C:\\x.txt"]),
        ("see @\\\\server\\share\\x.txt", ["\\\\server\\share\\x.txt"]),
        ("thanks @alice? See @bob: he is *here* (@carol)", []),
    ],
)
def test_names_on_windows(
    ca: Any, monkeypatch: pytest.MonkeyPatch, prompt: str, paths: list[str]
) -> None:
    def lstat(path: str) -> None:
        if path in ("C:\\work\\app.env", "C:\\work\\sub\\notes.txt"):
            return
        if set(ntpath.splitdrive(path)[1]).isdisjoint('<>:"|?*'):
            raise FileNotFoundError(errno.ENOENT, "Not found", path)
        invalid = OSError(errno.EINVAL, "The filename syntax is incorrect", path)
        invalid.winerror = 123  # type: ignore[attr-defined]
        raise invalid

    with monkeypatch.context() as windows:
        windows.setattr(ntpath, "isdir", lambda path: path == "C:\\work")
        windows.setattr(ca.os, "path", ntpath)
        windows.setattr(ca.os, "lstat", lstat)
        found = ca.mentioned_files(prompt, "C:\\work")
    assert found == paths


def test_a_report_only_hook_records_the_file_and_lets_it_through(ca: Any, folder: Path) -> None:
    observer = AgentObserver()
    settings = {"tool_policy": ToolPolicy(allow=[]), "observer": observer}
    assert submit(ca, "@app.env", folder, block_on_violation=False, **settings) == {}
    assert submit(ca, "@app.env", folder, **settings)["decision"] == "block"
    spans = [span["operation"] for span in observer.get_traces()]
    assert "claude_agent.UserPromptSubmit.Read.report_only" in spans
    assert "claude_agent.UserPromptSubmit.Read.block" in spans
