"""Files named with ``@`` in a prompt, against a live Claude Code CLI.

The CLI reads such a file itself, without a tool call. These tests use the
hermetic lab of ``tests/test_real_claude_cli.py``: the real CLI, a stand-in for
the model on this machine, no network and no key.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import Any

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

from adapt_agent.core import ToolPolicy  # noqa: E402
from adapt_agent.integrations import claude_agent as ca  # noqa: E402
from tests import test_real_claude_cli as cli  # noqa: E402

pytestmark = cli.pytestmark
lab_factory = cli.lab_factory

#: What may stand around a file's name in a prompt: some of it makes the CLI read the file.
PIECES = [*" @\"'#()[]{}<>.,:;!?*/\\`|~+-=&%$_xé\n\t\xa0\u200b\u202f\u3000\ufeff\x85"]
PIECES += '@ @ @ @" @[x] @[ @/ @~/ #L1 ./ ../ x/../'.split()

NOTHING = ToolPolicy(allow=[])

FORMS = ["@{}", "@{}.", "(see @{})", "@{}#L1-2", '@"{}"', '@"{}"#L1', '@" {} "', "@{}@[x]", "@./{}"]


def files_in(prompt: str, lab: Any) -> set[str]:
    """The files in the lab's folder that the hook judges for ``prompt``."""
    return {Path(path).name for path in ca.mentioned_files(prompt, str(lab.home))}


def files_sent(lab: Any) -> set[str]:
    """The files whose text is in any request to the model."""
    sent = cli.dump(lab.model.requests)
    return {path.name for path in lab.home.rglob("*.txt") if path.read_text().strip() in sent}


def ask(lab: Any, prompt: str, **options: Any) -> None:
    """Send ``prompt`` to a CLI with ``options``."""
    settings = {"cli_path": cli.CLI, "cwd": str(lab.home), "setting_sources": [], **options}

    async def go() -> None:
        async with sdk.ClaudeSDKClient(sdk.ClaudeAgentOptions(**settings)) as client:
            await client.query(prompt)
            async for _ in client.receive_response():
                pass

    asyncio.run(asyncio.wait_for(go(), 60))


@pytest.mark.parametrize(
    ("options", "read"),
    [
        ({"hooks": ca.governance_hooks(tool_policy=NOTHING, events=("PreToolUse",))}, True),
        (ca.native_tool_options(NOTHING), True),
        (ca.native_tool_options(ToolPolicy(deny=["Read"])), True),
        ({"disallowed_tools": ["Read(//**)"]}, False),
    ],
    ids=["tool hook", "no tools", "Read disallowed", "every path disallowed"],
)
def test_what_else_stops_the_cli_from_reading_a_named_file(
    lab_factory: Any, options: dict[str, Any], read: bool
) -> None:
    """No tool is called, so only the prompt hook and a rule about paths can stop it."""
    lab = lab_factory()
    (lab.home / "note.txt").write_text("MARK-7\n")
    ask(lab, "What does @note.txt say?", **options)
    assert lab.model.requests and files_sent(lab) == ({"note.txt"} if read else set())


@pytest.mark.parametrize("command", ["", "/show "])
@pytest.mark.parametrize("seed", range(3))
def test_every_file_the_cli_reads_for_a_prompt_is_judged(
    lab_factory: Any, command: str, seed: int
) -> None:
    """If this fails, the CLI has a way to name a file that ``mentioned_files`` does not know."""
    lab = lab_factory()
    chance = random.Random(seed)
    words = []
    for number in range(30):
        name = f"file{number}.txt"
        (lab.home / name).write_text(f"MARK-{number}-END\n")
        before, after = ("".join(chance.choices(PIECES, k=chance.randint(0, 3))) for _ in range(2))
        words.append(f"{before}@{name}{after}" if number % 3 else chance.choice(FORMS).format(name))
    prompt = command + chance.choice([" ", "\n"]).join(words)

    lab.run(prompt, ca.governance_hooks(tool_policy=ToolPolicy(allow=["Read"])), allowed=())

    assert len(files_sent(lab)) >= 5
    assert files_sent(lab) <= files_in(prompt, lab)


@pytest.mark.parametrize(
    "prompt",
    [
        "What does @secret.txt say?",
        'What does @"secret.txt"#L1 say?',
        "/review @secret.txt",
        "/review '@secret.txt'",
        "List @vault",
        'List @"."',
        "What does @../outside.txt say?",
    ],
)
def test_a_file_whose_read_is_refused_never_reaches_the_model(
    lab_factory: Any, prompt: str
) -> None:
    lab = lab_factory()
    (lab.home / "secret.txt").write_text("SECRET-7\n")
    (lab.home / "vault").mkdir()
    (lab.home / "vault" / "SECRET-7.txt").write_text("x")
    (lab.home.parent / "outside.txt").write_text("SECRET-7\n")

    lab.run(prompt, ca.governance_hooks(tool_policy=NOTHING), allowed=())

    assert lab.model.requests == []  # refused before the model was asked anything


def test_a_name_that_is_no_file_is_only_text(lab_factory: Any) -> None:
    lab = lab_factory()
    prompt = "Thanks @alice, does @types/node need this?"
    lab.run(prompt, ca.governance_hooks(tool_policy=NOTHING), allowed=())
    assert "@types/node" in cli.dump(lab.model.requests)
