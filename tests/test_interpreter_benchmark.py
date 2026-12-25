"""The benchmark in ``examples/interpreter_benchmark``, played by scripts.

No model runs here. A player that knows how to do every task shows that both
agents can, that the rows are right, and that the verdict follows its rules.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core.messages import ModelResponse
from adapt_agent.harness import ScriptedProvider
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization.pricing import clear_model_prices
from adapt_agent.optimization.providers import TruncatedResponseError
from examples.interpreter_benchmark import __main__ as cli
from examples.interpreter_benchmark.measure import BenchmarkStopped, Setup, measure
from examples.interpreter_benchmark.report import as_text, judge, pair_up, summarise
from examples.interpreter_benchmark.tasks import (
    KINDS,
    MANY,
    PER_KIND,
    SPLITS,
    fingerprint,
    given_answer,
    is_right,
    make_tasks,
)
from tests.monty_support import monty_available, stand_in

ORDERS = "orders = list_orders('{month}')\n"
SENT = "sent = [get_shipment(o['id']) for o in orders if o['status'] == 'delivered']\n"
SUM = "round(sum(o['total'] for o in orders if {test}), 2)"
#: The code that does each question, found by the words in it.
PROGRAMS = {
    r"that are (?P<status>.+) come to": ORDERS + SUM.format(test="o['status'] == '{status}'"),
    r"how much more did": ORDERS
    + "sums = {{'delivered': 0, 'cancelled': 0, 'in transit': 0}}\n"
    + "for o in orders:\n    sums[o['status']] += o['total']\n"
    + "round(sums['delivered'] - sums['cancelled'], 2)",
    r"more than (?P<limit>\d+) days": ORDERS
    + SENT
    + "', '.join(s['order_id'] for s in sent if s['days'] > {limit})",
    r"more than (?P<limit>[\d.]+) kg": ORDERS
    + SENT
    + "', '.join(s['order_id'] for s in sent if s['weight_kg'] > {limit})",
    r"placed by (?P<tier>\w+) customers": ORDERS
    + SUM.format(test="get_customer(o['customer_id'])['tier'] == '{tier}'"),
    r"customers in (?P<city>\w+)": ORDERS
    + SUM.format(test="get_customer(o['customer_id'])['city'] == '{city}'"),
    r"carried order (?P<order>ORD-\d+)": "get_shipment('{order}')['courier']",
    r"tier is customer (?P<customer>C-\d+)": "get_customer('{customer}')['tier']",
}


@pytest.fixture(autouse=True)
def monty(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for Monty where it is not installed."""
    if not monty_available():
        monkeypatch.setitem(sys.modules, "pydantic_monty", stand_in())


class NotRead(Exception):
    """A program needs something that no tool has shown yet."""


def program(question: str) -> str:
    month = re.search(r"2026-\d\d", question)
    for words, text in PROGRAMS.items():
        found = re.search(words, question)
        if found:
            return text.format(month=month and month[0], **found.groupdict())
    raise AssertionError(f"no program for {question!r}")


def by_hand(question: str, shown: dict[tuple[str, str], Any]) -> Any:
    """The answer from what the tools have ``shown`` alone, by the same program."""

    def function(name: str, argument: str) -> Any:
        def read(value: str) -> Any:
            if (name, value) not in shown:
                raise NotRead(name, {argument: value})
            return shown[name, value]

        return read

    names = {"list_orders": "month", "get_shipment": "order_id", "get_customer": "customer_id"}
    scope = {name: function(name, argument) for name, argument in names.items()}
    *steps, last = program(question).splitlines()
    exec("\n".join(steps), scope)  # noqa: S102 - the programs above
    return eval(last, scope)  # noqa: S307 - the programs above


def play(request: Any) -> ModelResponse:
    """Plays either agent well. The code agent answers with what its code gave
    back. The direct agent makes one call a turn until it has read enough."""
    question = request.messages[0].text
    read = sum(len(str(message.to_dict())) for message in request.messages) // 4
    results = [each for message in request.messages for each in message.tool_results]
    if any(each.name == "run_code" for each in request.tools):
        if results:
            return reply(f"Done.\n\nAnswer: {results[-1].content}", usage=(read, 20))
        return tool_calls(("run_code", {"code": program(question)}), usage=(read, 60))
    made = {each.id: each for message in request.messages for each in message.tool_calls}
    calls = [(made[each.tool_use_id], each) for each in results]
    shown = {
        (call.name, *call.arguments.values()): json.loads(each.content) for call, each in calls
    }
    try:
        return reply(f"Answer: {by_hand(question, shown)}", usage=(read, 20))
    except NotRead as needed:
        return tool_calls(needed.args, usage=(read, 20))


def setup(tmp_path: Path, model: Any) -> Setup:
    return Setup(model, {}, tmp_path / "transcripts.jsonl")


# -- the tasks ---------------------------------------------------------------------------


def test_the_tasks_do_not_change() -> None:
    """A result says which tasks it is from, and has to be repeatable on them."""
    assert {split: fingerprint(make_tasks(split))[:12] for split in SPLITS} == {
        "dev": "2639f494aaf4",
        "test": "28a327b2a874",
        "retest": "d2709598f955",
    }


def test_no_question_is_asked_in_two_splits() -> None:
    asked = [task.shop for split in SPLITS for task in make_tasks(split)]
    assert len(asked) == len(SPLITS) * len(KINDS) * PER_KIND
    assert all(shop not in asked[place + 1 :] for place, shop in enumerate(asked))


@pytest.mark.skipif(not monty_available(), reason="needs the monty extra")
@pytest.mark.parametrize("split", SPLITS)
def test_both_agents_can_do_every_task(split: str, tmp_path: Path) -> None:
    tasks = make_tasks(split)
    shared = setup(tmp_path, ScriptedProvider(play))
    rows = [measure(shared, task, arm) for task in tasks for arm in ("direct", "code")]
    assert [row["task"] for row in rows if not row["right"]] == []
    code = [row for row in rows if row["arm"] == "code"]
    assert all(row["code_calls"] == 1 and row["code_errors"] == 0 for row in code)
    calls = {(row["task"], row["arm"]): row["tool_calls"] for row in rows}
    assert all(calls[task.id, "direct"] >= 1 and calls[task.id, "code"] >= 1 for task in tasks)
    summary = summarise(rows, final=True)
    assert summary["verdict"] == "passed"
    assert summary["kinds"]["lookup"]["code"]["right"] == PER_KIND


@pytest.mark.parametrize(
    "answer, output, right",
    [
        (1234.5, "Answer: £1,234.50", True),
        (1234.5, "**Answer:** 1234.5", True),
        (-12.05, "Answer: -12.05", True),
        (-12.05, "Answer: -£12.05", True),
        (12.05, "Answer: -12.05", False),
        (1234.5, "Answer: 1234.51", False),
        (1234.5, "Answer: 1234.50 from 12 orders", False),
        (1234.5, "It is 1234.50", False),
        (1234.5, "Answer: 1\nOn reflection:\nAnswer: 1234.50", True),
        (("ORD-1", "ORD-2"), "Answer: ORD-2 and ORD-1.", True),
        (("ORD-1", "ORD-2"), "Answer: ORD-1", False),
        (("ORD-1",), "Answer: ORD-1, ORD-12", False),
        ("gold", "answer: Gold.", True),
        ("gold", "Answer: gold or silver", False),
        ("gold", "Answer:", False),
    ],
)
def test_an_answer_is_marked_by_its_last_answer_line(answer: Any, output: str, right: bool) -> None:
    assert is_right(answer, given_answer(output)) is right


# -- one run -----------------------------------------------------------------------------


def test_a_reply_cut_off_is_wrong_and_what_it_cost_is_kept(tmp_path: Path) -> None:
    task, *_ = make_tasks("dev", 1)
    cut = ScriptedProvider([reply("The orders", stop_reason="max_tokens", usage=(900, 100))])
    row = measure(setup(tmp_path, cut), task, "direct")
    assert (row["right"], row["error"], row["tokens"]) == (
        False,
        TruncatedResponseError.__name__,
        1000,
    )


def test_a_tool_call_the_server_could_not_read_is_the_models_mistake(tmp_path: Path) -> None:
    task, *_ = make_tasks("dev", 1)

    def unreadable(request: Any) -> ModelResponse:
        raise RuntimeError("Error code: 500 - error parsing tool call: raw='{\"code\": '")

    row = measure(setup(tmp_path, ScriptedProvider(unreadable)), task, "code")
    assert (row["right"], row["error"]) == (False, "RuntimeError")


def test_any_other_error_stops_the_benchmark(tmp_path: Path) -> None:
    task, *_ = make_tasks("dev", 1)

    def down(request: Any) -> ModelResponse:
        raise ConnectionError("refused")

    with pytest.raises(BenchmarkStopped, match="ConnectionError: refused"):
        measure(setup(tmp_path, ScriptedProvider(down)), task, "code")


def test_a_model_that_reports_no_tokens_is_refused(tmp_path: Path) -> None:
    task, *_ = make_tasks("dev", 1)
    with pytest.raises(BenchmarkStopped, match="does not report its tokens"):
        measure(setup(tmp_path, ScriptedProvider([reply("Answer: 1")])), task, "direct")


# -- the verdict -------------------------------------------------------------------------


def rows_of(direct: tuple[float, int], code: tuple[float, int], **changes: Any) -> list[dict]:
    """Rows for all of a split, with each arm's share of right answers and tokens a run."""
    made = []
    tasks = make_tasks("test")
    for arm, (share, tokens) in {"direct": direct, "code": code}.items():
        for place, task in enumerate(tasks):
            row = {"task": task.id, "kind": task.kind, "arm": arm, "error": None, "given": "1"}
            row |= {"right": place < share * len(tasks), "tokens": tokens, "output_tokens": 1}
            row |= {"cost": None, "turns": 2, "tool_calls": 1, "code_calls": 0, "code_errors": 0}
            made.append({**row, "seconds": 1.0, **changes})
    return made


@pytest.mark.parametrize(
    "direct, code, verdict, reason",
    [
        ((0.9, 1000), (0.9, 500), "passed", "50% saved"),
        ((0.9, 1000), (0.9, 700), "passed", "30% saved"),
        ((0.9, 1000), (0.9, 710), "failed", "29% saved"),
        ((0.9, 1000), (0.7, 100), "failed", "not shown to be no worse"),
        ((0.9, 1000), (0.84, 100), "failed", "not shown to be no worse"),
        ((0.4, 1000), (0.4, 100), "none", "beyond this model"),
    ],
    ids=["both", "just enough", "too few tokens", "worse", "unproven", "too hard"],
)
def test_the_verdict(direct: Any, code: Any, verdict: str, reason: str) -> None:
    found = judge(pair_up(rows_of(direct, code)), final=True)
    assert found["verdict"] == verdict
    assert reason in " ".join(found["why"])


def test_an_unfinished_split_gives_no_verdict() -> None:
    summary = summarise(rows_of((0.9, 1000), (0.9, 100)), final=False)
    assert summary["verdict"] == "none"
    assert "| all | direct | 87/96 |" in as_text(summary, "A title")


def test_stopping_early_is_not_a_saving() -> None:
    rows = rows_of((0.9, 1000), (0.9, 1000))
    for row in rows:
        if row["arm"] == "code" and row["kind"] == MANY[0]:
            row |= {"tokens": 1, "error": "TruncatedResponseError"}
    assert judge(pair_up(rows), final=True)["saving"] == 0


# -- the command -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, problem",
    [
        (["--split", "test", "--per-kind", "3"], "a verdict needs every task"),
        (["--split", "test", "--description", "words.txt"], "judge new words on retest"),
        (["--split", "retest"], "for a new --description"),
        (["--model", "openai:gpt"], "needs --max-usd and --usd-per-million"),
        (["--model", "openai:gpt", "--max-usd", "1"], "needs --max-usd and --usd-per-million"),
        (["--settings", "[1]"], "must be a JSON object"),
        (["--per-kind", "0"], "from 1 to 24"),
    ],
)
def test_the_plan_cannot_be_bent(
    options: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.arguments(["--model", "ollama:any", "--output", "out", *options])
    assert problem in capsys.readouterr().err


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """An Ollama that has the model, and a player in the model's place."""
    server = {"context": cli.MIN_CONTEXT, "model": ScriptedProvider(play)}

    class Local:
        version, digest = "1.0", "abc"

        def __init__(self, name: str) -> None:
            self.name = name

        def verify(self) -> None:
            pass

    def request(path: str, body: Any = None, timeout: int = 30) -> dict[str, Any]:
        loaded = {"name": "other", "context_length": 1}, {
            "name": "any",
            "context_length": server["context"],
        }
        return {"models": loaded} if path == "ps" else {}

    monkeypatch.setattr(cli, "Ollama", Local)
    monkeypatch.setattr(cli, "request", request)
    monkeypatch.setattr(cli, "tool_provider", lambda name: server["model"])
    monkeypatch.setattr(cli, "version", lambda package: "1.0")
    return server


def run(folder: Path, *options: str) -> int:
    return cli.main(["--model", "ollama:any", "--output", str(folder), *options])


def test_the_command_writes_its_rows_and_a_report(tmp_path: Path, local: Any) -> None:
    assert run(tmp_path / "out") == 0
    rows = [json.loads(each) for each in (tmp_path / "out/rows.jsonl").read_text().splitlines()]
    assert [row["arm"] for row in rows[:4]] == ["direct", "code", "code", "direct"]
    assert len(rows) == 2 * 2 * len(KINDS)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert (summary["verdict"], summary["stopped"]) == ("none", None)
    assert "**Verdict: none**" in (tmp_path / "out/report.md").read_text(encoding="utf-8")
    assert len((tmp_path / "out/transcripts.jsonl").read_text().splitlines()) == len(rows)


def test_a_run_that_stopped_carries_on_where_it_was(
    tmp_path: Path, local: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    good, asked = local["model"], []

    def fails_later(request: Any) -> ModelResponse:
        asked.append(request)
        if len(asked) > 10:
            raise ConnectionError("refused")
        return good.respond(request.messages, tools=request.tools)

    local["model"] = ScriptedProvider(fails_later)
    assert run(tmp_path / "out") == 1
    assert "Run the same command to carry on" in capsys.readouterr().out
    before = (tmp_path / "out/rows.jsonl").read_text()
    assert 0 < len(before.splitlines()) < 16
    local["model"] = good
    assert run(tmp_path / "out") == 0
    after = (tmp_path / "out/rows.jsonl").read_text()
    assert after.startswith(before)
    assert len({(row["task"], row["arm"]) for row in map(json.loads, after.splitlines())}) == 16


def test_another_runs_folder_is_refused(
    tmp_path: Path, local: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path / "out")
    assert run(tmp_path / "out", "--per-kind", "3") == 1
    assert "was started with another fingerprint, tasks" in capsys.readouterr().out
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/notes.txt").write_text("keep")
    assert run(tmp_path / "mine") == 1
    assert "holds something else" in capsys.readouterr().out


@pytest.mark.parametrize("context", [4096, None])
def test_a_context_too_small_for_the_longest_task_is_refused(
    context: int | None, tmp_path: Path, local: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    local["context"] = context
    assert run(tmp_path / "out") == 1
    assert "OLLAMA_CONTEXT_LENGTH=32768" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_a_hosted_run_stops_at_its_spending_limit(
    tmp_path: Path, local: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    hosted = ["--model", "openai:scripted", "--output", str(tmp_path / "out")]
    prices = ["--usd-per-million", "10", "10"]
    try:
        assert cli.main([*hosted, *prices, "--max-usd", "0.05"]) == 1
        assert "Stopped: the spending limit was reached" in capsys.readouterr().out
        rows = [json.loads(each) for each in (tmp_path / "out/rows.jsonl").read_text().splitlines()]
        assert rows and sum(row["cost"] for row in rows) <= 0.05
        assert cli.main([*hosted, *prices, "--max-usd", "5"]) == 0
        assert "in all" in capsys.readouterr().out
    finally:
        clear_model_prices()
