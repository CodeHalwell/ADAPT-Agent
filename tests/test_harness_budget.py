"""Run budgets: ``Agent(budget=Budget(tokens=..., cost=...))``.

The run's spend is counted after every model call, summary calls included, and
checked before each model call and before the tools a reply asked for run. A
run that reaches its budget stops with ``stop_reason="budget"``; the calls in
the reply that reached it are answered as not run, so the history stays valid.
A cost budget fails closed: no known price for the model, no agent and no run.

Everything runs offline on ``ScriptedProvider``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate
from adapt_agent.core.messages import ModelResponse
from adapt_agent.harness import (
    Agent,
    Budget,
    Hooks,
    ModelRequest,
    RunFinished,
    RunLog,
    ScriptedProvider,
    Summarize,
    TextEvent,
    ToolFinished,
    tool,
)
from adapt_agent.harness.budget import Spend
from adapt_agent.harness.result import RUN_STOP_REASONS
from adapt_agent.harness.testing import RecordedRequest, call_tool, reply, tool_calls
from adapt_agent.optimization import OptimizableAgent
from adapt_agent.optimization.pricing import clear_model_prices, set_model_prices
from adapt_agent.optimization.providers import ProviderResponseError, TokenUsage
from adapt_agent.optimization.retry import RetryPolicy

MTOK = 1_000_000


class Spy:
    """A tool that records each call it actually receives."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def tool(self) -> Any:
        @tool
        def act(target: str) -> str:
            """Act on a target."""
            self.ran.append(target)
            return f"acted on {target}"

        return act


class RecordingGate(GovernanceGate):
    """Allows everything, and records each tool call it is asked about."""

    def __init__(self) -> None:
        super().__init__()
        self.checked: list[str] = []

    def check_tool_call(self, tool_name: str, arguments: Any = None, *, state: Any = None) -> Any:
        self.checked.append(tool_name)
        return super().check_tool_call(tool_name, arguments, state=state)


def make_agent(script: Any, spy: Spy | None = None, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("tools", [(spy or Spy()).tool()])
    return Agent(model=model, **kw), model


@pytest.fixture
def priced() -> Iterator[None]:
    """``scripted`` at $1 per million input tokens and $2 per million output."""
    clear_model_prices()
    set_model_prices({"scripted": (1.0, 2.0)})
    yield
    clear_model_prices()


@pytest.fixture
def unpriced() -> Iterator[None]:
    clear_model_prices()
    yield
    clear_model_prices()


class Unmetered(ScriptedProvider):
    """A provider that, like some inference servers, reports no usage."""

    def respond(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return dataclasses.replace(super().respond(*args, **kwargs), usage=None)


def rejected(input_tokens: int, output_tokens: int) -> Any:
    """A model turn the provider was billed for, then rejected, as Bedrock
    rejects a malformed one: the error carries the usage it reported."""

    def turn(request: RecordedRequest) -> Any:
        raise ProviderResponseError(
            "scripted model 'scripted' did not produce a usable turn",
            stop_reason="malformed_model_output",
            usage=TokenUsage(input_tokens, output_tokens, 1),
        )

    return turn


#: Retries every error at once, a rejected answer included.
RETRY_ALL = RetryPolicy(attempts=3, initial_backoff=0.0, jitter=0.0, is_transient=lambda exc: True)


class Backup(ScriptedProvider):
    """A fallback provider of its own."""

    name = "backup"


def answered(messages: list[Any]) -> bool:
    """Whether every tool call in ``messages`` has exactly one result, in the
    next message."""
    for place, message in enumerate(messages):
        calls = [call.id for call in message.tool_calls]
        if not calls:
            continue
        if place + 1 >= len(messages):
            return False
        answers = [result.tool_use_id for result in messages[place + 1].tool_results]
        if answers != calls:
            return False
    return True


# -- the Budget value ----------------------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"tokens": 0},
        {"tokens": -5},
        {"tokens": 1.5},
        {"tokens": True},
        {"cost": 0},
        {"cost": -1.0},
        {"cost": float("nan")},
        {"cost": float("inf")},
        {"cost": True},
        {"cost": "1.0"},
    ],
)
def test_a_budget_must_name_a_positive_limit(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Budget"):
        Budget(**kw)


def test_a_budget_may_limit_tokens_cost_or_both() -> None:
    assert Budget(tokens=10).cost is None
    assert Budget(cost=1).tokens is None
    assert Budget(tokens=10, cost=0.5) == Budget(10, 0.5)


def test_the_agent_takes_only_a_budget() -> None:
    with pytest.raises(TypeError, match="Budget"):
        make_agent([], budget={"tokens": 10})


def test_the_new_stop_reason_is_listed() -> None:
    assert "budget" in RUN_STOP_REASONS


# -- token budgets -------------------------------------------------------------------


def test_a_reply_that_spends_the_budget_has_its_calls_answered_without_running() -> None:
    spy = Spy()
    gate = RecordingGate()
    script = [
        tool_calls(
            call_tool("act", {"target": "a"}, id="a"),
            call_tool("act", {"target": "b"}, id="b"),
            text="On it.",
            usage=(80, 20),
        ),
        reply("never sent"),
    ]
    agent, model = make_agent(script, spy, gate=gate, budget=Budget(tokens=100))
    result = agent.run("go")

    assert result.stop_reason == "budget"
    assert spy.ran == [] and gate.checked == [] and result.decisions == []
    assert len(model.requests) == 1  # no further model call
    answer = result.messages[-1]
    assert answer.role == "user"
    assert [r.tool_use_id for r in answer.tool_results] == ["a", "b"]
    assert all(r.is_error and "budget was spent" in r.content for r in answer.tool_results)
    assert answered(result.messages)
    assert result.output == "" and result.messages[-2].text == "On it."
    assert result.trajectory.tool_names == ["act", "act"]
    assert "not run" in result.trajectory.tool_calls[0].result
    assert (result.usage.input_tokens, result.usage.output_tokens) == (80, 20)
    assert result.to_record()["stop_reason"] == "budget"


def test_a_run_under_its_budget_carries_on() -> None:
    spy = Spy()
    script = [
        tool_calls(call_tool("act", {"target": "a"}), usage=(80, 19)),
        reply("Done.", usage=(1, 0)),
    ]
    agent, model = make_agent(script, spy, budget=Budget(tokens=100))
    result = agent.run("go")
    assert (result.stop_reason, result.output) == ("end_turn", "Done.")
    assert spy.ran == ["a"]
    assert result.usage.total_tokens == 100


def test_a_final_answer_ends_the_run_with_its_own_stop_reason() -> None:
    """A reply that ends the run anyway leaves nothing for the budget to stop."""
    agent, _ = make_agent([reply("All done.", usage=(500, 500))], budget=Budget(tokens=10))
    result = agent.run("go")
    assert (result.stop_reason, result.output) == ("end_turn", "All done.")


def test_spend_adds_up_over_the_run() -> None:
    spy = Spy()
    script = [
        tool_calls(call_tool("act", {"target": "a"}), usage=(30, 10)),
        tool_calls(call_tool("act", {"target": "b"}), usage=(40, 10)),
        tool_calls(call_tool("act", {"target": "c"}), usage=(5, 5)),
        reply("never sent"),
    ]
    agent, model = make_agent(script, spy, budget=Budget(tokens=100))
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert spy.ran == ["a", "b"]  # 40, then 90, then 100 tokens spent
    assert len(model.requests) == 3
    assert answered(result.messages)


def test_a_paused_turn_is_not_resumed_once_the_budget_is_spent() -> None:
    agent, model = make_agent(
        [reply("Working.", stop_reason="pause_turn", usage=(100, 0)), reply("never sent")],
        budget=Budget(tokens=50),
    )
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1


def test_a_summary_call_counts_and_no_turn_follows_once_it_spends_the_budget() -> None:
    @tool
    def read_log(day: str) -> str:
        """The support log for a day."""
        return f"{day}: " + "routine entry. " * 200

    model = ScriptedProvider(
        [
            tool_calls(("read_log", {"day": "Monday"}), usage=(10, 10)),
            reply("<summary>Monday's log is routine.</summary>", usage=(400, 100)),
            reply("never sent"),
        ]
    )
    agent = Agent(
        model=model,
        tools=[read_log],
        context=Summarize(trigger_tokens=200),
        budget=Budget(tokens=500),
    )
    result = agent.run("Anything odd in the logs?")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 2  # the turn, then the summary; no turn after it
    assert len(result.summaries) == 1
    assert result.usage.total_tokens == 520
    assert result.messages[-1].role == "user"
    assert answered(result.messages)


def test_each_run_has_its_own_budget() -> None:
    spy = Spy()
    script = [
        reply("One.", usage=(100, 0)),
        tool_calls(call_tool("act", {"target": "a"}), usage=(100, 0)),
        reply("Two."),
    ]
    agent, _ = make_agent(script, spy, budget=Budget(tokens=150))
    session = agent.session()
    assert session.run("first").stop_reason == "end_turn"
    second = session.run("second")
    assert (second.stop_reason, spy.ran) == ("end_turn", ["a"])


def test_a_session_carries_on_after_a_budget_stop() -> None:
    script = [
        tool_calls(call_tool("act", {"target": "a"}, id="a"), usage=(100, 0)),
        reply("Fresh start.", usage=(1, 0)),
    ]
    agent, model = make_agent(script, budget=Budget(tokens=50))
    session = agent.session()
    assert session.run("first").stop_reason == "budget"
    assert session.run("second").output == "Fresh start."
    sent = list(model.requests[1].messages)
    assert answered(sent)
    assert sent[2].tool_results[0].tool_use_id == "a"


# -- cost budgets --------------------------------------------------------------------


def test_a_cost_budget_stops_the_run_once_spent(priced: None) -> None:
    spy = Spy()
    script = [
        tool_calls(call_tool("act", {"target": "a"}), usage=(MTOK, 0)),  # $1.00
        tool_calls(call_tool("act", {"target": "b"}), usage=(0, MTOK // 4)),  # $0.50
        reply("never sent"),
    ]
    agent, model = make_agent(script, spy, budget=Budget(cost=1.5))
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert spy.ran == ["a"]
    assert len(model.requests) == 2
    assert result.cost_usd == pytest.approx(1.5)
    assert result.usage.cost_usd == pytest.approx(1.5)


def test_the_cost_is_priced_for_the_model_the_run_asks_for(priced: None) -> None:
    """A reply naming another model (a dated snapshot, say) is still priced
    for the model asked for, as the provider prices it."""
    spy = Spy()
    turn = tool_calls(call_tool("act", {"target": "a"}), usage=(MTOK, 0))
    script = [ModelResponse(turn.content, turn.stop_reason, usage=turn.usage, model="snap-1")]
    agent, _ = make_agent([*script, reply("never sent")], spy, budget=Budget(cost=1.0))
    result = agent.run("go")
    assert (result.stop_reason, result.model, spy.ran) == ("budget", "snap-1", [])
    assert result.cost_usd == pytest.approx(1.0)


def test_usage_a_hook_reports_is_priced_by_the_run(priced: None) -> None:
    """A reply a ``before_model`` hook gives in place of the model carries
    tokens but no cost; the run prices them itself."""

    def cached(ctx: Any, request: ModelRequest) -> ModelResponse:
        return tool_calls(call_tool("act", {"target": "a"}), usage=(MTOK, 0))

    spy = Spy()
    agent, model = make_agent([], spy, hooks=Hooks(before_model=cached), budget=Budget(cost=1.0))
    result = agent.run("go")
    assert (result.stop_reason, spy.ran, model.requests) == ("budget", [], [])
    assert result.cost_usd == pytest.approx(1.0)


def test_a_cost_budget_needs_a_price_for_the_model(unpriced: None) -> None:
    with pytest.raises(ValueError, match="no price is known for model 'scripted'"):
        make_agent([], budget=Budget(cost=1.0))
    make_agent([], budget=Budget(tokens=10))  # a token budget needs no price
    set_model_prices({"*": (1.0, 1.0)})
    make_agent([], budget=Budget(cost=1.0))  # a default price is a price


def test_a_cost_budget_is_checked_again_when_a_run_starts(priced: None) -> None:
    """A tuned config can change the model after the agent was built."""
    agent, model = make_agent([reply("never sent")], budget=Budget(cost=1.0))
    OptimizableAgent.from_agent(agent).apply({"agent.model": "unpriced-model"})
    with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
        agent.run("go")
    with pytest.raises(ValueError, match="no price"):
        asyncio.run(agent.arun("go"))

    async def stream() -> list[Any]:
        return [event async for event in agent.astream("go")]

    with pytest.raises(ValueError, match="no price"):
        asyncio.run(stream())
    assert model.requests == []


def test_a_price_removed_since_the_agent_was_built_stops_the_run_starting(priced: None) -> None:
    agent, model = make_agent([reply("never sent")], budget=Budget(cost=1.0))
    clear_model_prices()
    with pytest.raises(ValueError, match="no price is known for model 'scripted'"):
        agent.run("go")
    assert model.requests == []


def test_a_cost_that_turns_unknown_mid_run_stops_the_run(priced: None) -> None:
    """The run's price went away part-way through: the next call's cost is
    unknown, which is never taken for a cost of zero."""
    ran: list[str] = []

    @tool
    def forget(target: str) -> str:
        """Drop every price."""
        ran.append(target)
        clear_model_prices()
        return "forgotten"

    script = [
        tool_calls(call_tool("forget", {"target": "a"}), usage=(10, 0)),
        tool_calls(call_tool("forget", {"target": "b"}), usage=(10, 0)),
        reply("never sent"),
    ]
    agent, model = make_agent(script, tools=[forget], budget=Budget(cost=100.0))
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert ran == ["a"]
    assert len(model.requests) == 2
    assert answered(result.messages)


@pytest.mark.parametrize("budget", [Budget(tokens=1_000_000), Budget(cost=100.0)])
def test_a_call_that_reports_no_usage_stops_the_run(priced: None, budget: Budget) -> None:
    """What a call spent is unknown when its provider reports no usage: never
    taken for nothing, whichever limit the budget sets."""
    spy = Spy()
    script = [tool_calls(call_tool("act", {"target": "a"}, id="a")), reply("never sent")]
    model = Unmetered(script)
    result = Agent(model=model, tools=[spy.tool()], budget=budget).run("go")
    assert result.stop_reason == "budget"
    assert spy.ran == []
    assert len(model.requests) == 1
    assert "budget was spent" in result.messages[-1].tool_results[0].content
    assert answered(result.messages)


def test_a_run_without_a_budget_is_not_stopped_by_missing_usage() -> None:
    spy = Spy()
    script = [tool_calls(call_tool("act", {"target": "a"})), reply("Done.")]
    result = Agent(model=Unmetered(script), tools=[spy.tool()]).run("go")
    assert (result.stop_reason, result.output, spy.ran) == ("end_turn", "Done.", ["a"])


def test_a_cached_answer_from_a_hook_costs_nothing() -> None:
    """A reply a ``before_model`` hook gives in place of the model, with no
    usage, made no provider call: the budget is not touched."""
    calls = iter([tool_calls(call_tool("act", {"target": "a"}))])

    def cached(ctx: Any, request: ModelRequest) -> ModelResponse | None:
        return next(calls, None)

    spy = Spy()
    agent, model = make_agent(
        [reply("Done.", usage=(1, 1))],
        spy,
        hooks=Hooks(before_model=cached),
        budget=Budget(tokens=100),
    )
    result = agent.run("go")
    assert (result.stop_reason, result.output, spy.ran) == ("end_turn", "Done.", ["a"])
    assert len(model.requests) == 1


def test_a_hook_cannot_call_the_model_again_after_a_call_reported_no_usage() -> None:
    """Within one ``around_model`` hook, a call whose spend is unknown stops
    the next ``call_next`` too."""

    def twice(ctx: Any, request: ModelRequest, call_next: Any) -> ModelResponse:
        call_next()
        return call_next()

    model = Unmetered([reply("first"), reply("second")])
    agent = Agent(model=model, hooks=Hooks(around_model=twice), budget=Budget(tokens=1_000_000))
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1


# -- a reply the provider rejected ------------------------------------------------------


def test_a_reply_the_provider_rejected_counts_though_the_run_fails(tmp_path: Path) -> None:
    """The provider reported the call's usage before it rejected the answer:
    billed all the same, so counted, though the run ends with the error."""
    log = RunLog(tmp_path / "runs.jsonl")
    agent, _ = make_agent([rejected(150, 50)], budget=Budget(tokens=1000), run_log=log)
    with pytest.raises(ProviderResponseError):
        agent.run("go")
    (line,) = Path(log.path).read_text(encoding="utf-8").splitlines()
    usage = json.loads(line)["usage"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (150, 50)


def test_a_retry_after_a_rejected_reply_counts_both_calls() -> None:
    spy = Spy()
    script = [rejected(30, 10), tool_calls(call_tool("act", {"target": "a"}), usage=(20, 5))]
    script.append(reply("Done.", usage=(1, 0)))
    agent, model = make_agent(script, spy, retry=RETRY_ALL, budget=Budget(tokens=1000))
    result = agent.run("go")
    assert (result.stop_reason, result.output, spy.ran) == ("end_turn", "Done.", ["a"])
    assert len(model.requests) == 3
    assert (result.usage.total_tokens, result.usage.calls) == (66, 3)


def test_no_retry_is_tried_once_a_rejected_reply_spends_the_budget() -> None:
    script = [rejected(150, 50), reply("never sent")]
    agent, model = make_agent(script, retry=RETRY_ALL, budget=Budget(tokens=100))
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1
    assert result.usage.total_tokens == 200


def test_no_fallback_is_tried_once_a_rejected_reply_spends_the_budget() -> None:
    backup = Backup([reply("never sent")])
    agent, model = make_agent(
        [rejected(150, 50)],
        retry=RetryPolicy(attempts=1, is_transient=lambda exc: True),
        fallbacks=[backup],
        budget=Budget(tokens=100),
    )
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1 and backup.requests == []
    assert result.usage.total_tokens == 200


def test_a_hook_cannot_call_the_model_again_once_a_rejected_reply_spends_the_budget() -> None:
    """An ``around_model`` hook that catches the rejection and calls again is
    stopped too: the spend is checked before every ``call_next``, not only
    once a call has returned."""

    def again(ctx: Any, request: ModelRequest, call_next: Any) -> ModelResponse:
        try:
            return call_next()
        except ProviderResponseError:
            return call_next()

    agent, model = make_agent(
        [rejected(15, 5), reply("never sent")],
        hooks=Hooks(around_model=again),
        budget=Budget(tokens=10),
    )
    result = agent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1
    assert result.usage.total_tokens == 20


# -- what a stream shows ---------------------------------------------------------------


def test_a_streamed_budget_stop_shows_the_text_and_answers_each_call() -> None:
    agent, _ = make_agent(
        [
            tool_calls(call_tool("act", {"target": "secret"}, id="a"), text="On it.", usage=(9, 1)),
            reply("never sent"),
        ],
        budget=Budget(tokens=10),
    )

    async def collect() -> list[Any]:
        return [event async for event in agent.astream("go")]

    events = asyncio.run(collect())
    assert [type(e) for e in events] == [TextEvent, ToolFinished, RunFinished]
    assert events[0].text == "On it."
    finished = events[1]
    assert finished.call.arguments == {}  # never passed by the gate, so not shown
    assert "budget was spent" in finished.result.content
    result = events[-1].result
    assert result.stop_reason == "budget"
    assert result.trajectory.tool_calls[0].arguments == {}


# -- the run's spend, in one place -----------------------------------------------------


def test_a_child_runs_spend_adds_to_its_parents() -> None:
    """The seam a sub-agent's run uses: its total is added to the parent's
    spend, and the parent's budget counts it."""
    parent = Spend()
    parent.add(TokenUsage(10, 5, 1), 0.25)
    child = TokenUsage(100, 50, 3, cost_usd=0.75)
    parent.add(child, child.cost_usd)
    assert (parent.tokens, parent.usage.calls, parent.cost) == (165, 4, pytest.approx(1.0))
    assert parent.reached(Budget(cost=1.0)) is not None
    assert parent.reached(Budget(cost=1.5)) is None
    assert parent.reached(Budget(tokens=165)) is not None
    assert parent.reached(None) is None
    parent.add(TokenUsage(1, 0, 1), None)  # a child whose cost is unknown
    assert parent.reached(Budget(cost=1.5)) == "the cost of a model call is unknown"
    assert parent.reached(Budget(tokens=1000)) is None


def test_spend_that_is_unmetered_has_reached_any_budget() -> None:
    """A child's call that reported no usage makes its parent's spend unknown
    too, and a copy keeps it so."""
    parent = Spend()
    child = Spend(parent=parent)
    child.add(TokenUsage(1, 1, 1), 0.0)
    assert parent.reached(Budget(tokens=10)) is None
    child.add_unmetered()
    for spend in (child, parent, parent.copy()):
        assert spend.reached(Budget(tokens=10)) == "a model call did not report its usage"
        assert spend.reached(Budget(cost=10.0)) == "a model call did not report its usage"
        assert spend.reached(None) is None
