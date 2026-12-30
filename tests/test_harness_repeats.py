"""An agent that goes round in circles: ``Agent(max_repeat_tool_calls=...)``.

What matters here: the same calls made once too often are not run, whichever tool they
are to; the model is told so, or the run ends; and an agent that is getting somewhere,
though it runs the same test after every edit, is left alone.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import Message, ToolResultBlock, ToolUseBlock
from adapt_agent.harness import (
    DEFER,
    Agent,
    Checkpoint,
    CodeInterpreter,
    Route,
    Router,
    ScriptedDecisions,
    ScriptedProvider,
    Summarize,
    ToolFinished,
    tool,
)
from adapt_agent.harness.repeats import REPEATED, repeated_turns
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from tests.monty_support import stand_in


class Desk:
    """Tools that note each time they run."""

    def __init__(self) -> None:
        self.ran: list[str] = []

        @tool(parallel_safe=True)
        def look(order_id: str) -> str:
            """Look an order up."""
            self.ran.append(f"look {order_id}")
            raise LookupError("no such order")

        @tool
        def edit(line: int) -> str:
            """Change a line."""
            self.ran.append(f"edit {line}")
            return "changed"

        self.tools = [look, edit]


LOOK = ("look", {"order_id": "7"})


def spinning(desk: Desk, script: Any = lambda request: tool_calls(LOOK), **options: Any) -> Agent:
    return Agent(model=ScriptedProvider(script), tools=desk.tools, **options)


def answers(result: Any) -> list[str]:
    return [block.content for message in result.messages for block in message.tool_results]


# -- what becomes of a repeat ---------------------------------------------------------------


def test_the_model_is_told_and_its_call_is_not_run() -> None:
    desk = Desk()
    script = [tool_calls(LOOK), tool_calls(LOOK), tool_calls(LOOK), "There is no order 7."]
    result = spinning(desk, script, max_repeat_tool_calls=2).run("Order 7?")
    assert desk.ran == ["look 7", "look 7"]
    assert answers(result)[2] == f"Tool call 'look' was not run: {REPEATED}."
    assert (result.output, result.stop_reason) == ("There is no order 7.", "end_turn")
    assert len(result.trajectory.tool_calls) == 3  # it is on record as a call that was made


def test_a_model_that_does_not_listen_is_told_each_time_until_its_turns_run_out() -> None:
    desk = Desk()
    result = spinning(desk, max_repeat_tool_calls=1, max_turns=5).run("Order 7?")
    assert desk.ran == ["look 7"] and result.stop_reason == "max_turns"
    assert sum(REPEATED in answer for answer in answers(result)) == 4


def test_or_the_run_ends_there() -> None:
    desk = Desk()
    agent = spinning(desk, max_repeat_tool_calls=2, on_repeat="stop", max_turns=9)
    result = agent.run("Order 7?")
    assert desk.ran == ["look 7", "look 7"]
    assert (result.stop_reason, result.output) == ("max_repeat_tool_calls", "")
    assert result.trajectory.steps == 3
    # The unrun call is still answered, so the transcript is valid as history.
    assert "too many turns running" in answers(result)[-1]


def test_there_is_no_limit_unless_one_is_set() -> None:
    desk = Desk()
    assert spinning(desk, max_turns=6).run("Order 7?").stop_reason == "max_turns"
    assert len(desk.ran) == 6


def test_repeats_count_towards_the_other_limits() -> None:
    desk = Desk()
    agent = spinning(desk, max_repeat_tool_calls=1, max_tool_calls=3, max_turns=9)
    result = agent.run("Order 7?")
    assert result.stop_reason == "max_tool_calls" and result.trajectory.steps == 4


def test_an_interpreter_is_held_to_it_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run this is for: the same syntax error, sent until the turns ran out."""
    monkeypatch.setitem(sys.modules, "pydantic_monty", stand_in())
    broken = tool_calls(call_tool("run_code", {"code": "total = = 1"}))
    model = ScriptedProvider([broken, broken, broken, "I could not work it out."])
    result = Agent(model=model, tools=[CodeInterpreter()], max_repeat_tool_calls=2).run("Go")
    assert ["raised an error" in answer for answer in answers(result)] == [True, True, False]
    assert REPEATED in answers(result)[2]


def test_a_stream_shows_that_the_call_was_not_run() -> None:
    agent = spinning(Desk(), max_repeat_tool_calls=1, max_turns=2)

    async def events() -> list[Any]:
        return [event async for event in agent.astream("Order 7?")]

    finished = [event for event in asyncio.run(events()) if isinstance(event, ToolFinished)]
    assert [REPEATED in event.result.content for event in finished] == [False, True]


def test_a_sub_agent_that_went_round_in_circles_has_no_answer_to_give() -> None:
    finder = spinning(Desk(), name="finder", max_repeat_tool_calls=1, on_repeat="stop")
    boss = Agent(
        model=ScriptedProvider([tool_calls(("finder", {"input": "Order 7?"})), "No idea."]),
        tools=[finder.as_tool()],
    )
    assert "it kept making the same tool call" in answers(boss.run("Order 7?"))[0]


def test_a_lighter_model_that_repeats_itself_gives_way_to_the_agents_own() -> None:
    desk = Desk()
    agent = Agent(
        model=ScriptedProvider(
            lambda request: tool_calls(LOOK) if request.settings.get("model") else reply("Gone.")
        ),
        router=Router(ScriptedDecisions(["quick"]), [Route("quick", "Easy.", model="small")]),
        tools=desk.tools,
        max_repeat_tool_calls=1,
    )
    result = agent.run("Order 7?")
    assert result.output == "Gone." and desk.ran == ["look 7"]


# -- what is a repeat ------------------------------------------------------------------------


def test_an_agent_that_is_getting_somewhere_is_left_alone() -> None:
    """It makes the same call every turn, beside one that is new."""
    desk = Desk()
    script = [tool_calls(("edit", {"line": n}), LOOK) for n in range(4)]
    spinning(desk, [*script, "Done."], max_repeat_tool_calls=1).run("Fix it")
    assert len(desk.ran) == 8


def test_the_same_calls_in_another_order_are_a_repeat() -> None:
    desk = Desk()
    both = [("look", {"order_id": "7"}), ("look", {"order_id": "8"})]
    script = [tool_calls(*both), tool_calls(*reversed(both)), tool_calls(both[0]), "Done."]
    result = spinning(desk, script, max_repeat_tool_calls=1).run("Orders 7 and 8?")
    assert sorted(desk.ran) == ["look 7", "look 8"]
    assert sum(REPEATED in answer for answer in answers(result)) == 3


def turn(*calls: ToolUseBlock) -> list[Message]:
    results = tuple(ToolResultBlock(call.id, "ok") for call in calls)
    return [Message("assistant", calls), Message("user", results)]


A, B = call_tool("a", {"x": 1, "y": [True]}), call_tool("b")
SAME_AS_A = call_tool("a", {"y": [True], "x": 1})
NEARLY_A = call_tool("a", {"x": 1, "y": [1]})
FINAL = call_tool("final_result", {"total": 1})


@pytest.mark.parametrize(
    ("messages", "turns"),
    [
        ([*turn(A)], 1),
        ([*turn(A), *turn(SAME_AS_A), *turn(A)], 3),
        ([*turn(A), *turn(NEARLY_A)], 1),
        ([*turn(A), *turn(B), *turn(A)], 1),
        ([*turn(A, B), *turn(A)], 2),
        ([*turn(A), *turn(A, B)], 1),
        ([*turn(A), Message.user("And again?"), *turn(A)], 1),
        ([*turn(A), Message.assistant("Hm."), *turn(A)], 1),
        ([*turn(FINAL, A), *turn(A)], 1),
        ([Message.user("Hi")], 0),
        ([], 0),
    ],
)
def test_turns_that_make_the_same_calls_are_counted(messages: list[Message], turns: int) -> None:
    assert repeated_turns(messages[:-1] if messages and turns else messages) == turns


def test_an_earlier_question_does_not_count_against_a_later_one() -> None:
    desk = Desk()
    session = spinning(desk, [tool_calls(LOOK), "No."] * 3, max_repeat_tool_calls=1).session()
    for _ in range(3):
        assert session.run("Order 7?").output == "No."
    assert len(desk.ran) == 3


def test_a_run_that_was_paused_is_held_to_the_same_limit() -> None:
    gate = GovernanceGate(tool_policy=ToolPolicy(require_approval=["look"]))
    desk = Desk()
    script = [tool_calls(call_tool(*LOOK, id=str(n))) for n in range(2)]
    options = {"gate": gate, "approve": DEFER, "max_repeat_tool_calls": 1}
    agent = spinning(desk, [*script, "Done."], **options)
    paused = agent.run("Order 7?")
    done = agent.resume(paused, decisions={"0": True})
    # Nobody is asked to approve the same call again.
    assert (done.output, desk.ran) == ("Done.", ["look 7"]) and REPEATED in answers(done)[1]


def summarised(request: Any, spin: Any = LOOK) -> Any:
    """A model that repeats itself, and is asked for a summary after each turn."""
    if request.messages[-1].text.startswith("Summarize the transcript"):
        return "<summary>Order 7 was looked up.</summary>"
    return tool_calls(spin)


EVERY_TURN = Summarize(trigger_tokens=1)


@pytest.mark.parametrize("examples", [0, 2])
def test_a_summary_does_not_let_a_run_start_again(examples: int) -> None:
    """Each turn is summarised, so the conversation never holds two of them."""
    desk = Desk()
    shown = [Message.user("Order 1?"), Message.assistant("Sent.")][:examples]
    options = {"context": EVERY_TURN, "few_shot": shown, "max_turns": 9}
    agent = spinning(desk, summarised, max_repeat_tool_calls=2, on_repeat="stop", **options)
    result = agent.run("Order 7?")
    assert desk.ran == ["look 7", "look 7"] and len(result.summaries) == 2
    assert result.stop_reason == "max_repeat_tool_calls"


def test_a_summarised_run_that_was_paused_is_held_to_the_same_limit() -> None:
    gate = GovernanceGate(tool_policy=ToolPolicy(require_approval=["look"]))
    desk = Desk()
    options = {"gate": gate, "approve": DEFER, "context": EVERY_TURN, "on_repeat": "stop"}
    agent = spinning(desk, summarised, max_repeat_tool_calls=2, max_turns=9, **options)
    result = agent.run("Order 7?")
    for _ in range(2):
        assert result.stop_reason == "awaiting_approval"
        checkpoint = Checkpoint(json.loads(json.dumps(result.checkpoint.to_record())))
        waiting = [call.id for call in result.pending]
        result = agent.resume(checkpoint, decisions=dict.fromkeys(waiting, True))
    assert result.stop_reason == "max_repeat_tool_calls" and desk.ran == ["look 7"] * 2


def test_a_question_asked_after_a_summary_is_still_a_new_one() -> None:
    desk = Desk()
    script = [tool_calls(LOOK), "No.", "<summary>It was not found.</summary>"]
    script += [tool_calls(LOOK), "<summary>It was not found again.</summary>", "Still no."]
    options = {"context": Summarize(trigger_tokens=1), "max_repeat_tool_calls": 1}
    session = spinning(desk, script[:2], max_repeat_tool_calls=1).session()
    session.run("Order 7?")
    later = spinning(desk, script[2:], **options)
    assert later.run("And now?", history=session.messages).output == "Still no."
    assert desk.ran == ["look 7", "look 7"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_repeat_tool_calls": 0}, "max_repeat_tool_calls"),
        ({"max_repeat_tool_calls": True}, "max_repeat_tool_calls"),
        ({"on_repeat": "ignore"}, "on_repeat must be 'warn' or 'stop'"),
    ],
)
def test_a_limit_that_makes_no_sense_is_refused(options: dict[str, Any], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        spinning(Desk(), **options)
