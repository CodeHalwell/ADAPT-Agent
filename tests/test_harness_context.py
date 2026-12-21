"""Context management: server-side compaction and clearing, and summaries."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

import pytest

from adapt_agent.core.messages import Message, ModelResponse, RawBlock, TextBlock, ToolSpec
from adapt_agent.harness import (
    Agent,
    ClearToolResults,
    Hooks,
    RunFinished,
    ScriptedProvider,
    ServerCompaction,
    Summarize,
    Summarized,
    tool,
)
from adapt_agent.harness.context import (
    CONTINUE,
    SUMMARY_FRAME,
    SUMMARY_PROMPT,
    as_policies,
    estimate_tokens,
    summary_request,
    summary_text,
)
from adapt_agent.harness.testing import RecordedRequest, reply, tool_calls
from adapt_agent.optimization.providers import ModelProvider

BIG = "x" * 4000  # about 1,000 tokens by the estimate


@tool
def lookup(order_id: str) -> str:
    """Look an order up."""
    return f"order {order_id}: shipped. {BIG}"


def make_agent(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("tools", [lookup])
    return Agent(model=model, **kw), model


# -- server-side policies --------------------------------------------------------


def test_server_compaction_is_sent_as_request_settings() -> None:
    agent, model = make_agent(
        ["ok"], context=ServerCompaction(trigger_tokens=100_000, instructions="Keep order ids.")
    )
    agent.run("hi")
    settings = model.requests[0].settings
    assert settings["betas"] == ["compact-2026-01-12"]
    assert settings["context_management"] == {
        "edits": [
            {
                "type": "compact_20260112",
                "trigger": {"type": "input_tokens", "value": 100_000},
                "instructions": "Keep order ids.",
            }
        ]
    }


def test_clearing_comes_before_compaction_and_both_betas_are_sent() -> None:
    clear = ClearToolResults(
        trigger_tokens=50_000,
        keep=3,
        clear_at_least=10_000,
        exclude_tools=["lookup"],
        clear_inputs=True,
    )
    agent, model = make_agent(["ok"], context=[ServerCompaction(), clear])
    agent.run("hi")
    settings = model.requests[0].settings
    assert settings["betas"] == ["compact-2026-01-12", "context-management-2025-06-27"]
    assert settings["context_management"]["edits"] == [
        {
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": 50_000},
            "keep": {"type": "tool_uses", "value": 3},
            "clear_at_least": {"type": "input_tokens", "value": 10_000},
            "exclude_tools": ["lookup"],
            "clear_tool_inputs": True,
        },
        {"type": "compact_20260112"},
    ]


def test_betas_in_settings_are_kept_alongside_the_policies() -> None:
    agent, model = make_agent(["ok"], context=ServerCompaction(), settings={"betas": "other-beta"})
    agent.run("hi")
    assert model.requests[0].settings["betas"] == ["other-beta", "compact-2026-01-12"]
    assert agent.settings == {"betas": "other-beta"}  # the agent's own settings are untouched


def test_context_management_cannot_be_set_twice() -> None:
    with pytest.raises(ValueError, match="both"):
        make_agent(
            ["ok"],
            context=ServerCompaction(),
            settings={"context_management": {"edits": []}},
        )


def test_server_policies_need_a_provider_that_has_them() -> None:
    class Plain(ModelProvider):
        def complete(self, prompt: str, **kw: Any) -> str:
            return ""

        def respond(self, messages: Any, **kw: Any) -> ModelResponse:
            return reply("ok")

    with pytest.raises(ValueError, match="Summarize"):
        Agent(model=Plain("m"), context=ClearToolResults())
    Agent(model=Plain("m"), context=Summarize(trigger_tokens=10))  # works anywhere


def test_a_compaction_block_stays_in_the_history_and_goes_back() -> None:
    compaction = RawBlock("anthropic", {"type": "compaction", "content": "earlier work"})
    first = ModelResponse((compaction, TextBlock("Shipped.")), "end_turn")
    agent, model = make_agent([first, "You're welcome."], context=ServerCompaction())
    session = agent.session()
    session.run("Where is 1042?")
    session.run("Thanks")
    sent = model.requests[1].messages
    assert sent[1].content[0] is compaction  # verbatim, as the API requires


@pytest.mark.parametrize(
    ("make", "error"),
    [
        (lambda: ServerCompaction(trigger_tokens=0), ValueError),
        (lambda: ServerCompaction(instructions=" "), ValueError),
        (lambda: ClearToolResults(keep=-1), ValueError),
        (lambda: ClearToolResults(exclude_tools="lookup"), TypeError),
        (lambda: ClearToolResults(exclude_tools=[""]), TypeError),
        (lambda: Summarize(trigger_tokens=None), ValueError),  # type: ignore[arg-type]
        (lambda: Summarize(trigger_tokens=True), ValueError),
        (lambda: Summarize(trigger_tokens=10, instructions=""), ValueError),
        (lambda: as_policies([Summarize(10), Summarize(20)]), ValueError),
        (lambda: as_policies(["summarise"]), TypeError),  # type: ignore[list-item]
    ],
)
def test_policies_check_their_settings(make: Any, error: type) -> None:
    with pytest.raises(error):
        make()


def test_policies_are_one_or_several() -> None:
    summary = Summarize(10)
    assert as_policies(None) == ()
    assert as_policies(summary) == (summary,)
    assert as_policies([summary, ServerCompaction()]) == (summary, ServerCompaction())


# -- Summarize -------------------------------------------------------------------


def summary_turn(request: RecordedRequest) -> str:
    assert request.messages[-1].text.endswith(SUMMARY_PROMPT)
    return "<summary>Order 1042 was looked up: shipped.</summary>"


def test_a_long_conversation_is_summarised_and_carries_on_afresh() -> None:
    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1042"})), summary_turn, "It has shipped."],
        context=Summarize(trigger_tokens=500),
    )
    result = agent.run("Where is 1042?")

    summary_call, after = model.requests[1], model.requests[2]
    # The summary call is the conversation as it was, plus the instruction,
    # with the same tools (dropping them would invalidate the history).
    results = summary_call.messages[-1]
    assert results.tool_results and results.content[-1] == TextBlock(SUMMARY_PROMPT)
    assert summary_call.tools == model.requests[0].tools
    # Then a fresh conversation: one user message holding the summary.
    frame = SUMMARY_FRAME.format(summary="Order 1042 was looked up: shipped.")
    assert after.messages == (Message("user", (TextBlock(frame), TextBlock(CONTINUE))),)

    assert result.output == "It has shipped."
    assert result.messages[0] == after.messages[0]
    (summary,) = result.summaries
    assert summary.text == "Order 1042 was looked up: shipped."
    assert summary.turn == 1
    assert [m.role for m in summary.replaced] == ["user", "assistant", "user"]
    # The summary call is not a turn, but its tokens are paid for.
    assert result.trajectory.steps == 2
    assert result.usage.calls == 3
    record = result.to_record()
    assert record["summaries"][0]["text"] == summary.text
    assert len(record["summaries"][0]["replaced"]) == 3


def test_a_new_user_turn_is_kept_word_for_word_after_the_summary() -> None:
    history = [Message.user(f"Tell me about order 1. {BIG}"), Message.assistant("It shipped.")]
    agent, model = make_agent(
        ["<summary>Order 1 shipped.</summary>", "Order 2 is pending."],
        context=Summarize(trigger_tokens=500),
    )
    result = agent.run("And order 2?", history=history)
    summary_call, after = model.requests
    # The new turn is not part of what is summarised...
    assert [m.text for m in summary_call.messages] == [
        history[0].text,
        "It shipped.",
        SUMMARY_PROMPT,
    ]
    # ...and follows the summary unchanged.
    (opening,) = after.messages
    assert opening.content[1:] == (TextBlock("And order 2?"),)
    assert result.summaries[0].replaced == (*history, Message.user("And order 2?"))


def test_nothing_is_summarised_before_the_model_has_said_anything() -> None:
    agent, model = make_agent(["ok"], context=Summarize(trigger_tokens=10))
    agent.run(f"A long question. {BIG}")
    assert len(model.requests) == 1
    assert model.requests[0].messages[-1].text.startswith("A long question.")


def test_a_short_conversation_is_left_alone() -> None:
    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), "done"],
        context=Summarize(trigger_tokens=100_000),
    )
    result = agent.run("hi")
    assert len(model.requests) == 2 and result.summaries == []


def test_the_reported_size_counts_when_it_is_larger_than_the_estimate() -> None:
    agent, model = make_agent(
        [
            tool_calls(("lookup", {"order_id": "1"}), usage=(90_000, 50)),
            "<summary>s</summary>",
            "done",
        ],
        tools=[tool(lambda order_id: "short", name="lookup", description="Look up.")],
        context=Summarize(trigger_tokens=80_000),
    )
    assert agent.run("hi").summaries[0].text == "s"


@pytest.mark.parametrize(
    "bad_summary",
    [
        reply("", stop_reason="end_turn"),
        reply("<summary>half", stop_reason="max_tokens"),
        reply("no", stop_reason="refusal"),
        reply("<summary>half", stop_reason="pause_turn"),
        tool_calls(("lookup", {"order_id": "9"}), text="Let me check that first."),
    ],
    ids=["empty", "cut-off", "refused", "paused", "tool-call"],
)
def test_a_failed_summary_leaves_the_conversation_and_is_not_retried(
    bad_summary: ModelResponse, caplog: pytest.LogCaptureFixture
) -> None:
    agent, model = make_agent(
        [
            tool_calls(("lookup", {"order_id": "1"})),
            bad_summary,
            tool_calls(("lookup", {"order_id": "2"})),
            "done",
        ],
        context=Summarize(trigger_tokens=500),
    )
    with caplog.at_level(logging.WARNING, logger="adapt_agent.harness.loop"):
        result = agent.run("hi")
    assert result.output == "done" and result.summaries == []
    assert len(model.requests) == 4  # one summary attempt, then the turns carry on
    assert model.requests[2].messages[0] == Message.user("hi")  # the conversation kept
    assert "without one" in caplog.text
    assert [call.arguments for call in result.trajectory.tool_calls] == [
        {"order_id": "1"},
        {"order_id": "2"},
    ]  # a call in the summary reply is not run


def test_examples_stay_ahead_of_the_summary() -> None:
    examples = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), "<summary>s</summary>", "done"],
        few_shot=examples,
        context=Summarize(trigger_tokens=500),
    )
    agent.run("hi")
    after = model.requests[2].messages
    assert [m.text for m in after[:2]] == ["Q?", "A."]
    assert len(after) == 3 and after[2].text.startswith("[The conversation so far")


def test_a_resumed_session_keeps_its_examples_ahead_of_a_summary() -> None:
    examples = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
    agent, model = make_agent(
        ["first", tool_calls(("lookup", {"order_id": "1"})), "<summary>s</summary>", "done"],
        few_shot=examples,
        context=Summarize(trigger_tokens=500),
    )
    session = agent.session()
    session.run("hi")
    session.run("and now?")  # the history the run resumes from starts with the examples
    after = model.requests[-1].messages
    assert [m.text for m in after[:2]] == ["Q?", "A."]
    assert len(after) == 3 and after[2].text.startswith("[The conversation so far")


def test_hooks_see_the_summary_call_and_may_answer_it() -> None:
    purposes: list[str] = []

    def before_model(ctx: Any, request: Any) -> Any:
        purposes.append(request.purpose)
        return reply("<summary>from a hook</summary>") if request.purpose == "summary" else None

    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), "done"],
        hooks=Hooks(before_model=before_model),
        context=Summarize(trigger_tokens=500),
    )
    result = agent.run("hi")
    assert purposes == ["turn", "summary", "turn"]
    assert result.summaries[0].text == "from a hook"
    assert len(model.requests) == 2


def test_a_streamed_run_reports_the_summary() -> None:
    agent, _ = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), "<summary>s</summary>", "done"],
        context=Summarize(trigger_tokens=500),
    )

    async def collect() -> list[Any]:
        return [event async for event in agent.astream("hi")]

    events = asyncio.run(collect())
    (summarized,) = [e for e in events if isinstance(e, Summarized)]
    assert summarized.summary.text == "s" and summarized.turn == 1
    assert isinstance(events[-1], RunFinished)
    assert events[-1].result.summaries == [summarized.summary]


def test_a_session_carries_on_from_the_summary() -> None:
    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), "<summary>s</summary>", "done", "again"],
        context=Summarize(trigger_tokens=500),
    )
    session = agent.session()
    session.run("hi")
    session.run("and now?")
    assert model.requests[-1].messages[0].text.startswith("[The conversation so far")
    assert model.requests[-1].messages[-1] == Message.user("and now?")


def test_a_paused_turn_is_not_summarised() -> None:
    agent, model = make_agent(
        [reply(BIG, stop_reason="pause_turn"), "done"],
        context=Summarize(trigger_tokens=10),
    )
    assert agent.run("hi").summaries == []
    assert len(model.requests) == 2


# -- helpers ----------------------------------------------------------------------


def test_the_summary_instruction_joins_the_last_user_message() -> None:
    conversation: Sequence[Message] = [Message.user("a"), Message.assistant("b")]
    assert summary_request(conversation, "sum")[-1] == Message.user("sum")
    joined = summary_request([Message.user("a")], "sum")
    assert joined == [Message("user", (TextBlock("a"), TextBlock("sum")))]


def test_the_summary_is_read_from_its_tags() -> None:
    assert summary_text("<summary> a </summary>") == "a"
    assert summary_text("thinking... <summary>one</summary> <summary>two</summary>") == "two"
    assert summary_text("  plain  ") == "plain"


def test_the_estimate_counts_every_kind_of_block() -> None:
    spec = ToolSpec("t", "d" * 40, {"type": "object"})
    messages = [
        Message.user("a" * 400),
        Message(
            "assistant",
            (RawBlock("anthropic", {"type": "thinking", "thinking": "b" * 400}),),
        ),
    ]
    assert estimate_tokens(messages, "s" * 400, [spec]) > 300
    assert estimate_tokens([]) == 0
