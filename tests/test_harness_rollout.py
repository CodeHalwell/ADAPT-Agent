"""The record a trainer is given: ``RunResult.rollout``, from a ``SampledPolicy``.

What matters here: the tokens are exactly the ones the policy was given and
gave back; nothing another model wrote, and nothing the run did not use, is in
the record; calls join only on an exact prefix; and the record, which holds
what the gate withheld, never reaches a log, a store or a stream.

Everything runs offline on ``ScriptedPolicy``, whose tokens are characters.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import CallTokens, Message, ModelResponse, TextBlock, ToolUseBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    DEFER,
    Agent,
    Hooks,
    MemoryStore,
    Rollout,
    Route,
    Router,
    RunFinished,
    RunLog,
    Sample,
    SampledPolicy,
    ScriptedDecisions,
    ScriptedPolicy,
    ScriptedProvider,
    Summarize,
    loop,
    sequence,
    tool,
)
from adapt_agent.harness.policy import Prompt, text_arguments
from adapt_agent.harness.rollout import RolloutRecorder
from adapt_agent.harness.testing import RecordedRequest, reply, tool_calls
from adapt_agent.optimization.providers import ProviderResponseError, TokenUsage
from adapt_agent.optimization.retry import RetryPolicy


@tool(parallel_safe=True)
def lookup(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id} is paid"


@tool
def delete_order(order_id: str) -> str:
    """Delete an order."""
    return "deleted"


LOOK = tool_calls(("lookup", {"order_id": "7"}))


def written(rollout: Rollout | None) -> list[str]:
    """What the policy wrote in each segment, as text."""
    assert rollout is not None
    return [
        "".join(chr(t) for t, own in zip(s.tokens, s.sampled, strict=True) if own)
        for s in rollout.segments
    ]


def read(rollout: Rollout | None) -> list[str]:
    """Each segment, as text."""
    assert rollout is not None
    return ["".join(map(chr, segment.tokens)) for segment in rollout.segments]


def whys(rollout: Rollout | None) -> list[str]:
    assert rollout is not None
    return [segment.why for segment in rollout.segments]


def line(response: ModelResponse | str) -> str:
    """The line a :class:`ScriptedPolicy` writes for a reply (its ids aside)."""
    message = Message.assistant(response) if isinstance(response, str) else response.to_message()
    content = [block.to_dict() for block in message.content]
    return json.dumps({"role": "assistant", "content": content}) + "\n"


# -- one run ------------------------------------------------------------------


@pytest.mark.parametrize("sync", [True, False])
def test_a_run_is_one_segment_of_exactly_what_was_sampled(sync: bool) -> None:
    policy = ScriptedPolicy([LOOK, "It is paid."])
    agent = Agent(model=policy, tools=[lookup], system_prompt="Be brief.")
    result = agent.run("Order 7?") if sync else asyncio.run(agent.arun("Order 7?"))

    rollout = result.rollout
    assert rollout is not None and rollout.complete and rollout.left_out == 0
    assert rollout.run_id == result.run_id
    assert written(rollout) == [line(LOOK) + line("It is paid.")]
    (segment,) = rollout.segments
    assert len(segment.tokens) == len(segment.sampled) == len(segment.logprobs)
    assert {p for p, own in zip(segment.logprobs, segment.sampled, strict=True) if own} == {-0.5}
    assert {p for p, own in zip(segment.logprobs, segment.sampled, strict=True) if not own} == {0.0}
    # The tool's answer is context: it is in the sequence, and not the policy's.
    assert "order 7 is paid" in read(rollout)[0]
    assert "order 7 is paid" not in written(rollout)[0]
    assert [call.tokens.sample_id for call in rollout.calls] == ["sample_1", "sample_2"]
    assert [(call.turn, call.purpose, call.agent) for call in rollout.calls] == [
        (1, "turn", "agent"),
        (2, "turn", "agent"),
    ]


def test_usage_counts_the_tokens() -> None:
    result = Agent(model=ScriptedPolicy(["Hi."])).run("Hello")
    (call,) = result.rollout.calls  # type: ignore[union-attr]
    assert result.usage.input_tokens == len(call.tokens.prompt)
    assert result.usage.output_tokens == len(call.tokens.sampled)


def test_an_ordinary_provider_and_a_dry_run_leave_no_record() -> None:
    assert Agent(model=ScriptedProvider(["Hi."])).run("Hello").rollout is None
    assert Agent(model=ScriptedPolicy(["Hi."])).run("Hello", dry_run=True).rollout is None


def test_a_blocked_call_is_kept() -> None:
    delete = tool_calls(("delete_order", {"order_id": "7"}))
    agent = Agent(
        model=ScriptedPolicy([delete, "I cannot."]),
        tools=[delete_order],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["delete_order"])),
    )
    result = agent.run("Delete order 7")
    assert len(result.blocked) == 1
    assert written(result.rollout) == [line(delete) + line("I cannot.")]


# -- what is left out ----------------------------------------------------------


class Busy(RuntimeError):
    status_code = 503


def test_a_fallbacks_answer_is_context_and_not_trained_on() -> None:
    def busy(request: RecordedRequest) -> str:
        raise Busy("overloaded")

    policy = ScriptedPolicy([LOOK, busy, "Paid."])
    other = ScriptedProvider([tool_calls(("lookup", {"order_id": "8"}))])
    agent = Agent(model=policy, fallbacks=[other], retry=RetryPolicy(attempts=1), tools=[lookup])
    result = agent.run("Orders 7 and 8?")
    assert result.fallback_calls == 1
    assert result.rollout is not None and result.rollout.left_out == 1
    # The calls around it still join: the fallback's reply is part of the later prompt.
    assert written(result.rollout) == [line(LOOK) + line("Paid.")]
    assert "order 8 is paid" in read(result.rollout)[0]


class Rewrite(Hooks):
    def after_model(self, ctx: Any, response: ModelResponse) -> ModelResponse | None:
        if response.tool_calls:
            return None
        return dataclasses.replace(response, content=(TextBlock("Something else."),))


class Look(Hooks):
    def after_model(self, ctx: Any, response: ModelResponse) -> ModelResponse:
        return response


def test_a_reply_a_hook_changed_is_left_out() -> None:
    agent = Agent(model=ScriptedPolicy([LOOK, "Paid."]), tools=[lookup], hooks=[Rewrite()])
    result = agent.run("Order 7?")
    assert result.output == "Something else."
    assert result.rollout is not None and result.rollout.left_out == 1
    assert written(result.rollout) == [line(LOOK)]


def test_a_reply_a_hook_only_read_is_kept() -> None:
    agent = Agent(model=ScriptedPolicy(["Paid."]), hooks=[Look()])
    assert written(agent.run("Order 7?").rollout) == [line("Paid.")]


class AskTwice(Hooks):
    async def around_model(self, ctx: Any, request: Any, call_next: Any) -> ModelResponse:
        await call_next()
        second: ModelResponse = await call_next()
        return second


def test_of_two_tries_only_the_one_used_is_kept() -> None:
    result = Agent(model=ScriptedPolicy(["First.", "Second."]), hooks=[AskTwice()]).run("Go")
    assert result.output == "Second."
    assert written(result.rollout) == [line("Second.")]
    assert result.rollout is not None and result.rollout.left_out == 1


def test_a_draft_the_router_turns_down_is_left_out() -> None:
    light = Route("light", "Easy.", settings={"max_tokens": 500})
    router = Router(ScriptedDecisions(["light", False]), routes=[light], check_drafts=True)
    result = Agent(model=ScriptedPolicy(["A poor draft.", "Better."]), router=router).run("Go")
    assert result.output == "Better."
    assert written(result.rollout) == [line("Better.")]
    assert result.rollout is not None and result.rollout.left_out == 1


def test_a_policy_that_loses_its_tokens_ends_the_run() -> None:
    class Forgetful(ScriptedPolicy):
        async def arespond(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return dataclasses.replace(await super().arespond(*args, **kwargs), tokens=None)

    with pytest.raises(ProviderResponseError, match="without its tokens"):
        Agent(model=Forgetful(["Hi."])).run("Hello")


# -- segments ------------------------------------------------------------------


def test_a_summary_starts_a_new_segment() -> None:
    script = ["Hello.", "<summary>We said hello.</summary>", "Bye."]
    agent = Agent(model=ScriptedPolicy(script), context=[Summarize(trigger_tokens=1)])
    history = [Message.user("Hi " * 40), Message.assistant("Hello.")]
    first = agent.run("Hi " * 40)
    second = agent.run("And goodbye", history=first.messages)
    assert history and second.summaries
    assert whys(second.rollout) == ["start", "summary"]
    assert [call.purpose for call in second.rollout.calls] == ["summary", "turn"]  # type: ignore[union-attr]
    assert written(second.rollout) == [line(script[1]), line("Bye.")]
    assert second.rollout is not None and second.rollout.breaks == {"summary": 1}


def test_a_summary_that_was_not_used_is_left_out() -> None:
    agent = Agent(
        model=ScriptedPolicy([LOOK, tool_calls(("lookup", {"order_id": "9"})), "Paid."]),
        tools=[lookup],
        context=[Summarize(trigger_tokens=150)],
    )
    result = agent.run("Order 7?")
    assert not result.summaries
    assert whys(result.rollout) == ["start"]
    assert written(result.rollout) == [line(LOOK) + line("Paid.")]
    assert result.rollout is not None and result.rollout.left_out == 1


def test_history_written_differently_starts_a_new_segment() -> None:
    class Trims(ScriptedPolicy):
        """Drops the spaces a reply ends with from the history, as some templates do."""

        def __init__(self, script: Any):
            super().__init__(script)
            render = self._render
            self._render = lambda system, messages, tools: [
                *map(ord, "".join(map(chr, render(system, messages, tools))).replace("Look  ", ""))
            ]

    first = tool_calls(("lookup", {"order_id": "7"}), text="Look  ")
    result = Agent(model=Trims([first, "Paid."]), tools=[lookup]).run("Order 7?")
    assert whys(result.rollout) == ["start", "rewritten"]
    assert written(result.rollout) == [line(first), line("Paid.")]
    # The second prompt is the one the policy was given, not one patched to match.
    assert "Look  " not in read(result.rollout)[1]


def by_agent(request: RecordedRequest) -> ModelResponse | str:
    """The parent asks two helpers at once; each helper looks an order up."""
    asked = request.messages[0].text
    answered = sum(len(message.tool_results) for message in request.messages)
    if asked.startswith("order "):
        return f"{asked} is fine" if answered else tool_calls(("lookup", {"order_id": asked[6:]}))
    if answered:
        return "Both are fine."
    return tool_calls(("helper", {"input": "order 7"}), ("helper", {"input": "order 8"}))


def test_sub_agents_on_the_same_policy_follow_their_parent_a_segment_at_a_time() -> None:
    policy = ScriptedPolicy(by_agent)
    helper = Agent(name="helper", model=policy, tools=[lookup])
    boss = Agent(name="boss", model=policy, tools=[helper.as_tool()])
    result = boss.run("Check them")
    assert result.output == "Both are fine."
    rollout = result.rollout
    assert whys(rollout) == ["start", "sub_agent", "sub_agent"]
    assert [s.calls[0].agent for s in rollout.segments] == ["boss", "helper", "helper"]  # type: ignore[union-attr]
    assert written(rollout)[0].endswith(line("Both are fine."))
    assert written(rollout)[1].endswith(line("order 7 is fine"))
    assert written(rollout)[2].endswith(line("order 8 is fine"))


def test_a_sub_agent_on_another_model_is_left_out() -> None:
    helper = Agent(name="helper", model=ScriptedProvider(["Fine."]))
    call = tool_calls(("helper", {"input": "order 7"}))
    boss = Agent(name="boss", model=ScriptedPolicy([call, "Done."]), tools=[helper.as_tool()])
    rollout = boss.run("Check it").rollout
    assert written(rollout) == [line(call) + line("Done.")]
    assert rollout is not None and rollout.left_out == 1


def test_each_step_of_a_composition_keeps_its_own_record() -> None:
    policy = ScriptedPolicy(["One.", "Two."])
    steps = [Agent(name="a", model=policy), Agent(name="b", model=policy)]
    result = sequence(*steps).run("Go")
    rollouts = [step.rollout for step in result.steps]
    assert [written(rollout) for rollout in rollouts] == [[line("One.")], [line("Two.")]]


def test_the_whole_case() -> None:
    """A blocked call, a summary, a sub-agent and a fallback in one run."""

    def busy(request: RecordedRequest) -> str:
        raise Busy("overloaded")

    delete = tool_calls(("delete_order", {"order_id": "7"}))
    ask = dataclasses.replace(
        tool_calls(("helper", {"input": "order 7"})), usage=TokenUsage(2000, 20, 1)
    )
    summary = "<summary>Order 7 was looked at.</summary>"
    policy = ScriptedPolicy([delete, busy, "It is fine.", summary, "Done."])
    helper = Agent(name="helper", model=policy)
    boss = Agent(
        name="boss",
        model=policy,
        fallbacks=[ScriptedProvider([ask])],
        retry=RetryPolicy(attempts=1),
        tools=[delete_order, helper.as_tool()],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["delete_order"])),
        context=[Summarize(trigger_tokens=1500)],
    )
    result = boss.run("See to order 7")
    assert result.output == "Done." and result.blocked and result.summaries
    assert whys(result.rollout) == ["start", "summary", "sub_agent"]
    assert written(result.rollout) == [
        line(delete) + line(summary),
        line("Done."),
        line("It is fine."),
    ]
    assert result.rollout is not None and result.rollout.left_out == 1


# -- limits, pauses and blocks --------------------------------------------------


def test_a_reply_cut_off_ends_the_run_and_is_kept() -> None:
    cut = reply("I was going to", stop_reason="max_tokens")
    result = Agent(model=ScriptedPolicy([cut])).run("Go")
    assert (result.stop_reason, result.output) == ("max_tokens", "I was going to")
    assert written(result.rollout) == [line("I was going to")]


def test_a_cut_off_reply_runs_no_call_and_leaves_a_valid_history() -> None:
    ran: list[str] = []

    @tool
    def note(text: str) -> str:
        """Note it."""
        ran.append(text)
        return "noted"

    long = tool_calls(("note", {"text": "x" * 50}))
    agent = Agent(model=ScriptedPolicy([long]), tools=[note], settings={"max_tokens": 40})
    result = agent.run("Go")
    assert result.stop_reason == "max_tokens" and not ran
    assert not result.messages[-1].tool_calls
    assert len(written(result.rollout)[0]) == 40


def test_a_cut_off_sub_agent_says_so() -> None:
    policy = ScriptedPolicy(
        [tool_calls(("helper", {"input": "go"})), reply("I", stop_reason="max_tokens"), "Oh."]
    )
    helper = Agent(name="helper", model=policy)
    result = Agent(name="boss", model=policy, tools=[helper.as_tool()]).run("Go")
    assert "cut off at its token limit" in str(result.trajectory.tool_calls[0].result)


def test_a_paused_run_and_its_rest_are_not_complete() -> None:
    script = [tool_calls(("delete_order", {"order_id": "7"})), "Deleted."]
    agent = Agent(
        model=ScriptedPolicy(script),
        tools=[delete_order],
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["delete_order"])),
        approve=DEFER,
    )
    paused = agent.run("Delete order 7")
    assert paused.rollout is not None and not paused.rollout.complete
    done = agent.resume(paused, decisions={paused.pending[0].key: True})
    assert done.output == "Deleted."
    assert written(done.rollout) == [line("Deleted.")]
    assert done.rollout is not None and not done.rollout.complete


class NoNumbers(GovernanceGate):
    def scan_output(self, payload: Any) -> list[str]:
        return ["number"] if "7" in str(payload) else []


def test_text_that_was_cut_off_goes_through_the_output_check() -> None:
    cut = reply("It is 7, and", stop_reason="max_tokens")
    with pytest.raises(SecurityBlockedError):
        Agent(model=ScriptedPolicy([cut]), gate=NoNumbers()).run("Go")


def test_a_given_recorder_keeps_the_calls_of_a_run_that_raised() -> None:
    policy = ScriptedPolicy(["It is 7."])
    agent = Agent(model=policy, gate=NoNumbers())
    recorder = RolloutRecorder(policy)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(loop.run(agent, "Go", (), sync_model=False, recorder=recorder))
    assert len(recorder.rollout().calls) == 1


# -- privacy ---------------------------------------------------------------------


def test_the_record_is_kept_out_of_logs_stores_and_streams(tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    store = MemoryStore()
    agent = Agent(
        model=ScriptedPolicy([LOOK, "Paid.", LOOK, "Paid.", LOOK, "Paid."]),
        tools=[lookup],
        run_log=RunLog(log),
        checkpoints=store,
    )
    result = agent.run("Order 7?")
    session = agent.session(store=store, key="s")
    session.run("Order 7?")
    assert "rollout" not in result.to_record() and "sample_1" not in json.dumps(result.to_record())
    assert "logprobs" not in log.read_text() and "sample_" not in log.read_text()
    assert "logprobs" not in json.dumps([store.get(key) for key in store.keys()], default=str)

    async def last(events: AsyncIterator[Any]) -> Any:
        return [event async for event in events][-1]

    finished = asyncio.run(last(agent.astream("Order 7?")))
    assert isinstance(finished, RunFinished) and finished.result.rollout is None


def test_it_is_not_in_a_results_repr_and_reads_back_as_json() -> None:
    result = Agent(model=ScriptedPolicy(["Hi."])).run("Hello")
    assert "logprobs" not in repr(result) and "rollout" not in repr(result)
    data = json.loads(json.dumps(result.rollout.to_dict()))  # type: ignore[union-attr]
    assert data["complete"] is True and data["segments"][0]["why"] == "start"
    call = data["segments"][0]["calls"][0]
    assert (
        CallTokens(call["prompt"], call["sampled"], call["logprobs"], call["sample_id"])
        == result.rollout.calls[0].tokens
    )  # type: ignore[union-attr]


# -- the policy itself -------------------------------------------------------------


@pytest.mark.parametrize("logprobs", [(), (-0.1,), (-0.1, float("nan")), (-0.1, float("-inf"))])
def test_every_sampled_token_needs_a_finite_probability(logprobs: tuple[float, ...]) -> None:
    policy = SampledPolicy(
        lambda system, messages, tools: [1, 2],
        lambda prompt, max_tokens: Sample([3, 4], logprobs),
        lambda sampled, tools: [TextBlock("Hi.")],
    )
    with pytest.raises(ValueError, match="log-probabilit"):
        Agent(model=policy).run("Hello")


def test_the_trainer_sets_the_sampling() -> None:
    with pytest.raises(ValueError, match="takes no temperature"):
        Agent(model=ScriptedPolicy(["Hi."]), settings={"temperature": 0.2}).run("Hello")


def test_an_async_sampler_is_waited_for_and_told_the_token_limit() -> None:
    limits: list[int | None] = []

    async def sample(prompt: Any, max_tokens: int | None) -> Sample:
        limits.append(max_tokens)
        return Sample([5], [-0.1], "s1")

    policy = SampledPolicy(
        lambda *a: [1], sample, lambda sampled, tools: [TextBlock("Hi.")], model="m"
    )
    for settings in ({}, {"max_tokens": 9}):
        result = Agent(model=policy, settings=settings).run("Hello")
        assert (result.output, result.model, result.provider) == ("Hi.", "m", "policy")
    assert limits == [None, 9]
    assert policy.complete("Hello") == "Hi."


def test_a_prompt_can_bring_what_reads_its_reply() -> None:
    """As where a library's parser depends on the prompt."""

    def render(system: Any, messages: Any, tools: Any) -> Prompt:
        turn = len(messages)
        return Prompt([1] * turn, lambda sampled, offered: [TextBlock(f"{turn}: {sampled[0]}")])

    policy = SampledPolicy(render, lambda prompt, max_tokens: Sample([7], [-0.1]))
    first = Agent(model=policy).run("Hello")
    assert first.output == "1: 7" and first.rollout is not None
    assert first.rollout.calls[0].tokens.prompt == (1,)
    assert policy.respond([Message.user("Hello")] * 4).text == "4: 7"


def test_a_prompts_own_parser_comes_first() -> None:
    policy = SampledPolicy(
        lambda *a: Prompt([1], lambda sampled, tools: [TextBlock("the prompt's")]),
        lambda *a: Sample([2], [-0.1]),
        lambda sampled, tools: [TextBlock("the policy's")],
    )
    assert policy.complete("Hello") == "the prompt's"


def test_a_policy_with_nothing_to_read_replies_with_says_so() -> None:
    asked: list[Any] = []
    policy = SampledPolicy(lambda *a: [1], lambda *a: asked.append(a))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="needs `parse`"):
        policy.complete("Hello")
    assert not asked  # nothing was paid for


def test_text_the_parser_took_for_something_else_is_put_back() -> None:
    schema = {
        "properties": {
            "id": {"type": "string"},
            "flag": {"type": "string"},
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "any": {},
        }
    }
    parsed = {"id": 7, "flag": True, "name": "é", "count": 7, "any": 7, "extra": 7}
    assert text_arguments(parsed, schema) == {**parsed, "id": "7", "flag": "true"}
    maybe = {"properties": {"id": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}
    assert text_arguments({"id": 7}, maybe) == {"id": "7"}
    assert text_arguments({"id": None}, maybe) == {"id": None}
    either = {"properties": {"id": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}}
    assert text_arguments({"id": 7}, either) == {"id": 7}


def test_a_call_parsed_with_no_id_is_given_one() -> None:
    calls = [
        ToolUseBlock("", "lookup", {"order_id": 7}),
        ToolUseBlock("", "lookup", {"order_id": 8}),
    ]
    replies = iter([calls, [TextBlock("Paid.")]])
    policy = SampledPolicy(
        lambda *a: [1], lambda *a: Sample([2], [-0.1]), lambda sampled, tools: next(replies)
    )
    result = Agent(model=policy, tools=[lookup]).run("Orders?")
    assert [call.result for call in result.trajectory.tool_calls] == [
        "order 7 is paid",
        "order 8 is paid",
    ]
    assert len({call.id for call in result.trajectory.tool_calls}) == 2
