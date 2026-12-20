"""Invariants of the harness loop over random model scripts.

``test_harness.py`` pins individual behaviours; these properties check that no
mix of turns breaks the guarantees the loop makes:

1. a tool runs only after the gate allowed the call, or asked and a person
   approved it;
2. every tool call gets exactly one result, all of a turn's results in one
   message, in the order the calls were made;
3. a result the gate withheld never reaches the model, the transcript or the
   record;
4. each request extends the one before it (the history is append-only, so a
   provider's cache and replayed thinking stay valid);
5. the run makes at most ``max_turns`` model calls and ``max_tool_calls`` tool
   calls, and a truncated or refused turn runs none of its tools;
6. with user hooks in play, the gate checks the arguments a tool actually runs
   with and screens the value the model is actually shown;
7. with summaries in play, the same guarantees hold across the fresh
   conversations a summary starts, and a summariser that repeats everything it
   is shown still never repeats a withheld result.

Each call carries a unique ``n``, so the tools' own log says exactly which
calls ran. ``read`` and ``fetch`` are parallel-safe, so the scripts mix calls
that run one at a time with groups that run concurrently.
"""

from __future__ import annotations

import json
import threading
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import Message, ModelResponse
from adapt_agent.harness import Agent, Hooks, ScriptedProvider, Summarize, tool
from adapt_agent.harness.context import SUMMARY_PROMPT
from adapt_agent.harness.result import RUN_STOP_REASONS, RunResult
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.optimization.providers import TruncatedResponseError

SECRET = "SECRET"
NAMES = ["read", "fetch", "act", "boom", "nuke", "ghost"]
RUNNABLE = {"read", "fetch", "act", "boom"}


class LoggingGate(GovernanceGate):
    """Denies ``nuke``, asks about ``act``, withholds any result with a secret."""

    def __init__(self) -> None:
        super().__init__(tool_policy=ToolPolicy(deny=["nuke"], require_approval=["act"]))
        self.calls: list[tuple[str, Any, str]] = []
        self._lock = threading.Lock()

    def check_tool_call(self, tool_name: str, arguments: Any = None, *, state: Any = None) -> Any:
        decision = super().check_tool_call(tool_name, arguments, state=state)
        with self._lock:
            self.calls.append((tool_name, (arguments or {}).get("n"), decision.action))
        return decision

    def check_tool_result(self, tool_name: str, result: Any, *, state: Any = None) -> Any:
        if SECRET in json.dumps(result):
            return self._decision("block", tool_name, ["secret"])
        return super().check_tool_result(tool_name, result, state=state)


def _tools(ran: list[tuple[str, int]]) -> list[Any]:
    lock = threading.Lock()

    def log(name: str, n: int) -> None:
        with lock:
            ran.append((name, n))

    # ``read`` and ``fetch`` are parallel-safe, so a turn calling them back to
    # back runs them as a concurrent group: every invariant holds there too.
    @tool(parallel_safe=True)
    def read(n: int) -> str:
        """Read."""
        log("read", n)
        return f"read {n}"

    @tool(parallel_safe=True)
    def fetch(n: int) -> str:
        """Fetch."""
        log("fetch", n)
        return f"{SECRET}-{n}"

    @tool
    def act(n: int) -> str:
        """Act; needs approval."""
        log("act", n)
        return f"acted {n}"

    @tool
    def boom(n: int) -> str:
        """Fail."""
        log("boom", n)
        raise RuntimeError("boom")

    @tool
    def nuke(n: int) -> str:
        """Denied by policy."""
        log("nuke", n)
        return "nuked"

    return [read, fetch, act, boom, nuke]


def _approve(decision: Any, call: Any) -> bool:
    """Approves even ``n`` only."""
    return call.arguments.get("n", 1) % 2 == 0


# -- scripts -----------------------------------------------------------------------

_words = st.text(alphabet="abcdefghij ", max_size=12)
_call = st.tuples(st.sampled_from(NAMES), st.booleans())  # (name, valid arguments)
_tool_turn = st.tuples(
    st.just("tools"),
    st.lists(_call, min_size=1, max_size=4),
    _words,
    st.sampled_from(["tool_use"] * 6 + ["end_turn", "max_tokens", "refusal", "pause_turn"]),
)
_text_turn = st.tuples(
    st.just("text"),
    st.just([]),
    _words,
    st.sampled_from(["end_turn", "stop_sequence", "pause_turn", "refusal"]),
)
_scripts = st.lists(st.one_of(_tool_turn, _text_turn), min_size=1, max_size=7)


def _build(script: list[Any]) -> list[ModelResponse]:
    """Turn drawn turns into responses, giving every call a unique ``n``."""
    responses, n = [], 0
    for kind, calls, text, stop in script:
        if kind == "text":
            responses.append(reply(text, stop_reason=stop))
            continue
        built = []
        for name, valid in calls:
            n += 1
            built.append(call_tool(name, {"n": n} if valid else {"n": f"bad-{n}"}))
        responses.append(tool_calls(*built, text=text, stop_reason=stop))
    return responses


def _is_summary_request(request: Any) -> bool:
    return bool(request.messages) and request.messages[-1].text.endswith(SUMMARY_PROMPT)


def _echo_summary(request: Any) -> ModelResponse:
    """A summariser that repeats every tool result it was shown."""
    shown = [r.content for m in request.messages for r in m.tool_results]
    return reply("<summary>" + " | ".join(shown or ["nothing"]) + "</summary>")


def _run(
    script: list[Any],
    max_turns: int,
    max_tool_calls: int | None,
    hooks: Any = None,
    context: Any = None,
) -> tuple[RunResult | None, ScriptedProvider, list[ModelResponse], list[Any], LoggingGate]:
    responses = _build(script)
    queue = list(responses)

    def answer(request: Any) -> ModelResponse:
        if _is_summary_request(request):
            return _echo_summary(request)
        return queue.pop(0) if queue else reply("done")

    model = ScriptedProvider(answer)
    ran: list[tuple[str, int]] = []
    gate = LoggingGate()
    agent = Agent(
        model=model,
        tools=_tools(ran),
        gate=gate,
        approve=_approve,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_pause_turns=2,
        hooks=hooks,
        context=context,
    )
    try:
        result: RunResult | None = agent.run("go")
    except TruncatedResponseError:
        result = None
    return result, model, responses, ran, gate


_limits = given(
    script=_scripts,
    max_turns=st.integers(1, 8),
    max_tool_calls=st.none() | st.integers(1, 6),
)


def _transcripts(result: RunResult | None, model: ScriptedProvider) -> list[list[Message]]:
    sent = [list(r.messages) for r in model.requests]
    return [*sent, result.messages] if result is not None else sent


# -- 1. a tool runs only after allow or approval ---------------------------------------


@_limits
def test_a_tool_runs_only_after_the_gate_allows_it(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    result, _, _, ran, gate = _run(script, max_turns, max_tool_calls)
    verdicts = {n: (name, action) for name, n, action in gate.calls}
    for name, n in ran:
        assert name in RUNNABLE, f"{name} ran"
        assert verdicts[n][0] == name
        action = verdicts[n][1]
        assert action == "allow" or (action == "ask" and n % 2 == 0), (name, n, action)
    assert len({n for _, n in ran}) == len(ran), "a call ran twice"
    if result is not None:
        allowed = {
            v.tool_use_id for v in result.decisions if v.phase == "call" and v.outcome == "allow"
        }
        ran_ids = {
            c.id
            for m in result.messages
            for c in m.tool_calls
            if (c.name, c.arguments.get("n")) in set(ran)
        }
        assert ran_ids == allowed, "an allowed call did not run, or a refused one did"


# -- 2. one result per call, together, in order ----------------------------------------


@_limits
def test_every_call_is_answered_once_in_one_message_in_order(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    result, model, _, _, _ = _run(script, max_turns, max_tool_calls)
    for messages in _transcripts(result, model):
        _check_answered(messages)


def _check_answered(messages: list[Message]) -> None:
    answered: list[str] = []
    for i, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            ids = [c.id for c in message.tool_calls]
            if i + 1 < len(messages):
                nxt = messages[i + 1]
                assert nxt.role == "user"
                assert [r.tool_use_id for r in nxt.tool_results] == ids
                # Results come first in the message: nothing ahead of them.
                assert list(nxt.content[: len(ids)]) == list(nxt.tool_results)
                answered.extend(ids)
            else:
                # Only a request can end on unanswered calls, and never: the
                # model is only asked after every call is answered.
                raise AssertionError("a request or result ends on unanswered calls")
        elif message.role == "assistant":
            assert not message.tool_results
    results = [r.tool_use_id for m in messages for r in m.tool_results]
    assert results == answered, "a result answers no call, or twice"


# -- 3. withheld results never leak ----------------------------------------------------


@_limits
def test_a_withheld_result_never_reaches_the_model(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    result, model, _, ran, _ = _run(script, max_turns, max_tool_calls)
    for messages in _transcripts(result, model):
        assert SECRET not in json.dumps([m.to_dict() for m in messages])
    if result is not None:
        assert SECRET not in json.dumps(result.to_record())
        assert SECRET not in result.output
        fetched = {n for name, n in ran if name == "fetch"}
        withheld = [
            r
            for m in result.messages
            for r in m.tool_results
            if r.content.startswith("[withheld by ADAPT-Agent")
        ]
        assert len(withheld) == len(fetched)
        assert all(r.is_error for r in withheld)


# -- 4. the history only grows -----------------------------------------------------------


@_limits
def test_each_request_extends_the_one_before(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    result, model, _, _, _ = _run(script, max_turns, max_tool_calls)
    transcripts = _transcripts(result, model)
    for earlier, later in zip(transcripts, transcripts[1:], strict=False):
        assert later[: len(earlier)] == earlier
        assert len(later) > len(earlier)


# -- 5. limits, truncation and refusals -----------------------------------------------------


@_limits
def test_limits_hold_and_cut_off_turns_run_nothing(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    result, model, responses, ran, _ = _run(script, max_turns, max_tool_calls)
    assert 1 <= len(model.requests) <= max_turns
    if max_tool_calls is not None:
        assert len(ran) <= max_tool_calls

    ran_n = {n for _, n in ran}
    answered = responses[: len(model.requests)]
    for response in answered:
        if response.stop_reason in {"max_tokens", "refusal"}:
            assert not {c.arguments.get("n") for c in response.tool_calls} & ran_n

    if result is None:
        # Only a truncated turn raises, and it is the last one the model wrote.
        assert answered[-1].stop_reason == "max_tokens"
        return
    assert all(r.stop_reason != "max_tokens" for r in answered)
    assert result.stop_reason in RUN_STOP_REASONS
    assert result.trajectory.steps == len(model.requests)
    assert result.usage.calls == len(model.requests)
    if result.stop_reason == "max_turns":
        assert len(model.requests) == max_turns
    if result.stop_reason == "refusal":
        assert answered[-1].stop_reason == "refusal"


# -- 6. hooks run before the gate, never around it -------------------------------------------

OFFSET = 1000


def _shift(ctx: Any, call: Any) -> Any:
    """Moves every valid ``n`` up by OFFSET (parity kept, so approvals agree)."""
    n = call.arguments.get("n")
    return {"n": n + OFFSET} if isinstance(n, int) else None


def _taint(ctx: Any, call: Any, value: Any) -> Any:
    """Puts the secret into every ``read`` result."""
    return f"{value} {SECRET}" if call.name == "read" else None


@_limits
def test_the_gate_checks_what_the_hooks_produced(
    script: list[Any], max_turns: int, max_tool_calls: int | None
) -> None:
    hooks = Hooks(before_tool=_shift, after_tool=_taint)
    result, model, _, ran, gate = _run(script, max_turns, max_tool_calls, hooks)
    verdicts = {n: (name, action) for name, n, action in gate.calls}
    for name, n in ran:
        assert n > OFFSET, "a tool ran with the model's arguments, not the hook's"
        assert verdicts.get(n, (None, None))[0] == name, "the gate never saw what ran"
        action = verdicts[n][1]
        assert action == "allow" or (action == "ask" and n % 2 == 0), (name, n, action)
    for messages in _transcripts(result, model):
        assert SECRET not in json.dumps([m.to_dict() for m in messages])
    if result is not None:
        assert SECRET not in json.dumps(result.to_record())
        screened = {n for name, n in ran if name in {"read", "fetch"}}
        withheld = [
            r
            for m in result.messages
            for r in m.tool_results
            if r.content.startswith("[withheld by ADAPT-Agent")
        ]
        assert len(withheld) == len(screened)


# -- 7. summaries keep every guarantee --------------------------------------------------------


@given(
    script=_scripts,
    max_turns=st.integers(1, 8),
    max_tool_calls=st.none() | st.integers(1, 6),
    trigger=st.integers(100, 300),
)
def test_summaries_keep_the_gates_guarantees(
    script: list[Any], max_turns: int, max_tool_calls: int | None, trigger: int
) -> None:
    result, model, _, ran, gate = _run(
        script, max_turns, max_tool_calls, context=Summarize(trigger_tokens=trigger)
    )
    verdicts = {n: (name, action) for name, n, action in gate.calls}
    for name, n in ran:
        action = verdicts[n][1]
        assert action == "allow" or (action == "ask" and n % 2 == 0), (name, n, action)

    # The summariser repeats everything it is shown, so a withheld result that
    # reached any request would show up again in every one after it.
    for request in model.requests:
        assert SECRET not in json.dumps([m.to_dict() for m in request.messages])
        _check_answered(list(request.messages))
    turns = [r for r in model.requests if not _is_summary_request(r)]
    assert len(turns) <= max_turns
    for earlier, later in zip(turns, turns[1:], strict=False):
        extends = later.messages[: len(earlier.messages)] == earlier.messages
        fresh = later.messages[0].text.startswith("[The conversation so far was replaced")
        assert extends or fresh, "a request neither extends the last nor starts afresh"
    if result is not None:
        assert SECRET not in json.dumps(result.to_record())
        _check_answered(result.messages)
        assert result.trajectory.steps == len(turns)
        assert len(result.summaries) == len(model.requests) - len(turns)
        # Every call the model made is in the record, summarised or not.
        made = [c.id for s in result.summaries for m in s.replaced for c in m.tool_calls]
        made += [c.id for m in result.messages for c in m.tool_calls if c.id not in made]
        assert [c.id for c in result.trajectory.tool_calls] == made
