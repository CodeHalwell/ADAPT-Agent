"""Typed output: ``Agent(output_type=...)``, the ``final_result`` tool, validators
and retries, and how the gate's output check sees a typed answer.

Everything runs offline: ``ScriptedProvider`` for the loop, and each provider's
real SDK on a mocked transport for the request shapes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import importlib
import json
from typing import Any, Literal, TypedDict

import pytest

from adapt_agent.core import GovernanceGate
from adapt_agent.core.messages import Message, ModelResponse, ToolUseBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    Agent,
    RetryOutput,
    RunFinished,
    ScriptedProvider,
    TextEvent,
    ToolFinished,
    ToolStarted,
    tool,
)
from adapt_agent.harness.output import ACCEPTED, DESCRIPTION, FINAL_RESULT, NUDGE
from adapt_agent.harness.result import RUN_STOP_REASONS
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.optimization import OptimizableAgent
from adapt_agent.optimization.parameters import ParameterKind
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
)

# -- shared pieces ----------------------------------------------------------------


@dataclasses.dataclass
class Invoice:
    """An invoice read from a customer's message."""

    number: str
    total: float


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Address(TypedDict):
    city: str
    postcode: str


class Spy:
    """A tool and a validator that record what they are given."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.validated: list[Any] = []

    def tool(self) -> Any:
        def act(target: str) -> str:
            """Do something to a target."""
            self.ran.append(target)
            return "done"

        return tool(act)

    def validator(self, data: Any) -> None:
        self.validated.append(data)


class PasswordGate(GovernanceGate):
    """Blocks any output that mentions a password."""

    def scan_output(self, payload: Any) -> list[str]:
        return ["leak"] if "password" in str(payload) else []


class RecordingGate(GovernanceGate):
    """Records what the output check and the tool-call check are given."""

    def __init__(self) -> None:
        super().__init__()
        self.outputs: list[Any] = []
        self.tool_calls: list[str] = []

    def review_output(self, payload: Any) -> list[str]:
        self.outputs.append(payload)
        return super().review_output(payload)

    def check_tool_call(self, tool_name: str, arguments: Any = None, *, state: Any = None) -> Any:
        self.tool_calls.append(tool_name)
        return super().check_tool_call(tool_name, arguments, state=state)


def answer(arguments: dict[str, Any], *, id: str | None = None, text: str = "") -> ModelResponse:
    """A model turn that gives its answer through ``final_result``."""
    return tool_calls(call_tool(FINAL_RESULT, arguments, id=id), text=text)


def typed(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("output_type", Invoice)
    return Agent(model=model, **kw), model


def answered_once(messages: list[Message]) -> None:
    """Every tool call is answered exactly once, in the next message, in order."""
    for place, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            assert place + 1 < len(messages), "the last turn's calls have no answers"
            answers = [result.tool_use_id for result in messages[place + 1].tool_results]
            assert answers == [call.id for call in message.tool_calls]


def collect_events(agent: Agent, prompt: str = "go") -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in agent.astream(prompt)]

    return asyncio.run(collect())


# -- the answer comes back typed --------------------------------------------------


def test_a_typed_answer_comes_back_as_data() -> None:
    agent, model = typed([answer({"number": "INV-7", "total": 30})])
    result = agent.run("Invoice INV-7 came to 30 pounds.")

    assert result.data == Invoice("INV-7", 30.0)
    assert isinstance(result.data.total, float)
    assert result.stop_reason == "end_turn"
    # The output is the answer's JSON text, as the gate passed it.
    assert result.output == '{"number": "INV-7", "total": 30}'
    assert str(result) == result.output
    # final_result is the answer, not a tool call: no trajectory entry, no verdict.
    assert result.trajectory.tool_calls == [] and result.decisions == []
    assert result.trajectory.steps == 1
    # It is answered, so the transcript is valid history.
    answered_once(result.messages)
    assert result.messages[-1].tool_results[0].content == ACCEPTED


def test_final_result_is_offered_beside_the_tools_with_automatic_choice() -> None:
    spy = Spy()
    agent, model = typed([answer({"number": "1", "total": 1})], tools=[spy.tool()])
    agent.run("go")
    request = model.requests[0]
    assert request.tool_names == ["act", FINAL_RESULT]
    (spec,) = [t for t in request.tools if t.name == FINAL_RESULT]
    assert spec.input_schema == {
        "type": "object",
        "properties": {"number": {"type": "string"}, "total": {"type": "number"}},
        "required": ["number", "total"],
        "additionalProperties": False,
        "description": "An invoice read from a customer's message.",
    }
    assert "tool_choice" not in request.settings  # the newest models refuse a forced choice
    assert agent.run_tools()[-1].name == "act"  # never one of the agent's own tools


@pytest.mark.parametrize(
    ("output_type", "inner", "sent", "expected"),
    [
        (int, {"type": "integer"}, 42, 42),
        (list[str], {"type": "array", "items": {"type": "string"}}, ["a", "b"], ["a", "b"]),
        (Literal["yes", "no"], {"enum": ["yes", "no"], "type": "string"}, "no", "no"),
        (Colour, {"enum": ["red", "blue"], "type": "string"}, "blue", Colour.BLUE),
        (
            dict[str, int],
            {"type": "object", "additionalProperties": {"type": "integer"}},
            {"a": 1},
            {"a": 1},
        ),
        (int | None, {"anyOf": [{"type": "integer"}, {"type": "null"}]}, None, None),
    ],
)
def test_a_type_without_named_fields_is_wrapped(
    output_type: Any, inner: dict[str, Any], sent: Any, expected: Any
) -> None:
    agent, model = typed([answer({"response": sent})], output_type=output_type)
    result = agent.run("go")
    assert model.requests[0].tools[-1].input_schema == {
        "type": "object",
        "properties": {"response": inner},
        "required": ["response"],
        "additionalProperties": False,
    }
    assert result.data == expected and result.stop_reason == "end_turn"
    assert json.loads(result.output) == {"response": sent}


def test_a_typeddict_answer_is_not_wrapped() -> None:
    agent, model = typed([answer({"city": "Leeds", "postcode": "LS1"})], output_type=Address)
    result = agent.run("go")
    assert result.data == {"city": "Leeds", "postcode": "LS1"}
    assert model.requests[0].tools[-1].input_schema["required"] == ["city", "postcode"]


def test_a_pydantic_answer_is_read_and_checked_by_pydantic() -> None:
    pydantic = pytest.importorskip("pydantic")

    class Item(pydantic.BaseModel):
        sku: str
        quantity: int = pydantic.Field(ge=1)

    class Order(pydantic.BaseModel):
        """An order."""

        items: list[Item]

    agent, model = typed(
        [
            answer({"items": [{"sku": "A1", "quantity": 0}]}),  # below the minimum
            answer({"items": [{"sku": "A1", "quantity": 2}]}),
        ],
        output_type=Order,
    )
    result = agent.run("go")
    schema = model.requests[0].tools[-1].input_schema
    assert "Item" in schema["$defs"]  # nested models resolve from the root
    rejected = model.requests[1].messages[-1].tool_results[0]
    assert rejected.is_error and "quantity" in rejected.content
    assert result.data == Order(items=[Item(sku="A1", quantity=2)])


# -- the gate ---------------------------------------------------------------------


def test_the_answer_is_screened_once_and_never_sent_to_the_tool_call_check() -> None:
    gate = RecordingGate()
    spy = Spy()
    agent, _ = typed(
        [
            tool_calls(("act", {"target": "x"})),
            answer({"number": "INV-7", "total": 30}),
        ],
        tools=[spy.tool()],
        gate=gate,
    )
    result = agent.run("go")
    assert gate.tool_calls == ["act"]  # final_result is not a tool call
    assert gate.outputs == [result.output]  # screened exactly once, as given


@pytest.mark.parametrize("on_block", ["continue", "raise"])
def test_an_answer_the_gate_blocks_raises_before_anything_reads_it(on_block: str) -> None:
    """A typed answer cannot get round output screening: the gate sees its JSON
    text before it is parsed, validated or shown, and blocks it as it would a
    plain final answer."""
    spy = Spy()
    agent, _ = typed(
        [answer({"number": "the password is hunter2", "total": 1})],
        gate=PasswordGate(),
        output_validators=[spy.validator],
        on_block=on_block,
    )
    with pytest.raises(SecurityBlockedError, match="Output blocked"):
        agent.run("go")
    assert spy.validated == []


def test_a_rejected_answer_was_screened_before_it_was_read() -> None:
    """A rejected answer is the model's own text going back to it, but it was
    still screened first: the gate's verdict comes before the parse."""
    spy = Spy()
    agent, _ = typed(
        [answer({"number": "password", "total": "lots"})],
        gate=PasswordGate(),
        output_validators=[spy.validator],
    )
    with pytest.raises(SecurityBlockedError):
        agent.run("go")
    assert spy.validated == []


def test_a_plain_answer_the_run_ends_with_is_still_screened() -> None:
    agent, _ = typed(["the password is hunter2"], gate=PasswordGate(), output_retries=0)
    with pytest.raises(SecurityBlockedError, match="Output blocked"):
        agent.run("go")


def test_text_a_typed_run_stops_on_at_a_limit_is_not_given_as_its_answer() -> None:
    """Nothing the output check has not passed is: neither returned nor shown."""
    agent, _ = typed(
        [tool_calls(("act", {"target": "x"}), text="the password is hunter2")] * 2,
        tools=[Spy().tool()],
        gate=PasswordGate(),
        max_turns=1,
    )
    result = agent.run("go")
    assert (result.output, result.data, result.stop_reason) == ("", None, "max_turns")
    assert not any("hunter2" in repr(event) for event in collect_events(agent))


# -- validation and retries -------------------------------------------------------


def test_an_answer_that_does_not_match_the_schema_goes_back_as_an_error_result() -> None:
    agent, model = typed(
        [
            answer({"number": "INV-7", "total": "thirty"}, id="a1"),
            answer({"number": "INV-7", "total": 30}, id="a2"),
        ]
    )
    result = agent.run("go")
    assert result.data == Invoice("INV-7", 30.0)
    (rejected,) = model.requests[1].messages[-1].tool_results
    assert rejected.tool_use_id == "a1" and rejected.is_error
    assert "total: expected number" in rejected.content
    assert "thirty" not in rejected.content  # fields are named, values never repeated
    # Append-only: the first request's messages start the second's.
    first, second = model.requests
    assert second.messages[: len(first.messages)] == first.messages
    answered_once(result.messages)


def test_a_validator_asks_again_with_retry_output() -> None:
    def positive(invoice: Invoice) -> None:
        if invoice.total <= 0:
            raise RetryOutput("the total must be positive")

    agent, model = typed(
        [answer({"number": "INV-7", "total": -5}), answer({"number": "INV-7", "total": 30})],
        output_validators=[positive],
    )
    result = agent.run("go")
    rejected = model.requests[1].messages[-1].tool_results[0]
    assert rejected.is_error and "the total must be positive" in rejected.content
    assert result.data == Invoice("INV-7", 30.0)


def test_validators_run_in_order_and_may_replace_the_data() -> None:
    seen: list[Any] = []

    def upper(invoice: Invoice) -> Invoice:
        return dataclasses.replace(invoice, number=invoice.number.upper())

    async def record(invoice: Invoice) -> None:
        seen.append(invoice)

    agent, _ = typed([answer({"number": "inv-7", "total": 30})], output_validators=[upper, record])
    result = agent.run("go")
    assert seen == [Invoice("INV-7", 30.0)]
    assert result.data == Invoice("INV-7", 30.0)
    # The output stays the text the gate passed; only the data is replaced.
    assert json.loads(result.output)["number"] == "inv-7"


def test_an_async_validator_is_cut_off_at_the_runs_time_limit() -> None:
    """A validator that waits on I/O cannot hold the run past ``max_seconds``:
    the answer is not accepted, and the run stops with ``timeout``."""

    async def slow(invoice: Invoice) -> None:
        await asyncio.sleep(5)

    agent, model = typed(
        [answer({"number": "1", "total": 1}, text="Here it is.")],
        output_validators=[slow],
        max_seconds=0.2,
    )
    result = agent.run("go")
    assert result.stop_reason == "timeout"
    assert result.data is None
    assert result.output == ""
    assert result.duration_s < 2
    (verdict,) = result.messages[-1].tool_results
    assert verdict.is_error and "time limit" in verdict.content
    answered_once(result.messages)
    assert len(model.requests) == 1


def test_a_validator_that_fails_any_other_way_ends_the_run() -> None:
    def broken(invoice: Invoice) -> None:
        raise KeyError("a bug in the validator")

    agent, _ = typed([answer({"number": "1", "total": 1})], output_validators=[broken])
    with pytest.raises(KeyError):
        agent.run("go")


def test_a_dataclass_that_refuses_its_fields_goes_back_to_the_model() -> None:
    @dataclasses.dataclass
    class Refund:
        amount: float

        def __post_init__(self) -> None:
            if self.amount <= 0:
                raise ValueError("the amount must be positive")

    agent, model = typed([answer({"amount": 0}), answer({"amount": 12.5})], output_type=Refund)
    result = agent.run("go")
    rejected = model.requests[1].messages[-1].tool_results[0]
    assert "ValueError: the amount must be positive" in rejected.content
    assert result.data == Refund(12.5)


def test_arguments_that_are_not_json_go_back_to_the_model() -> None:
    broken = ModelResponse((ToolUseBlock("a1", FINAL_RESULT, {"_raw": "{number: 7"}),), "tool_use")
    agent, model = typed([broken, answer({"number": "7", "total": 1})])
    result = agent.run("go")
    rejected = model.requests[1].messages[-1].tool_results[0]
    assert rejected.is_error and "not valid JSON" in rejected.content
    assert result.data == Invoice("7", 1.0)


def test_when_the_retries_run_out_the_run_ends_with_invalid_output() -> None:
    agent, model = typed(
        [
            answer({"number": "INV-7"}, id="a1"),
            answer({"number": "INV-7", "total": "thirty"}, id="a2"),
        ],
        output_retries=1,
    )
    result = agent.run("go")  # a third model call would exhaust the script
    assert "invalid_output" in RUN_STOP_REASONS
    assert (result.stop_reason, result.data) == ("invalid_output", None)
    assert len(model.requests) == 2
    assert result.output == '{"number": "INV-7", "total": "thirty"}'
    # The last answer is answered too, so the transcript stays valid history.
    assert result.messages[-1].tool_results[0].tool_use_id == "a2"
    assert result.messages[-1].tool_results[0].is_error
    answered_once(result.messages)
    assert result.to_record()["data"] is None


def test_no_retries_means_the_first_rejection_ends_the_run() -> None:
    agent, model = typed([answer({"number": "INV-7"})], output_retries=0)
    assert agent.run("go").stop_reason == "invalid_output"
    assert len(model.requests) == 1


def test_running_out_of_turns_while_retrying_stops_at_the_limit() -> None:
    agent, _ = typed(
        [answer({"number": "1"}), answer({"number": "2"})], output_retries=3, max_turns=2
    )
    result = agent.run("go")
    assert (result.stop_reason, result.data) == ("max_turns", None)


# -- plain-text answers -----------------------------------------------------------


def test_a_plain_answer_gets_a_nudge() -> None:
    agent, model = typed(["It is INV-7, 30 pounds.", answer({"number": "INV-7", "total": 30})])
    result = agent.run("go")
    assert model.requests[1].messages[-1] == Message.user(NUDGE)
    assert (result.stop_reason, result.data) == ("end_turn", Invoice("INV-7", 30.0))


def test_the_nudge_counts_against_the_retries() -> None:
    agent, model = typed(["It is INV-7.", answer({"number": "INV-7"})], output_retries=1)
    result = agent.run("go")
    assert (result.stop_reason, len(model.requests)) == ("invalid_output", 2)


def test_a_plain_answer_is_nudged_only_once() -> None:
    agent, model = typed(["first", "second"], output_retries=3)
    result = agent.run("go")
    assert (result.stop_reason, result.output, result.data) == ("invalid_output", "second", None)
    assert len(model.requests) == 2


def test_no_retries_means_no_nudge() -> None:
    agent, model = typed(["It is INV-7."], output_retries=0)
    result = agent.run("go")
    assert (result.stop_reason, result.output) == ("invalid_output", "It is INV-7.")
    assert len(model.requests) == 1


# -- other calls in the answer's turn -----------------------------------------------


def test_calls_beside_the_answer_are_answered_without_running() -> None:
    spy = Spy()
    agent, _ = typed(
        [
            tool_calls(
                call_tool("act", {"target": "x"}, id="c1"),
                call_tool(FINAL_RESULT, {"number": "INV-7", "total": 30}, id="a1"),
            )
        ],
        tools=[spy.tool()],
    )
    result = agent.run("go")
    assert spy.ran == []
    assert result.stop_reason == "end_turn" and result.data == Invoice("INV-7", 30.0)
    unrun, accepted = result.messages[-1].tool_results
    assert (unrun.tool_use_id, accepted.tool_use_id) == ("c1", "a1")
    assert unrun.is_error and "was not run" in unrun.content
    assert accepted.content == ACCEPTED
    assert result.trajectory.tool_names == ["act"]  # the unrun call, as any unrun call is
    answered_once(result.messages)


def test_calls_beside_a_rejected_answer_are_not_run_either() -> None:
    spy = Spy()
    agent, model = typed(
        [
            tool_calls(("act", {"target": "x"}), (FINAL_RESULT, {"number": "1"})),
            answer({"number": "1", "total": 1}),
        ],
        tools=[spy.tool()],
    )
    result = agent.run("go")
    assert spy.ran == [] and result.data == Invoice("1", 1.0)
    unrun, rejected = model.requests[1].messages[-1].tool_results
    assert unrun.is_error and rejected.is_error
    answered_once(result.messages)


def test_only_the_first_final_result_in_a_turn_is_read() -> None:
    gate = RecordingGate()
    agent, _ = typed(
        [
            tool_calls(
                call_tool(FINAL_RESULT, {"number": "first", "total": 1}, id="a1"),
                call_tool(FINAL_RESULT, {"number": "second", "total": 2}, id="a2"),
            )
        ],
        gate=gate,
    )
    result = agent.run("go")
    assert result.data == Invoice("first", 1.0)
    assert gate.outputs == [result.output]
    first, second = result.messages[-1].tool_results
    assert first.content == ACCEPTED and second.is_error
    assert result.trajectory.tool_calls == []


def test_a_final_result_in_a_refused_turn_is_not_read() -> None:
    refused = ModelResponse(
        (ToolUseBlock("a1", FINAL_RESULT, {"number": "1", "total": 1}),), "refusal"
    )
    agent, _ = typed([refused])
    result = agent.run("go")
    assert (result.stop_reason, result.data) == ("refusal", None)
    answered_once(result.messages)


# -- streaming ----------------------------------------------------------------------


def test_a_streamed_typed_answer_is_one_final_text_event() -> None:
    agent, _ = typed(
        [
            tool_calls(("act", {"target": "x"})),
            answer({"number": "INV-7"}),  # rejected
            answer({"number": "INV-7", "total": 30}),
        ],
        tools=[Spy().tool()],
    )
    events = collect_events(agent)
    calls = [e.call.name for e in events if isinstance(e, (ToolStarted, ToolFinished))]
    assert calls == ["act", "act"]  # nothing for final_result
    texts = [e for e in events if isinstance(e, TextEvent)]
    assert texts == [TextEvent(3, '{"number": "INV-7", "total": 30}', final=True)]
    finished = events[-1]
    assert isinstance(finished, RunFinished)
    assert finished.result.data == Invoice("INV-7", 30.0)
    assert finished.result.output == texts[0].text


def test_a_streamed_typed_answer_the_gate_blocks_is_never_shown() -> None:
    agent, _ = typed(
        [answer({"number": "the password is hunter2", "total": 1})], gate=PasswordGate()
    )
    shown: list[Any] = []

    async def collect() -> None:
        async for event in agent.astream("go"):
            shown.append(event)

    with pytest.raises(SecurityBlockedError):
        asyncio.run(collect())
    assert not any("hunter2" in repr(event) for event in shown)


def test_a_streamed_plain_answer_that_gets_a_nudge_is_shown_as_it_goes() -> None:
    agent, _ = typed(["Let me think.", answer({"number": "1", "total": 1})])
    texts = [e for e in collect_events(agent) if isinstance(e, TextEvent)]
    assert [(e.text, e.final) for e in texts] == [
        ("Let me think.", False),
        ('{"number": "1", "total": 1}', True),
    ]


# -- sessions, records, configuration ---------------------------------------------------


def test_a_session_carries_on_after_a_typed_answer() -> None:
    agent, model = typed([answer({"number": "1", "total": 1}), answer({"number": "2", "total": 2})])
    session = agent.session()
    session.run("first")
    second = session.run("second")
    assert second.data == Invoice("2", 2.0)
    answered_once(second.messages)
    assert model.requests[1].messages[-1] == Message.user("second")


def test_the_record_carries_the_data() -> None:
    agent, _ = typed([answer({"number": "INV-7", "total": 30})])
    record = json.loads(json.dumps(agent.run("go").to_record()))
    assert record["data"] == {"number": "INV-7", "total": 30.0}


def test_without_an_output_type_nothing_changes() -> None:
    model = ScriptedProvider([tool_calls((FINAL_RESULT, {"x": 1})), reply("Done.")])
    agent = Agent(model=model)
    result = agent.run("go")
    assert model.requests[0].tool_names == []
    assert (result.output, result.data, result.stop_reason) == ("Done.", None, "end_turn")
    assert "Unknown tool" in result.trajectory.tool_calls[0].result
    assert "agent.output_retries" not in [p.name for p in agent.parameters()]


def test_output_retries_is_a_tunable_parameter() -> None:
    agent, model = typed([answer({"number": "1"})], name="billing")
    (param,) = [p for p in agent.parameters() if p.name == "billing.output_retries"]
    assert (param.kind, param.value, param.bounds, param.step) == (
        ParameterKind.HYPERPARAM,
        1,
        (0, 3),
        1,
    )
    param.setter(0)
    assert agent.output_retries == 0
    assert agent.run("go").stop_reason == "invalid_output"  # no retry: one call
    assert len(model.requests) == 1
    names = OptimizableAgent.from_agent(agent).describe()
    assert "billing.output_retries" in str(names)


class _NoSchema:
    pass


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        ({"output_type": _NoSchema}, TypeError, "output_type"),
        ({"output_validators": [print]}, ValueError, "need an output_type"),
        ({"output_type": Invoice, "output_validators": ["no"]}, TypeError, "callable"),
        ({"output_type": Invoice, "output_retries": -1}, ValueError, "output_retries"),
        ({"output_type": Invoice, "output_retries": True}, ValueError, "output_retries"),
    ],
)
def test_bad_output_configuration(kw: dict[str, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        Agent(model=ScriptedProvider(), **kw)


def test_a_tool_named_final_result_is_refused_with_an_output_type() -> None:
    def final_result(x: int) -> int:
        """Clashes."""
        return x

    with pytest.raises(ValueError, match="final_result"):
        Agent(model=ScriptedProvider(), tools=[final_result], output_type=Invoice)
    Agent(model=ScriptedProvider(), tools=[final_result])  # fine without one


# -- each provider's request, through its real SDK on a mocked transport ----------------


def http_module(sdk: Any) -> Any:
    base = next(cls for cls in sdk.DefaultHttpxClient.__mro__[1:] if cls.__name__ == "Client")
    return importlib.import_module(base.__module__.split(".")[0])


def transport(sdk: Any, replies: list[dict[str, Any]], seen: list[dict[str, Any]]) -> Any:
    http = http_module(sdk)
    queue = list(replies)

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        return http.Response(200, json={"model": sent["model"], **queue.pop(0)})

    return http.Client(transport=http.MockTransport(handler))


_SCHEMA = {
    "type": "object",
    "properties": {"number": {"type": "string"}, "total": {"type": "number"}},
    "required": ["number", "total"],
    "additionalProperties": False,
    "description": "An invoice read from a customer's message.",
}


def test_anthropic_is_asked_through_a_final_result_tool() -> None:
    sdk = pytest.importorskip("anthropic")

    def turn(arguments: dict[str, Any], id: str) -> dict[str, Any]:
        return {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 3},
            "content": [{"type": "tool_use", "id": id, "name": FINAL_RESULT, "input": arguments}],
            "stop_reason": "tool_use",
        }

    seen: list[dict[str, Any]] = []
    replies = [turn({"number": "7"}, "toolu_1"), turn({"number": "7", "total": 30}, "toolu_2")]
    client = sdk.Anthropic(api_key="test", max_retries=0, http_client=transport(sdk, replies, seen))
    agent = Agent(model=AnthropicProvider("claude-opus-5-5", client=client), output_type=Invoice)
    result = agent.run("Invoice 7 came to 30 pounds.")

    assert result.data == Invoice("7", 30.0)
    assert seen[0]["tools"] == [
        {"name": FINAL_RESULT, "description": DESCRIPTION, "input_schema": _SCHEMA}
    ]
    assert "tool_choice" not in seen[0]  # automatic: current models refuse a forced choice
    rejected = seen[1]["messages"][-1]["content"][0]
    assert rejected["type"] == "tool_result" and rejected["tool_use_id"] == "toolu_1"
    assert rejected["is_error"] is True


def test_openai_chat_completions_is_asked_through_a_final_result_tool() -> None:
    sdk = pytest.importorskip("openai")

    def turn(arguments: str, id: str) -> dict[str, Any]:
        call = {
            "id": id,
            "type": "function",
            "function": {"name": FINAL_RESULT, "arguments": arguments},
        }
        return {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }

    seen: list[dict[str, Any]] = []
    replies = [turn('{"number": "7"}', "call_1"), turn('{"number": "7", "total": 30}', "call_2")]
    client = sdk.OpenAI(api_key="test", max_retries=0, http_client=transport(sdk, replies, seen))
    agent = Agent(model=OpenAIProvider(client=client), output_type=Invoice)
    result = agent.run("Invoice 7 came to 30 pounds.")

    assert result.data == Invoice("7", 30.0)
    assert seen[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": FINAL_RESULT,
                "description": DESCRIPTION,
                "parameters": _SCHEMA,
            },
        }
    ]
    assert "tool_choice" not in seen[0]
    rejected = seen[1]["messages"][-1]
    assert rejected["role"] == "tool" and rejected["tool_call_id"] == "call_1"


def test_openai_responses_is_asked_through_a_final_result_tool() -> None:
    sdk = pytest.importorskip("openai")

    def turn(arguments: str, id: str) -> dict[str, Any]:
        return {
            "id": "resp",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": f"fc_{id}",
                    "call_id": id,
                    "name": FINAL_RESULT,
                    "arguments": arguments,
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 9,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 6,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 15,
            },
        }

    seen: list[dict[str, Any]] = []
    replies = [turn('{"number": "7"}', "call_1"), turn('{"number": "7", "total": 30}', "call_2")]
    client = sdk.OpenAI(api_key="test", max_retries=0, http_client=transport(sdk, replies, seen))
    agent = Agent(model=OpenAIResponsesProvider(client=client), output_type=Invoice)
    result = agent.run("Invoice 7 came to 30 pounds.")

    assert result.data == Invoice("7", 30.0)
    assert seen[0]["tools"] == [
        {
            "type": "function",
            "name": FINAL_RESULT,
            "description": DESCRIPTION,
            "parameters": _SCHEMA,
            "strict": False,
        }
    ]
    assert "tool_choice" not in seen[0]
    rejected = seen[1]["input"][-1]
    assert rejected["type"] == "function_call_output" and rejected["call_id"] == "call_1"


def test_gemini_is_asked_through_a_final_result_tool() -> None:
    genai = pytest.importorskip("google.genai")
    api = importlib.import_module("google.genai._api_client")
    http = getattr(api, "httpx", None) or getattr(api, "httpx2", None)
    if http is None:  # pragma: no cover - only with neither installed
        pytest.skip("google-genai has no httpx client here")

    def turn(arguments: dict[str, Any], id: str) -> dict[str, Any]:
        part = {"functionCall": {"id": id, "name": FINAL_RESULT, "args": arguments}}
        return {
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
            "modelVersion": "gemini-3.8-flash-001",
        }

    seen: list[dict[str, Any]] = []
    queue = [turn({"number": "7"}, "c1"), turn({"number": "7", "total": 30}, "c2")]

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return http.Response(200, json=queue.pop(0))

    client = genai.Client(
        api_key="test",
        http_options={"httpx_client": http.Client(transport=http.MockTransport(handler))},
    )
    agent = Agent(model=GeminiProvider(client=client), output_type=Invoice)
    result = agent.run("Invoice 7 came to 30 pounds.")

    assert result.data == Invoice("7", 30.0)
    (declaration,) = seen[0]["tools"][0]["functionDeclarations"]
    assert declaration["name"] == FINAL_RESULT
    schema = declaration.get("parametersJsonSchema", declaration.get("parameters_json_schema"))
    assert schema == _SCHEMA
    assert "toolConfig" not in seen[0]  # automatic choice
    response = seen[1]["contents"][-1]["parts"][0]["functionResponse"]
    assert (response["name"], response["id"]) == (FINAL_RESULT, "c1")
