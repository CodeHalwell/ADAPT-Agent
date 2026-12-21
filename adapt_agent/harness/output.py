"""Typed output: the model answers through a ``final_result`` tool.

An agent with ``output_type=`` is offered one more tool, ``final_result``,
whose input schema is built from the type::

    @dataclass
    class Invoice:
        \"\"\"An invoice read from the customer's message.\"\"\"

        number: str
        total: float

    agent = Agent(model=..., output_type=Invoice)
    result = agent.run("Invoice INV-7 came to 30 pounds.")
    result.data       # Invoice(number="INV-7", total=30.0)
    result.output     # '{"number": "INV-7", "total": 30.0}', the text the gate passed

``output_type`` takes anything :func:`~adapt_agent.harness.tools.function_schema`
can describe (a dataclass, a ``TypedDict``, an ``Enum``, ``Literal``, plain
types and their unions and containers) and Pydantic models, detected by
``model_json_schema`` so Pydantic is never imported. A type whose schema is not
an object with named fields (``int``, ``list[str]``, a union) is wrapped as the
one field ``response``, since a tool's input is always an object.

The tool is offered with automatic tool choice, for every provider: the newest
Claude models refuse a forced one. The loop handles ``final_result`` itself
(see :mod:`adapt_agent.harness.loop`): it is never run as a user tool or sent to
the gate's tool-call check, but its JSON text goes through the gate's
final-output check before it is parsed or shown, exactly as a plain final
answer does, so typed output cannot get round output screening.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from adapt_agent.core.messages import ToolSpec, ToolUseBlock
from adapt_agent.harness.run_context import RunContext, is_run_context
from adapt_agent.harness.tools import (
    ToolDefinitionError,
    coerce,
    render_result,
    short_error,
    signature_params,
    type_schema,
    validate,
)

#: The name of the tool the model gives its typed answer through.
FINAL_RESULT = "final_result"

#: The field a type that is not an object with named fields is wrapped in.
WRAPPER = "response"

#: What the model is told ``final_result`` is for.
DESCRIPTION = (
    "Give your final answer. Call this once you have everything you need, with "
    "the answer in the form its schema describes. Do not answer in plain text."
)

#: The answer to a ``final_result`` call that was accepted.
ACCEPTED = "Final answer accepted."

#: The answer to a ``final_result`` call that was not; ``{why}`` says why.
REJECTED = (
    f"Your final answer was not accepted: {{why}}. Call {FINAL_RESULT} again with a "
    "corrected answer."
)

#: The user message that asks once for an answer through the tool, after a
#: plain-text one.
NUDGE = f"Please give your final answer by calling the {FINAL_RESULT} tool, not as plain text."

#: ``validator(data) -> replacement or None``, or ``validator(ctx, data)`` when
#: its first parameter is annotated :class:`~adapt_agent.harness.RunContext`
#: (either may be a coroutine function).
OutputValidator = Callable[..., Any | Awaitable[Any]]


class RetryOutput(Exception):
    """Raised by an output validator to have the model answer again.

    The message goes back to the model with the rejected answer, so say what
    is wrong with it::

        def positive_total(invoice: Invoice) -> None:
            if invoice.total <= 0:
                raise RetryOutput("the total must be positive")
    """


@dataclasses.dataclass(frozen=True)
class OutputSchema:
    """How a typed answer is asked for and read back.

    Attributes:
        output_type: The type the answer is read into.
        schema: The ``final_result`` tool's input schema.
        wrapped: The answer is the one field :data:`WRAPPER` of the object
            the model sends, not the object itself.
    """

    output_type: Any
    schema: dict[str, Any]
    wrapped: bool

    def spec(self) -> ToolSpec:
        """The ``final_result`` tool, as the model is told about it."""
        return ToolSpec(FINAL_RESULT, DESCRIPTION, self.schema)

    def parse(self, text: str) -> Any:
        """The answer in ``text`` (the JSON the gate passed) as the output type.

        Raises:
            RetryOutput: ``text`` is not a JSON object, does not match the
                schema, or cannot be read as the type (a dataclass's
                ``__post_init__`` refused it, say). The reason names fields,
                never their values.
        """
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            raise RetryOutput("it is not valid JSON") from None
        if not isinstance(value, dict):
            raise RetryOutput("it is not a JSON object") from None
        problems = validate(self.schema, value)
        if problems:
            raise RetryOutput("it does not match the schema: " + "; ".join(problems))
        if self.wrapped:
            value = value[WRAPPER]
        try:
            return coerce(self.output_type, value)
        except Exception as exc:  # noqa: BLE001 - reported to the model, which can correct it
            raise RetryOutput(f"it could not be read: {short_error(exc)}") from None


def output_schema(output_type: Any) -> OutputSchema:
    """The :class:`OutputSchema` for ``output_type``.

    Raises:
        TypeError: ``output_type`` has no JSON Schema form.
    """
    defs: dict[str, Any] = {}
    try:
        inner = type_schema(output_type, defs, "plain", set())
    except ToolDefinitionError as exc:
        raise TypeError(f"output_type {output_type!r} has no JSON Schema form: {exc}") from exc
    wrapped = not (inner.get("type") == "object" and isinstance(inner.get("properties"), dict))
    if wrapped:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {WRAPPER: inner},
            "required": [WRAPPER],
            "additionalProperties": False,
        }
    else:
        schema = dict(inner)
    if defs:
        schema["$defs"] = defs
    return OutputSchema(output_type, schema, wrapped)


def answer_text(call: ToolUseBlock) -> str:
    """The JSON text of a ``final_result`` call: what the gate screens, what is
    parsed and what the run returns as its output.

    Arguments that would not parse as a JSON object (kept under ``"_raw"``)
    are returned as the model wrote them, so the screen sees them as they are.
    """
    arguments = dict(call.arguments)
    if set(arguments) == {"_raw"}:
        raw = arguments["_raw"]
        return raw if isinstance(raw, str) else render_result(raw)[0]
    return render_result(arguments)[0]


def as_validators(validators: Iterable[OutputValidator]) -> tuple[OutputValidator, ...]:
    """``validators`` as a tuple, each checked to be callable."""
    out = tuple(validators)
    for validator in out:
        if not callable(validator):
            raise TypeError(f"an output validator must be callable, not {validator!r}")
    return out


def takes_context(validator: OutputValidator) -> bool:
    """Whether ``validator``'s first parameter is annotated ``RunContext``, so it
    is called as ``validator(ctx, data)`` rather than ``validator(data)``."""
    params = [p for key, p in signature_params(validator).items() if not key.startswith("**")]
    return bool(params) and is_run_context(params[0].annotation)


async def run_validators(
    validators: Iterable[OutputValidator], data: Any, context: RunContext[Any] | None = None
) -> Any:
    """``data`` after every validator has had its say, in order.

    Each validator is given what the one before returned. ``None`` keeps the
    data as it is; anything else replaces it. A validator whose first
    parameter is annotated ``RunContext`` is given ``context`` first (the
    run's deps, turn, and usage and cost so far). A plain function runs on the
    event loop, so keep it quick; make it ``async`` if it does I/O.

    Raises:
        RetryOutput: A validator asked for another answer.
    """
    for validator in validators:
        answer = validator(context, data) if takes_context(validator) else validator(data)
        if inspect.isawaitable(answer):
            answer = await answer
        if answer is not None:
            data = answer
    return data


__all__ = [
    "ACCEPTED",
    "DESCRIPTION",
    "FINAL_RESULT",
    "NUDGE",
    "REJECTED",
    "WRAPPER",
    "OutputSchema",
    "OutputValidator",
    "RetryOutput",
    "answer_text",
    "as_validators",
    "output_schema",
    "run_validators",
    "takes_context",
]
