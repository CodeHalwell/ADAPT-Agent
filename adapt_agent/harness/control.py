"""Control tools: the tool calls a composition hands its steps to steer it.

A :mod:`composition <adapt_agent.harness.composition>` steers its agents with
tool calls, so that the gate governs them as it governs any other call:

* ``transfer_to_<agent>``, offered by a :func:`~adapt_agent.harness.composition.handoff`,
  hands the conversation to that agent;
* ``exit_loop``, offered by a :func:`~adapt_agent.harness.composition.loop`,
  ends the loop after the current round.

Each call passes the step's ``before_tool`` hooks, argument checks and the
gate's tool-call check, with an ``ask`` going to the approver, exactly as a
call to one of the agent's own tools does, and it shows in the trajectory. A
refused call is answered as refused and the agent carries on. A call that
passes is not run as a user tool: the loop handles it itself, as it handles
``final_result`` (see :mod:`adapt_agent.harness.loop`), and answers it with
the harness's own text, so no ``around_tool`` or ``after_tool`` hook and no
result check sees it.

* A transfer that passes ends the agent's run with ``stop_reason="handoff"``.
  Any calls after it in the same turn are answered as not run, so every call
  has its answer and the history stays valid.
* ``exit_loop`` that passes is answered, and the run carries on to its answer;
  the loop runs no further round once the run has finished.

Only a composition offers these tools, and only to its own steps: a step's
sub-agents never get them.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

from adapt_agent.harness.tools import Tool, ToolDefinitionError

#: The name of the tool that ends a loop.
EXIT_LOOP = "exit_loop"

#: The start of the name of each transfer tool: ``transfer_to_<agent>``.
TRANSFER_PREFIX = "transfer_to_"

#: The arguments of a control tool: none.
NO_ARGUMENTS: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}

#: What a model is told ``exit_loop`` is for, unless the loop is given its own text.
EXIT_DESCRIPTION = (
    "End the loop: call this once your answer needs no further rounds, then give your "
    "final answer as usual."
)

#: What a model is told a transfer tool is for, unless the handoff is given its own text.
TRANSFER_DESCRIPTION = (
    "Hand the conversation to the {agent!r} agent, which carries it on from here and gives "
    "the answer. Call this on its own: other calls in the same turn are not run."
)

#: The answer to an ``exit_loop`` call that passed the gate.
EXIT_ACCEPTED = "The loop ends after this round. Give your final answer now."

#: The answer to a transfer call that passed the gate.
TRANSFERRED = "The conversation was handed to {agent!r}, which carries it on from here."


@dataclasses.dataclass(eq=False)
class ControlTool(Tool):
    """A tool a composition offers its steps, handled by the loop itself.

    Internal: made by the composition runners. The gate checks a call to it
    as it checks any call; one that passes is handled as the module docstring
    says, never run as a user tool.

    Attributes:
        target: For a transfer, the name of the agent it hands the
            conversation to; ``None`` for ``exit_loop``.
    """

    target: str | None = None

    def __repr__(self) -> str:
        return f"ControlTool(name={self.name!r})"


def outside_a_composition() -> None:
    raise RuntimeError("a control tool is handled by the loop of a composition's step, not called")


def transfer_tool(agent: str, description: str | None = None) -> ControlTool:
    """The ``transfer_to_<agent>`` tool.

    Raises:
        ValueError: ``agent`` cannot be part of a tool name.
    """
    text = TRANSFER_DESCRIPTION.format(agent=agent) if description is None else description
    try:
        return ControlTool(
            fn=outside_a_composition,
            name=f"{TRANSFER_PREFIX}{agent}",
            description=checked_description(text),
            input_schema=copy.deepcopy(NO_ARGUMENTS),
            target=agent,
        )
    except ToolDefinitionError as exc:
        raise ValueError(
            f"agent {agent!r} cannot be handed to: {TRANSFER_PREFIX}{agent} is not a valid tool "
            f"name ({exc}); give the agent a name of letters, digits, '_' or '-'"
        ) from None


def exit_tool(description: str | None = None) -> ControlTool:
    """The ``exit_loop`` tool."""
    return ControlTool(
        fn=outside_a_composition,
        name=EXIT_LOOP,
        description=checked_description(EXIT_DESCRIPTION if description is None else description),
        input_schema=copy.deepcopy(NO_ARGUMENTS),
    )


def checked_description(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a control tool's description must be non-empty text")
    return text


__all__ = [
    "EXIT_ACCEPTED",
    "EXIT_LOOP",
    "TRANSFERRED",
    "TRANSFER_PREFIX",
    "ControlTool",
    "exit_tool",
    "transfer_tool",
]
