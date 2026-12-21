"""Pydantic AI adapter for ADAPT-Agent.

`Pydantic AI <https://ai.pydantic.dev>`_ centres on an ``Agent`` whose
``run_sync(prompt)`` (sync) and ``run(prompt)`` (async) methods return an
``AgentRunResult`` carrying the final output on ``.output``.

This adapter wraps a Pydantic AI ``Agent`` (or anything exposing a callable
``run_sync`` / ``run``) and applies ADAPT-Agent's governance pipeline at the
boundary of the run. ``execute`` drives ``run_sync``; ``aexecute`` awaits
``run``. Importing this module never imports ``pydantic_ai``.

Run arguments
-------------
Keyword arguments given to ``execute`` / ``aexecute`` are forwarded to the run
method: ``deps=``, ``message_history=``, ``model_settings=``,
``usage_limits=``, ``deferred_tool_results=``, ``output_type=``,
``capabilities=`` and the rest. They are configuration, not content -- with
two exceptions. ``message_history`` *is* content: it reaches the model as the
conversation so far, so a poisoned history is as dangerous as a poisoned
prompt. ``deferred_tool_results`` is too: it supplies tool output produced
outside the run, and approvals that may replace a call's arguments. Both are
screened as input, like the payload, before the agent runs.

When a ``message_history`` is given and the payload carries no prompt (no
message, no ``prompt``/``input``/``query``/``text`` key) the run gets
``user_prompt=None`` -- how Pydantic AI continues a conversation, e.g. to
resume deferred tool calls -- rather than the payload's ``repr``.

The adapter sees the run's boundary only. To govern tool calls, model requests
and streams *inside* the run, give the agent the capability from
:func:`adapt_agent.integrations.pydantic_ai.governance_capability` -- through
the adapter too: ``guarded.execute(payload, capabilities=[governance])``.

Example
-------
>>> from pydantic_ai import Agent                       # doctest: +SKIP
>>> agent = Agent("openai:gpt-5.6-luna", deps_type=Deps)      # doctest: +SKIP
>>> from adapt_agent.adapters import PydanticAIAdapter
>>> from adapt_agent.security import Firewall
>>> adapter = PydanticAIAdapter(firewall=Firewall())
>>> guarded = adapter.wrap_agent(agent)                  # doctest: +SKIP
>>> guarded.execute({"messages": [{"role": "user", "content": "hi"}]}, deps=Deps())  # doctest: +SKIP
"""

from collections.abc import Mapping
from typing import Any

from adapt_agent.adapters._governed import GovernedAdapter, Runner, _extract_prompt

#: Payload keys :func:`~adapt_agent.core.governance.extract_prompt` reads a prompt from.
_PROMPT_KEYS = ("prompt", "input", "query", "text")


class PydanticAIAdapter(GovernedAdapter):
    """Adapter for integrating ADAPT-Agent with Pydantic AI agents.

    Wrap a Pydantic AI ``Agent`` (or any object exposing a callable
    ``run_sync`` / ``run``). The agent is run from a prompt string derived from
    the payload's latest user message; extra ``execute`` keyword arguments are
    forwarded to the run (see the module docstring, including why
    ``message_history`` is screened). See
    :class:`~adapt_agent.adapters._governed.GovernedAdapter` for the full
    constructor signature.
    """

    framework_name = "Pydantic AI"
    run_method_names = ("run_sync", "run")
    async_run_method_names = ("run", "run_sync")
    operation = "pydantic_ai.run"

    def _prepare_input(self, payload: dict[str, Any]) -> Any:
        return _extract_prompt(payload)

    def _output_view(self, result: Any, input_data: Any = None) -> Any:
        """Screen the run's output and the messages it generated.

        An ``AgentRunResult`` holds the whole message history, which starts with
        the agent's own system prompt and instructions and the user's prompt.
        Screened whole, an output rule fired on the application's own
        configuration. What the run produced is the output plus, from the new
        messages, every model response and everything sent back to the model
        after one -- tool returns, retries, and the user-prompt part that
        carries a tool's ``ToolReturn(content=...)``. The system-prompt,
        instruction and user-prompt parts of the opening request are the
        caller's input and are left to the input screen.
        """
        return produced(result)

    def _run_content(self, run_kwargs: Mapping[str, Any]) -> list[Any]:
        """The run arguments the model reads next: content, not configuration.

        A ``message_history`` is the conversation so far; ``deferred_tool_results``
        are tool output supplied from outside the run, and approvals that may
        carry replacement arguments.
        """
        found = (run_kwargs.get("message_history"), run_kwargs.get("deferred_tool_results"))
        return [content for content in found if content]

    def _call_runner(self, runner: Runner, payload: dict[str, Any], **run_kwargs: Any) -> Any:
        history = run_kwargs.get("message_history")
        if history and not has_prompt(payload):
            return runner(None, **run_kwargs)
        return runner(self._prepare_input(payload), **run_kwargs)


#: Request parts that restate the caller's input rather than anything the run made.
_INPUT_PART_KINDS = frozenset({"system-prompt", "user-prompt"})


def produced(result: Any) -> Any:
    """The part of an ``AgentRunResult`` the run generated; anything else, whole.

    Only the requests *before the first model response* restate the caller's
    input. A user-prompt part after it was written by the run: it is how a
    tool's ``ToolReturn(content=...)`` reaches the model.
    """
    if isinstance(result, dict):
        if getattr(result, "__adapt_governed_envelope__", False) and "result" in result:
            view = dict(result)
            view["result"] = produced(result["result"])
            return view
        return result
    new_messages = getattr(result, "new_messages", None)
    if not hasattr(result, "output") or not callable(new_messages):
        return result
    try:
        messages = list(new_messages())
    except Exception:
        return result  # unreadable: screen the whole result rather than part of it
    generated: list[Any] = []
    answered = False
    for message in messages:
        parts = getattr(message, "parts", None)
        if getattr(message, "kind", None) != "request" or not isinstance(parts, (list, tuple)):
            generated.append(message)  # a model response, or a shape we do not know
            answered = True
            continue
        generated.extend(
            part
            for part in parts
            if answered or getattr(part, "part_kind", None) not in _INPUT_PART_KINDS
        )
    return {"output": result.output, "new_messages": generated}


def has_prompt(payload: Any) -> bool:
    """Whether ``payload`` carries a prompt of its own (vs. only continuing a history)."""
    if isinstance(payload, str):
        return bool(payload)
    if not isinstance(payload, dict):
        return payload is not None
    if payload.get("messages"):
        return True
    return any(isinstance(payload.get(key), str) for key in _PROMPT_KEYS)


__all__ = ["PydanticAIAdapter"]
