"""Framework-aware runners: drive any supported agent with plain eval inputs.

:func:`~adapt_agent.optimization.evaluation.resolve_runner` already turns most
framework objects into a ``Callable[[input], output]`` (finding ``run_sync`` /
``invoke`` / ``kickoff`` / ``run`` and materialising async results). Three gaps
remain when running *evals* from a golden dataset of plain strings:

* the produced output is framework-native (an ``AgentRunResult``, a LangGraph
  state mapping, an event stream) rather than the final response text,
* some frameworks do not accept a plain string input -- a LangGraph
  message-state graph wants ``{"messages": [...]}``, and a Google ADK agent is
  driven through a ``Runner`` with a session and a ``Content`` message, and
* some frameworks' agent objects are not runnable *at all* on their own -- an
  OpenAI Agents SDK ``Agent`` is driven by ``agents.Runner.run_sync(agent,
  input)``, and a Claude Agent SDK setup is an options object driven by
  ``claude_agent_sdk.query(prompt=..., options=...)``.

This module closes all three:

* :func:`framework_runner` -- wrap any supported agent as
  ``Callable[[input], text]``: input adaptation (auto-detected for LangGraph),
  sync/async resolution, then output extraction via
  :func:`~adapt_agent.optimization.extractors.extract_output_text`. An object
  drivable only through framework machinery is *delegated* by detected framework (checked before any run method is probed): an OpenAI
  Agents ``Agent`` to :func:`openai_agents_runner`, a Claude Agent SDK options
  object to :func:`claude_agent_runner`, a bare Google ADK agent to
  :func:`adk_runner` -- so every supported framework is drivable through the one
  entry point.
* :func:`langgraph_inputs` -- the string -> message-state input adapter.
* :func:`adk_runner` -- drive a Google ADK agent (or prebuilt ``Runner``)
  synchronously with a fresh session per call, returning final response text.
* :func:`openai_agents_runner` -- drive an OpenAI Agents SDK ``Agent`` through
  the SDK's ``Runner``.
* :func:`claude_agent_runner` -- drive a Claude Agent SDK options object
  through ``query``, draining the async message stream synchronously.

A runner returns the final text, and an evaluation harness still scores the tool
calls, tokens and cost: :func:`extracting` leaves it the result behind the text.

Importing this module never imports an agent framework; ``google.adk`` /
``google.genai`` / ``agents`` / ``claude_agent_sdk`` are imported lazily inside
the runner builders, only when the corresponding framework object actually needs
them.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from typing import Any

from adapt_agent.optimization.evaluation import require_finished, resolve_runner
from adapt_agent.optimization.extractors import extract_output_text
from adapt_agent.optimization.trajectory import record_run

#: Sentinel: pick the input adapter automatically from the detected framework.
AUTO = "auto"


def framework_runner(
    agent: Any,
    *,
    input_adapter: Callable[[Any], Any] | str | None = AUTO,
    output_extractor: Callable[[Any], Any] | None = extract_output_text,
) -> Callable[[Any], Any]:
    """Wrap ``agent`` as a plain ``input -> final output`` callable for evals.

    Resolution builds on :func:`~adapt_agent.optimization.evaluation.resolve_runner`
    (so anything with ``run_sync`` / ``invoke`` / ``kickoff`` / ``run`` /
    ``execute``, or a bare callable, works) and adds the two eval-specific
    steps: dataset inputs are adapted to the framework's native shape, and
    framework-native results are unwrapped to the final response text.

    A LangGraph graph with a checkpointer gets a fresh thread ID for every
    invocation, even if the graph has a default thread. To continue an existing
    thread, supply a custom runner to ``OptimizableAgent.from_agent``, e.g.
    ``runner=lambda text: graph.invoke(langgraph_inputs(text), config=thread_config)``.

    Framework detection comes before the generic run-method probe. Some
    frameworks' agent objects carry a method that merely shares a probed name
    without being the entry point: a Google ADK 2.x ``LlmAgent`` inherits
    ``BaseNode.run(*, ctx, node_input)``, which the probe would grab and then
    fail on with a confusing ``TypeError`` at the first call.

    Args:
        agent: A framework agent (LangGraph compiled graph, Microsoft Agent
            Framework ``Agent``, Pydantic AI ``Agent``, CrewAI ``Crew``,
            ...), a governed adapter, or any callable. For Google ADK prefer
            :func:`adk_runner`, which handles sessions and message packing.
        input_adapter: ``"auto"`` (default) applies :func:`langgraph_inputs`
            when the agent is a compiled LangGraph graph and nothing otherwise
            (an LCEL chain, chat model or ``RunnableLambda`` gets its input
            unchanged). Pass a callable for custom adaptation or ``None`` to
            disable.
        output_extractor: Applied to each raw result;
            :func:`~adapt_agent.optimization.extractors.extract_output_text`
            by default. Pass ``None`` to keep framework-native outputs.

    Returns:
        A synchronous ``Callable[[input], output]`` (async agents are awaited /
        drained internally) suitable for
        :meth:`EvaluationHarness.evaluate <adapt_agent.optimization.evaluation.EvaluationHarness.evaluate>`.

    Raises:
        TypeError: When the object exposes no run method, is not callable, and
            is not detected as a delegatable framework object.
        ImportError: When a delegated framework's SDK is needed but not
            installed (the message names the extra to install).
        RunPausedError: From the callable, when a run of an ADAPT-Agent
            harness agent or composition paused for a person instead of
            finishing (see
            :func:`~adapt_agent.optimization.evaluation.require_finished`). It
            is never resumed, and an evaluation counts the row as failed.
    """
    adapter = resolve_input_adapter(agent, input_adapter)
    delegated = delegated_runner(agent, output_extractor)
    if delegated is not None:
        if adapter is None:
            return delegated

        def adapted(input_data: Any) -> Any:
            return delegated(adapter(input_data))

        return adapted
    from adapt_agent.optimization.introspection import detect
    from adapt_agent.optimization.introspection.microsoft_agent_framework import (
        check_isolatable,
        run_workflow,
        workflow_of,
    )

    runner: Callable[[Any], Any]
    if workflow_of(agent) is not None:
        # Fail once, here: a failure on every row would be scored as zero, not stop the run.
        check_isolatable(agent)
        runner = partial(run_workflow, agent)
    elif detect(agent) == "langgraph" and getattr(agent, "checkpointer", None):
        runner = partial(invoke_fresh_thread, agent)
    else:
        runner = resolve_runner(agent)

    def run(input_data: Any) -> Any:
        if adapter is not None:
            input_data = adapter(input_data)
        # Refuse a paused harness run before an extractor could flatten it to its empty answer.
        return require_finished(materialize(runner(input_data)))

    return extracting(run, output_extractor)


def extracting(
    run: Callable[[Any], Any], output_extractor: Callable[[Any], Any] | None
) -> Callable[[Any], Any]:
    """``run`` with ``output_extractor`` applied to each result.

    An evaluation harness still reads the tool calls, tokens and cost from the
    result itself, although the caller is given only what was extracted.
    """

    def runner(input_data: Any) -> Any:
        result = record_run(run, input_data)
        return result if output_extractor is None else output_extractor(result)

    return runner


def invoke_fresh_thread(graph: Any, state: Any) -> Any:
    thread_id = f"adapt-eval-{uuid.uuid4().hex}"
    return graph.invoke(state, config={"configurable": {"thread_id": thread_id}})


def langgraph_inputs(input_data: Any) -> Any:
    """Adapt a plain dataset input into LangGraph message-state form.

    A string becomes ``{"messages": [{"role": "user", "content": <s>}]}`` (the
    ``MessagesState`` convention used by ``langchain.agents.create_agent`` and most
    graphs); a list is taken as a ready message list and wrapped the same way;
    mappings and anything else pass through unchanged (the dataset already
    carries graph-native state).
    """
    if isinstance(input_data, str):
        return {"messages": [{"role": "user", "content": input_data}]}
    if isinstance(input_data, (list, tuple)):
        return {"messages": list(input_data)}
    return input_data


def adk_runner(
    target: Any,
    *,
    app_name: str = "adapt-agent-eval",
    user_id: str = "adapt-eval-user",
    message_factory: Callable[[Any], Any] | None = None,
    output_extractor: Callable[[Any], Any] | None = extract_output_text,
) -> Callable[[Any], Any]:
    """Drive a Google ADK agent synchronously: ``input -> final response text``.

    Google ADK agents are not directly runnable -- they execute inside a
    ``Runner`` that needs an app name, a session, and a ``google.genai``
    ``Content`` message. This helper hides that machinery behind a plain
    callable the :class:`~adapt_agent.optimization.evaluation.EvaluationHarness`
    can drive. Every call creates a **fresh session**, so eval examples stay
    independent instead of leaking conversation history into each other.

    Args:
        target: A prebuilt ADK ``Runner`` (anything with a callable ``run`` and
            a ``session_service``), or a bare ADK agent -- in which case
            ``google.adk`` is imported (lazily, only here) to build an
            ``InMemoryRunner`` around it.
        app_name: Application name used when building an ``InMemoryRunner``
            and when creating sessions (a prebuilt runner's own ``app_name``
            wins for sessions).
        user_id: User id recorded on eval sessions.
        message_factory: Optional ``input -> new_message`` override. By default
            strings are packed into a ``google.genai`` user ``Content`` (values
            that already look like a ``Content`` pass through).
        output_extractor: Applied to the drained event list;
            :func:`~adapt_agent.optimization.extractors.extract_output_text`
            by default (yields the final response text). ``None`` returns the
            raw event list.

    Returns:
        A synchronous ``Callable[[input], output]``.

    Raises:
        ImportError: When ``google-adk`` (or ``google-genai`` for default
            message packing) is needed but not installed.
    """
    factory = None if is_adk_runner_like(target) else inmemory_runner_factory(target, app_name)
    make_message = message_factory if message_factory is not None else adk_user_message

    def run(input_data: Any) -> Any:
        runner = factory() if factory is not None else target
        session_app_name = getattr(runner, "app_name", None) or app_name
        session_id = f"adapt-eval-{uuid.uuid4().hex}"
        ensure_session(runner, session_app_name, user_id, session_id)
        events = runner.run(
            user_id=user_id,
            session_id=session_id,
            new_message=make_message(input_data),
        )
        return materialize(events)

    return extracting(run, output_extractor)


def openai_agents_runner(
    agent: Any,
    *,
    runner: Any = None,
    run_kwargs: Mapping[str, Any] | None = None,
    output_extractor: Callable[[Any], Any] | None = extract_output_text,
) -> Callable[[Any], Any]:
    """Drive an OpenAI Agents SDK ``Agent``: ``input -> final response text``.

    An OpenAI Agents ``Agent`` is a configuration dataclass with no run method
    of its own -- the SDK executes it with ``agents.Runner.run_sync(agent,
    input)``. This helper hides that behind a plain callable the
    :class:`~adapt_agent.optimization.evaluation.EvaluationHarness` (and every
    optimizer) can drive.

    Args:
        agent: The OpenAI Agents ``Agent`` (the *starting* agent -- handoffs
            from it run as normal).
        runner: The object whose ``run_sync(agent, input, ...)`` executes the
            agent. Defaults to the SDK's ``agents.Runner`` class, imported
            lazily here. Anything with a compatible ``run_sync`` (or an async
            ``run``, which is awaited) works -- useful for tests and for the
            SDK's own subclassable runners.
        run_kwargs: Extra keyword arguments forwarded to every run call (e.g.
            ``{"max_turns": 5}`` or a shared ``context``).
        output_extractor: Applied to each ``RunResult``;
            :func:`~adapt_agent.optimization.extractors.extract_output_text`
            by default (yields ``final_output`` as text). ``None`` returns the
            raw ``RunResult``.

    Returns:
        A synchronous ``Callable[[input], output]``.

    Raises:
        ImportError: When the SDK is needed (no ``runner`` supplied) but not
            installed.
        TypeError: When ``runner`` exposes neither ``run_sync`` nor ``run``.

    Note:
        ``Runner.run_sync`` refuses to run inside an already-running event
        loop (the SDK's own constraint); drive evals from sync code, or pass a
        ``runner`` wrapping the async API appropriately.
    """
    run_cls = runner if runner is not None else load_openai_agents_runner()
    run_method = getattr(run_cls, "run_sync", None)
    if not callable(run_method):
        run_method = getattr(run_cls, "run", None)
    if not callable(run_method):
        raise TypeError(
            "openai_agents_runner: runner must expose run_sync(agent, input) or "
            f"an awaitable run(agent, input); got {type(run_cls)!r}"
        )
    kwargs = dict(run_kwargs or {})

    def run(input_data: Any) -> Any:
        return materialize(run_method(agent, input_data, **kwargs))

    return extracting(run, output_extractor)


def claude_agent_runner(
    options: Any,
    *,
    query_fn: Callable[..., Any] | None = None,
    output_extractor: Callable[[Any], Any] | None = extract_output_text,
) -> Callable[[Any], Any]:
    """Drive a Claude Agent SDK setup: ``input -> final response text``.

    The Claude Agent SDK has no agent object to call -- a configured
    ``ClaudeAgentOptions`` is passed to ``claude_agent_sdk.query(prompt=...,
    options=...)``, which returns an async stream of messages. This helper
    hides that behind a plain synchronous callable: the stream is drained, and
    the final ``ResultMessage`` text extracted.

    Because ``options`` is closed over (not copied), the returned runner always
    reads the *live* object -- exactly what
    :class:`~adapt_agent.optimization.target.OptimizableAgent` needs, since the
    introspected parameters mutate that same options object between runs.

    Args:
        options: The ``ClaudeAgentOptions`` (or options-shaped) object.
        query_fn: The query callable, ``claude_agent_sdk.query`` by default
            (imported lazily here). Must accept ``prompt=`` and ``options=``
            keywords and return an awaitable or (async) message stream.
        output_extractor: Applied to the drained message list;
            :func:`~adapt_agent.optimization.extractors.extract_output_text`
            by default (yields the ``ResultMessage`` text). ``None`` returns
            the raw message list.

    Returns:
        A synchronous ``Callable[[input], output]``.

    Raises:
        ImportError: When ``claude-agent-sdk`` is needed (no ``query_fn``
            supplied) but not installed.
    """
    fn = query_fn if query_fn is not None else load_claude_agent_query()

    def run(input_data: Any) -> Any:
        return materialize(fn(prompt=input_data, options=options))

    return extracting(run, output_extractor)


# -- internals -----------------------------------------------------------------


def delegated_runner(
    agent: Any, output_extractor: Callable[[Any], Any] | None
) -> Callable[[Any], Any] | None:
    """Build a runner for an object that is only drivable via framework machinery.

    Returns ``None`` when the object is not detected as one of the delegatable
    frameworks, so the caller falls through to the generic run-method probe
    (which raises its own ``TypeError`` for an unrunnable object).
    """
    detected = delegated_framework(agent)
    if detected == "openai_agents":
        return openai_agents_runner(agent, output_extractor=output_extractor)
    if detected == "claude_agent":
        return claude_agent_runner(agent, output_extractor=output_extractor)
    if detected == "google_adk":
        return adk_runner(agent, output_extractor=output_extractor)
    return None


def delegated_framework(agent: Any) -> str | None:
    """The detected framework when ``agent`` must be driven by framework machinery.

    ``"openai_agents"``, ``"claude_agent"`` or ``"google_adk"``; ``None`` for
    everything else (including objects whose detection raises).
    """
    from adapt_agent.optimization.introspection import detect

    try:
        detected = detect(agent)
    except Exception:
        return None
    return detected if detected in ("openai_agents", "claude_agent", "google_adk") else None


def load_openai_agents_runner() -> Any:
    try:
        from agents import Runner
    except ImportError as exc:  # pragma: no cover - exercised without the SDK
        raise ImportError(
            "openai_agents_runner needs the OpenAI Agents SDK to drive the "
            "agent: pip install 'adapt-agent[openai-agents]'. Alternatively "
            "pass runner= (anything exposing run_sync(agent, input))."
        ) from exc
    return Runner


def load_claude_agent_query() -> Any:
    try:
        from claude_agent_sdk import query
    except ImportError as exc:  # pragma: no cover - exercised without the SDK
        raise ImportError(
            "claude_agent_runner needs claude-agent-sdk to drive the agent: "
            "pip install 'adapt-agent[claude-agent]'. Alternatively pass "
            "query_fn= (a callable like claude_agent_sdk.query)."
        ) from exc
    return query


def resolve_input_adapter(
    agent: Any, input_adapter: Callable[[Any], Any] | str | None
) -> Callable[[Any], Any] | None:
    if input_adapter is None:
        return None
    if callable(input_adapter):
        return input_adapter
    if input_adapter == AUTO:
        # Imported here, to keep introspection's sub-modules off this module's import path.
        from adapt_agent.optimization.introspection import detect
        from adapt_agent.optimization.introspection.langgraph import is_compiled_graph

        try:
            detected = detect(agent)
        except Exception:
            detected = None
        # A plain LangChain runnable is detected as "langgraph" too, but takes its input unchanged.
        return langgraph_inputs if detected == "langgraph" and is_compiled_graph(agent) else None
    raise ValueError(f"input_adapter must be a callable, None, or 'auto', got {input_adapter!r}")


def materialize(value: Any) -> Any:
    """Await coroutines and drain (a)sync generators into concrete values."""
    # Imported lazily; reuses the adapters' resolver. No framework SDK involved.
    from adapt_agent.adapters._governed import resolve_result

    return resolve_result(value)


def is_adk_runner_like(obj: Any) -> bool:
    """A Google ADK ``Runner``: callable ``run`` plus a ``session_service``."""
    return callable(getattr(obj, "run", None)) and hasattr(obj, "session_service")


def inmemory_runner_factory(agent: Any, app_name: str) -> Callable[[], Any]:
    """Keep ADK user and app state local to a row when ADAPT owns the runner."""
    try:
        from google.adk.runners import InMemoryRunner
    except ImportError as exc:  # pragma: no cover - exercised without the SDK
        raise ImportError(
            "adk_runner needs google-adk to build a Runner around a bare agent: "
            "pip install 'adapt-agent[google-adk]'. Alternatively pass a "
            "prebuilt google.adk Runner as the target."
        ) from exc
    return partial(InMemoryRunner, agent=agent, app_name=app_name)


def ensure_session(runner: Any, app_name: str, user_id: str, session_id: str) -> None:
    """Create the eval session on the runner's session service (sync or async)."""
    service = getattr(runner, "session_service", None)
    if service is None:
        return
    # The async method first: ADK logs every call of the sync twin as deprecated.
    create = getattr(service, "create_session", None)
    if not callable(create):
        create = getattr(service, "create_session_sync", None)
    if not callable(create):
        return
    outside_running_loop(lambda: create(app_name=app_name, user_id=user_id, session_id=session_id))


def outside_running_loop(call: Callable[[], Any]) -> Any:
    """Run ``call`` and materialise its result, even from inside a running loop.

    A synchronous runner is often called from a thread that is already running
    an event loop -- a notebook cell, an async web handler -- where a coroutine
    cannot be run to completion. There it runs on a short-lived helper thread
    with its own loop, so the async-only session API works from both places.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return materialize(call())
    from adapt_agent.adapters._governed import aresolve_result

    async def complete() -> Any:
        return await aresolve_result(call())

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(copy_context().run, asyncio.run, complete()).result()


def adk_user_message(input_data: Any) -> Any:
    """Pack a dataset input into a ``google.genai`` user ``Content`` message."""
    if not isinstance(input_data, str):
        # Already Content-shaped (or an explicit framework payload): pass through.
        if hasattr(input_data, "parts") or isinstance(input_data, Mapping):
            return input_data
        input_data = str(input_data)
    try:
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - exercised without the SDK
        raise ImportError(
            "adk_runner needs google-genai to pack a string into a Content "
            "message: pip install 'adapt-agent[google-adk]'. Alternatively pass "
            "message_factory= to build messages yourself."
        ) from exc
    return types.Content(role="user", parts=[types.Part(text=input_data)])


__all__ = [
    "AUTO",
    "adk_runner",
    "claude_agent_runner",
    "delegated_framework",
    "framework_runner",
    "langgraph_inputs",
    "openai_agents_runner",
]
