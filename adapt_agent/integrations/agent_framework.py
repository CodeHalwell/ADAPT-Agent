"""Governance as Microsoft Agent Framework middleware.

Microsoft Agent Framework (MAF) has three middleware seams, and ADAPT-Agent binds
all three:

* **agent middleware** ``async (AgentContext, call_next)`` -- once per
  ``agent.run``: the caller's messages in, the final response out;
* **chat middleware** ``async (ChatContext, call_next)`` -- once per *model
  call*, inside the tool loop: everything the model is about to read (history,
  context-provider content, tool results) and everything it answers;
* **function middleware** ``async (FunctionInvocationContext, call_next)`` --
  once per *tool call*, MCP tools included: the name and arguments before the
  tool runs, its result before the model sees it.

The recommended entry point is :func:`governance_bundle`, which returns all
three as one MAF ``MiddlewareBundle``:

.. code-block:: python

    from agent_framework import Agent
    from adapt_agent.core.governance import ToolPolicy
    from adapt_agent.integrations.agent_framework import governance_bundle

    agent = Agent(
        client,
        "You are an operations assistant.",
        tools=[shell, fetch],
        middleware=[governance_bundle(firewall=fw, tool_policy=ToolPolicy(deny=["shell"]))],
    )

The same bundle works per run (``agent.run(..., middleware=[bundle])``) and on
every agent inside a workflow -- including ``WorkflowBuilder(...).build()
.as_agent()``, where wrapping the outer agent with the adapter would govern only
the outermost boundary. :func:`governance_middleware`, the original factory, is
a single agent middleware that installs the chat and function layers into each
run it governs, so existing code gains tool governance without changes.

What each layer sees (verified against the installed release):

* The agent layer sees only the caller's new messages -- not session history,
  not context-provider content. It evaluates the ``policy_enforcer`` (once per
  run) and screens the final response.
* The chat layer sees the full request sent to the model, including messages a
  ``ContextProvider`` injected (RAG, memory) and the tool results of the
  previous step. Screening the response *here* matters for sessions: MAF
  persists a response to the session's history before the agent middleware
  regains control, so a response blocked only at the agent layer still reached
  the next turn's model call. A block at the chat layer aborts the run before
  that persistence happens.
* The function layer is the only one that can stop a tool from running.

Tool decisions come from :meth:`GovernanceGate.check_tool_call
<adapt_agent.core.governance.GovernanceGate.check_tool_call>` and
:meth:`~adapt_agent.core.governance.GovernanceGate.check_tool_result`:

* **block**, ``on_tool_violation="refuse"`` (the default): the tool does not
  run; the model receives ``decision.reason`` as the tool's result and the run
  continues. This is MAF's own convention for a failed tool and lets the model
  explain the refusal instead of the whole run failing.
* **block**, ``on_tool_violation="raise"``: the run aborts. An ordinary
  exception raised in MAF function middleware is converted into a tool error
  *and fed back to the model* -- the run carries on -- so this raises an error
  that is both a MAF ``MiddlewareFailure`` (the loop's fail-closed escape) and a
  :class:`~adapt_agent.exceptions.SecurityBlockedError` carrying the threats,
  which is what reaches the caller of ``agent.run``.
* a **blocked result** is replaced by a content-free placeholder (or aborts, in
  raise mode) before the next model call.
* **ask** becomes a MAF ``function_approval_request``: the run pauses, the
  request appears on ``AgentResponse.user_input_requests``, and the caller
  resumes with ``request.to_function_approval_response(approved)`` on the *same*
  ``AgentSession``. MAF binds the response to the request recorded in that
  session (so the arguments cannot be swapped), and the gate re-screens the
  arguments on the approved replay. Without a session MAF cannot bind -- and
  ignores -- approval responses, so an ask there fails closed to a block, as it
  does with ``approvals=False``.

Streaming: with ``stream=True`` the response is a ``ResponseStream``, and the
output checks ride its gates. ``buffer_streams=True`` (default) holds every
update until the response has passed screening, so a blocked response is never
delivered -- at the cost of time-to-first-token. ``buffer_streams=False``
screens the accumulated text as each update arrives and stops the stream at the
update that completes a match; the text *before* that update has already been
delivered.

Being async-native, these hooks never touch the sync/async bridge ``execute``
needs, so they work unchanged inside a running event loop.
"""

from __future__ import annotations

import contextlib
import contextvars
import fnmatch
import sys
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from adapt_agent._threads import on_worker_thread
from adapt_agent.core.governance import (
    ALLOW,
    ASK,
    BLOCK,
    DEFAULT_MAX_SCAN_SECONDS,
    GovernanceGate,
    ToolDecision,
    ToolPolicy,
)
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.integrations._common import (
    RunScreens,
    ScreenedItems,
    as_state,
    build_gate,
    context_state,
    error_summary,
    scan_history,
    traced,
    with_rendering,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from adapt_agent.adversarial import AdversarialDefense
    from adapt_agent.core.policy import PolicyEnforcer
    from adapt_agent.security.firewall import Firewall

#: ``on_tool_violation`` values.
_TOOL_VIOLATION_MODES = ("refuse", "raise")

#: What the chat layer has screened clean in the run the agent layer opened.
_RUN_ITEMS: contextvars.ContextVar[ScreenedItems | None] = contextvars.ContextVar(
    "adapt_maf_run_items", default=None
)

#: How deep a walk of nested MAF ``Content`` goes, so a cyclic tree stops rather than recursing.
_MAX_CONTENT_DEPTH = 8

#: Message roles the chat layer does not screen as model input; see `governance_chat_middleware`.
_UNSCREENED_INPUT_ROLES = frozenset({"assistant", "system"})


# -- shared helpers -----------------------------------------------------------


def role_of(message: Any) -> str:
    role = getattr(message, "role", None)
    role = getattr(role, "value", role)  # older releases used a Role enum
    return role.lower() if isinstance(role, str) else ""


#: Every ``Content.type`` MAF defines (``agent_framework._types.ContentType``).
_CONTENT_KINDS = frozenset(
    {
        "text",
        "text_reasoning",
        "data",
        "uri",
        "error",
        "function_call",
        "function_result",
        "usage",
        "hosted_file",
        "hosted_vector_store",
        "code_interpreter_tool_call",
        "code_interpreter_tool_result",
        "image_generation_tool_call",
        "image_generation_tool_result",
        "mcp_server_tool_call",
        "mcp_server_tool_result",
        "search_tool_call",
        "search_tool_result",
        "shell_tool_call",
        "shell_tool_result",
        "shell_command_output",
        "computer_tool_call",
        "computer_tool_result",
        "function_approval_request",
        "function_approval_response",
        "oauth_consent_request",
    }
)

#: The ``Content`` fields that can carry text the model reads; see :func:`content_payload`.
_CONTENT_TEXT_FIELDS = (
    "text",
    "name",
    "annotations",
    "consent_link",
    "pending_safety_checks",
    "acknowledged_safety_checks",
    "user_input_request",
    "tool_name",
    "server_name",
    "error_code",
    "result",
    "arguments",
    "function_call",
    "items",
    "message",
    "error_details",
    "exception",
    "stdout",
    "stderr",
    "output",
    "outputs",
    "inputs",
    "commands",
    "actions",
    "additional_properties",
)

#: Every attribute a ``Content`` has: an object carrying anything else is not one.
_CONTENT_FIELDS = frozenset(
    _CONTENT_TEXT_FIELDS
    + (
        "type",
        "protected_data",
        "uri",
        "media_type",
        "usage_details",
        "call_id",
        "informational_only",
        "file_id",
        "vector_store_id",
        "image_id",
        "timeout_ms",
        "max_output_length",
        "status",
        "screenshot",
        "exit_code",
        "timed_out",
        "hosted",
        "id",
        "approved",
        "merge_mode",
        "raw_representation",
    )
)

#: Every attribute a ``Message`` has.
_MESSAGE_FIELDS = frozenset(
    {
        "role",
        "contents",
        "text",
        "author_name",
        "message_id",
        "additional_properties",
        "raw_representation",
    }
)


def framework_type(name: str) -> type | None:
    """A MAF class, if MAF is already imported. Never imports it."""
    module = sys.modules.get("agent_framework")
    cls = getattr(module, name, None) if module is not None else None
    return cls if isinstance(cls, type) else None


def only_fields(value: Any, allowed: frozenset[str]) -> bool:
    """Whether every instance attribute of ``value`` is one of ``allowed``."""
    try:
        attributes = vars(value)
    except TypeError:
        return False
    return all(name.startswith("_") or name in allowed for name in attributes)


def is_content(value: Any) -> bool:
    """Whether ``value`` is a MAF ``Content`` -- the real class, or its exact shape.

    A tool may return any object, and ``type`` is a common attribute name. Read
    as a ``Content`` on the strength of a string ``type`` alone, a tool's own
    ``Doc(type="article", body=...)`` had only the five ``Content`` fields
    looked at -- none of which it has -- and its ``body`` reached the model
    unscreened. So the object must be MAF's class, or (for duck-typed callers,
    and tests without the SDK) name a real content kind *and* carry nothing a
    ``Content`` does not. Anything else is handed to the gate whole.
    """
    cls = framework_type("Content")
    if cls is not None and isinstance(value, cls):
        return True
    kind = getattr(value, "type", None)
    return isinstance(kind, str) and kind in _CONTENT_KINDS and only_fields(value, _CONTENT_FIELDS)


def is_message(value: Any) -> bool:
    """Whether ``value`` is a MAF ``Message`` -- the real class, or its exact shape."""
    cls = framework_type("Message")
    if cls is not None and isinstance(value, cls):
        return True
    return (
        isinstance(getattr(value, "contents", None), (list, tuple))
        and hasattr(value, "role")
        and only_fields(value, _MESSAGE_FIELDS)
    )


def content_payload(value: Any, depth: int = 0) -> list[Any]:
    """Flatten MAF ``Message`` / ``Content`` objects into screenable values.

    The gate's generic extractor reads ``Message.text`` but not the
    ``contents`` list behind it, so a ``function_result`` -- the tool output
    that is the classic indirect-injection carrier -- would go unscreened. This
    walks the content tree explicitly: every text-bearing field of a
    ``Content`` (text, function results, call arguments, hosted-tool output,
    errors, nested content). Anything that is not recognisably a ``Message`` or
    a ``Content`` is passed through whole for the gate's own structural
    extraction, together with its ``str()`` rendering, so nothing is silently
    dropped. The walk is bounded by :data:`_MAX_CONTENT_DEPTH`: a function
    result can hold content that holds content.
    """
    if depth > _MAX_CONTENT_DEPTH or value is None:
        return []
    if isinstance(value, _PLAIN_PAYLOAD_TYPES):
        return [value]
    if isinstance(value, (list, tuple)):
        return items_payload(value, depth, content_payload)
    if is_message(value):
        return message_payload(value, depth, content_payload)
    if is_content(value):
        return content_fields_payload(value, depth)
    return [with_rendering(value)]


#: Values the gate's own extractor reads as they are.
_PLAIN_PAYLOAD_TYPES = (str, bytes, int, float, bool, Mapping)


def items_payload(
    items: Iterable[Any], depth: int, walk: Callable[[Any, int], list[Any]]
) -> list[Any]:
    """Each of ``items`` walked by ``walk``, one level deeper, in order."""
    out: list[Any] = []
    for item in items:
        out.extend(walk(item, depth + 1))
    return out


def message_payload(message: Any, depth: int, walk: Callable[[Any, int], list[Any]]) -> list[Any]:
    """A ``Message``'s contents walked by ``walk``, then the author name the model is sent."""
    out = walk(list(message.contents), depth + 1)
    author = getattr(message, "author_name", None)
    if isinstance(author, str) and author:
        out.append(author)
    return out


def content_fields_payload(content: Any, depth: int) -> list[Any]:
    """Every text-bearing field of a ``Content``, walked.

    That is every field that is not an opaque id, a number, a flag or a binary
    payload. Binary payloads (a ``data:`` ``uri`` for an image or audio clip,
    and ``screenshot``) are deliberately left out: they are not text, and
    decoding megabytes of base64 to regex-scan it only trips the payload
    budget. A ``uri`` that is a link rather than data *is* text the model is
    given, and is read. ``raw_representation`` is the provider's own copy of the
    same content.
    """
    out: list[Any] = []
    for attr in _CONTENT_TEXT_FIELDS:
        inner = getattr(content, attr, None)
        if inner is not None:
            out.extend(content_payload(inner, depth + 1))
    uri = getattr(content, "uri", None)
    if isinstance(uri, str) and uri and not uri[:5].lower() == "data:":
        out.append(uri)
    return out


#: Content kinds that request a tool run; their arguments are judged at the tool seam.
_TOOL_REQUEST_KINDS = frozenset(
    {"function_call", "function_approval_request", "function_approval_response"}
)


def output_payload(result: Any, depth: int = 0) -> list[Any]:
    """The screenable content of a model or agent response, minus tool requests.

    Output screening judges what the agent *says*. A function call in the
    response is the model asking for a tool; the function layer screens its
    arguments and applies ``on_tool_violation``. Screening the same arguments
    here as output would abort the run before that refusal could be returned
    to the model, which is the difference between the two modes.

    Everything else is kept -- text, reasoning, tool results already in the
    transcript, a structured ``value`` -- and anything unrecognised is passed
    through whole for the gate's own extraction, so nothing is dropped by
    omission.
    """
    if depth > _MAX_CONTENT_DEPTH or result is None:
        return []
    if isinstance(result, _PLAIN_PAYLOAD_TYPES):
        return [result]
    if isinstance(result, (list, tuple)):
        return items_payload(result, depth, output_payload)
    messages = getattr(result, "messages", None)
    if isinstance(messages, (list, tuple)) and is_response(result):
        out = output_payload(list(messages), depth + 1)
        value = getattr(result, "value", None)  # structured output, when present
        if value is not None and not isinstance(value, str):
            out.append(value)
        return out
    if is_message(result):
        return message_payload(result, depth, output_payload)
    if is_content(result):
        if result.type in _TOOL_REQUEST_KINDS:
            return []
        return content_payload(result, depth)
    return [with_rendering(result)]


def is_response(value: Any) -> bool:
    """Whether ``value`` is an ``AgentResponse`` / ``ChatResponse`` (or shaped like one).

    A response is read by its ``messages`` and structured ``value`` only, so --
    as for a ``Content`` -- an object is taken for one only when it is MAF's
    class or carries no text-bearing attribute of its own beyond those.
    """
    for name in ("AgentResponse", "ChatResponse"):
        cls = framework_type(name)
        if cls is not None and isinstance(value, cls):
            return True
    return only_fields(value, _RESPONSE_FIELDS)


#: Every attribute an ``AgentResponse`` / ``ChatResponse`` has.
_RESPONSE_FIELDS = frozenset(
    {
        "messages",
        "text",
        "value",
        "response_id",
        "agent_id",
        "conversation_id",
        "model",
        "model_id",
        "created_at",
        "finish_reason",
        "usage_details",
        "response_format",
        "continuation_token",
        "additional_properties",
        "raw_representation",
        "user_input_requests",
    }
)


def review_output(gate: GovernanceGate) -> Callable[[Any], Any]:
    """``gate.review_output`` over :func:`output_payload` of its argument."""

    def review(result: Any) -> Any:
        return gate.review_output(output_payload(result))

    return review


def arguments_dict(arguments: Any) -> Any:
    """Return tool arguments as a plain mapping where possible.

    MAF hands middleware either a mapping or a pydantic model; the gate scans
    either, but a ``ToolPolicy``/policy rule reads ``arguments`` as a mapping.
    """
    dump = getattr(arguments, "model_dump", None)
    if callable(dump):
        try:
            return dump()
        except Exception:
            return arguments
    if isinstance(arguments, Mapping):
        return dict(arguments)
    return arguments


def blocked_error(reason: str, threats: Iterable[str]) -> SecurityBlockedError:
    """A ``SecurityBlockedError`` that MAF's tool loop will not swallow.

    MAF converts an ordinary exception raised in function middleware into a
    tool-error result and lets the model carry on -- fail-open for a security
    control. ``MiddlewareFailure`` is the loop's one fail-closed escape. The
    returned error is both, so the loop aborts and the caller can still
    ``except SecurityBlockedError`` and read ``.threats``. Without the SDK
    (unit tests) a plain ``SecurityBlockedError`` is returned.
    """
    cls = maf_blocked_error_class()
    return cls(reason, list(threats))


_BLOCKED_ERROR_CLASS: type[SecurityBlockedError] | None = None


def maf_blocked_error_class() -> type[SecurityBlockedError]:
    global _BLOCKED_ERROR_CLASS
    if _BLOCKED_ERROR_CLASS is None:
        try:
            from agent_framework import MiddlewareFailure
        except Exception:  # pragma: no cover - exercised without the SDK
            return SecurityBlockedError

        class ToolCallBlockedError(SecurityBlockedError, MiddlewareFailure):
            """A tool-seam block: a ``SecurityBlockedError`` and a ``MiddlewareFailure``."""

        _BLOCKED_ERROR_CLASS = ToolCallBlockedError
    return _BLOCKED_ERROR_CLASS


def check_mode(on_tool_violation: str) -> None:
    if on_tool_violation not in _TOOL_VIOLATION_MODES:
        raise ValueError(
            f"on_tool_violation must be one of {_TOOL_VIOLATION_MODES}, got {on_tool_violation!r}"
        )


def mark(
    decorator_name: str, func: Callable[..., Awaitable[None]]
) -> Callable[..., Awaitable[None]]:
    """Tag ``func`` with MAF's own middleware decorator when MAF is importable.

    MAF decides whether a bare callable is agent/chat/function middleware from
    either its decorator marker or the *name* of its first parameter's
    annotation. A duck-typed integration has neither, so without this tag MAF
    raises ``MiddlewareException: Cannot determine middleware type``. Applying
    the real decorator is exact; the import is deferred and optional, which
    keeps this module importable with no SDK installed.
    """
    try:
        import agent_framework
    except Exception:  # pragma: no cover - exercised without the SDK
        return func
    decorator = getattr(agent_framework, decorator_name, None)
    if decorator is None:  # pragma: no cover - a release without this seam
        return func
    return decorator(func)  # type: ignore[no-any-return]


class _Span:
    """An observer trace that can be closed after ``call_next`` returns, exactly once.

    For a streamed run ``call_next()`` returns before a single update has been
    produced -- the response is consumed later, by the caller. Closing the span
    when ``call_next`` returns recorded a completed run for output that had not
    yet been screened, so a streamed span stays open until consumption ends.
    """

    def __init__(self, observer: Any, agent_id: str, operation: str) -> None:
        self._observer = observer
        self._trace_id = uuid.uuid4().hex
        self._open = observer is not None
        if self._open:
            observer.start_trace(self._trace_id, agent_id, operation)

    def end(self, status: str, result: Any = None) -> None:
        if self._open:
            self._open = False
            if result is None:
                self._observer.end_trace(self._trace_id, status=status)
            else:
                self._observer.end_trace(self._trace_id, status=status, result=result)

    @contextlib.contextmanager
    def ends_on_error(self) -> Iterator[None]:
        """End the span as failed if the block raises, cancellation included."""
        try:
            yield
        except BaseException as exc:
            self.end("error", error_summary(exc))
            raise


def screen_stream_output(
    context: Any,
    review: Callable[[Any], Any],
    *,
    buffer_streams: bool,
    span: _Span,
) -> None:
    """Attach output screening to a streamed MAF response.

    Uses the context's gate lists, which MAF applies to the ``ResponseStream``
    after the middleware chain unwinds. Gates must return ``None`` (or raise);
    a raised error surfaces to the consumer when the stream is iterated.

    The span is closed by a consumption context manager rather than by the
    gate: when an *inner* layer (the chat middleware, or the model itself)
    raises, MAF never runs this layer's gates, and a span closed only there
    stayed open forever.
    """
    if not hasattr(context, "stream_result_gates_after"):
        # With no stream gates (an older release) the response would go out unscreened.
        span.end("error", "stream output cannot be screened on this release")
        raise SecurityBlockedError(
            "Streamed output cannot be screened on this agent_framework release; "
            "upgrade agent-framework-core or pass screen_output=False explicitly",
            ["stream:unscreenable"],
        )

    factories = getattr(context, "stream_consumption_context_manager_factories", None)
    if isinstance(factories, list):

        @contextlib.contextmanager
        def span_scope() -> Iterator[None]:
            with span.ends_on_error():
                yield
            span.end("completed")

        factories.append(span_scope)

    if buffer_streams:
        context.stream_buffer_updates = True

        def result_gate(final: Any) -> None:
            review(final)

        context.stream_result_gates_after.append(result_gate)
        return

    seen: list[str] = []

    def update_gate(update: Any) -> None:
        text = getattr(update, "text", None)
        if isinstance(text, str) and text:
            seen.append(text)
        review("".join(seen))

    context.stream_update_gates_after.append(update_gate)


# -- the three middleware -----------------------------------------------------


def governance_function_middleware(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    on_tool_violation: str = "refuse",
    approvals: bool = True,
    observer: Any = None,
    operation: str = "agent_framework.tool",
) -> Callable[..., Awaitable[None]]:
    """Build MAF *function* middleware: governs every tool call, MCP tools included.

    Before the tool runs the gate's :meth:`check_tool_call` decides on the name,
    the arguments and any tool-scoped policy rule; after it returns,
    :meth:`check_tool_result` screens the result before the model sees it. See
    the module docstring for what ``refuse``, ``raise`` and an ``ask`` do.

    Install it last among your function middleware (or let
    :func:`governance_middleware` install it for you, which places it
    innermost). MAF runs function middleware outermost-first, and an
    argument-repair middleware that runs *after* this one could change the
    arguments the gate has already approved.

    Policy rules evaluated here see ``state["tool"]`` (``{"name", "arguments"}``)
    plus the run's ``AgentSession.state`` keys and an empty ``messages`` list.

    Args:
        on_tool_violation: ``"refuse"`` (default) or ``"raise"``.
        approvals: Map an ``"ask"`` onto MAF's approval flow. ``False`` treats
            every ask as a block.
        observer: Records one span per governed tool call.
        operation: Span label.
    """
    check_mode(on_tool_violation)
    resolved = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )

    async def adapt_tool_governance(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        raw_name = getattr(getattr(context, "function", None), "name", None)
        if refused_unnamed(context, raw_name, resolved, on_tool_violation):
            return
        name = str(raw_name or "unknown")
        arguments = arguments_dict(getattr(context, "arguments", None))
        state = as_state([], **context_state(context))
        with traced(observer, resolved.agent_id, operation):
            decision = await on_worker_thread(
                resolved.check_tool_call, name, arguments, state=state
            )
            action = decision.action
            if action == ASK:
                action = resolve_ask(context, decision, name, approvals=approvals)
            if action == ASK:
                return  # an approval request is now the call's result
            if action == BLOCK:
                refuse_or_raise(context, decision.reason, decision.threats, on_tool_violation)
                return

            await call_next()

            result_decision = await on_worker_thread(
                resolved.check_tool_result,
                name,
                content_payload(getattr(context, "result", None)),
                state=state,
            )
            if result_decision.blocked:
                refuse_or_raise(
                    context, withheld(result_decision), result_decision.threats, on_tool_violation
                )

    return mark("function_middleware", adapt_tool_governance)


def refuse_or_raise(
    context: Any, refusal: str, threats: Iterable[str], on_tool_violation: str
) -> None:
    """Make ``refusal`` the tool call's result, or raise it as a block in ``"raise"`` mode."""
    if on_tool_violation == "raise":
        raise blocked_error(refusal, threats)
    context.result = refusal


def refused_unnamed(
    context: Any, raw_name: Any, gate: GovernanceGate, on_tool_violation: str
) -> bool:
    """Whether a call with no usable tool name was refused, its refusal now its result.

    A call the binding cannot name cannot be judged by name: a deny-list would
    not match it and it would run. So it is refused, whatever the mode, rather
    than decided under a made-up name. Raises in ``"raise"`` mode.
    """
    if isinstance(raw_name, str) and raw_name:
        return False
    refusal = gate._reason("Tool call refused: the tool could not be identified")
    if not gate.block_on_violation:
        return False
    refuse_or_raise(context, refusal, ["tool:unidentified"], on_tool_violation)
    return True


def withheld(decision: ToolDecision) -> str:
    """Placeholder that replaces a blocked tool result. Labels only, no content."""
    who = f" [{decision.agent_id}]" if decision.agent_id else ""
    found = ", ".join(decision.threats) or "policy"
    return f"Tool result from {decision.tool_name!r} withheld by ADAPT-Agent{who}: {found}."


def approved_replay(context: Any, name: str) -> bool:
    """True when this invocation is MAF replaying a call a human approved.

    MAF puts the approval response it bound to this call on
    ``context.metadata["approval_response"]``. With an ``AgentSession`` that
    response has already been matched against the request MAF recorded --
    arguments included -- so it cannot be forged by editing the resume message.
    The name check is belt and braces: an approval of one tool never runs
    another.
    """
    metadata = getattr(context, "metadata", None)
    response = metadata.get("approval_response") if isinstance(metadata, Mapping) else None
    if response is None or getattr(response, "type", None) != "function_approval_response":
        return False
    if getattr(response, "approved", None) is not True:
        return False
    call = getattr(response, "function_call", None)
    return getattr(call, "name", None) == name


def resolve_ask(context: Any, decision: ToolDecision, name: str, *, approvals: bool) -> str:
    """Turn an ``"ask"`` into ``allow`` (approved replay), ``block``, or a pending request.

    An ask cannot pause without a session, because MAF ignores approval
    responses it cannot bind to a recorded request and the run could never
    resume: it is refused at once rather than paused for ever. Nor without a
    call id: the call was made outside MAF's tool loop, so there is nothing to
    pause.
    """
    if approved_replay(context, name):
        return ALLOW
    metadata = getattr(context, "metadata", None)
    call_id = metadata.get("call_id") if isinstance(metadata, Mapping) else None
    can_pause = approvals and getattr(context, "session", None) is not None and bool(call_id)
    if not can_pause:
        return decision.resolve(approvals_supported=False)
    try:
        from agent_framework import Content
    except Exception:  # pragma: no cover - exercised without the SDK
        return decision.resolve(approvals_supported=False)
    occurrence = metadata.get("function_call_occurrence_id") if metadata else None
    call = Content.from_function_call(
        call_id=str(call_id),
        name=name,
        arguments=arguments_dict(getattr(context, "arguments", None)),
        id=occurrence,
    )
    context.result = Content.from_function_approval_request(
        id=str(occurrence or call_id),
        function_call=call,
        additional_properties={
            "reason": decision.reason,
            "adapt_agent_threats": list(decision.threats),
        },
    )
    return ASK


def governance_chat_middleware(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    screen_output: bool = True,
    buffer_streams: bool = True,
    observer: Any = None,
    operation: str = "agent_framework.model_call",
) -> Callable[..., Awaitable[None]]:
    """Build MAF *chat* middleware: screens every model call inside the tool loop.

    Input: every non-``assistant``, non-``system`` message in the request --
    the user's turn, session history, ``ContextProvider`` content and tool
    results -- is screened with the firewall and adversarial defense. Output:
    each model response is screened before MAF persists it to the session or
    acts on it (streamed responses through the stream's gates).

    Policy rules are *not* evaluated here; they run once per run in the agent
    layer, so a ``warn`` rule is not re-fired on every tool step.
    ``tool_policy`` is accepted for a uniform signature and has no effect on
    this layer (tool calls are the function layer's job).

    ``assistant`` messages are left out of input screening because they are the
    model's own earlier output, screened as output when it was produced, and
    ``system`` ones because they are the developer's instructions, where input
    rules mostly find false positives on the app's own prompt.

    The request is the whole conversation, re-sent on every step of the tool
    loop, so a message screened clean on an earlier step of *this run* is not
    read again. The run is the one the agent layer opened; a chat layer
    installed on its own has only the session to tell conversations apart, and
    without either nothing is remembered.

    Raises:
        SecurityBlockedError: From the model call, when a blocking gate finds a
            threat. MAF propagates chat-middleware exceptions to the caller.
    """
    model_gate = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )
    sessions = RunScreens()

    async def adapt_model_call_governance(
        context: Any, call_next: Callable[[], Awaitable[None]]
    ) -> None:
        messages = list(getattr(context, "messages", []) or [])
        screened = [
            content_payload(m) for m in messages if role_of(m) not in _UNSCREENED_INPUT_ROLES
        ]
        seen = _RUN_ITEMS.get()
        if seen is None:
            seen = sessions.for_run(getattr(context, "session", None))
        # In a worker, or a regex pass over a long history stalls every request on the loop.
        threats = await on_worker_thread(scan_history, model_gate, screened, seen)
        if threats and model_gate.block_on_violation:
            raise SecurityBlockedError(
                model_gate._reason("Model input blocked by security controls"), threats
            )

        streaming = bool(getattr(context, "stream", False))
        span = _Span(observer, model_gate.agent_id, operation)
        with span.ends_on_error():
            await call_next()
        await screen_response(
            context,
            model_gate,
            span,
            screen_output=screen_output,
            streaming=streaming,
            buffer_streams=buffer_streams,
        )

    return mark("chat_middleware", adapt_model_call_governance)


async def screen_response(
    context: Any,
    resolved: GovernanceGate,
    span: _Span,
    *,
    screen_output: bool,
    streaming: bool,
    buffer_streams: bool,
) -> None:
    """Screen the response ``call_next`` produced, then close ``span``.

    A streamed response is screened through the stream's gates, which close the
    span when consumption ends. Otherwise the response is screened inside the
    span, not after it: a blocked result is exactly the event an observer exists
    to surface. Only its *text* is screened: function-call arguments in it are
    the tool layer's to judge, and screening them here aborted the run before a
    refusal could be returned to the model.
    """
    if not screen_output:
        span.end("completed")
        return
    if streaming:
        screen_stream_output(
            context,
            review_output(resolved),
            buffer_streams=buffer_streams,
            span=span,
        )
        return
    with span.ends_on_error():
        await on_worker_thread(
            resolved.review_output, output_payload(getattr(context, "result", None))
        )
    span.end("completed")


def governance_middleware(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    screen_output: bool = True,
    observer: Any = None,
    operation: str = "agent_framework.run",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    on_tool_violation: str = "refuse",
    approvals: bool = True,
    govern_tools: bool = True,
    screen_model_calls: bool = True,
    buffer_streams: bool = True,
) -> Callable[..., Awaitable[None]]:
    """Build MAF agent middleware that applies ADAPT-Agent governance.

    On its own this governs the whole run: it screens the caller's messages and
    evaluates policy, screens the final response (streamed responses through
    the stream's gates), and -- unless ``govern_tools`` / ``screen_model_calls``
    are turned off -- installs :func:`governance_function_middleware` and
    :func:`governance_chat_middleware` into each run it governs, innermost, by
    appending them to the run's ``client_kwargs["middleware"]`` (the list MAF
    hands the chat client). Use :func:`governance_bundle` instead when you want
    the three layers as one explicit ``MiddlewareBundle``.

    Policy rules evaluated here see ``state["messages"]`` (the caller's new
    messages for this run) and ``state["context"]``, plus every key of the
    run's ``AgentSession.state`` -- the place to keep a ``trust_score`` or an
    account flag a rule gates on.

    Args:
        gate: A pre-built :class:`~adapt_agent.core.governance.GovernanceGate`
            to share across agents. When omitted one is built from the controls
            below.
        firewall: Screens the inbound messages and the outbound response.
        defense: Adversarial/prompt-injection analysis of inbound messages.
        policy_enforcer: Evaluated against the state described above. Content
            rules belong on the ``firewall``; policy rules gate on state.
        block_on_violation: ``True`` (default) raises
            :class:`~adapt_agent.exceptions.SecurityBlockedError` on a hit.
            ``False`` runs the agent anyway -- useful to shake out false
            positives before enforcing.
        agent_id: Named in the raised error, so a refusal inside a workflow
            identifies which agent produced it.
        screen_output: Screen the response (final and per model call).
        observer: Optional :class:`~adapt_agent.observability.AgentObserver`.
            Records a span per run, per model call and per tool call.
        operation: Trace operation label for the run span.
        tool_policy: Name-based allow/deny/approval lists for tool calls.
        on_tool_violation: ``"refuse"`` (default) or ``"raise"``; see the
            module docstring.
        approvals: Map a tool ``"ask"`` onto MAF's approval flow (needs an
            ``AgentSession``); ``False`` treats every ask as a block.
        govern_tools: Install the function (tool) layer into each run.
        screen_model_calls: Install the chat (per model call) layer.
        buffer_streams: Hold streamed updates until the response has passed
            screening (default). ``False`` screens incrementally; see the
            module docstring for what that can deliver.

    Returns:
        An async ``(context, call_next)`` callable for ``Agent(middleware=[...])``
        or ``agent.run(..., middleware=[...])``. When ``agent_framework`` is
        installed it is tagged with ``@agent_middleware`` so MAF categorises it
        without a type annotation; without the SDK the plain callable is
        returned and remains directly unit-testable.
    """
    check_mode(on_tool_violation)
    resolved = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )
    inner: list[Callable[..., Awaitable[None]]] = []
    if govern_tools:
        inner.append(
            governance_function_middleware(
                gate=resolved,
                on_tool_violation=on_tool_violation,
                approvals=approvals,
                observer=observer,
            )
        )
    if screen_model_calls:
        inner.append(
            governance_chat_middleware(
                gate=resolved,
                screen_output=screen_output,
                buffer_streams=buffer_streams,
                observer=observer,
            )
        )
    return agent_middleware(
        resolved,
        screen_output=screen_output,
        buffer_streams=buffer_streams,
        observer=observer,
        operation=operation,
        inject=inner,
    )


def agent_middleware(
    resolved: GovernanceGate,
    *,
    screen_output: bool,
    buffer_streams: bool,
    observer: Any,
    operation: str,
    inject: list[Callable[..., Awaitable[None]]],
) -> Callable[..., Awaitable[None]]:
    """The agent layer: screens the run's input and final response, and installs ``inject``.

    ``context.messages`` is a list of ``Message``. ``Message.text`` covers plain
    turns; the explicit content walk adds what it hides (function results or
    call arguments a caller passes in directly).

    The span carries ``resolved.agent_id``, not the binding's parameter:
    :func:`build_gate` decides which label wins when a shared gate and a binding
    both name themselves, and the span must carry the same one the raised error
    does.
    """

    async def adapt_governance(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        messages = list(getattr(context, "messages", []) or [])
        # `state=` is required, or a configured policy_enforcer never runs.
        await on_worker_thread(
            resolved.review_input,
            [messages, *content_payload(messages)],
            state=as_state(messages, **context_state(context)),
        )
        if inject:
            install_layers(context, resolved, inject)
        streaming = bool(getattr(context, "stream", False))
        span = _Span(observer, resolved.agent_id, operation)
        # What the chat layer has screened clean belongs to this run alone.
        scope = _RUN_ITEMS.set(ScreenedItems())
        try:
            with span.ends_on_error():
                await call_next()
        finally:
            _RUN_ITEMS.reset(scope)
        await screen_response(
            context,
            resolved,
            span,
            screen_output=screen_output,
            streaming=streaming,
            buffer_streams=buffer_streams,
        )

    return mark("agent_middleware", adapt_governance)


def install_layers(
    context: Any, resolved: GovernanceGate, inject: list[Callable[..., Awaitable[None]]]
) -> None:
    """Add the tool and model-call layers to this run's chat-client middleware.

    They travel to the chat client on ``context.client_kwargs``. Without that
    mapping they cannot be installed, and carrying on would leave the agent
    layer screening the boundary while every tool call inside the run went
    ungoverned, with no sign that anything was missing -- so the run is
    refused. The layers go on a fresh list: the existing one may be shared with
    the agent's own configuration, and one run's additions must not leak into
    the next.
    """
    client_kwargs = getattr(context, "client_kwargs", None)
    if not isinstance(client_kwargs, dict):
        raise SecurityBlockedError(
            resolved._reason(
                "governance_middleware() could not install its tool and model-call "
                "layers: this agent_framework release gives agent middleware no "
                "client_kwargs mapping to add them to. Install governance_bundle() "
                "on the agent instead, or pass govern_tools=False and "
                "screen_model_calls=False to govern the run boundary only"
            ),
            ["governance:not_installed"],
        )
    existing = list(client_kwargs.get("middleware") or [])
    client_kwargs["middleware"] = [*existing, *inject]


def governance_bundle(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    on_tool_violation: str = "refuse",
    approvals: bool = True,
    screen_output: bool = True,
    screen_model_calls: bool = True,
    buffer_streams: bool = True,
    observer: Any = None,
    operation: str = "agent_framework.run",
) -> Any:
    """All three ADAPT-Agent layers as one MAF ``MiddlewareBundle``.

    Members, in order: the agent middleware (input + policy, final output),
    the chat middleware (every model call; omitted with
    ``screen_model_calls=False``) and the function middleware (every tool
    call). A bundle cannot be installed partially -- MAF refuses to split it --
    which is the point: a binding that silently lost its tool layer would look
    configured and govern nothing that matters.

    Usable per agent (``Agent(..., middleware=[bundle])``), per run
    (``agent.run(..., middleware=[bundle])``) and on each agent of a workflow.
    Place it after any argument-repair function middleware of your own (MAF
    runs function middleware in list order, and arguments changed after the
    gate approved them would reach the tool unscreened).

    ``MiddlewareBundle`` is marked experimental in MAF (its ``AGENT_HOOKS``
    feature stage); its ``ExperimentalWarning`` is suppressed here because the
    choice to use it is ours, not the caller's. On a release without it, the
    members are returned as a plain list, which MAF categorises the same way.

    Arguments are those of :func:`governance_middleware`.
    """
    check_mode(on_tool_violation)
    resolved = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )
    members: list[Callable[..., Awaitable[None]]] = [
        agent_middleware(
            resolved,
            screen_output=screen_output,
            buffer_streams=buffer_streams,
            observer=observer,
            operation=operation,
            inject=[],
        )
    ]
    if screen_model_calls:
        members.append(
            governance_chat_middleware(
                gate=resolved,
                screen_output=screen_output,
                buffer_streams=buffer_streams,
                observer=observer,
            )
        )
    members.append(
        governance_function_middleware(
            gate=resolved,
            on_tool_violation=on_tool_violation,
            approvals=approvals,
            observer=observer,
        )
    )
    try:
        from agent_framework import MiddlewareBundle
    except Exception:
        return members
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*MiddlewareBundle is experimental.*")
        return MiddlewareBundle(members)


# -- MCP -----------------------------------------------------------------------

_GLOB_CHARS = frozenset("*?[")


def is_literal(pattern: str) -> bool:
    return not (_GLOB_CHARS & set(pattern))


def mcp_tool_options(
    tool_policy: ToolPolicy,
    *,
    tool_names: Iterable[str] | None = None,
    gate: GovernanceGate | None = None,
) -> dict[str, Any]:
    """Keyword arguments that make an MAF MCP tool honour a :class:`ToolPolicy`.

    MCP tool calls already pass through function middleware (verified with a
    real ``MCPStdioTool``), so :func:`governance_function_middleware` enforces
    the policy on every call. This narrows what the model is *offered* as well:

    .. code-block:: python

        MCPStdioTool("files", command="...", **mcp_tool_options(policy, tool_names=[...]))

    * ``allowed_tools`` -- the server's tools the policy does not refuse. MAF
      matches exact names only, so a policy with glob patterns needs
      ``tool_names=`` (the server's tool names) to expand them; without it this
      raises rather than return a filter that quietly filters nothing.
    * ``approval_mode`` -- a callable MAF evaluates per discovered tool:
      ``"always_require"`` for tools the policy sends for approval.
    * ``sampling_approval_callback`` -- only with ``gate=``: approves a server's
      sampling request (the server asking *your* model to generate) only when
      the request passes the gate's input screening. MAF denies sampling by
      default; omit ``gate`` to keep it that way.

    Names are matched as MAF's MCP filters match them -- the server's raw tool
    names. With ``tool_name_prefix=`` the function middleware sees the
    *prefixed* name, so write the policy to match both, or not use a prefix.
    """
    options: dict[str, Any] = {}

    def approval_mode(item: Any) -> str:
        action, _ = tool_policy.verdict(str(getattr(item, "name", "")))
        return "always_require" if action != ALLOW else "never_require"

    options["approval_mode"] = approval_mode

    if tool_names is not None:
        names = list(tool_names)
        options["allowed_tools"] = [n for n in names if tool_policy.verdict(n)[0] != BLOCK]
    elif tool_policy.allow is not None or tool_policy.deny:
        literal = all(is_literal(p) for p in (*(tool_policy.allow or ()), *tool_policy.deny))
        if tool_policy.allow is None or not literal:
            raise ValueError(
                "mcp_tool_options cannot turn this ToolPolicy into MAF's exact-name "
                "allowed_tools without the server's tool names: pass tool_names=[...]. "
                "governance_function_middleware enforces the policy per call either way."
            )
        options["allowed_tools"] = [
            n
            for n in tool_policy.allow
            if not any(fnmatch.fnmatchcase(n, d) for d in tool_policy.deny)
        ]

    if gate is not None:

        def sampling_approval_callback(params: Any) -> bool:
            threats = gate.scan_input(params)
            return not (threats and gate.block_on_violation)

        options["sampling_approval_callback"] = sampling_approval_callback
    return options


__all__ = [
    "governance_bundle",
    "governance_chat_middleware",
    "governance_function_middleware",
    "governance_middleware",
    "mcp_tool_options",
]
