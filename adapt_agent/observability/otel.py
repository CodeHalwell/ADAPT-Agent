"""Optional OpenTelemetry bridge for :class:`~adapt_agent.observability.AgentObserver`.

Every agent framework ADAPT governs now emits OpenTelemetry spans of its own. A
governance layer that keeps its traces only in process memory is invisible in
the tools people actually look at, so the observer can mirror each trace,
refusal and tool verdict into a real span -- a child of whatever span is
current, so a governance span nests under the framework's agent span (or, when
an adapter wraps the framework from outside, the framework's spans nest under
it).

This module imports without ``opentelemetry`` installed: only constructing an
:class:`OTelBridge` needs the API package, and the observer never constructs
one unless asked to. Nothing here is a security control, so a failure inside
the OpenTelemetry pipeline (a broken processor, an exporter that raises) is
counted and logged by the observer rather than allowed to fail the request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# --------------------------------------------------------------------------- #
# Attribute names
# --------------------------------------------------------------------------- #
# OpenTelemetry GenAI semantic conventions. Checked against the constants in
# ``opentelemetry-semantic-conventions`` 0.66b2
# (``opentelemetry.semconv._incubating.attributes.gen_ai_attributes`` and the
# stable ``error_attributes``); ``tests/test_observability_otel.py`` re-checks
# them whenever that package is importable. The GenAI conventions are still
# "development" status and have renamed attributes before, which is why they
# live in one block and are not imported from the (incubating) package itself.
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_AGENT_ID = "gen_ai.agent.id"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ERROR_TYPE = "error.type"
#: ``gen_ai.operation.name`` values (``GenAiOperationNameValues``).
OPERATION_INVOKE_AGENT = "invoke_agent"
OPERATION_EXECUTE_TOOL = "execute_tool"
OPERATION_CHAT = "chat"
OPERATION_GENERATE_CONTENT = "generate_content"
#: The convention's fallback ``error.type`` when no more specific type is known.
ERROR_TYPE_OTHER = "_OTHER"

# Governance-specific attributes. The GenAI conventions have no vocabulary for
# a policy verdict, so these use the library's own namespace.
ADAPT_TRACE_ID = "adapt_agent.trace_id"
ADAPT_OPERATION = "adapt_agent.operation"
ADAPT_STATUS = "adapt_agent.status"
ADAPT_STAGE = "adapt_agent.stage"
ADAPT_DECISION = "adapt_agent.decision"
ADAPT_THREATS = "adapt_agent.threats"
ADAPT_POLICY_RULES = "adapt_agent.policy.rules"
ADAPT_REPORT_ONLY = "adapt_agent.report_only"
ADAPT_DESCRIPTION = "adapt_agent.description"
#: Why the harness called the model: ``"turn"``, or ``"summary"`` for the
#: call that summarises a long conversation.
ADAPT_PURPOSE = "adapt_agent.purpose"
#: Span event added when a trace or tool span closes carrying threat labels.
EVENT_THREAT_DETECTED = "adapt_agent.threat_detected"

#: ``error.type`` for a run refused by a governance control without an
#: exception object to name (the exception, when there is one, names itself).
ERROR_TYPE_BLOCKED = "blocked"

#: Threat labels of the form ``policy:<rule>`` name the policy rule that fired.
_POLICY_PREFIX = "policy:"


def policy_rules(threats: Sequence[str]) -> list[str]:
    """The policy rule names inside a list of threat labels."""
    return [t[len(_POLICY_PREFIX) :] for t in threats if t.startswith(_POLICY_PREFIX)]


def to_attribute_value(value: Any) -> Any:
    """Coerce ``value`` into something OpenTelemetry accepts as an attribute.

    Attribute values must be ``str``/``bool``/``int``/``float`` or a homogeneous
    sequence of one of those; anything else is dropped by the SDK with a
    warning. Values reaching here have already been escaped and capped by the
    observer, so stringifying is safe.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [str(item) for item in value]
    return str(value)


def to_attributes(values: Mapping[str, Any]) -> dict[str, Any]:
    """Coerce a mapping into an attribute dict, dropping ``None`` values."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        coerced = to_attribute_value(value)
        if coerced is not None:
            out[str(key)] = coerced
    return out


def _active_span_class(span_base: type) -> type:
    """The span type the bridge puts in the context, built on OpenTelemetry's ``Span``.

    ``start_trace`` and ``end_trace`` are separate calls, possibly in separate
    threads, tasks or context copies, so the bridge cannot promise to take its
    span off every context that ever saw it. What it can do is make a span
    that is left behind harmless: this stand-in is the real span while the
    trace runs, and once it has ended it *is* the span that was current
    before it, for every purpose a later caller has -- parenting a new span,
    reading the trace id, setting an attribute. A dead span is then never a
    parent, wherever it lingers.
    """

    class ActiveSpan(span_base):
        __slots__ = ("_span", "_previous", "_ended", "_bridge", "_attached", "_before")

        def __init__(self, span: Any, previous: Any, bridge: Any, before: Any) -> None:
            self._span = span
            self._previous = previous
            self._ended = False
            self._bridge = bridge
            self._attached: Any = None
            self._before = before

        def _target(self) -> Any:
            return self._previous if self._ended else self._span

        def get_span_context(self) -> Any:
            return self._target().get_span_context()

        def is_recording(self) -> bool:
            return bool(self._target().is_recording())

        def end(self, end_time: int | None = None) -> None:
            self._target().end(end_time)

        def set_attributes(self, attributes: Any) -> None:
            self._target().set_attributes(attributes)

        def set_attribute(self, key: str, value: Any) -> None:
            self._target().set_attribute(key, value)

        def add_event(self, *args: Any, **kwargs: Any) -> None:
            self._target().add_event(*args, **kwargs)

        def add_link(self, *args: Any, **kwargs: Any) -> None:
            self._target().add_link(*args, **kwargs)

        def update_name(self, name: str) -> None:
            self._target().update_name(name)

        def set_status(self, *args: Any, **kwargs: Any) -> None:
            self._target().set_status(*args, **kwargs)

        def record_exception(self, *args: Any, **kwargs: Any) -> None:
            self._target().record_exception(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            # ``name``, ``attributes``, ``context``: whatever the SDK's span
            # offers beyond the API, for code that reads the current span.
            if name.startswith("__"):
                raise AttributeError(name)
            return getattr(self._target(), name)

    return ActiveSpan


class SpanHandle:
    """A started span, and the stand-in that made it current, if any.

    ``token`` is kept for callers that read it; it is always ``None`` (the
    bridge no longer holds context tokens -- see :class:`OTelBridge`).
    """

    __slots__ = ("span", "token", "_active")

    def __init__(self, span: Any, token: Any = None, active: Any = None) -> None:
        self.span = span
        self.token = token
        self._active = active


class OTelBridge:
    """Creates OpenTelemetry spans on behalf of an :class:`AgentObserver`.

    Args:
        tracer: An OpenTelemetry ``Tracer``. Defaults to
            ``opentelemetry.trace.get_tracer("adapt_agent", ...)`` on the
            globally configured (or the given) tracer provider.
        tracer_provider: Used only when ``tracer`` is omitted.
        agent_operation_name: ``gen_ai.operation.name`` for agent traces and
            refusals. ``"invoke_agent"`` by default. A framework that already
            emits its own ``invoke_agent`` span will then show two per run (its
            own and the governance one nested in or around it); a backend that
            counts agent invocations from spans should filter on the
            ``adapt_agent.trace_id`` attribute, or pass another value here.
        activate: Make each trace's span the *current* span between
            ``start_trace`` and ``end_trace``, so spans the framework opens in
            between become its children. On by default.

            ``start_trace`` and ``end_trace`` are separate calls, so this is
            not a ``with`` block: a trace may be ended in another thread,
            another task, or a copy of the context than the one that started
            it, where the starting context cannot be reached. Two things
            keep that safe. The span is taken off the context wherever the
            bridge next runs and finds it ended on top (``start`` and ``end``
            both look), without context tokens, so nothing is ever detached
            in the wrong place. And until then, an ended span left current
            behaves as the span that was current before it: a span a
            framework opens afterwards is parented to the *enclosing* trace,
            or is a root -- never to the trace that has ended.

            Pass ``activate=False`` to leave the context alone entirely;
            spans the framework opens are then siblings of the trace, not
            children.
        provider_name: ``gen_ai.provider.name`` to put on agent spans (the
            GenAI conventions require it on ``invoke_agent`` spans; it names
            the telemetry flavour, e.g. ``"openai"``, ``"aws.bedrock"``).
            Omitted by default: a governance layer does not know which
            provider the wrapped agent calls, and a guessed discriminator is
            worse than none. Set it when you do know.

    Raises:
        MissingDependencyError: If ``opentelemetry-api`` is not installed --
            loudly, because an observer asked to export spans that silently
            exported nothing would be the worst outcome.
    """

    def __init__(
        self,
        tracer: Any = None,
        *,
        tracer_provider: Any = None,
        agent_operation_name: str = OPERATION_INVOKE_AGENT,
        activate: bool = True,
        provider_name: str | None = None,
    ) -> None:
        try:
            from opentelemetry import context as otel_context
            from opentelemetry import trace as otel_trace
        except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
            from adapt_agent.exceptions import MissingDependencyError

            raise MissingDependencyError("opentelemetry-api", "otel") from exc

        self._trace = otel_trace
        self._context = otel_context
        self._status_cls = otel_trace.Status
        self._error_code = otel_trace.StatusCode.ERROR
        self._internal = otel_trace.SpanKind.INTERNAL
        if tracer is None:
            import adapt_agent

            tracer = otel_trace.get_tracer(
                "adapt_agent", adapt_agent.__version__, tracer_provider=tracer_provider
            )
        elif not callable(getattr(tracer, "start_span", None)):
            raise TypeError(f"tracer must be an OpenTelemetry Tracer, got {type(tracer).__name__}")
        self.tracer = tracer
        self.agent_operation_name = agent_operation_name
        self.activate = activate
        self.provider_name = provider_name
        self._active_cls = _active_span_class(otel_trace.Span)

    def _unwind(self) -> None:
        """Take every *ended* span of ours off the top of this context.

        Called wherever the bridge already runs (``start`` and ``end``). Not
        with a token: a token can only be reset in the context that made it,
        and this may be a different thread, task or context copy. The span
        key is set back instead, which works in any of them.
        """
        while True:
            current: Any = self._trace.get_current_span()
            # Ours, and ended? (Another bridge's stand-in is left to it.)
            if getattr(current, "_bridge", None) is not self or not current._ended:
                return
            if self._context.get_current() is current._attached:
                # Nothing else changed since: put back the very context that
                # was current before the trace started.
                self._context.attach(current._before)
            else:
                # Other values were set meanwhile (baggage, a framework's
                # own keys): keep them, and move only the span back.
                self._context.attach(self._trace.set_span_in_context(current._previous))

    def start(
        self,
        name: str,
        attributes: Mapping[str, Any],
        *,
        parent: SpanHandle | None = None,
        activate: bool | None = None,
    ) -> SpanHandle:
        """Start a span as a child of ``parent``, or of the current context."""
        self._unwind()
        if (
            self.provider_name is not None
            and attributes.get(GEN_AI_OPERATION_NAME) == self.agent_operation_name
            and GEN_AI_PROVIDER_NAME not in attributes
        ):
            attributes = {**attributes, GEN_AI_PROVIDER_NAME: self.provider_name}
        ctx = self._trace.set_span_in_context(parent.span) if parent is not None else None
        span = self.tracer.start_span(
            name, context=ctx, kind=self._internal, attributes=to_attributes(attributes)
        )
        if not (self.activate if activate is None else activate):
            return SpanHandle(span)
        before = self._context.get_current()
        active = self._active_cls(span, self._trace.get_current_span(before), self, before)
        active._attached = self._trace.set_span_in_context(active, before)
        self._context.attach(active._attached)
        return SpanHandle(span, None, active)

    def ids(self, handle: SpanHandle) -> tuple[str, str] | None:
        """``(trace_id, span_id)`` as lowercase hex, or ``None`` for a no-op span."""
        ctx = handle.span.get_span_context()
        if not getattr(ctx, "is_valid", False):
            return None
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

    def add_event(self, handle: SpanHandle, name: str, attributes: Mapping[str, Any]) -> None:
        """Attach a span event (an observer event or a threat detection)."""
        handle.span.add_event(name, attributes=to_attributes(attributes))

    def end(
        self,
        handle: SpanHandle,
        attributes: Mapping[str, Any],
        *,
        error_type: str | None = None,
        description: str | None = None,
    ) -> None:
        """Set final attributes and status, end the span, restore the context.

        The status is left UNSET on success, as the conventions recommend for
        instrumentation; ``error_type`` marks it ERROR.

        The span stops being current here if this context has it on top,
        and otherwise wherever the bridge next finds it (see ``activate``).
        """
        span = handle.span
        if attributes:
            span.set_attributes(to_attributes(attributes))
        if error_type is not None:
            span.set_attribute(ERROR_TYPE, error_type)
            span.set_status(self._status_cls(self._error_code, description))
        span.end()
        if handle._active is not None:
            handle._active._ended = True
        self._unwind()


__all__ = [
    "ADAPT_DECISION",
    "ADAPT_DESCRIPTION",
    "ADAPT_OPERATION",
    "ADAPT_POLICY_RULES",
    "ADAPT_PURPOSE",
    "ADAPT_REPORT_ONLY",
    "ADAPT_STAGE",
    "ADAPT_STATUS",
    "ADAPT_THREATS",
    "ADAPT_TRACE_ID",
    "ERROR_TYPE",
    "ERROR_TYPE_BLOCKED",
    "ERROR_TYPE_OTHER",
    "EVENT_THREAT_DETECTED",
    "GEN_AI_AGENT_ID",
    "GEN_AI_AGENT_NAME",
    "GEN_AI_OPERATION_NAME",
    "GEN_AI_PROVIDER_NAME",
    "GEN_AI_REQUEST_MODEL",
    "GEN_AI_RESPONSE_FINISH_REASONS",
    "GEN_AI_RESPONSE_MODEL",
    "GEN_AI_TOOL_CALL_ID",
    "GEN_AI_TOOL_NAME",
    "GEN_AI_USAGE_INPUT_TOKENS",
    "GEN_AI_USAGE_OUTPUT_TOKENS",
    "OPERATION_CHAT",
    "OPERATION_EXECUTE_TOOL",
    "OPERATION_GENERATE_CONTENT",
    "OPERATION_INVOKE_AGENT",
    "OTelBridge",
    "SpanHandle",
    "policy_rules",
]
