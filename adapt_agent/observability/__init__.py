"""Observability and monitoring for LLM agents."""

from __future__ import annotations

import contextlib
import logging
import math
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Reversible, Sequence
from datetime import UTC, datetime
from typing import Any, cast

logger = logging.getLogger(__name__)

#: Characters escaped in every string the observer stores; see :func:`escape_text`.
_UNSAFE_CHARS_RE = re.compile(
    "[\x00-\x1f\x7f-\x9f\u2028\u2029\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)
_NAMED_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

#: Statuses that mean the run did not succeed (the trace's span is an ERROR).
ERROR_STATUSES = frozenset({"error", "failed", "blocked"})

#: How deep :meth:`AgentObserver._clean_value` descends into caller-supplied metadata.
_MAX_DEPTH = 4
#: How many items of one container :meth:`AgentObserver._clean_value` keeps.
_MAX_ITEMS = 100
#: Cap for identifiers (agent ids, event types, levels, threat labels).
_MAX_ID_LENGTH = 256
_TRUNCATION_MARK = "...[truncated]"


def escape_char(match: re.Match[str]) -> str:
    char = match.group()
    named = _NAMED_ESCAPES.get(char)
    if named is not None:
        return named
    code = ord(char)
    return f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}"


def escape_text(text: str) -> str:
    r"""Escape every control, line/paragraph separator and bidi-override char.

    The result contains no character a log viewer, terminal or
    ``str.splitlines`` treats as a line break or a control sequence.

    That is all of Unicode categories ``Cc`` (C0/C1 controls and DEL, which
    covers ``\n``, ``\r``, ``\v``, ``\f``, ``\x1c``-``\x1e``, ``\x85`` and ESC),
    ``Zl`` (U+2028) and ``Zp`` (U+2029). Escaping only ``\n`` and ``\r`` left
    eight more characters that :meth:`str.splitlines`, and so every
    line-oriented log consumer, treats as a line break, which let a logged
    value forge a log line; and a raw ESC lets it rewrite a terminal
    (``\x1b[2K\x1b[1A`` erases the line above). The bidirectional-override
    controls are escaped for the same reason: they reorder what a human reads
    without changing the bytes ("Trojan Source"). Other format characters
    (``Cf``: zero-width joiners, soft hyphens) are left alone because ordinary
    text in many scripts uses them. ``tests/test_observability_hardening.py``
    re-derives the ``Cc``/``Zl``/``Zp`` part over the whole of Unicode.
    """
    if _UNSAFE_CHARS_RE.search(text) is None:  # the common case: nothing to do
        return text
    return _UNSAFE_CHARS_RE.sub(escape_char, text)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATION_MARK):
        return text[:limit]
    return text[: limit - len(_TRUNCATION_MARK)] + _TRUNCATION_MARK


#: Credential shapes :func:`redact_secrets` scrubs.
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),  # OpenAI / Anthropic style API keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key ids
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),  # Slack tokens
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)(\s*[:=]\s*)[^\s,;]+"),
)


def redact_secrets(text: str) -> str:
    """A ready-made ``redactor``: replace common credential shapes with ``[REDACTED]``.

    Not the default -- the default stores text escaped and truncated but
    otherwise verbatim, because no pattern list is complete and a default that
    looked like a guarantee would be worse than none. Pass it (or your own
    callable) as ``AgentObserver(redactor=redact_secrets)``.

    The patterns are deliberately a short list of shapes that are unambiguous
    credentials; a deployment with its own token formats should pass its own
    ``redactor``.
    """
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + m.group(2) + "[REDACTED]", text)
        else:
            text = pattern.sub("[REDACTED]", text)
    return text


def describe_error(exc: BaseException, limit: int = 200) -> str:
    """A description of ``exc`` that is safe to export in a span status.

    An exception raised by a framework, a model client or the caller's own tool
    routinely quotes what it was handling: a provider's 400 echoes the prompt,
    a ``KeyError`` names the key, a validation error prints the value, a failed
    request prints its ``Authorization`` header. A span status leaves the
    process with the span, so that text would leave with it.

    So nearly everything is reduced to its class name, which is what an
    operator needs to tell a timeout from a crash. Two exceptions, both built
    from fixed text and the operator's own configuration:

    * :class:`~adapt_agent.exceptions.SecurityBlockedError` is described by its
      threat *labels* -- ``SecurityBlockedError: firewall, tool:denied`` -- not
      its message, which for a refused tool call quotes the tool name the
      model chose. A ``tool:...:<name>`` label is cut before the name for the
      same reason.
    * :class:`~adapt_agent.exceptions.MissingDependencyError` keeps its message
      (which package to install).

    The library's other errors are not exempt: several wrap a provider's or a
    metric's exception and repeat its text. The result is capped at ``limit``
    and not escaped -- the observer escapes whatever it stores.
    """
    from adapt_agent.exceptions import MissingDependencyError, SecurityBlockedError

    name = type(exc).__name__
    if isinstance(exc, SecurityBlockedError):
        labels = distinct_labels(getattr(exc, "threats", None))
        text = f"{name}: {', '.join(labels)}" if labels else name
        return text[: max(limit, 0)]
    if isinstance(exc, MissingDependencyError):
        text = str(exc)
        return text[: max(limit, 0)] if text else name
    return name


#: An exportable threat label: an identifier, with the gate's and policy engine's separators.
_SAFE_LABEL_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def distinct_labels(threats: Any) -> list[str]:
    """Threat labels fit to leave the process, each once, in order."""
    labels: dict[str, None] = {}
    if not isinstance(threats, (list, tuple)):
        return []
    for threat in threats:
        if not isinstance(threat, str):
            continue
        if threat.startswith("tool:"):
            # "tool:denied:<name>": the name is whatever the model wrote.
            threat = ":".join(threat.split(":", 2)[:2])
        labels.setdefault(threat if _SAFE_LABEL_RE.fullmatch(threat) else "other", None)
    return list(labels)


def now() -> str:
    return datetime.now(UTC).isoformat()


def new_span_id() -> str:
    """A random 64-bit span id in hex.

    Not a secret, only for correlation: ``getrandbits`` is what the
    OpenTelemetry SDK itself uses for span ids, and is several times cheaper
    than ``uuid4``.
    """
    return f"{random.getrandbits(64):016x}"


class ToolSpan:
    """Handle yielded by :meth:`AgentObserver.tool_span`.

    Call :meth:`record` with each :class:`~adapt_agent.core.governance.ToolDecision`
    the gate returns for this tool call (the ``check_tool_call`` verdict and,
    after the tool ran, the ``check_tool_result`` one). The span closes with the
    most severe verdict recorded.
    """

    __slots__ = ("agent_id", "tool_name", "span_id", "parent_id", "tool_call_id", "_decisions")

    def __init__(
        self,
        agent_id: str,
        tool_name: str,
        span_id: str,
        parent_id: str | None,
        tool_call_id: str | None,
    ) -> None:
        self.agent_id = agent_id
        self.tool_name = tool_name
        self.span_id = span_id
        self.parent_id = parent_id
        self.tool_call_id = tool_call_id
        self._decisions: list[tuple[str, Any]] = []

    def record(self, decision: Any, phase: str = "call") -> None:
        """Record a verdict. ``phase`` is ``"call"`` or ``"result"``.

        Duck-typed: anything with ``action`` (``"allow"``/``"block"``/``"ask"``)
        and optionally ``threats``, ``report_only`` and ``tool_name`` works.
        """
        self._decisions.append((phase, decision))


class ChatSpan:
    """Handle yielded by :meth:`AgentObserver.chat_span`.

    Call :meth:`record` with the model's response once it has answered. The
    span closes with the model that answered, the tokens it used and why it
    stopped.
    """

    __slots__ = (
        "agent_id",
        "model",
        "provider",
        "operation",
        "purpose",
        "span_id",
        "parent_id",
        "response_model",
        "input_tokens",
        "output_tokens",
        "stop_reason",
    )

    def __init__(
        self,
        agent_id: str,
        model: str,
        provider: str | None,
        operation: str,
        purpose: str | None,
        span_id: str,
        parent_id: str | None,
    ) -> None:
        self.agent_id = agent_id
        self.model = model
        self.provider = provider
        self.operation = operation
        self.purpose = purpose
        self.span_id = span_id
        self.parent_id = parent_id
        self.response_model: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.stop_reason: str | None = None

    def record(self, response: Any) -> None:
        """Record what the model returned.

        Duck-typed: anything with ``model``, ``stop_reason`` and ``usage``
        (``input_tokens``, ``output_tokens``) works, such as a
        :class:`~adapt_agent.core.messages.ModelResponse`; missing fields are
        left out.
        """
        model = getattr(response, "model", None)
        self.response_model = model if isinstance(model, str) and model else None
        stop = getattr(response, "stop_reason", None)
        self.stop_reason = stop if isinstance(stop, str) and stop else None
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.input_tokens = count(getattr(usage, "input_tokens", None))
            self.output_tokens = count(getattr(usage, "output_tokens", None))


def count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def threats_of(error: BaseException) -> Sequence[str] | None:
    """The threat labels an exception carries (``SecurityBlockedError.threats``), if any."""
    found = getattr(error, "threats", None)
    return found if isinstance(found, (list, tuple)) else None


def reason_of(error: BaseException) -> str | None:
    """The ``reason`` string an exception carries, if any."""
    reason = getattr(error, "reason", None)
    return reason if isinstance(reason, str) else None


#: Severity order used to pick the verdict a tool span closes with.
_ACTION_RANK = {"allow": 0, "ask": 1, "block": 2}


def more_severe(action: str, than: str | None) -> bool:
    """Whether ``action`` outranks ``than``; an unknown action outranks every known one."""
    return than is None or _ACTION_RANK.get(action, 3) > _ACTION_RANK.get(than, 3)


def tool_status(
    action: str | None, report_only: bool, exc: BaseException | None
) -> tuple[str, str | None]:
    """A tool span's ``(status, error_type)``, from its verdict and whether its block raised."""
    if exc is not None:
        return "error", type(exc).__name__
    blocked = action is not None and action != "allow" and action != "ask"
    if blocked and not report_only:
        return "blocked", "blocked"
    if action == "ask":
        return "approval_required", None
    return "completed", None


def trace_decision(labels: list[str], blocked: bool) -> str | None:
    """A trace's decision: ``None`` without threat labels, else whether they blocked the run."""
    if not labels:
        return None
    return "block" if blocked else "allow"


def failure_type(error: BaseException | None, blocked: bool) -> str:
    """The ``error_type`` of a failed run: the exception's class, else ``blocked`` or ``_OTHER``."""
    if error is not None:
        return type(error).__name__
    return "blocked" if blocked else "_OTHER"


def has_fields(record: Mapping[str, Any], wanted: Mapping[str, str]) -> bool:
    return all(record.get(key) == value for key, value in wanted.items())


def matching(
    records: Reversible[dict[str, Any]], wanted: Mapping[str, str], limit: int | None
) -> list[dict[str, Any]]:
    """The records whose fields equal ``wanted``, oldest first.

    With a ``limit``, only the newest ``limit`` of them, found by walking back
    from the newest record so the cost is bounded by how far back they go. A
    ``limit`` below one still returns the newest match.
    """
    if limit is None:
        return [record for record in records if has_fields(record, wanted)]
    found = []
    for record in reversed(records):
        if has_fields(record, wanted):
            found.append(record)
            if len(found) >= limit:
                break
    found.reverse()
    return found


def last(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """The last ``limit`` records, or all of them without a limit."""
    if limit is None:
        return records
    return records[-limit:] if limit > 0 else []


class AgentObserver:
    """Provides observability and monitoring for LLM agents.

    Tracks agent execution, logs interactions, and provides debugging and
    monitoring capabilities. Every stored string is escaped (no control, line or
    paragraph separator, or bidi-override character survives), length-capped,
    and -- for free text -- passed through the optional ``redactor`` first.

    The observer is safe to share between threads: the governed adapters call
    it from worker threads (``asyncio.to_thread``) while monitoring code reads
    it. Readers get snapshots, never the live records.

    Args:
        max_logs: Maximum number of logs to store in memory.
        max_traces: Maximum number of traces to store in memory. Completed
            traces are evicted first; an active trace is evicted only when every
            stored trace is active, and that is counted in :meth:`get_stats`.
            Refusals, tool decisions and model calls each keep their own
            buffer of this size.
        max_metrics: Maximum number of values stored per metric name.
        max_events_per_trace: Maximum number of events to store per trace.
        max_metric_names: Maximum number of metric names to store in memory.
        max_text_length: Cap for a stored free-text string (log messages,
            event descriptions, metadata values, results).
        max_error_length: Cap for error text: the ``result`` of a trace that
            ended in an error status and an exception's message. Exception text
            routinely quotes the prompt, the model's output or a credential, so
            it is kept short by default.
        record_error_messages: What ``end_trace(error=exc)`` records as the
            result when none is given, and what a :meth:`chat_span` or
            :meth:`tool_span` whose block raised gives as its span status.
            ``False`` (the default) records :func:`describe_error`: the class
            name, plus the threat labels of a refusal or the message saying
            which package to install. ``True`` records the exception's message
            whatever raised it (redacted, escaped and capped at
            ``max_error_length``), as before 0.7.0; it is exported as the span
            status description when ``otel`` is on.
        redactor: Callable applied to every stored free-text string *before*
            escaping and truncation, e.g. :func:`redact_secrets`. A redactor
            that raises makes the text be stored as ``"[redaction failed]"``,
            never verbatim.
        otel: Mirror traces into OpenTelemetry spans. ``True`` uses the global
            tracer provider; an OpenTelemetry ``Tracer`` or an
            :class:`~adapt_agent.observability.otel.OTelBridge` is used as
            given. ``False`` (the default) never imports OpenTelemetry.
    """

    def __init__(
        self,
        max_logs: int = 1000,
        max_traces: int = 1000,
        max_metrics: int = 1000,
        max_events_per_trace: int = 1000,
        max_metric_names: int = 1000,
        *,
        max_text_length: int = 10000,
        max_error_length: int = 200,
        redactor: Callable[[str], str] | None = None,
        otel: Any = False,
        record_error_messages: bool = False,
    ):
        for name, value in (
            ("max_logs", max_logs),
            ("max_traces", max_traces),
            ("max_metrics", max_metrics),
            ("max_events_per_trace", max_events_per_trace),
            ("max_metric_names", max_metric_names),
            ("max_text_length", max_text_length),
            ("max_error_length", max_error_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if redactor is not None and not callable(redactor):
            raise TypeError("redactor must be a callable taking and returning a str")
        self.max_logs = max_logs
        self.max_traces = max_traces
        self.max_metrics = max_metrics
        self.max_events_per_trace = max_events_per_trace
        self.max_metric_names = max_metric_names
        self.max_text_length = max_text_length
        self.max_error_length = max_error_length
        self.redactor = redactor
        self.record_error_messages = bool(record_error_messages)
        self.otel = self._make_bridge(otel)
        # One lock for all state; text cleaning and OpenTelemetry calls (which may export) stay out.
        self._lock = threading.Lock()
        self._traces: dict[str, dict[str, Any]] = {}
        # Completed ids, oldest first, so eviction drops the oldest completed trace, not a live one.
        self._completed: dict[str, None] = {}
        self._clock: dict[str, int] = {}
        self._spans: dict[str, Any] = {}
        self._logs: deque[dict[str, Any]] = deque(maxlen=max_logs)
        self._metrics: dict[str, deque[float]] = {}
        self._refusals: deque[dict[str, Any]] = deque(maxlen=max_traces)
        self._tool_decisions: deque[dict[str, Any]] = deque(maxlen=max_traces)
        self._model_calls: deque[dict[str, Any]] = deque(maxlen=max_traces)
        self._stats: dict[str, int] = {
            "traces_evicted": 0,
            "active_traces_evicted": 0,
            "duplicate_trace_ids": 0,
            "end_trace_unknown": 0,
            "logs_evicted": 0,
            "refusals_recorded": 0,
            "tool_decisions_recorded": 0,
            "model_calls_recorded": 0,
            "otel_errors": 0,
        }

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _make_bridge(otel: Any) -> Any:
        if otel is False or otel is None:
            return None
        from adapt_agent.observability.otel import OTelBridge

        if otel is True:
            return OTelBridge()
        if isinstance(otel, OTelBridge):
            return otel
        if callable(getattr(otel, "start_span", None)):
            return OTelBridge(tracer=otel)
        raise TypeError(
            "otel must be True/False, an OpenTelemetry Tracer, or an OTelBridge; "
            f"got {type(otel).__name__}"
        )

    # --------------------------------------------------------------- cleaning

    def _clean(self, text: Any, limit: int) -> str:
        """Redact, escape and cap one free-text value.

        Truncating to ``limit`` first bounds the cost of the redactor and of
        escaping on a huge input; truncating again afterwards bounds what
        escaping (up to 6 characters per input character) or the redactor added.
        """
        if not isinstance(text, str):
            text = self._stringify(text)
        text = text[:limit]
        if self.redactor is not None:
            try:
                text = str(self.redactor(text))
            except Exception:  # noqa: BLE001 - fail closed on a broken hook
                logger.warning("AgentObserver redactor raised; text withheld", exc_info=True)
                return "[redaction failed]"
        return truncate(escape_text(text), limit)

    @staticmethod
    def _clean_id(value: Any) -> str:
        """Escape and cap an identifier.

        Identifiers are never passed to the redactor, which could otherwise
        rewrite them into something a filter no longer matches.
        """
        if not isinstance(value, str):
            value = AgentObserver._stringify(value)
        return truncate(escape_text(value[: _MAX_ID_LENGTH * 2]), _MAX_ID_LENGTH)

    @staticmethod
    def _stringify(value: Any) -> str:
        try:
            return str(value)
        except Exception:  # noqa: BLE001 - a hostile __str__ must not break logging
            return f"<unrepresentable {type(value).__name__}>"

    def _clean_value(self, value: Any, limit: int, depth: int = 0) -> Any:
        """Copy caller-supplied data with every string cleaned, to a bounded depth.

        Scalars that cannot carry text (``None``, ``bool``, ``int``, ``float``)
        are kept as they are; containers become plain ``dict``/``list`` copies
        of at most ``_MAX_ITEMS`` items; anything else is stored as its cleaned
        ``str()``, so the observer never retains a reference to caller objects.
        Without both bounds one deeply nested or huge value would be an
        unbounded copy.
        """
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return self._clean(value, limit)
        if depth >= _MAX_DEPTH:
            return "[truncated: nested too deep]"
        if isinstance(value, Mapping):
            return {
                self._clean_id(k): self._clean_value(v, limit, depth + 1)
                for k, v in list(value.items())[:_MAX_ITEMS]
            }
        if isinstance(value, (list, tuple, set, frozenset, deque)):
            return [self._clean_value(v, limit, depth + 1) for v in list(value)[:_MAX_ITEMS]]
        return self._clean(value, limit)

    def _clean_metadata(self, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        if not metadata:
            return {}
        return cast("dict[str, Any]", self._clean_value(dict(metadata), self.max_text_length))

    def _clean_threats(self, threats: Any) -> list[str]:
        if not threats:
            return []
        if isinstance(threats, str):
            threats = [threats]
        return [self._clean_id(t) for t in list(threats)[:_MAX_ITEMS]]

    # ------------------------------------------------------- otel plumbing

    def _otel_call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run one bridge call; a failure is counted and logged, never raised.

        The bridge is telemetry, not a control: an exporter or span processor
        that raises must not turn into a failed agent request.
        """
        try:
            return fn(*args, **kwargs)
        except Exception:  # noqa: BLE001
            with self._lock:
                self._stats["otel_errors"] += 1
            logger.warning("AgentObserver OpenTelemetry bridge call failed", exc_info=True)
            return None

    def _end_orphan_span(self, handle: Any, reason: str) -> None:
        """End the span of a trace that is leaving the store without end_trace.

        Called after the lock is released: it is not reentrant, and a logging
        handler that writes back into this observer (one forwarding library
        logs to ``observer.log``) would wait on it for ever.
        """
        if reason == "evicted":
            logger.warning(
                "AgentObserver evicted an active trace (all %d stored traces are "
                "active); its end_trace will be counted as unknown",
                self.max_traces,
            )
        if handle is not None and self.otel is not None:
            self._otel_call(
                self.otel.end,
                handle,
                {},
                error_type=reason,
                description=f"trace {reason} before end_trace",
            )

    def _start_span(
        self, name: str, attrs: dict[str, Any], parent_id: str | None, **options: Any
    ) -> tuple[Any, tuple[str, str] | None]:
        """Start a bridge span under the span of trace ``parent_id``, if it has one.

        Returns the span's handle and its ``(trace_id, span_id)``; either is
        ``None`` when the bridge call failed or the span is a no-op.
        """
        with self._lock:
            parent = self._spans.get(parent_id) if parent_id is not None else None
        handle = self._otel_call(self.otel.start, name, attrs, parent=parent, **options)
        ids = self._otel_call(self.otel.ids, handle) if handle is not None else None
        return handle, ids

    # ---------------------------------------------------------------- traces

    def start_trace(
        self,
        trace_id: str,
        agent_id: str,
        operation: str,
        metadata: dict[str, Any] | None = None,
        *,
        parent_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a new trace.

        Args:
            trace_id: Unique identifier for the trace
            agent_id: Agent identifier
            operation: Operation being traced
            metadata: Optional metadata
            parent_id: Optional id of the enclosing trace. With the OpenTelemetry
                bridge, a known parent's span becomes the parent span; otherwise
                the span is a child of the current context.

        Returns:
            A snapshot of the new trace record.
        """
        bridge = self.otel
        record: dict[str, Any] = {
            "trace_id": self._clean_id(trace_id),
            "span_id": new_span_id(),
            "parent_id": None if parent_id is None else self._clean_id(parent_id),
            "agent_id": self._clean_id(agent_id),
            "operation": self._clean_id(operation),
            "start_time": now(),
            "end_time": None,
            "duration_ms": None,
            "metadata": self._clean_metadata(metadata),
            "events": [],
            "status": "active",
            "result": None,
            "threats": [],
            "decision": None,
            "report_only": False,
            "error_type": None,
        }

        handle = None
        if bridge is not None:
            from adapt_agent.observability import otel as sc

            attrs = {
                sc.GEN_AI_OPERATION_NAME: bridge.agent_operation_name,
                sc.GEN_AI_AGENT_ID: record["agent_id"],
                sc.GEN_AI_AGENT_NAME: record["agent_id"],
                sc.ADAPT_TRACE_ID: record["trace_id"],
                sc.ADAPT_OPERATION: record["operation"],
            }
            name = f"{bridge.agent_operation_name} {record['agent_id']}"
            handle, ids = self._start_span(name, attrs, parent_id)
            if ids is not None:
                record["otel_trace_id"], record["span_id"] = ids

        with self._lock:
            orphans = self._store_trace(trace_id, record, handle)
            snapshot = self._snapshot(record)
        for orphan, reason in orphans:
            self._end_orphan_span(orphan, reason)
        return snapshot

    def _store_trace(
        self, trace_id: str, record: dict[str, Any], handle: Any
    ) -> list[tuple[Any, str]]:
        """Store a new trace (lock held) and return the spans of the traces it pushed out.

        A reused id replaces the old record, as it always has; the
        ``duplicate_trace_ids`` count makes the collision visible.
        """
        orphans: list[tuple[Any, str]] = []
        if self._traces.pop(trace_id, None) is not None:
            self._stats["duplicate_trace_ids"] += 1
            self._completed.pop(trace_id, None)
            orphans.append((self._spans.pop(trace_id, None), "replaced"))
        self._traces[trace_id] = record
        self._clock[trace_id] = time.perf_counter_ns()
        if handle is not None:
            self._spans[trace_id] = handle
        # SECURITY: Prevent unbounded memory growth
        if len(self._traces) > self.max_traces:
            orphans += self._evict_trace()
        return orphans

    def _evict_trace(self) -> list[tuple[Any, str]]:
        """Drop the oldest completed trace, or the oldest of all if none has completed.

        Called with the lock held. Returns the span of an evicted trace that was
        still running, for the caller to end once the lock is released.
        """
        orphans: list[tuple[Any, str]] = []
        if self._completed:
            victim = next(iter(self._completed))
            del self._completed[victim]
            self._stats["traces_evicted"] += 1
        else:
            victim = next(iter(self._traces))
            self._stats["active_traces_evicted"] += 1
            orphans.append((self._spans.pop(victim, None), "evicted"))
        del self._traces[victim]
        self._clock.pop(victim, None)
        return orphans

    def end_trace(
        self,
        trace_id: str,
        status: str = "completed",
        result: Any | None = None,
        *,
        threats: Sequence[str] | None = None,
        error: BaseException | None = None,
        report_only: bool = False,
    ) -> None:
        """End a trace.

        Args:
            trace_id: Trace identifier
            status: Final status. ``"error"``, ``"failed"`` and ``"blocked"``
                mark the span as an ERROR.
            result: Optional result data (cleaned; an error status caps a string
                result at ``max_error_length``).
            threats: Threat labels behind the outcome (e.g. the
                ``SecurityBlockedError.threats`` of an output block).
            error: The exception that ended the run. Its type is recorded as
                ``error_type``; its message, capped at ``max_error_length``,
                becomes the result if none is given; a ``threats`` attribute
                (``SecurityBlockedError``) supplies the threat labels.
            report_only: The threats were detected in report-only mode, so the
                run was not refused.
        """
        failed = status in ERROR_STATUSES
        if error is not None:
            threats = threats_of(error) if threats is None else threats
            if result is None:
                result = self._error_text(error)
        labels = self._clean_threats(threats)
        blocked = failed and bool(labels) and not report_only
        outcome: dict[str, Any] = {
            "status": self._clean_id(status),
            "result": self._clean_result(result, failed),
            "threats": labels,
            "decision": trace_decision(labels, blocked),
            "report_only": bool(report_only),
            "error_type": failure_type(error, blocked) if failed else None,
        }
        handle = self._close_trace(trace_id, outcome)
        if handle is not None and self.otel is not None:
            self._end_trace_span(handle, outcome, failed)

    def _clean_result(self, result: Any, failed: bool) -> Any:
        """Clean a trace's result; a failed run's text is error text, so it is capped shorter."""
        if failed and isinstance(result, str):
            return self._clean(result, self.max_error_length)
        return self._clean_value(result, self.max_text_length)

    def _close_trace(self, trace_id: str, outcome: dict[str, Any]) -> Any:
        """Write ``outcome`` into the stored trace, mark it completed and return its span."""
        end_ns = time.perf_counter_ns()
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                self._stats["end_trace_unknown"] += 1
                return self._spans.pop(trace_id, None)
            start_ns = self._clock.pop(trace_id, None)
            trace["end_time"] = now()
            if start_ns is not None:
                trace["duration_ms"] = round((end_ns - start_ns) / 1e6, 3)
            trace.update(outcome)
            self._completed.pop(trace_id, None)
            self._completed[trace_id] = None
            return self._spans.pop(trace_id, None)

    def _end_trace_span(self, handle: Any, outcome: dict[str, Any], failed: bool) -> None:
        from adapt_agent.observability import otel as sc

        labels = outcome["threats"]
        if labels:
            self._otel_call(
                self.otel.add_event,
                handle,
                sc.EVENT_THREAT_DETECTED,
                {sc.ADAPT_THREATS: labels, sc.ADAPT_REPORT_ONLY: outcome["report_only"]},
            )
        attrs: dict[str, Any] = {
            sc.ADAPT_STATUS: outcome["status"],
            sc.ADAPT_REPORT_ONLY: outcome["report_only"],
        }
        if labels:
            attrs[sc.ADAPT_THREATS] = labels
            attrs[sc.ADAPT_DECISION] = outcome["decision"]
            rules = sc.policy_rules(labels)
            if rules:
                attrs[sc.ADAPT_POLICY_RULES] = rules
        result = outcome["result"]
        self._otel_call(
            self.otel.end,
            handle,
            attrs,
            error_type=outcome["error_type"],
            description=result if failed and isinstance(result, str) else None,
        )

    # -------------------------------------------------------------- refusals

    def record_refusal(
        self,
        agent_id: str,
        operation: str,
        threats: Sequence[str] | None = None,
        *,
        stage: str = "input",
        reason: str | None = None,
        error: BaseException | None = None,
        report_only: bool = False,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a request refused before any trace was opened.

        An input block happens before the governed run starts, so it never had a
        trace to end -- and recorded nothing at all. This stores it in its own
        bounded buffer (:meth:`get_refusals`), so trace counts keep meaning "runs
        that started", and emits a zero-length ERROR span with the threat labels
        when the OpenTelemetry bridge is on.

        Args:
            agent_id: Agent identifier.
            operation: Operation label, as given to :meth:`start_trace`.
            threats: Threat labels behind the refusal (taken from
                ``error.threats`` when omitted).
            stage: Where the request was refused (``"input"``, ``"policy"``...).
            reason: Optional short, content-free reason.
            error: Optional exception; its type is recorded as ``error_type``.
            report_only: The controls only reported; nothing was refused.
            parent_id: Optional id of an enclosing trace.
            metadata: Optional metadata.

        Returns:
            A snapshot of the stored refusal record.
        """
        if error is not None:
            threats = threats_of(error) if threats is None else threats
            reason = reason_of(error) if reason is None else reason
        labels = self._clean_threats(threats)
        error_type = type(error).__name__ if error is not None else "blocked"
        record: dict[str, Any] = {
            "span_id": new_span_id(),
            "parent_id": None if parent_id is None else self._clean_id(parent_id),
            "agent_id": self._clean_id(agent_id),
            "operation": self._clean_id(operation),
            "stage": self._clean_id(stage),
            "time": now(),
            "threats": labels,
            "decision": "allow" if report_only else "block",
            "report_only": bool(report_only),
            "reason": None if reason is None else self._clean(reason, self.max_error_length),
            "error_type": None if report_only else error_type,
            "metadata": self._clean_metadata(metadata),
        }
        if self.otel is not None:
            self._export_refusal(record, parent_id)
        with self._lock:
            self._refusals.append(record)
            self._stats["refusals_recorded"] += 1
            return dict(record)

    def _export_refusal(self, record: dict[str, Any], parent_id: str | None) -> None:
        """Emit a refusal as a span that ends at once and is never made current."""
        from adapt_agent.observability import otel as sc

        bridge = self.otel
        labels = record["threats"]
        attrs = {
            sc.GEN_AI_OPERATION_NAME: bridge.agent_operation_name,
            sc.GEN_AI_AGENT_ID: record["agent_id"],
            sc.GEN_AI_AGENT_NAME: record["agent_id"],
            sc.ADAPT_OPERATION: record["operation"],
            sc.ADAPT_STAGE: record["stage"],
            sc.ADAPT_STATUS: "refused",
            sc.ADAPT_DECISION: record["decision"],
            sc.ADAPT_REPORT_ONLY: record["report_only"],
            sc.ADAPT_THREATS: labels,
            sc.ADAPT_POLICY_RULES: sc.policy_rules(labels) or None,
        }
        name = f"{bridge.agent_operation_name} {record['agent_id']}"
        handle, ids = self._start_span(name, attrs, parent_id, activate=False)
        if handle is None:
            return
        if ids is not None:
            record["otel_trace_id"], record["span_id"] = ids
        if labels:
            self._otel_call(
                bridge.add_event,
                handle,
                sc.EVENT_THREAT_DETECTED,
                {sc.ADAPT_THREATS: labels, sc.ADAPT_STAGE: record["stage"]},
            )
        self._otel_call(
            bridge.end, handle, {}, error_type=record["error_type"], description=record["reason"]
        )

    def get_refusals(
        self, agent_id: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Refusals recorded with :meth:`record_refusal`, oldest first."""
        return self._select(self._refusals, "agent_id", agent_id, limit)

    # ----------------------------------------------------------- tool spans

    @contextlib.contextmanager
    def tool_span(
        self,
        agent_id: str,
        tool_name: str,
        *,
        parent_id: str | None = None,
        tool_call_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ToolSpan]:
        """Time one tool call and record the gate's verdicts on it.

        Usage in a framework binding::

            with observer.tool_span(agent_id, name, parent_id=trace_id) as span:
                decision = gate.check_tool_call(name, args)
                span.record(decision, "call")
                if not decision.allowed:
                    return decision.reason
                result = run_tool(args)
                span.record(gate.check_tool_result(name, result), "result")

        With the OpenTelemetry bridge the span (``execute_tool <name>``) is
        current inside the block, so spans the tool opens nest under it. The
        span ends as an ERROR when a verdict blocked (outside report-only mode)
        or the block raised.
        """
        handle_span = ToolSpan(
            self._clean_id(agent_id),
            self._clean_id(tool_name),
            new_span_id(),
            None if parent_id is None else self._clean_id(parent_id),
            None if tool_call_id is None else self._clean_id(tool_call_id),
        )
        handle = None
        if self.otel is not None:
            from adapt_agent.observability import otel as sc

            attrs = {
                sc.GEN_AI_OPERATION_NAME: sc.OPERATION_EXECUTE_TOOL,
                sc.GEN_AI_TOOL_NAME: handle_span.tool_name,
                sc.GEN_AI_TOOL_CALL_ID: handle_span.tool_call_id,
                sc.GEN_AI_AGENT_ID: handle_span.agent_id,
                sc.GEN_AI_AGENT_NAME: handle_span.agent_id,
            }
            name = f"{sc.OPERATION_EXECUTE_TOOL} {handle_span.tool_name}"
            handle, ids = self._start_span(name, attrs, parent_id)
            if ids is not None:
                handle_span.span_id = ids[1]
        started_at = now()
        start_ns = time.perf_counter_ns()
        try:
            yield handle_span
        except BaseException as exc:  # CancelledError derives from BaseException
            self._finish_tool(handle_span, handle, started_at, start_ns, metadata, exc)
            raise
        self._finish_tool(handle_span, handle, started_at, start_ns, metadata, None)

    def record_tool_decision(
        self,
        agent_id: str | None,
        decision: Any,
        *,
        phase: str = "call",
        parent_id: str | None = None,
        tool_call_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one tool verdict as a zero-length tool span.

        The one-call form of :meth:`tool_span`, for a binding that only reports
        the verdict (for instance a block, where the tool never runs).

        Args:
            agent_id: Agent identifier; ``None`` uses ``decision.agent_id``.
            decision: A :class:`~adapt_agent.core.governance.ToolDecision`, or
                anything with ``action`` and ``tool_name`` (duck-typed).
            phase: ``"call"`` (``check_tool_call``) or ``"result"``
                (``check_tool_result``).
            parent_id: Optional id of the enclosing agent trace; the verdict is
                also logged as a ``tool_decision`` event on it.
            tool_call_id: The framework's tool-call id, if it has one.
            metadata: Optional metadata.

        Returns:
            A snapshot of the stored tool record.
        """
        if agent_id is None:
            agent_id = getattr(decision, "agent_id", None) or "unknown"
        tool_name = getattr(decision, "tool_name", None) or "unknown"
        with self.tool_span(
            agent_id, tool_name, parent_id=parent_id, tool_call_id=tool_call_id, metadata=metadata
        ) as span:
            span.record(decision, phase)
        with self._lock:
            for record in reversed(self._tool_decisions):
                if record["span_id"] == span.span_id:
                    return dict(record)
        return {}  # pragma: no cover - evicted between the two statements

    def _finish_tool(
        self,
        span: ToolSpan,
        handle: Any,
        started_at: str,
        start_ns: int,
        metadata: dict[str, Any] | None,
        exc: BaseException | None,
    ) -> None:
        action, threats, report_only, phases = self._tool_verdict(span)
        status, error_type = tool_status(action, report_only, exc)
        record: dict[str, Any] = {
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "agent_id": span.agent_id,
            "tool_name": span.tool_name,
            "tool_call_id": span.tool_call_id,
            "phases": phases,
            "decision": action,
            "threats": threats,
            "report_only": report_only,
            "status": status,
            "error_type": error_type,
            "start_time": started_at,
            "end_time": now(),
            "duration_ms": round((time.perf_counter_ns() - start_ns) / 1e6, 3),
            "metadata": self._clean_metadata(metadata),
        }
        with self._lock:
            self._tool_decisions.append(record)
            self._stats["tool_decisions_recorded"] += 1

        if span.parent_id is not None:
            self.log_event(
                span.parent_id,
                "tool_decision",
                f"{span.tool_name}: {action or 'unrecorded'}",
                metadata={"threats": threats, "status": status, "span_id": span.span_id},
            )

        if handle is not None and self.otel is not None:
            self._end_tool_span(handle, record, exc)

    def _tool_verdict(self, span: ToolSpan) -> tuple[str | None, list[str], bool, list[str]]:
        """The most severe action recorded on ``span``, its threats, report-only flag and phases."""
        action = None
        threats: list[str] = []
        report_only = False
        phases: list[str] = []
        for phase, decision in span._decisions:
            this = self._clean_id(getattr(decision, "action", "unknown"))
            phases.append(self._clean_id(phase))
            if more_severe(this, action):
                action = this
            for label in self._clean_threats(getattr(decision, "threats", None)):
                if label not in threats:
                    threats.append(label)
            report_only = report_only or bool(getattr(decision, "report_only", False))
        return action, threats, report_only, phases

    def _end_tool_span(
        self, handle: Any, record: dict[str, Any], exc: BaseException | None
    ) -> None:
        from adapt_agent.observability import otel as sc

        threats = record["threats"]
        if threats:
            self._otel_call(
                self.otel.add_event,
                handle,
                sc.EVENT_THREAT_DETECTED,
                {sc.ADAPT_THREATS: threats, sc.ADAPT_REPORT_ONLY: record["report_only"]},
            )
        attrs = {
            sc.ADAPT_STATUS: record["status"],
            sc.ADAPT_DECISION: record["decision"],
            sc.ADAPT_STAGE: ["tool_" + p for p in record["phases"]] or None,
            sc.ADAPT_THREATS: threats or None,
            sc.ADAPT_POLICY_RULES: sc.policy_rules(threats) or None,
            sc.ADAPT_REPORT_ONLY: record["report_only"],
        }
        error_type = record["error_type"]
        description = None
        if exc is not None:
            description = self._error_text(exc)
        elif error_type is not None:
            description = f"tool call blocked: {record['tool_name']}"
        self._otel_call(
            self.otel.end, handle, attrs, error_type=error_type, description=description
        )

    @contextlib.contextmanager
    def chat_span(
        self,
        agent_id: str,
        model: str,
        *,
        provider: str | None = None,
        operation: str = "chat",
        parent_id: str | None = None,
        purpose: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ChatSpan]:
        """Time one model call and record what it used.

        Usage in an agent loop::

            with observer.chat_span(agent_id, model, provider="anthropic",
                                    parent_id=trace_id) as span:
                response = provider.respond(messages, tools=specs)
                span.record(response)

        With the OpenTelemetry bridge this is a ``chat <model>`` span (or
        ``generate_content <model>`` with ``operation="generate_content"``)
        carrying the GenAI attributes for the requested and answering model,
        token usage and finish reason. Nothing from the conversation is put on
        it. The span ends as an ERROR when the block raised.

        Args:
            agent_id: The agent making the call.
            model: The model asked for.
            provider: ``gen_ai.provider.name``, in the conventions' terms
                (``"anthropic"``, ``"openai"``, ``"gcp.gemini"``, ...).
            operation: ``gen_ai.operation.name``.
            parent_id: The id of the enclosing agent trace, if any; the call
                is also logged as a ``model_call`` event on it.
            purpose: Why the call was made (the harness says ``"turn"``,
                ``"summary"``, or for a decision model what it was asked:
                ``"route"``, ``"effort"``, ``"draft"`` or ``"ask"``).
            metadata: Optional metadata for the in-memory record.
        """
        handle_span = ChatSpan(
            self._clean_id(agent_id),
            self._clean_id(model),
            None if provider is None else self._clean_id(provider),
            self._clean_id(operation),
            None if purpose is None else self._clean_id(purpose),
            new_span_id(),
            None if parent_id is None else self._clean_id(parent_id),
        )
        handle = None
        if self.otel is not None:
            from adapt_agent.observability import otel as sc

            attrs = {
                sc.GEN_AI_OPERATION_NAME: handle_span.operation,
                sc.GEN_AI_PROVIDER_NAME: handle_span.provider,
                sc.GEN_AI_REQUEST_MODEL: handle_span.model,
                sc.GEN_AI_AGENT_ID: handle_span.agent_id,
                sc.GEN_AI_AGENT_NAME: handle_span.agent_id,
                sc.ADAPT_PURPOSE: handle_span.purpose,
            }
            name = f"{handle_span.operation} {handle_span.model}"
            handle, ids = self._start_span(name, attrs, parent_id)
            if ids is not None:
                handle_span.span_id = ids[1]
        started_at = now()
        start_ns = time.perf_counter_ns()
        try:
            yield handle_span
        except BaseException as exc:  # CancelledError derives from BaseException
            self._finish_chat(handle_span, handle, started_at, start_ns, metadata, exc)
            raise
        self._finish_chat(handle_span, handle, started_at, start_ns, metadata, None)

    def _finish_chat(
        self,
        span: ChatSpan,
        handle: Any,
        started_at: str,
        start_ns: int,
        metadata: dict[str, Any] | None,
        exc: BaseException | None,
    ) -> None:
        response_model = (
            None if span.response_model is None else self._clean_id(span.response_model)
        )
        stop_reason = None if span.stop_reason is None else self._clean_id(span.stop_reason)
        status, error_type = (
            ("error", type(exc).__name__) if exc is not None else ("completed", None)
        )
        record: dict[str, Any] = {
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "agent_id": span.agent_id,
            "operation": span.operation,
            "provider": span.provider,
            "model": span.model,
            "response_model": response_model,
            "purpose": span.purpose,
            "input_tokens": span.input_tokens,
            "output_tokens": span.output_tokens,
            "stop_reason": stop_reason,
            "status": status,
            "error_type": error_type,
            "start_time": started_at,
            "end_time": now(),
            "duration_ms": round((time.perf_counter_ns() - start_ns) / 1e6, 3),
            "metadata": self._clean_metadata(metadata),
        }
        with self._lock:
            self._model_calls.append(record)
            self._stats["model_calls_recorded"] += 1

        if span.parent_id is not None:
            self.log_event(
                span.parent_id,
                "model_call",
                f"{response_model or span.model}: {stop_reason or status}",
                metadata={
                    "input_tokens": span.input_tokens,
                    "output_tokens": span.output_tokens,
                    "status": status,
                    "span_id": span.span_id,
                },
            )

        if handle is not None and self.otel is not None:
            from adapt_agent.observability import otel as sc

            attrs = {
                sc.GEN_AI_RESPONSE_MODEL: response_model,
                sc.GEN_AI_RESPONSE_FINISH_REASONS: [stop_reason] if stop_reason else None,
                sc.GEN_AI_USAGE_INPUT_TOKENS: span.input_tokens,
                sc.GEN_AI_USAGE_OUTPUT_TOKENS: span.output_tokens,
                sc.ADAPT_STATUS: status,
            }
            description = None if exc is None else self._error_text(exc)
            self._otel_call(
                self.otel.end, handle, attrs, error_type=error_type, description=description
            )

    def _error_text(self, exc: BaseException) -> str:
        """What ``exc`` is recorded as: :func:`describe_error`, or with
        ``record_error_messages`` its message; cleaned and capped either way."""
        described = (
            exc if self.record_error_messages else describe_error(exc, self.max_error_length)
        )
        return self._clean(described, self.max_error_length)

    def get_model_calls(
        self,
        agent_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Model call records from :meth:`chat_span`, oldest first."""
        return self._select(self._model_calls, "agent_id", agent_id, limit)

    def get_tool_decisions(
        self,
        agent_id: str | None = None,
        tool_name: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Tool records from :meth:`tool_span` / :meth:`record_tool_decision`."""
        records = self._select(self._tool_decisions, "agent_id", agent_id, None)
        if tool_name is not None:
            wanted = self._clean_id(tool_name)
            records = [r for r in records if r["tool_name"] == wanted]
        return last(records, limit)

    # ---------------------------------------------------------------- events

    def log_event(
        self,
        trace_id: str,
        event_type: str,
        description: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Log an event within a trace.

        Args:
            trace_id: Trace identifier
            event_type: Type of event
            description: Event description
            metadata: Optional metadata
        """
        event: dict[str, Any] = {
            "event_type": self._clean_id(event_type),
            "description": self._clean(description, self.max_text_length),
            "timestamp": now(),
            "metadata": self._clean_metadata(metadata),
        }

        with self._lock:
            if trace_id not in self._traces:
                return
            self._traces[trace_id]["events"].append(event)
            # SECURITY: Prevent unbounded memory growth
            if len(self._traces[trace_id]["events"]) > self.max_events_per_trace:
                self._traces[trace_id]["events"].pop(0)
            handle = self._spans.get(trace_id)

        if handle is not None and self.otel is not None:
            from adapt_agent.observability import otel as sc

            attrs: dict[str, Any] = {sc.ADAPT_DESCRIPTION: event["description"]}
            for key, value in event["metadata"].items():
                attrs[f"adapt_agent.event.{key}"] = value
            self._otel_call(self.otel.add_event, handle, event["event_type"], attrs)

    def log(
        self,
        level: str,
        message: str,
        agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Log a message.

        Args:
            level: Log level (debug, info, warning, error)
            message: Log message
            agent_id: Optional agent identifier
            metadata: Optional metadata
        """
        log_entry = {
            "level": self._clean_id(level),
            "message": self._clean(message, self.max_text_length),
            "agent_id": None if agent_id is None else self._clean_id(agent_id),
            "timestamp": now(),
            "metadata": self._clean_metadata(metadata),
        }
        with self._lock:
            if len(self._logs) == self.max_logs:
                self._stats["logs_evicted"] += 1
            self._logs.append(log_entry)

    # --------------------------------------------------------------- metrics

    def record_metric(
        self,
        metric_name: str,
        value: float,
    ) -> None:
        """Record a metric value.

        Args:
            metric_name: Name of the metric
            value: Metric value

        Raises:
            TypeError: If ``value`` is not an ``int``/``float`` (``bool`` included).
            ValueError: If ``value`` is NaN or infinite. One NaN would make every
                later ``min``/``max``/``avg`` of the series meaningless (``min``
                and ``max`` become order-dependent, the mean NaN), so it is
                refused at the door rather than stored.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"metric value must be a number, got {type(value).__name__}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"metric value must be finite, got {value!r}")
        with self._lock:
            if metric_name not in self._metrics:
                self._metrics[metric_name] = deque(maxlen=self.max_metrics)
                # SECURITY: Prevent memory exhaustion from unbounded dictionary
                if len(self._metrics) > self.max_metric_names:
                    oldest_metric = next(iter(self._metrics))
                    del self._metrics[oldest_metric]

            self._metrics[metric_name].append(value)

    def get_metric_stats(self, metric_name: str) -> dict[str, float]:
        """Get statistics for a metric.

        Args:
            metric_name: Name of the metric

        Returns:
            ``count``, ``min``, ``max`` and ``avg``; ``{}`` for an unknown or
            empty series.
        """
        with self._lock:
            series = self._metrics.get(metric_name)
            if not series:
                return {}
            values = list(series)
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            # fsum: the plain sum of many values of mixed magnitude drifts.
            "avg": math.fsum(values) / len(values),
        }

    # --------------------------------------------------------------- queries

    @staticmethod
    def _snapshot(trace: dict[str, Any]) -> dict[str, Any]:
        """A copy a reader can hold while writers keep updating the record.

        ``metadata`` and event dicts are created by the observer and never
        mutated afterwards, so sharing them is safe; the record itself and its
        ``events``/``threats`` lists are mutated, so they are copied.
        """
        snap = dict(trace)
        snap["events"] = list(trace["events"])
        snap["threats"] = list(trace["threats"])
        return snap

    def get_traces(
        self,
        agent_id: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get traces.

        Args:
            agent_id: Filter by agent ID
            status: Filter by status
            limit: Maximum number of traces to return

        Returns:
            Snapshots of the matching traces, oldest first.
        """
        wanted = self._id_filters(agent_id=agent_id, status=status)
        with self._lock:
            return [self._snapshot(t) for t in matching(self._traces.values(), wanted, limit)]

    def get_logs(
        self,
        level: str | None = None,
        agent_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get logs.

        Args:
            level: Filter by log level
            agent_id: Filter by agent ID
            limit: Maximum number of logs to return

        Returns:
            List of log entries
        """
        wanted = self._id_filters(level=level, agent_id=agent_id)
        with self._lock:
            return matching(self._logs, wanted, limit)

    def _id_filters(self, **filters: str | None) -> dict[str, str]:
        """The filters that were given, cleaned the way stored identifiers are."""
        return {key: self._clean_id(value) for key, value in filters.items() if value}

    def _select(
        self,
        buffer: deque[dict[str, Any]],
        key: str,
        wanted: str | None,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        if wanted is not None:
            wanted = self._clean_id(wanted)
        with self._lock:
            records = [dict(r) for r in buffer if wanted is None or r[key] == wanted]
        return last(records, limit)

    def get_stats(self) -> dict[str, int]:
        """Counters for everything the observer dropped, replaced or failed to export.

        ``active_traces_evicted`` and ``end_trace_unknown`` in particular should
        stay at zero; a non-zero value means ``max_traces`` is too small for the
        number of concurrently running traces (or a caller never ends its
        traces), and some runs were not recorded to completion.
        """
        with self._lock:
            stats = dict(self._stats)
            stats["traces_stored"] = len(self._traces)
            stats["traces_active"] = len(self._traces) - len(self._completed)
            stats["logs_stored"] = len(self._logs)
            stats["metric_names_stored"] = len(self._metrics)
        return stats


__all__ = [
    "AgentObserver",
    "ChatSpan",
    "ToolSpan",
    "describe_error",
    "escape_text",
    "redact_secrets",
]
