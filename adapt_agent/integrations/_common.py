"""Shared plumbing for the native-hook integrations."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.core.governance import GovernanceGate, ToolPolicy, walk_texts
from adapt_agent.exceptions import AdaptError, SecurityBlockedError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from adapt_agent.adversarial import AdversarialDefense
    from adapt_agent.core.policy import PolicyEnforcer
    from adapt_agent.security.firewall import Firewall


#: Default ``agent_id`` for a binding that does not name itself. A gate passed
#: in keeps its own label unless the binding overrides it -- see `build_gate`.
_DEFAULT_AGENT_ID = "agent"


def build_gate(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = _DEFAULT_AGENT_ID,
    tool_policy: ToolPolicy | None = None,
) -> GovernanceGate:
    """Return the supplied gate, or build one from individual controls.

    Every integration factory accepts both forms: pass ``gate=`` to share one
    configured gate across several agents, or pass the controls directly for a
    one-off. Passing ``gate=`` together with a control is refused: the gate
    already carries its own, so the extra one could only be dropped, and a
    ``firewall=`` or ``tool_policy=`` that is accepted and then never consulted
    looks exactly like one that is working.

    ``agent_id`` is the exception, because it identifies the *binding* rather
    than the controls. Sharing one gate across a graph is exactly the case where
    each agent needs its own label: returning the gate unchanged raised errors
    naming the shared gate while the hook traced the same invocation under the
    binding's id, so one violation was attributed two different ways.
    """
    if gate is not None:
        dropped = [
            name
            for name, value in (
                ("firewall", firewall),
                ("defense", defense),
                ("policy_enforcer", policy_enforcer),
                ("tool_policy", tool_policy),
            )
            if value is not None
        ]
        if dropped:
            raise ValueError(
                f"gate= was passed together with {', '.join(dropped)}, which would be "
                "ignored: a shared gate carries its own controls. Configure them on the "
                "GovernanceGate, or drop gate= and pass the controls directly."
            )
        if agent_id == _DEFAULT_AGENT_ID or agent_id == gate.agent_id:
            return gate
        return GovernanceGate(
            firewall=gate.firewall,
            defense=gate.defense,
            policy_enforcer=gate.policy_enforcer,
            block_on_violation=gate.block_on_violation,
            agent_id=agent_id,
            tool_policy=gate.tool_policy,
            max_payload_chars=gate.max_payload_chars,
        )
    return GovernanceGate(
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
    )


@contextlib.contextmanager
def traced(observer: Any, agent_id: str, operation: str) -> Iterator[None]:
    """Open an :class:`~adapt_agent.observability.AgentObserver` span, if given.

    A native hook sits *inside* the framework's execution, so the framework owns
    running the agent -- but the observer stage of the governance pipeline still
    applies, and inside a multi-agent graph it is what attributes a span to the
    specific agent that produced it. ``observer=None`` makes this a no-op.
    """
    if observer is None:
        yield
        return
    trace_id = uuid.uuid4().hex
    observer.start_trace(trace_id, agent_id, operation)
    try:
        yield
    except BaseException as exc:
        # BaseException, not Exception: `asyncio.CancelledError` derives from it,
        # so a cancelled request would otherwise leave the span open forever.
        _end_trace_error(observer, trace_id, exc)
        raise
    observer.end_trace(trace_id, status="completed")


def _end_trace_error(observer: Any, trace_id: str, exc: BaseException) -> None:
    """Close a span as failed, handing the exception over when the observer takes it.

    :class:`~adapt_agent.observability.AgentObserver` reads the threat labels
    and the exception class from ``error=``, which is what makes a blocked run
    distinguishable from a crashed one in a trace. A third-party observer
    written against the original two-argument contract is still supported: it
    is called without the keyword rather than failing inside an ``except``.
    """
    summary = error_summary(exc)
    if _accepts_keyword(observer.end_trace, "error"):
        observer.end_trace(trace_id, status="error", result=summary, error=exc)
    else:
        observer.end_trace(trace_id, status="error", result=summary)


#: Longest error summary handed to an observer.
_MAX_ERROR_SUMMARY = 200


def error_summary(exc: BaseException) -> str:
    """A description of ``exc`` that is safe to put in a span.

    An exception raised by the framework, the model client or the caller's own
    tool routinely quotes what it was handling -- a provider's 400 echoes the
    prompt, a ``KeyError`` names the key, a validation error prints the value.
    A span status is exported to whichever tracing backend is configured, so
    that text would leave the process with it. Only the library's own errors
    (:class:`~adapt_agent.exceptions.AdaptError`), whose messages are written to
    be content-free, are recorded verbatim; anything else is reduced to its
    class name, which is what an operator needs to tell a timeout from a crash.
    """
    name = type(exc).__name__
    if isinstance(exc, AdaptError):
        text = str(exc)
        return text[:_MAX_ERROR_SUMMARY] if text else name
    return name


def _accepts_keyword(func: Any, name: str) -> bool:
    """Whether ``func`` can be called with keyword ``name``; ``False`` if unknowable."""
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        for p in parameters
    )


def record_tool_decision(observer: Any, agent_id: str, decision: Any, *, phase: str) -> None:
    """Report a tool-call verdict to the observer, if it can record one.

    ``phase`` is ``"call"`` (before the tool runs) or ``"result"`` (before its
    result returns to the model). A no-op for ``observer=None`` and for an
    observer without ``record_tool_decision``, so a binding can call this
    unconditionally.
    """
    record = getattr(observer, "record_tool_decision", None)
    if callable(record):
        record(agent_id, decision, phase=phase)


def record_refusal(
    observer: Any, agent_id: str, operation: str, threats: list[str], *, stage: str
) -> None:
    """Report a refusal that happened before any span was opened.

    Without this an input block leaves no trace at all in the observer: the
    request was refused before the run began, so there is no span to mark as
    failed. A no-op for ``observer=None`` and for an observer without
    ``record_refusal``.
    """
    record = getattr(observer, "record_refusal", None)
    if callable(record):
        record(agent_id, operation, list(threats), stage=stage)


class ScreenedItems:
    """Remembers which conversation items have already been screened clean.

    A model-call hook is handed the *whole* conversation on every call, and the
    conversation only grows: screening all of it each time makes a run's total
    scanning cost quadratic in its length, and it is paid on the event loop. An
    item's verdict depends only on its text and the controls, so an item that
    was clean when it entered the conversation need not be read again.

    Items are remembered by a digest of their text (``blake2b``, 128 bits,
    together with the identity of the firewall and detector that judged them),
    never by object identity -- a framework is free to rebuild its message
    objects between calls. Only *clean* items are remembered: a flagged one is
    judged again every time, so a block cannot be cached away, and an item the
    walker could not read in full is never remembered at all.

    Bounded (least-recently-seen entries are dropped) and thread-safe. A control
    changed in place afterwards -- a pattern added to a live firewall -- applies
    to everything not yet seen; build a new binding to re-judge old history.
    """

    def __init__(self, limit: int = 8192) -> None:
        self._limit = max(0, int(limit))
        self._clean: OrderedDict[bytes, None] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._clean)

    @staticmethod
    def _digest(item: Any, gate: GovernanceGate) -> bytes | None:
        walk = walk_texts(item)
        if walk.incomplete:
            return None
        digest = hashlib.blake2b(digest_size=16)
        digest.update(f"{id(gate.firewall)}:{id(gate.defense)}:".encode())
        for text in walk.texts:
            raw = text.encode("utf-8", "surrogatepass")
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
        return digest.digest()

    def fresh(self, items: Iterable[Any], gate: GovernanceGate) -> tuple[list[Any], list[bytes]]:
        """The items not known to be clean, and the digests to mark if they pass."""
        pending: list[Any] = []
        digests: list[bytes] = []
        for item in items:
            digest = self._digest(item, gate) if self._limit else None
            if digest is not None:
                with self._lock:
                    if digest in self._clean:
                        self._clean.move_to_end(digest)
                        continue
                digests.append(digest)
            pending.append(item)
        return pending, digests

    def mark_clean(self, digests: Iterable[bytes]) -> None:
        with self._lock:
            for digest in digests:
                self._clean[digest] = None
                self._clean.move_to_end(digest)
            while len(self._clean) > self._limit:
                self._clean.popitem(last=False)


def scan_history(
    gate: GovernanceGate, items: Sequence[Any], seen: ScreenedItems | None
) -> list[str]:
    """``gate.scan_input`` over the items of a conversation not yet screened clean.

    With ``seen=None`` this is exactly ``gate.scan_input(list(items))``. The
    gate's per-payload text budget then applies to the items being read on this
    call, which is the cost it exists to bound.
    """
    if seen is None or (gate.firewall is None and gate.defense is None):
        return gate.scan_input(list(items))
    pending, digests = seen.fresh(items, gate)
    if not pending:
        return []
    threats = gate.scan_input(pending)
    if not threats:
        seen.mark_clean(digests)
    return threats


def review_history(
    gate: GovernanceGate,
    items: Sequence[Any],
    seen: ScreenedItems | None,
    *,
    state: Mapping[str, Any] | None = None,
) -> list[str]:
    """:meth:`GovernanceGate.review_input` for a growing conversation.

    Identical in what it raises and returns; only the scan skips items already
    screened clean (see :class:`ScreenedItems`). Policy is evaluated against
    the full ``state`` every time -- a rule gates on state, which changes.
    """
    threats = scan_history(gate, items, seen)
    if threats and gate.block_on_violation:
        raise SecurityBlockedError(gate._reason("Input blocked by security controls"), threats)
    if state is not None:
        violations = [f"policy:{name}" for name in gate.policy_violations(state)]
        if violations:
            if gate.block_on_violation:
                raise SecurityBlockedError(gate._reason("Input blocked by policy"), violations)
            threats.extend(violations)
    return threats


_PLAIN_TYPES = (str, bytes, bytearray, int, float, bool, complex, Mapping, list, tuple, set)


def with_rendering(value: Any) -> Any:
    """``value``, plus the text a framework would show the model for it.

    A tool may return any object, and a framework that cannot serialise one
    falls back to ``str()``. Screening reads an object's fields; text that only
    its ``__str__`` produces is then read by the model and by nothing else. So
    for an object that is not plain data, the rendering is screened beside it.
    Plain data, and an object that renders to nothing, is returned unchanged.
    """
    if value is None or isinstance(value, _PLAIN_TYPES) or isinstance(value, frozenset):
        return value
    cls = type(value)
    if cls.__str__ is object.__str__ and cls.__repr__ is object.__repr__:
        return value  # the default "<Foo object at 0x...>": nothing a model could read
    try:
        rendered = str(value)
    except Exception:
        return value
    return [value, rendered] if rendered else value


def optional_import(module: str, extra: str, needed_for: str) -> Any:
    """Import a framework module, or raise a message that names the fix.

    Integrations are duck-typed and work without their SDK installed; this is
    only for the few places that genuinely need a framework *type* (constructing
    an ADK refusal response, wrapping an OpenAI guardrail object).
    """
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as exc:  # pragma: no cover - exercised without the SDK
        raise ImportError(
            f"{needed_for} needs the {module!r} package: " f"pip install 'adapt-agent[{extra}]'."
        ) from exc


def context_state(context: Any) -> dict[str, Any]:
    """Extract a framework callback context's own state mapping, if it has one.

    A policy rule typically gates on session data -- ``state['trust_score']`` --
    which lives on the framework's context, not in the model request. Without
    this the key is simply absent: a fail-closed enforcer (the default) then
    refuses every request, and a fail-open one reads it as "no violation" -- the
    rule never fires and nothing says so.
    """
    # ADK: `Context.state`; some versions expose it via the session instead.
    state = _as_mapping(getattr(context, "state", None))
    if state is not None:
        return state
    session = getattr(context, "session", None)
    session_state = _as_mapping(getattr(session, "state", None))
    if session_state is not None:
        return session_state
    # OpenAI Agents: `RunContextWrapper.context` is whatever the caller passed to
    # `Runner.run(..., context=...)` -- the conventional home for authorization
    # data a policy rule gates on.
    runtime = getattr(context, "context", None)
    if isinstance(runtime, Mapping):
        return dict(runtime)
    return {}


def _as_mapping(state: Any) -> dict[str, Any] | None:
    """A state object as a plain dict, or ``None`` if it is not one.

    ADK's ``State`` is not a :class:`~collections.abc.Mapping` -- it exposes
    ``to_dict()`` instead -- so an ``isinstance`` check alone reads it as "no
    state", and every policy rule that gates on session data then fails closed
    on every request.
    """
    if isinstance(state, Mapping):
        return dict(state)
    to_dict = getattr(state, "to_dict", None)
    if callable(to_dict):
        try:
            converted = to_dict()
        except Exception:
            return None
        if isinstance(converted, Mapping):
            return dict(converted)
    return None


def as_state(messages: Any, /, **extra: Any) -> dict[str, Any]:
    """Shape framework messages into the mapping a policy rule expects.

    :meth:`GovernanceGate.review_input <adapt_agent.core.governance.GovernanceGate.review_input>`
    only evaluates policy when it is given a ``state``. Every hook must pass one,
    or a configured ``policy_enforcer`` is silently inert -- accepted, documented
    and doing nothing, which is the worst possible failure mode for a security
    control.

    ``extra`` is the framework's own session or runtime state, splatted in by the
    hooks. Its keys are arbitrary -- an app is free to keep one called
    ``messages`` -- so the first parameter is **positional-only**: named
    ``messages`` it would collide, and every benign request through the ADK and
    OpenAI hooks would raise ``TypeError`` before governance ever ran. For the
    same reason the messages being *screened* win the merge: a session's own
    ``messages`` entry must not quietly replace the ones under inspection, or a
    message-based rule evaluates something other than the request in hand.
    """
    if isinstance(messages, dict):
        state = dict(messages)
        state.setdefault("messages", [])
        state.setdefault("context", {})
    elif isinstance(messages, (list, tuple)):
        state = {"messages": list(messages), "context": {}}
    elif messages is None:
        state = {"messages": [], "context": {}}
    else:
        state = {"messages": [messages], "context": {}}
    screened = state["messages"]
    state.update(extra)
    state["messages"] = screened
    return state


__all__ = [
    "as_state",
    "build_gate",
    "context_state",
    "error_summary",
    "optional_import",
    "record_refusal",
    "record_tool_decision",
    "review_history",
    "scan_history",
    "ScreenedItems",
    "traced",
    "with_rendering",
]
