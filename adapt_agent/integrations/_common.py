"""Shared plumbing for the native-hook integrations."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

from adapt_agent.core.governance import (
    DEFAULT_MAX_SCAN_SECONDS,
    GovernanceGate,
    ToolPolicy,
    role_of,
    walk_texts,
)
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.observability import describe_error

if TYPE_CHECKING:  # pragma: no cover - typing only
    from adapt_agent.adversarial import AdversarialDefense
    from adapt_agent.core.policy import PolicyEnforcer
    from adapt_agent.security.firewall import Firewall


#: Default ``agent_id`` for a binding that does not name itself; see :func:`build_gate`.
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
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: Any = None,
) -> GovernanceGate:
    """Return the supplied gate, or build one from individual controls.

    Every integration factory accepts both forms: pass ``gate=`` to share one
    configured gate across several agents, or pass the controls directly for a
    one-off. Passing ``gate=`` together with a control is refused: the gate
    already carries its own, so the extra one could only be dropped, and a
    ``firewall=`` or ``tool_policy=`` that is accepted and then never consulted
    looks exactly like one that is working. The same holds for the gate's
    options, ``trusted_roles`` and ``max_scan_seconds``, and for
    ``block_on_violation=False`` with a gate that blocks.

    ``agent_id`` is the exception, because it identifies the *binding* rather
    than the controls. Sharing one gate across a graph is exactly the case where
    each agent needs its own label: returning the gate unchanged raised errors
    naming the shared gate while the hook traced the same invocation under the
    binding's id, so one violation was attributed two different ways. A
    relabelled gate is a *view* of the shared one (see :func:`gate_view`): every
    control and option is read from the shared gate each time, so a change made
    to it later reaches every binding.

    ``observer`` receives the detector's *advisories* -- findings below the
    defense's ``min_confidence``, which never block -- as ``"info"`` log
    entries. It does nothing without a defense, and never changes a verdict.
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
        if tuple(trusted_roles or ()):
            dropped.append("trusted_roles")
        if max_scan_seconds != DEFAULT_MAX_SCAN_SECONDS:
            dropped.append("max_scan_seconds")
        if not block_on_violation and gate.block_on_violation:
            dropped.append("block_on_violation")
        if dropped:
            raise ValueError(
                f"gate= was passed together with {', '.join(dropped)}, which would be "
                "ignored: a shared gate carries its own controls. Configure them on the "
                "GovernanceGate, or drop gate= and pass the controls directly."
            )
        relabel = agent_id not in (_DEFAULT_AGENT_ID, gate.agent_id)
        return gate_view(gate, agent_id=agent_id if relabel else None, observer=observer)
    built = GovernanceGate(
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles or (),
        max_scan_seconds=max_scan_seconds,
    )
    return gate_view(built, observer=observer)


# -- gate views: a per-binding label and advisory sink over a shared gate -------------


class _GateView(GovernanceGate):
    """A :class:`GovernanceGate` that *is* another gate, under its own label.

    It shares the other gate's attribute dictionary, so every control and
    option -- including ones a later release adds -- is the shared gate's, live.
    Only two things are the view's own, kept in slots so they never leak into
    the shared state: the ``agent_id`` it reports under, and the observer its
    detector's advisories go to.
    """

    __slots__ = ("_view_agent_id", "_view_observer", "_view_tap")

    _view_agent_id: str | None
    _view_observer: Any
    _view_tap: tuple[Any, Any] | None

    @classmethod
    def over(cls, gate: GovernanceGate, agent_id: str | None, observer: Any) -> _GateView:
        """A view sharing ``gate``'s attribute dictionary, with its own label and sink."""
        view = object.__new__(cls)
        view.__dict__ = gate.__dict__
        view._view_agent_id = agent_id
        view._view_observer = observer
        view._view_tap = None
        return view

    def _view_merged(self, agent_id: str | None, observer: Any) -> tuple[str | None, Any]:
        """The label and sink a view of this view gets: these, unless given new ones."""
        return (
            agent_id if agent_id is not None else self._view_agent_id,
            observer if observer is not None else self._view_observer,
        )

    @property
    def agent_id(self) -> str:
        own = self._view_agent_id
        return own if own is not None else cast(str, self.__dict__["agent_id"])

    @agent_id.setter
    def agent_id(self, value: str) -> None:
        if self._view_agent_id is not None:
            self._view_agent_id = value
        else:
            self.__dict__["agent_id"] = value

    @property
    def defense(self) -> Any:
        inner = self.__dict__.get("defense")
        observer = self._view_observer
        if inner is None or observer is None:
            return inner
        tap = self._view_tap
        if tap is None or tap[0] is not inner:
            tap = self._view_tap = (inner, tap_defense(inner, observer, self))
        return tap[1]

    @defense.setter
    def defense(self, value: Any) -> None:
        self.__dict__["defense"] = value


def gate_view(
    gate: GovernanceGate, *, agent_id: str | None = None, observer: Any = None
) -> GovernanceGate:
    """``gate`` itself, or a live view of it with its own label / advisory sink.

    Returns ``gate`` unchanged when neither is asked for (or when there is no
    defense for an observer to listen to). A view of a view keeps the label and
    the sink it already has unless given new ones.
    """
    if isinstance(gate, _GateView):
        agent_id, observer = gate._view_merged(agent_id, observer)
        if agent_id == gate._view_agent_id and observer is gate._view_observer:
            return gate
    wants_tap = (
        observer is not None
        and gate.defense is not None
        and callable(getattr(observer, "log", None))
    )
    if agent_id is None and not wants_tap:
        return gate
    try:
        return _GateView.over(gate, agent_id, observer if wants_tap else None)
    except (AttributeError, TypeError):  # pragma: no cover - a gate without a __dict__
        return gate if agent_id is None else relabelled_copy(gate, agent_id)


def relabelled_copy(gate: GovernanceGate, agent_id: str) -> GovernanceGate:
    """A new gate with ``gate``'s controls and options, reporting under ``agent_id``."""
    return GovernanceGate(
        firewall=gate.firewall,
        defense=gate.defense,
        policy_enforcer=gate.policy_enforcer,
        block_on_violation=gate.block_on_violation,
        agent_id=agent_id,
        tool_policy=gate.tool_policy,
        max_payload_chars=gate.max_payload_chars,
        max_scan_seconds=gate.max_scan_seconds,
        trusted_roles=gate.trusted_roles,
    )


_TAP_CLASSES: dict[type, type] = {}
_TAP_LOCK = threading.Lock()


def tap_class(base: type) -> type:
    with _TAP_LOCK:
        found = _TAP_CLASSES.get(base)
        if found is None:

            def analyze_input(self: Any, input_text: str) -> Any:
                result = cast(Any, base).analyze_input(self, input_text)
                report_advisories(self._tap_sink, result)
                return result

            found = type(
                f"Observed{base.__name__}",
                (base,),
                {
                    "__slots__": ("_tap_sink",),
                    "__module__": __name__,
                    "__adapt_tapped__": True,
                    "analyze_input": analyze_input,
                },
            )
            _TAP_CLASSES[base] = found
        return found


def tap_defense(defense: Any, observer: Any, gate: GovernanceGate) -> Any:
    """``defense``, reporting its advisories to ``observer`` as it analyses.

    The same object in every way that matters -- same class (a subclass of it),
    same state (it shares the instance dictionary, so the attack history, the
    custom patterns and any later change are common to both). Falls back to
    the untouched defense for one that cannot be viewed this way.
    """
    try:
        tapped: Any = object.__new__(tap_class(type(defense)))
        tapped.__dict__ = defense.__dict__
        tapped._tap_sink = (weakref.ref(gate), observer)
        return tapped
    except (AttributeError, TypeError):
        return defense


def report_advisories(sink: Any, result: Any) -> None:
    """Log a scan's advisories. Never raises and never alters the result."""
    try:
        advisories = list(result.get("advisories") or ())
        if not advisories:
            return
        gate_ref, observer = sink
        gate = gate_ref()
        agent_id = gate.agent_id if gate is not None else _DEFAULT_AGENT_ID
        observer.log(
            "info",
            f"Advisory findings (below the blocking threshold): {', '.join(advisories)}",
            agent_id,
            {"kind": "advisory", "advisories": advisories, "blocking": False},
        )
    except Exception:  # noqa: BLE001 - reporting must never affect a verdict
        return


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
    except BaseException as exc:  # a cancelled request must close its span too
        end_trace_error(observer, trace_id, exc)
        raise
    observer.end_trace(trace_id, status="completed")


def end_trace_error(observer: Any, trace_id: str, exc: BaseException) -> None:
    """Close a span as failed, handing the exception over when the observer takes it.

    :class:`~adapt_agent.observability.AgentObserver` reads the threat labels
    and the exception class from ``error=``, which is what makes a blocked run
    distinguishable from a crashed one in a trace. A third-party observer
    written against the original two-argument contract is still supported: it
    is called without the keyword rather than failing inside an ``except``.
    """
    summary = error_summary(exc)
    if accepts_keyword(observer.end_trace, "error"):
        observer.end_trace(trace_id, status="error", result=summary, error=exc)
    else:
        observer.end_trace(trace_id, status="error", result=summary)


#: Longest error summary handed to an observer.
_MAX_ERROR_SUMMARY = 200


def error_summary(exc: BaseException) -> str:
    """A description of ``exc`` that is safe to put in a span.

    :func:`adapt_agent.observability.describe_error`, capped for a span status:
    the library's own errors by their message, anything else by its class name
    (a framework's or provider's error text can quote the prompt).
    """
    return describe_error(exc, _MAX_ERROR_SUMMARY)


def accepts_keyword(func: Any, name: str) -> bool:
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
    item's verdict depends only on its text, its role (when the gate trusts
    some roles) and the controls, so an item that was clean when it entered the
    conversation need not be read again.

    Items are remembered by a digest of their text (``blake2b``, 128 bits),
    never by object identity: a framework is free to rebuild its message
    objects between calls. The memory is valid for one set of controls in one
    configuration -- see :func:`controls_fingerprint`. The controls are held
    here (so another object can never be mistaken for them), and a control
    replaced on the gate or changed in place -- a pattern added to a live
    firewall, a different ``min_confidence`` or ``trusted_roles`` -- empties
    the memory, so everything is judged again under the new configuration.
    Only *clean* items are remembered: a flagged one is judged again every
    time, so a block cannot be cached away, and an item the walker could not
    read in full is never remembered at all.

    Bounded (least-recently-seen entries are dropped) and thread-safe. One
    instance belongs to one run -- see :class:`RunScreens` -- so a verdict is
    never carried from one conversation into another.
    """

    def __init__(self, limit: int = 8192) -> None:
        self._limit = max(0, int(limit))
        self._clean: OrderedDict[bytes, None] = OrderedDict()
        self._lock = threading.Lock()
        self._controls: tuple[Any, ...] = ()
        self._config: Any = None

    def __len__(self) -> int:
        return len(self._clean)

    @staticmethod
    def _digest(item: Any, trusted_roles: frozenset[str]) -> bytes | None:
        walk = walk_texts(item)
        if walk.incomplete:
            return None
        digest = hashlib.blake2b(digest_size=16)
        # The detector skips a trusted role's text, so the role is part of the digest.
        digest.update(b"T" if trusted_roles and role_of(item) in trusted_roles else b"U")
        for text in walk.texts:
            raw = text.encode("utf-8", "surrogatepass")
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
        return digest.digest()

    def _same_controls(self, gate: GovernanceGate) -> None:
        """Empty the memory unless ``gate`` judges exactly as it did last time."""
        with self._lock:
            if not self._judges_as_before(gate):
                self._clean.clear()
                self._controls = control_identities(gate)
                self._config = controls_fingerprint(gate)

    def _judges_as_before(self, gate: GovernanceGate) -> bool:
        controls = control_identities(gate)
        return (
            len(controls) == len(self._controls)
            and all(a is b for a, b in zip(controls, self._controls, strict=True))
            and controls_fingerprint(gate) == self._config
        )

    def fresh(self, items: Iterable[Any], gate: GovernanceGate) -> tuple[list[Any], list[bytes]]:
        """The items not known to be clean, and the digests to mark if they pass."""
        pending: list[Any] = []
        digests: list[bytes] = []
        if not self._limit:
            return list(items), digests
        self._same_controls(gate)
        trusted = getattr(gate, "trusted_roles", None) or frozenset()
        for item in items:
            digest = self._digest(item, trusted)
            if digest is not None:
                with self._lock:
                    if digest in self._clean:
                        self._clean.move_to_end(digest)
                        continue
                digests.append(digest)
            pending.append(item)
        return pending, digests

    def mark_clean(self, digests: Iterable[bytes], gate: GovernanceGate | None = None) -> None:
        """Remember ``digests`` as clean -- unless the controls changed meanwhile.

        Pass the gate that judged them: a pattern added while the scan was
        running must not have its verdicts filed under the new configuration.
        """
        with self._lock:
            if gate is not None and not self._judges_as_before(gate):
                return
            for digest in digests:
                self._clean[digest] = None
                self._clean.move_to_end(digest)
            while len(self._clean) > self._limit:
                self._clean.popitem(last=False)


#: Settings a verdict depends on, backing up a control's ``revision``; see `control_fingerprint`.
_CONFIG_SCALARS = ("max_content_length", "whitelist_mode", "normalize", "min_confidence")
_CONFIG_SIZED = ("_blocked", "_allowed", "_custom_filters", "_attack_patterns_tuple")


def control_identity(control: Any) -> Any:
    """What identifies a control: its instance dictionary, which a tapped detector shares."""
    state = getattr(control, "__dict__", None)
    return state if state is not None else control


def control_identities(gate: GovernanceGate) -> tuple[Any, ...]:
    return (control_identity(gate.firewall), control_identity(gate.defense))


def control_fingerprint(control: Any) -> Any:
    """A control's ``revision`` counter, with its settings and pattern-list sizes as a backstop.

    Scalars are compared by value; collections by length, which is exact for the
    append-only pattern and filter lists.
    """
    if control is None:
        return None
    revision = getattr(control, "revision", 0)
    if callable(revision):
        revision = revision()
    scalars = tuple(repr(getattr(control, name, None)) for name in _CONFIG_SCALARS)
    sizes = []
    for name in _CONFIG_SIZED:
        value = getattr(control, name, None)
        try:
            sizes.append(len(value) if value is not None else None)
        except TypeError:
            sizes.append(id(value))
    return (revision, scalars, tuple(sizes))


def controls_fingerprint(gate: GovernanceGate) -> tuple[Any, ...]:
    """The configuration of ``gate`` that can change the verdict on a clean item.

    For the firewall and the detector: the ``revision`` counter each bumps on
    every change that alters a verdict, plus -- as a backstop for a control
    without one -- their documented settings and the sizes of their pattern
    lists. And the gate's ``trusted_roles``, which decides whether the detector
    reads a message at all. *Which* objects the controls are is tracked
    separately, by holding them (:class:`ScreenedItems`): an ``id()`` can be
    reused by a different object, a held reference cannot.
    """
    return (
        control_fingerprint(gate.firewall),
        control_fingerprint(gate.defense),
        tuple(sorted(getattr(gate, "trusted_roles", ()) or ())),
    )


_T = TypeVar("_T")


class RunScoped(Generic[_T]):
    """One ``factory()`` object per run, so no state is carried across runs.

    A binding object outlives the runs it governs; what it remembers about a
    run must not. Each run is identified by the handle its framework gives
    every hook of that run:

    * a plain id (an ADK ``invocation_id``, a run id string) -- kept until
      :meth:`end` or until ``max_runs`` newer runs have displaced it;
    * an object that can be weakly referenced (an OpenAI Agents
      ``RunContextWrapper``) -- kept exactly as long as the framework keeps the
      object;
    * any other object (a LangGraph ``Runtime``, which has ``__slots__``) --
      held, and so told apart by identity, until ``max_runs`` newer runs have
      displaced it;
    * ``None`` -- no run can be told from another, so nothing is remembered:
      every call gets a fresh ``throwaway()`` object.

    The lock is re-entrant, and has to be. The callback that forgets a collected
    run object runs on whichever thread happens to allocate at that moment,
    which can be this one, inside :meth:`for_run` with the lock already held
    (building the new run's state is an allocation). With a plain lock that
    thread would wait for itself for ever.
    """

    def __init__(
        self,
        factory: Callable[[], _T],
        throwaway: Callable[[], _T] | None = None,
        max_runs: int = 256,
    ) -> None:
        self._factory = factory
        self._throwaway = throwaway or factory
        self._max_runs = max(1, int(max_runs))
        self._by_key: OrderedDict[Any, _T] = OrderedDict()
        self._by_object: dict[int, tuple[Any, _T]] = {}
        self._held: OrderedDict[int, tuple[Any, _T]] = OrderedDict()
        self._lock = threading.RLock()  # re-entrant: see the class docstring

    def __len__(self) -> int:
        return len(self._by_key) + len(self._by_object) + len(self._held)

    def for_run(self, run: Any) -> _T:
        """The state of ``run``; a throwaway one when the run has no identity."""
        if run is None:
            return self._throwaway()
        if isinstance(run, (str, int, bytes)) or (
            isinstance(run, tuple) and isinstance(run, Hashable)
        ):
            return self._for_key(run)
        return self._for_object(run)

    def _for_key(self, run: Hashable) -> _T:
        """The state of a run identified by a plain id, newest runs kept."""
        with self._lock:
            if run in self._by_key:
                self._by_key.move_to_end(run)
                return self._by_key[run]
            found = self._by_key[run] = self._factory()
            while len(self._by_key) > self._max_runs:
                self._by_key.popitem(last=False)
            return found

    def _for_object(self, run: Any) -> _T:
        """The state of a run identified by an object: weakly referenced, or else held."""
        key = id(run)
        with self._lock:
            entry = self._by_object.get(key)
            if entry is not None and entry[0]() is run:
                return entry[1]
            held = self._held.get(key)
            if held is not None and held[0] is run:
                self._held.move_to_end(key)
                return held[1]
            state = self._factory()
            try:
                self._by_object[key] = (weakref.ref(run, self._forgetter(key)), state)
            except TypeError:
                self._held[key] = (run, state)
                while len(self._held) > self._max_runs:
                    self._held.popitem(last=False)
            return state

    def _forgetter(self, key: int) -> Any:
        def forget(ref: Any) -> None:
            # May run inside for_run; it removes only the entry of the reference that died.
            with self._lock:
                entry = self._by_object.get(key)
                if entry is not None and entry[0] is ref:
                    del self._by_object[key]

        return forget

    def end(self, run: Any) -> None:
        """Drop the state of a finished run. A no-op for an unknown one."""
        with self._lock:
            try:
                self._by_key.pop(run, None)
            except TypeError:
                pass
            entry = self._by_object.get(id(run))
            if entry is not None and entry[0]() is run:
                del self._by_object[id(run)]
            held = self._held.get(id(run))
            if held is not None and held[0] is run:
                del self._held[id(run)]


class RunScreens(RunScoped[ScreenedItems]):
    """One :class:`ScreenedItems` per run, so no verdict is remembered across runs.

    A run without an identity gets a memory that remembers nothing: every call
    screens everything (correct, merely slower).
    """

    def __init__(self, max_runs: int = 256, limit: int = 8192) -> None:
        super().__init__(
            lambda: ScreenedItems(limit), lambda: ScreenedItems(limit=0), max_runs=max_runs
        )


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
        seen.mark_clean(digests, gate)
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
            f"{needed_for} needs the {module!r} package: pip install 'adapt-agent[{extra}]'."
        ) from exc


def context_state(context: Any) -> dict[str, Any]:
    """Extract a framework callback context's own state mapping, if it has one.

    A policy rule typically gates on session data -- ``state['trust_score']`` --
    which lives on the framework's context, not in the model request. Without
    this the key is simply absent: a fail-closed enforcer (the default) then
    refuses every request, and a fail-open one reads it as "no violation" -- the
    rule never fires and nothing says so.

    On OpenAI Agents the state is ``RunContextWrapper.context``: whatever the
    caller passed to ``Runner.run(..., context=...)``, the conventional home for
    the authorisation data a policy rule gates on.
    """
    # ADK: `Context.state`; some versions expose it via the session instead.
    state = as_mapping(getattr(context, "state", None))
    if state is not None:
        return state
    session = getattr(context, "session", None)
    session_state = as_mapping(getattr(session, "state", None))
    if session_state is not None:
        return session_state
    runtime = getattr(context, "context", None)
    if isinstance(runtime, Mapping):
        return dict(runtime)
    return {}


def as_mapping(state: Any) -> dict[str, Any] | None:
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
    "controls_fingerprint",
    "gate_view",
    "review_history",
    "RunScoped",
    "RunScreens",
    "scan_history",
    "ScreenedItems",
    "traced",
    "with_rendering",
]
