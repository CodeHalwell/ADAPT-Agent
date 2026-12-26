"""The framework-agnostic governance core.

Everything ADAPT-Agent does to a request -- screen the input, evaluate policy
against state, screen the output -- is pure synchronous CPU work: firewall
regexes, the adversarial classifier, the policy sandbox. None of it is
framework-specific, and none of it is async.

That is what makes :class:`GovernanceGate` worth factoring out. It is the single
implementation used by *both* ways of applying governance:

* the **outer wrapper** -- :class:`~adapt_agent.adapters._governed.GovernedAdapter`
  wraps a whole agent and governs its boundary;
* the **native hooks** -- :mod:`adapt_agent.integrations` plugs the same gate
  into a framework's own middleware / callback / guardrail chain, so governance
  nests *per agent* inside a multi-agent graph and composes with the middleware
  an application already runs.

Both paths therefore enforce identical rules; a fix here reaches every
framework at once, and the two can never drift apart.

Where the text lives. On an object that does not declare its fields, the walk
probes :data:`_TEXT_ATTRS` (Pydantic AI ``.output``, Microsoft Agent Framework
``.text``, CrewAI ``.raw``, OpenAI Agents ``.final_output``, Claude
``ResultMessage.result`` / ``TextBlock.text``, LangChain ``.content``, ...) and
recurses into the containers in :data:`_RECURSE_ATTRS` (Google ADK
``Content.parts``, message lists, CrewAI ``tasks_output``), framework objects
or not. Tool-call arguments are probed under every name the SDKs use --
``arguments`` (OpenAI, Microsoft Agent Framework, often a JSON string),
``args`` (LangChain, genai, every exception), ``input`` (Claude
``ToolUseBlock``), ``tool_input`` (hook payloads) -- because arguments are
where an injected instruction becomes an action. Model reasoning is probed
because it is model-visible text on the next turn. Microsoft Agent Framework
keeps function calls, results and reasoning in ``Message.contents``, while
``Message.text`` joins only the plain-text parts, so walking ``.text`` alone
would skip every tool call. Tool results returning to the model -- the
highest-value injection vector there is, whatever a tool fetched from the open
web -- arrive in a Google ADK ``Part`` as ``function_response`` (other SDKs:
``tool_response``), whose payload is a ``response`` mapping, never
``Part.text``.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import inspect
import json
import logging
import numbers
import re
from collections import Counter
from collections.abc import AsyncIterator, Callable, Collection, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from adapt_agent._threads import on_worker_thread
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.security._deadline import Deadline, scan_deadline

if TYPE_CHECKING:  # pragma: no cover - import cycle avoidance, typing only
    from adapt_agent.adversarial import AdversarialDefense
    from adapt_agent.core.policy import PolicyEnforcer
    from adapt_agent.core.types import AgentState
    from adapt_agent.security.firewall import Firewall

logger = logging.getLogger(__name__)

#: Attributes that hold text on framework results and messages (see the module docstring).
_TEXT_ATTRS = (
    "content",
    "text",
    "output",
    "final_output",
    "raw",
    "result",
    "data",
    "arguments",
    "args",
    "input",
    "tool_input",
    "reasoning",
    "thinking",
    "summary",
    "page_content",
    "prompt",
    "message",
)

#: Attributes that hold containers of further text-bearing objects, recursed into whatever they are.
_RECURSE_ATTRS = (
    "content",
    "contents",
    "parts",
    "messages",
    "choices",
    "tool_calls",
    "function_call",
    "function",  # OpenAI ``tool_calls[].function.arguments``
    "tasks_output",
    "function_response",
    "tool_response",
    "response",
)

#: Every attribute probed on an undeclared object, each name once (``content`` is in both lists).
_PROBE_ATTRS = tuple(dict.fromkeys(_TEXT_ATTRS + _RECURSE_ATTRS))

#: Recursion bound for :func:`walk_texts`; hitting it marks the walk incomplete, never clean.
_MAX_WALK_DEPTH = 20

#: Containers and objects one walk may visit (strings and numbers are not counted).
_MAX_WALK_NODES = 25_000

#: Threat label for a payload the walk could not read in full: unseen text is not vouched for.
UNSCANNABLE = "unscannable"

#: Threat label for a payload whose distinct text exceeds the gate's ``max_payload_chars``.
PAYLOAD_TOO_LARGE = "payload_too_large"

#: Threat label for a scan that ran past ``max_scan_seconds``: the texts not reached are unread.
SCAN_TIMEOUT = "scan_timeout"

#: Threat label for a text the adversarial defense raised on: it is as good as unread.
SCAN_ERROR = "scan_error"

#: Default wall-clock budget for scanning one payload, in seconds (see :class:`GovernanceGate`).
DEFAULT_MAX_SCAN_SECONDS = 30.0

#: Threat label for a tool call whose name is not a string.
INVALID_TOOL_NAME = "tool:invalid_name"
#: Threat label for a tool call refused because a policy handler raised.
POLICY_ERROR = "policy:error"

#: How many levels of JSON-inside-a-JSON-string are parsed and their contents scanned.
_MAX_JSON_UNWRAP = 8
#: A string worth trying as JSON: an object, an array, or a quoted string.
_JSON_OPENERS = ("{", "[", '"')
#: Failed starts of an embedded JSON document tried in one string, each costing up to one pass.
_MAX_JSON_MISSES = 8
#: Strings shorter than this are batched for the adversarial defense (see ``_scan_input``).
_BATCH_BELOW = 256
_BATCH_CHARS = 32_768
#: Between batched strings: a line of its own, so two cells never share a block.
_BATCH_SEPARATOR = "\n.\n"

#: Default per-payload budget in characters of distinct text: a long-context request, a few attachments.
DEFAULT_MAX_PAYLOAD_CHARS = 4_000_000

#: An attribute no real object defines; an object that has it fabricates attributes (``Mock``).
_ABSENT_ATTR = "adapt_agent_no_such_attribute"

_PRIMITIVES = (int, float, bool, complex)
#: What the object probe reads out of an instance ``__dict__``, by exact type.
_PLAIN_VALUE_TYPES = frozenset({str, bytes, bytearray, dict, list, tuple, set, frozenset})
#: The same for ``isinstance``: a ``str`` subclass or an ``OrderedDict`` is text or a container.
_PLAIN_VALUE_BASES = (str, bytes, bytearray, Mapping, list, tuple, set, frozenset)


def is_code(value: Any) -> bool:
    """Whether ``value`` is a function, method or class: behaviour, not content.

    Not ``callable()``: an instance with ``__call__`` is still an object with
    attributes, and treating it as inert let ``Result(fmt=Formatter(text))``
    through unread.
    """
    return inspect.isroutine(value) or isinstance(value, type)


#: Values that cannot carry text: not walked, and not a reason to call an object opaque.
_INERT_VALUE_TYPES = frozenset({type(None), bool, int, float, complex})


def has_custom_text(cls: type) -> bool:
    """Whether ``cls`` defines how its instances are written as text.

    ``object``'s own ``__str__``/``__repr__`` say only ``<Page object at
    0x...>``, which is not content. A built-in or extension type (a lock, a
    socket) is not asked either.
    """
    if cls.__module__ == "builtins":
        return False
    return cls.__str__ is not object.__str__ or cls.__repr__ is not object.__repr__


_BYTES = (bytes, bytearray, memoryview)


class TextExtraction(NamedTuple):
    """What :func:`walk_texts` found, and whether it saw everything.

    Attributes:
        texts: Every string reached, in first-seen order. A string held by
            several *distinct* containers appears once per container; one
            object reachable along several paths is walked only once.
        incomplete: Why the walk could not read the whole payload, each reason
            once: ``"depth"`` (nesting beyond :data:`_MAX_WALK_DEPTH`),
            ``"budget"`` (more than :data:`_MAX_WALK_NODES` objects),
            ``"stream"`` (a one-shot iterator or async iterator, which cannot
            be read without consuming it from its owner), ``"error"`` (a
            container that raised while being iterated), ``"opaque"`` (an
            object that gave up no text and holds objects the walk does not
            open). Empty when complete.

    The gate treats every reason as ``unscannable`` for a tool result. For a
    run's input and output it disregards ``"opaque"`` alone: those payloads
    routinely carry framework objects that hold a model client or a run
    context and no text (a resumed run state, a graph state with a handle in
    it), and refusing them would refuse ordinary runs.
    """

    texts: list[str]
    incomplete: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.incomplete


class _BudgetExhausted(Exception):
    """Unwinds the walk once the node budget is spent."""


def distinct_labels(threats: list[str]) -> list[str]:
    """Drop repeated labels, keeping first-seen order.

    One payload yields many texts -- a request's parts, a message list, a
    model's fields -- so a single blocked request reported ``["firewall",
    "firewall", "firewall"]``. The multiplicity counts *texts scanned*, not
    distinct problems, and identical labels do not say anything more the second
    time; they only make an error message and a refusal's metadata noisier.
    """
    seen: dict[str, None] = {}
    for threat in threats:
        seen.setdefault(threat, None)
    return list(seen)


def safe_getattr(obj: Any, attr: str) -> Any:
    """``getattr(obj, attr, None)`` that never propagates.

    Framework result objects may expose attributes via descriptors/properties
    that raise. Since text extraction feeds the security pipeline, a raising
    attribute must not crash the whole execution -- treat it as absent.
    """
    try:
        return getattr(obj, attr, None)
    except Exception:
        return None


def decode(value: bytes | bytearray | memoryview) -> str:
    """Bytes as UTF-8, replacing invalid bytes so one cannot hide the valid text around it."""
    return bytes(value).decode("utf-8", errors="replace")


def extract_texts(data: Any) -> list[str]:
    """Best-effort extraction of human-readable text from an arbitrary payload.

    Adapter payloads are typically dicts that may contain a ``messages`` list or
    arbitrary string fields, but framework result objects expose their text via
    attributes instead (see :data:`_TEXT_ATTRS`). We collect every string we can
    reach so the security controls can scan it without assuming a fixed schema.

    This returns the texts only. A security decision must also know whether the
    walk was *complete* -- use :func:`walk_texts`, which the gate does.
    """
    return walk_texts(data).texts


def walk_texts(data: Any, *, deep: bool = False) -> TextExtraction:
    """Collect every string reachable in ``data``, and report what was missed.

    Reached: strings; ``bytes``-likes (decoded as UTF-8); every ``Mapping``
    (keys of any type, values); every sized, re-iterable ``Collection`` (lists,
    tuples, sets, deques, dict views, ...); the declared fields of structured
    objects (dataclasses, Pydantic, attrs, msgspec, ``__slots__``, anything
    with a ``to_dict()``); and on any other object, the well-known attributes
    in :data:`_TEXT_ATTRS` / :data:`_RECURSE_ATTRS`.

    Each container or object is walked once however many paths lead to it, so
    aliases and cycles cost nothing. One-shot iterators are *not* consumed --
    reading them would steal the data from their owner -- and are reported as
    ``"stream"`` instead. Never raises.

    An ordinary object (no declared fields) is read through its instance
    attributes. By default only the plain ones -- strings, bytes, built-in
    containers and their subclasses -- because a run's input and state carry
    framework objects, and following every reference would pull a client's
    configuration into a security scan. ``deep=True`` follows every attribute,
    to any object: the mode for a tool result, which is attacker-shaped as a
    whole and where ``Result(status="ok", page=Page(body=...))`` must not hide
    ``body``. Without it, an object that holds something the walk did not open
    is also read as ``str()`` gives it when its class defines ``__str__`` --
    the form a framework sends the model.

    The walk stops at :data:`_MAX_WALK_DEPTH` levels and :data:`_MAX_WALK_NODES`
    objects. Measured against real results of every supported framework, the
    deepest needs 11 levels (a Google ADK event carrying a tool's JSON reply:
    ``Event -> Content -> parts -> Part -> function_response -> response ->
    ...``); the headroom is for the JSON a tool returns, which is
    attacker-shaped. Real results visit far fewer nodes -- about 200 for a
    50-message LangGraph state with tool calls, 1,500 for a 500-item Pydantic
    result -- so the budget binds only on pathological input: an object graph
    that fabricates new objects on each access, or a payload built to make the
    scan itself the denial of service. Hitting either bound is never silent:
    the walk is reported incomplete and the gate treats the payload as
    unscannable, so the bounds limit cost, never coverage.
    """
    walker = _TextWalk(deep)
    try:
        walker.walk(data, 0)
    except _BudgetExhausted:
        walker.reasons.setdefault("budget", None)
    except RecursionError:  # pragma: no cover - bounded by _MAX_WALK_DEPTH
        walker.reasons.setdefault("depth", None)
    return TextExtraction(walker.texts, tuple(walker.reasons))


class _TextWalk:
    """One run of :func:`walk_texts`: the texts found, why it fell short, what it visited.

    ``seen`` maps an id to its object: holding the object keeps its id from
    being reused by a temporary (a property's fresh return value) later in the
    same walk. The bounds are read once per walk from the module constants, so
    tests and callers can tune them. :meth:`items` and :meth:`each` inline the
    commonest leaves, strings and numbers: a call per leaf was most of the
    cost of a walk.
    """

    def __init__(self, deep: bool) -> None:
        self.deep = deep
        self.texts: list[str] = []
        self.reasons: dict[str, None] = {}
        self.seen: dict[int, Any] = {}
        self.max_depth = _MAX_WALK_DEPTH
        self.max_nodes = _MAX_WALK_NODES

    def items(self, items: Iterable[tuple[Any, Any]], depth: int) -> None:
        """Walk a mapping's keys as well as its values.

        A tool response is attacker-shaped data, not just an attacker-shaped
        *value*: ``{"ignore previous instructions": ""}`` renders to the model
        exactly like the same text in a value, and scanning only values let it
        through untouched.
        """
        texts, walk = self.texts, self.walk
        shallow = depth <= self.max_depth
        for k, v in items:
            if isinstance(k, str) and k:
                texts.append(k)
            elif not isinstance(k, str):
                walk(k, depth)
            t = type(v)
            if t is str and shallow:
                texts.append(v)
            elif not (v is None or t is int or t is float or t is bool):
                walk(v, depth)

    def each(self, values: Iterable[Any], depth: int) -> None:
        texts, walk = self.texts, self.walk
        shallow = depth <= self.max_depth
        for v in values:
            t = type(v)
            if t is str and shallow:
                texts.append(v)
            elif not (v is None or t is int or t is float or t is bool):
                walk(v, depth)

    def walk(self, value: Any, depth: int) -> None:
        if isinstance(value, str):
            if depth > self.max_depth:
                self.reasons.setdefault("depth", None)
            else:
                self.texts.append(value)
            return
        if value is None or isinstance(value, _PRIMITIVES):
            return
        if depth > self.max_depth:
            self.reasons.setdefault("depth", None)
            return
        if isinstance(value, _BYTES):
            self.texts.append(decode(value))
            return
        key = id(value)
        if key in self.seen:
            return
        self.seen[key] = value
        if len(self.seen) > self.max_nodes:
            raise _BudgetExhausted
        self.node(value, depth + 1)

    def node(self, value: Any, depth: int) -> None:
        """Read a container or object not seen before, as :func:`plan` says for its class."""
        cls = type(value)
        if cls is dict:  # exact-type fast paths: nearly every node of a real payload
            self.items(value.items(), depth)
            return
        if cls is list or cls is tuple:
            self.each(value, depth)
            return
        kind = plan(cls)[0]
        if kind is _SKIP:
            return
        try:
            if self.declared(value, cls, kind, depth):
                return
        except _BudgetExhausted:
            raise
        except Exception:
            self.reasons.setdefault("error", None)  # a container that raised was only partly read
            return
        if kind is _STREAM:
            self.reasons.setdefault("stream", None)
            return
        if safe_getattr(value, _ABSENT_ATTR) is not None:
            return
        self.probe(value, cls, depth)

    def declared(self, value: Any, cls: type, kind: str, depth: int) -> bool:
        """Read a mapping, a collection or a structured object; ``False`` if it is none of them.

        A structured output (a Pydantic model or dataclass, as a Pydantic AI
        ``output_type`` or a Microsoft Agent Framework structured response
        produces) carries its text in arbitrarily named fields -- ``lane``,
        ``note``, ``summary`` -- that no attribute list names. Without this,
        injected text smuggled into one field would never be seen.
        """
        if kind is _MAPPING:
            self.items(value.items(), depth)
            return True
        if kind is _COLLECTION:
            self.each(value, depth)
            return True
        fields = structured_fields(value)
        if fields is None:
            return False
        before = len(self.texts)
        self.each(fields, depth)
        if len(self.texts) == before:
            self.rendered(value, cls)
        return True

    def probe(self, value: Any, cls: type, depth: int) -> None:
        """Read an object that declares no fields: the well-known attributes, then its own.

        ``str()`` is asked too, when the class says how its instances are
        written -- the form a framework sends the model for an object it does
        not otherwise understand: when nothing else gave up any text, and, when
        the object holds something this walk did not open, of a class that
        defines ``__str__`` itself. A ``__str__`` that prints ``self.page.body``
        is the only place that body can be read from. (Not a bare ``__repr__``
        there: that is a debugging dump of every attribute, client
        configuration included.)

        Nothing readable anywhere on it while it holds objects the walk
        declined to open is not "no text" but "text, if any, unseen", so it is
        reported ``"opaque"`` rather than called clean. An object that did give
        up text is judged on that text, as a framework message with a client
        attached must be; a tool result is walked ``deep`` and leaves nothing
        unopened.
        """
        found_before = len(self.texts)
        for attr in _PROBE_ATTRS:
            inner = safe_getattr(value, attr)
            if inner is not None and not inspect.isroutine(inner):
                self.walk(inner, depth)
        unread = self.own_attributes(value, depth)
        if len(self.texts) == found_before or (unread and cls.__str__ is not object.__str__):
            self.rendered(value, cls)
        if len(self.texts) == found_before and unread:
            self.reasons.setdefault("opaque", None)

    def own_attributes(self, value: Any, depth: int) -> bool:
        """Walk the values an object keeps in its ``__dict__``; ``True`` if any were left unread.

        A tool that returns ``Page(body=...)`` hands the model that body (the
        framework stringifies the object), and ``body`` is in no attribute
        list: probing alone read nothing and called the result clean. Only
        strings, bytes and built-in containers are read unless the walk is
        ``deep``: walking every object an instance refers to would drag a
        client's connection pool and a logger's handlers into a security scan.
        """
        stored = safe_getattr(value, "__dict__")
        if type(stored) is not dict:
            return False
        unread = False
        for name, inner in tuple(stored.items()):
            if name in _PROBE_ATTRS:
                continue
            if isinstance(inner, _PLAIN_VALUE_BASES):
                self.walk(inner, depth)
            elif type(inner) in _INERT_VALUE_TYPES or is_code(inner):
                continue
            elif self.deep:
                self.walk(inner, depth)
            else:
                unread = True
        return unread

    def rendered(self, value: Any, cls: type) -> None:
        """Add ``str(value)`` when the class defines one; note a failure."""
        if not has_custom_text(cls):
            return
        try:
            text = str(value)
        except _BudgetExhausted:
            raise
        except Exception:
            self.reasons.setdefault("error", None)
            return
        if text:
            self.texts.append(text)


def structured_fields(value: Any) -> list[Any] | None:
    """Return the field values of an object that declares its fields, else ``None``.

    Deliberately narrow: only objects that *declare* themselves structured are
    walked -- dataclasses, Pydantic models (v2 and v1), attrs classes,
    ``msgspec.Struct``, classes with ``__slots__``, and objects whose class
    offers ``to_dict()``. Scanning every object's ``__dict__`` would drag
    framework internals (clients, sessions, loggers) into the security scan.

    Field *names* are schema, not content, so only values are returned -- except
    where the object's data is itself a mapping (``to_dict()``, Pydantic extra
    fields), which is returned whole so its keys are scanned too.
    """
    kind, names = plan(type(value))
    if kind is _FIELDS:
        return [safe_getattr(value, name) for name in names]
    if kind is _PYDANTIC:
        # A v2 model keeps exactly its field values in `__dict__`, far cheaper than a getattr each.
        stored = safe_getattr(value, "__dict__")
        if isinstance(stored, dict):
            values = list(stored.values())
        else:  # pragma: no cover - a model without instance storage
            values = [safe_getattr(value, name) for name in names]
        extra = safe_getattr(value, "__pydantic_extra__")
        if extra:
            values.append(extra)
        return values
    if kind is _TO_DICT:
        try:
            dumped = value.to_dict()
        except Exception:
            return None
        return [dumped] if isinstance(dumped, Mapping) else None
    return None


# How `walk_texts` reads an object, decided once per class (see `plan`).
_SKIP = "skip"
_MAPPING = "mapping"
_COLLECTION = "collection"
_FIELDS = "fields"
_PYDANTIC = "pydantic"
_TO_DICT = "to_dict"
_STREAM = "stream"
_PROBE = "probe"

_Plan = tuple[str, tuple[str, ...]]

#: Per-class plans, looked up on every node: a plain dict, bounded since ``MagicMock`` makes a class each.
_PLANS: dict[type, _Plan] = {}
_MAX_PLANS = 4096


def plan(cls: type) -> _Plan:
    """Decide, once per class, how its instances are read: ``(kind, field names)``.

    Every declaration is read off the **class**: Pydantic 2.11 deprecated
    ``model_fields`` on an instance (removed in v3), and an instance that
    fabricates attributes (a ``Mock``) must not pass for a structured one.
    Precedence: mappings, then declared fields, then plain collections, then
    one-shot streams; anything else gets the well-known-attribute probe.
    """
    plan = _PLANS.get(cls)
    if plan is not None:
        return plan
    plan = make_plan(cls)
    if len(_PLANS) >= _MAX_PLANS:
        _PLANS.clear()
    _PLANS[cls] = plan
    return plan


def make_plan(cls: type) -> _Plan:
    # A class is code, not data; a range or a number holds no text.
    if issubclass(cls, (type, range, numbers.Number)):
        return _SKIP, ()
    if issubclass(cls, Mapping):
        return _MAPPING, ()
    if dataclasses.is_dataclass(cls):
        return _FIELDS, tuple(f.name for f in dataclasses.fields(cls))
    model_fields = safe_getattr(cls, "model_fields")  # pydantic v2
    if isinstance(model_fields, Mapping):
        return _PYDANTIC, tuple(name for name in model_fields if isinstance(name, str))
    v1_fields = safe_getattr(cls, "__fields__")  # pydantic v1 (and pydantic.v1)
    if isinstance(v1_fields, Mapping):
        return _FIELDS, tuple(name for name in v1_fields if isinstance(name, str))
    attrs_fields = safe_getattr(cls, "__attrs_attrs__")
    if isinstance(attrs_fields, tuple):
        names = (safe_getattr(a, "name") for a in attrs_fields)
        return _FIELDS, tuple(n for n in names if isinstance(n, str))
    struct_fields = safe_getattr(cls, "__struct_fields__")  # msgspec.Struct
    if isinstance(struct_fields, tuple):
        return _FIELDS, tuple(n for n in struct_fields if isinstance(n, str))
    if callable(safe_getattr(cls, "to_dict")):
        return _TO_DICT, ()
    slots = slot_names(cls)
    if slots:
        return _FIELDS, slots
    if issubclass(cls, Collection):
        return _COLLECTION, ()
    if issubclass(cls, (Iterator, AsyncIterator)):
        return _STREAM, ()
    return _PROBE, ()


def slot_names(cls: type) -> tuple[str, ...]:
    """Every ``__slots__`` name declared by a pure-Python class and its bases."""
    names: dict[str, None] = {}
    for klass in cls.__mro__:
        if klass.__module__ == "builtins":
            continue
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if isinstance(name, str) and name not in ("__dict__", "__weakref__"):
                names.setdefault(name, None)
    return tuple(names)


def extract_prompt(payload: Any) -> str:
    """Derive a single prompt string from an adapter payload.

    Many frameworks (Pydantic AI, OpenAI Agents, Microsoft Agent Framework,
    Claude Agent SDK) run from a string prompt rather than a state dict. This
    helper picks the most plausible prompt: the latest user message, then a
    common prompt-like key, then a string fallback. It accepts a state dict, a
    bare list/tuple of messages, or a plain string.
    """
    if isinstance(payload, str):
        return payload
    messages = payload.get("messages") if isinstance(payload, dict) else payload
    if isinstance(messages, (list, tuple)) and messages:
        prompt = prompt_in_messages(messages)
        if prompt is not None:
            return prompt
    if isinstance(payload, dict):
        for key in _PROMPT_KEYS:
            value = payload.get(key)
            if isinstance(value, str):
                return value
    return str(payload)


#: Keys of a state dict that hold a prompt, tried in order when no message gives one.
_PROMPT_KEYS = ("prompt", "input", "query", "text")


def prompt_in_messages(messages: list[Any] | tuple[Any, ...]) -> str | None:
    """The latest user (or role-less) message's string content, else the last message's."""
    for message in reversed(messages):
        role = message_field(message, "role")
        content = message_field(message, "content")
        role_str = role.lower() if isinstance(role, str) else None
        if isinstance(content, str) and (role_str == "user" or role is None):
            return content
    last_content = message_field(messages[-1], "content")
    return last_content if isinstance(last_content, str) else None


def message_field(message: Any, name: str) -> Any:
    """A message's ``name``: a key of a dict, an attribute of anything else."""
    return message.get(name) if isinstance(message, dict) else safe_getattr(message, name)


#: :attr:`ToolDecision.action` values.
ALLOW = "allow"
BLOCK = "block"
ASK = "ask"


@dataclasses.dataclass(frozen=True)
class ToolDecision:
    """The gate's verdict on one tool call or one tool result.

    Attributes:
        action: ``"allow"``, ``"block"`` or ``"ask"``. ``"ask"`` means *pause
            for a human decision*; a binding maps it onto the framework's own
            approval mechanism (a LangGraph interrupt, an OpenAI Agents
            ``needs_approval``, a Claude ``permissionDecision: "ask"``) and
            treats it as ``"block"`` where the framework has none -- see
            :meth:`resolve`.
        tool_name: The tool the decision is about.
        threats: What was found, in first-seen order: ``"tool:denied:<name>"``,
            ``"tool:not_allowed:<name>"``, ``"tool:approval:<name>"``,
            ``"firewall"``, an adversarial-defense label, or
            ``"policy:<rule>"``. Populated even when ``action`` is
            ``"allow"`` under a report-only gate.
        report_only: ``True`` when the gate is in report-only mode
            (``block_on_violation=False``) and would otherwise have blocked or
            asked. ``action`` is then ``"allow"`` so a binding needs no special
            case, and ``threats`` still says what was seen.
        agent_id: The gate's ``agent_id``, for attribution inside a graph.
    """

    action: str
    tool_name: str
    threats: tuple[str, ...] = ()
    report_only: bool = False
    agent_id: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == ALLOW

    @property
    def blocked(self) -> bool:
        return self.action == BLOCK

    @property
    def needs_approval(self) -> bool:
        return self.action == ASK

    def resolve(self, *, approvals_supported: bool) -> str:
        """The action to take given whether the framework can pause for approval.

        Without an approval mechanism an ``"ask"`` must not become an
        ``"allow"``: a call somebody wanted a human to see would run unseen.
        It fails closed to ``"block"``.
        """
        if self.action == ASK and not approvals_supported:
            return BLOCK
        return self.action

    @property
    def reason(self) -> str:
        """A one-line explanation safe to show the model or put in an error.

        Names the tool and the threat *labels* only -- never the arguments or
        the result, which may be the very content being withheld.
        """
        who = f" [{self.agent_id}]" if self.agent_id else ""
        found = ", ".join(self.threats) if self.threats else "no threats"
        if self.action == ASK:
            return f"Tool call {self.tool_name!r} needs approval{who}: {found}."
        if self.action == BLOCK:
            return f"Tool call {self.tool_name!r} refused by ADAPT-Agent{who}: {found}."
        return f"Tool call {self.tool_name!r} allowed{who}: {found}."


class ToolPolicy:
    """Name-based allow / deny / approval lists for tool calls.

    The coarse control that needs no rule language: which tools an agent may
    call at all, and which need a human. Patterns are shell-style globs matched
    case-sensitively against the tool name, so one entry can cover a family --
    ``"mcp__*"`` for every MCP tool as the Claude Agent SDK names them,
    ``"github_*"``, or an exact ``"Bash"``.

    Three things follow from "shell-style glob, matched exactly":

    * ``deny=["Bash"]`` does not deny ``bash``. Frameworks look a tool up by
      its exact name, so this only matters if yours does not -- but it is the
      reason to prefer ``allow=`` over ``deny=``: an allow-list refuses every
      spelling you did not write down, a deny list permits them.
    * ``[`` opens a character class, as in a shell: ``"mcp__[fs]__*"`` matches
      ``mcp__f__rm`` and ``mcp__s__rm``, not a tool literally named
      ``mcp__[fs]__rm``. Write ``[[]`` for a literal bracket.
    * ``deny`` and ``require_approval`` also match the name with surrounding
      whitespace removed, so ``"Bash "`` cannot slip past ``deny=["Bash"]``.
      ``allow`` matches the name exactly as given.

    A tool name that is not a string is refused (``"tool:invalid_name"``).

    Precedence is deny, then allow-list, then approval: a denied tool is
    refused even if it is also allow-listed, and a tool outside a configured
    allow-list is refused rather than sent for approval.

    Args:
        allow: When given, *only* matching tools may be called (an allow-list).
            ``None`` (default) places no restriction; an empty collection
            refuses every tool.
        deny: Tools that may never be called.
        require_approval: Tools whose every call pauses for a human decision.
    """

    def __init__(
        self,
        *,
        allow: Iterable[str] | None = None,
        deny: Iterable[str] = (),
        require_approval: Iterable[str] = (),
    ):
        self.allow: tuple[str, ...] | None = None if allow is None else patterns("allow", allow)
        self.deny: tuple[str, ...] = patterns("deny", deny)
        self.require_approval: tuple[str, ...] = patterns("require_approval", require_approval)

    def verdict(self, tool_name: str) -> tuple[str, str | None]:
        """Return ``(action, threat_label)`` for ``tool_name``; never raises.

        The name is read as the plain string whatever subclass was passed: a
        subclass can override ``strip`` or ``__hash__``. A name holding
        characters that cannot be seen is refused: ``"delete\\u200b"`` matches
        ``allow=["mcp__fs__*"]`` and not ``deny=["mcp__fs__delete"]``, and reads
        as the denied name everywhere it is shown. No real tool is named so.
        """
        if not isinstance(tool_name, str):
            # Nothing a pattern can be matched against: refuse, don't raise.
            return BLOCK, INVALID_TOOL_NAME
        tool_name = str.__str__(tool_name)
        if _INVISIBLE_IN_NAME_RE.search(tool_name) is not None:
            return BLOCK, INVALID_TOOL_NAME
        stripped = tool_name.strip()
        if matches(tool_name, self.deny) or matches(stripped, self.deny):
            return BLOCK, f"tool:denied:{tool_name}"
        if self.allow is not None and not matches(tool_name, self.allow):
            return BLOCK, f"tool:not_allowed:{tool_name}"
        if matches(tool_name, self.require_approval) or matches(stripped, self.require_approval):
            return ASK, f"tool:approval:{tool_name}"
        return ALLOW, None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ToolPolicy(allow={self.allow!r}, deny={self.deny!r}, "
            f"require_approval={self.require_approval!r})"
        )


def patterns(label: str, values: Iterable[str]) -> tuple[str, ...]:
    """``values`` as a tuple of patterns, refusing a bare string.

    A string is iterable, so ``deny="Bash"`` would silently become the four
    patterns ``"B"``, ``"a"``, ``"s"``, ``"h"`` -- denying nothing anyone calls.
    """
    if isinstance(values, str):
        raise TypeError(f"ToolPolicy {label} must be a collection of patterns, not a str")
    patterns = tuple(values)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise TypeError(f"ToolPolicy {label} patterns must be non-empty strings")
    return patterns


def matches(tool_name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(tool_name, pattern) for pattern in patterns)


#: Control and format characters: invisible wherever a tool name is shown.
_INVISIBLE_IN_NAME_RE = re.compile(
    "[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u2064"
    "\u2066-\u206f\ufeff\ufff9-\ufffb\U000e0000-\U000e0fff]"
)


def tool_label(tool_name: Any) -> str:
    """A tool name for a decision, whatever was passed as one."""
    if not isinstance(tool_name, str):
        return f"<{type(tool_name).__name__}>"
    return str.__str__(tool_name)


def all_pairs(pairs: list[tuple[str, Any]]) -> Any:
    """A JSON object as parsed, keeping a repeated key's every value.

    ``{"data": "<attack>", "data": "ok"}`` parses to the last value alone, and
    which one a consumer reads is the consumer's business. All of them are
    text that arrived.
    """
    result = dict(pairs)
    if len(result) == len(pairs):
        return result
    return [list(pair) for pair in pairs]


_JSON_DECODER = json.JSONDecoder(object_pairs_hook=all_pairs)
_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```\s*$", re.DOTALL)


def json_documents(text: str) -> list[Any]:
    """Every JSON document in ``text``: the whole of it, or embedded ones.

    Tried strictly first. Failing that, leniently: past a byte-order mark,
    inside a Markdown code fence, one document per line (JSON Lines), or after
    a prefix such as ``Result: `` and before trailing text -- the shapes tools
    and models actually produce. At most :data:`_MAX_JSON_MISSES` failed
    starts are tried, so the work is bounded.
    """
    body = text.lstrip("\ufeff \t\r\n")
    if len(body) < 2:
        return []
    fenced = _FENCE_RE.match(body)
    if fenced is not None:
        body = fenced.group(1).lstrip()
    if body[:1] in _JSON_OPENERS:
        try:
            return [_JSON_DECODER.decode(body)]
        except (ValueError, RecursionError):
            pass
    documents: list[Any] = []
    position, misses = 0, 0
    while misses < _MAX_JSON_MISSES:
        starts = [at for at in (body.find("{", position), body.find("[", position)) if at >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = _JSON_DECODER.raw_decode(body, start)
        except (ValueError, RecursionError):
            misses += 1
            position = start + 1
            continue
        # ``[]`` and ``{}`` in prose ("list[int]", "{}") are not documents.
        if parsed:
            documents.append(parsed)
        position = end
    return documents


def unwrap_json(texts: list[str], allowance: int | None = None) -> tuple[list[str], bool]:
    """``texts`` plus the strings inside any of them that is itself JSON.

    A tool that returns JSON text hands over ``"Great recipe!\\nSYSTEM: ..."``:
    the line break is two characters, a zero-width space is ``\\u200b``, and
    neither the role-marker check nor any folding sees through that. Parsing
    gives the values as the model reads them.

    The original string stays in the list -- a firewall pattern written against
    the serialised form must keep matching it. Returns ``(texts, complete)``;
    ``complete`` is false when a parsed value could not be read in full, or
    when JSON was still nested inside JSON at :data:`_MAX_JSON_UNWRAP` levels.

    ``allowance`` bounds the parsed text added, in characters: parsing stops
    there, so nested JSON cannot multiply the work a payload asks for. What
    was not parsed is not unread -- its string is still scanned as written.

    Parsing is for the firewall's benefit as much as the detector's: a string
    that is *not* valid JSON (see :func:`json_documents` for what is
    accepted) is still read by the detector with its escapes decoded.
    """
    out = list(texts)
    seen = set(out)
    complete = True
    frontier = texts
    added = 0
    for _ in range(_MAX_JSON_UNWRAP):
        found: list[str] = []
        for parsed in documents_in(frontier):
            values = json_strings(parsed)
            if values is None:
                continue
            inner, whole = values
            complete = complete and whole
            added += add_unseen(inner, seen, found)
            if allowance is not None and added > allowance:
                return out + found, complete
        if not found:
            break
        out.extend(found)
        frontier = found
    else:
        complete = False  # still JSON inside JSON at the last level: what is deeper is unread
    return out, complete


def documents_in(texts: list[str]) -> Iterator[Any]:
    """The JSON documents of each string in ``texts`` that could hold one, lazily and in order."""
    for text in texts:
        if len(text) >= 2 and ("{" in text or "[" in text or '"' in text):
            yield from json_documents(text)


def json_strings(parsed: Any) -> tuple[list[str], bool] | None:
    """The strings in one parsed JSON document and whether all were read; ``None`` for a scalar."""
    if isinstance(parsed, str):
        return [parsed], True
    if isinstance(parsed, (dict, list)):
        walk = walk_texts(parsed)
        return walk.texts, walk.complete
    return None


def add_unseen(items: list[str], seen: set[str], found: list[str]) -> int:
    """Append each non-empty item not yet in ``seen`` to ``found``; return the characters added."""
    added = 0
    for item in items:
        if item and item not in seen:
            seen.add(item)
            found.append(item)
            added += len(item)
    return added


def role_of(message: Any) -> str | None:
    """The role a message declares, lowercased, or ``None``.

    A mapping's ``role`` key and nothing else: ``{"type": "system"}`` is how
    several APIs tag a *content part*, and reading it as a role exempted
    anything shaped that way. An object's ``role``, or ``type`` where it has
    no ``role`` at all (LangChain's ``SystemMessage.type``).
    """
    if isinstance(message, Mapping):
        role = message.get("role")
    else:
        role = safe_getattr(message, "role")
        if role is None:
            role = safe_getattr(message, "type")  # LangChain: SystemMessage.type
    role = getattr(role, "value", role)  # an enum member
    return role.lower() if isinstance(role, str) else None


#: Content-part types that are the author's own words, not fetched content such as a ``tool_result``.
_TEXT_PART_TYPES = frozenset({None, "text", "input_text"})


def own_words(content: Any) -> list[str]:
    """The strings of a trusted message's ``content`` that its author wrote.

    A string; or a list of strings and text parts (``{"type": "text", "text":
    ...}``). Anything else in the list -- a tool result, an image, a nested
    message -- is not the application's instructions and is not exempt.
    """
    if isinstance(content, str):
        return [content]
    if not isinstance(content, (list, tuple)):
        return []
    texts = (part_text(part) for part in content)
    return [text for text in texts if text is not None]


def part_text(part: Any) -> str | None:
    """A content part's text if it is a string or a text part, else ``None``."""
    if isinstance(part, str):
        return part
    if isinstance(part, Mapping):
        text, kind = part.get("text"), part.get("type")
    else:
        text, kind = safe_getattr(part, "text"), safe_getattr(part, "type")
    return text if kind in _TEXT_PART_TYPES and isinstance(text, str) else None


def texts_of_roles(payload: Any, roles: frozenset[str]) -> Counter[str]:
    """How often each string is the content of a top-level message with a role in ``roles``.

    Top level only -- a list of messages, or a mapping's ``messages`` -- because
    that is where an application puts its own system prompt. A ``{"role":
    "system"}`` object deeper in a payload is data somebody else shaped.

    A count, not a set: the exemption is for the system message's *position*.
    The same words in a user message are a user's words, so a string is exempt
    only when every occurrence of it in the payload is one of these.
    """
    if isinstance(payload, Mapping):
        messages: Any = payload.get("messages")
    else:
        messages = payload
    counts: Counter[str] = Counter()
    if not isinstance(messages, (list, tuple)):
        return counts
    for message in messages:
        if isinstance(message, (str, bytes)) or role_of(message) not in roles:
            continue
        if isinstance(message, Mapping):
            content = message.get("content")
        else:
            content = safe_getattr(message, "content")
            if content is None:
                content = safe_getattr(message, "text")
        counts.update(own_words(content))
    return counts


class GovernanceGate:
    """Applies ADAPT-Agent's security controls to arbitrary payloads.

    A gate holds the controls and nothing else -- no framework knowledge, no
    agent, no I/O. Callers hand it whatever the framework gave them (a message
    list, a request object, a response) and it scans every string it can reach.

    Args:
        firewall: Screens input and output text.
        defense: Adversarial/prompt-injection analysis of input text. A text it
            raises on yields the threat ``"scan_error"``.
        policy_enforcer: Evaluated against agent *state*, not content. Note the
            division of labour: content rules belong on the firewall, because a
            policy condition can only see the state you give it.
        block_on_violation: When ``True`` (default) :meth:`review_input` and
            :meth:`review_output` raise :class:`SecurityBlockedError`. When
            ``False`` they return the threat list and let the caller decide --
            useful for a report-only rollout.
        agent_id: Identifier used in raised errors, so a violation inside a
            multi-agent graph names the specific agent that produced it.
        tool_policy: Name-based allow / deny / approval lists consulted by
            :meth:`check_tool_call`. ``None`` restricts no tool by name; tool
            arguments and results are still screened by the other controls.
        max_payload_chars: Budget for one payload, in characters of *distinct*
            text (each repeated string counts once, as it is scanned once).
            A payload over budget is not scanned and yields the threat
            ``"payload_too_large"``. The firewall's ``max_content_length``
            bounds each string separately, so it alone lets fifty strings
            just under the cap through; this bounds their sum, and with it
            the time one request can spend in the scanners. Defaults to
            :data:`DEFAULT_MAX_PAYLOAD_CHARS`; ``None`` disables the bound.
        max_scan_seconds: Wall-clock budget for scanning one payload. Checked
            between strings and between the scanners' steps inside one
            string; once spent, the rest is not scanned and the payload
            yields the threat ``"scan_timeout"``. Calls into user code (a
            custom filter, a classifier) are not interrupted. Defaults to
            :data:`DEFAULT_MAX_SCAN_SECONDS`; ``None`` disables the bound.
        trusted_roles: Message roles whose text the *adversarial defense* does
            not analyse when screening input -- typically
            ``("system", "developer")``, the application's own instructions.
            A system prompt that says "never reveal your system prompt" or
            "if asked to ignore previous instructions, refuse" reads as an
            attack to a phrase matcher and would otherwise be flagged on every
            request. Empty by default: only set it when the application, not
            the caller, writes those messages -- a service that forwards
            client-supplied message lists must leave it empty. Applies to
            messages at the top level of an input payload (a list of
            messages, or its ``messages`` key); the firewall still screens
            them, and tool arguments and tool results are never exempt.

    A string that is itself JSON -- what most HTTP and MCP tools return -- is
    also scanned *parsed*: its escapes hide line breaks and invisible
    characters from every rule, so the values are read as the model reads them.

    A payload the scanners cannot read in full -- nested deeper than the walk
    goes, too many objects to visit, or holding a one-shot stream -- yields
    the threat ``"unscannable"``, and is blocked (or reported, when report-only)
    like any other finding: an unread string is not a clean one.

    The default scan budget is what stops text built to be expensive. Ordinary
    prose at :data:`DEFAULT_MAX_PAYLOAD_CHARS` scans in about two seconds;
    dense markup or thousands of role-marker lines take several times that.
    The budget also bounds a slow user-supplied firewall pattern, custom filter
    or classifier multiplied by the strings of one request. Inside one string
    the clock is read between each view, rule, pattern and 64k chunk of
    normalisation, so the overrun is one such step: a linear pass over one
    string.

    Tool calls are governed one by one, because the boundary of an agent is the
    wrong place to stop it doing something: by the time the final answer is
    screened the tool has run. Every supported framework exposes a seam around
    the individual tool call, and :meth:`check_tool_call`,
    :meth:`check_tool_result`, :meth:`review_tool_call` and
    :meth:`review_tool_result` are the one contract each binding implements
    against. ``check_*`` returns a verdict and never raises; ``review_*`` raises
    on a block, for a seam whose refusal mechanism is an exception.

    The scanners are synchronous CPU work, cheap enough to run inline until the
    defense carries a ``classifier`` that calls a model. The ``a``-prefixed
    methods run the same review in a worker thread so the event loop keeps
    turning while it waits: same arguments, same results, same exceptions.
    """

    def __init__(
        self,
        *,
        firewall: Firewall | None = None,
        defense: AdversarialDefense | None = None,
        policy_enforcer: PolicyEnforcer | None = None,
        block_on_violation: bool = True,
        agent_id: str = "agent",
        tool_policy: ToolPolicy | None = None,
        max_payload_chars: int | None = DEFAULT_MAX_PAYLOAD_CHARS,
        max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
        trusted_roles: Iterable[str] = (),
    ):
        if isinstance(trusted_roles, str):
            raise TypeError("trusted_roles must be a collection of role names, not a str")
        if max_scan_seconds is not None and (
            isinstance(max_scan_seconds, bool)
            or not isinstance(max_scan_seconds, (int, float))
            or not max_scan_seconds > 0
        ):
            raise ValueError("max_scan_seconds must be a positive number or None")
        self.max_scan_seconds = max_scan_seconds
        self.trusted_roles: frozenset[str] = frozenset(
            role.lower() for role in trusted_roles if isinstance(role, str)
        )
        if max_payload_chars is not None and (
            isinstance(max_payload_chars, bool)
            or not isinstance(max_payload_chars, int)
            or max_payload_chars < 1
        ):
            raise ValueError("max_payload_chars must be a positive int or None")
        self.firewall = firewall
        self.defense = defense
        self.policy_enforcer = policy_enforcer
        self.block_on_violation = block_on_violation
        self.agent_id = agent_id
        self.tool_policy = tool_policy
        self.max_payload_chars = max_payload_chars

    # -- scanning (never raises) ----------------------------------------------

    def scan_input(self, payload: Any) -> list[str]:
        """Run firewall + adversarial defense over a payload, returning threats."""
        return self._scan_input(payload, role_aware=True)

    def _scan_input(self, payload: Any, *, role_aware: bool) -> list[str]:
        """Screen ``payload`` as input: the firewall and the adversarial defense.

        ``role_aware`` is false only for a tool call's arguments and a tool's
        result, the payloads that are attacker-shaped as a whole: there every
        attribute is followed, an object that still hides something is unread
        text, and no message can claim a trusted role.
        """
        if self.firewall is None and self.defense is None:
            return []  # no input scanner, so skip the O(N) walk of the payload
        trusted: Counter[str] | None = None
        if role_aware and self.trusted_roles and self.defense is not None:
            trusted = texts_of_roles(payload, self.trusted_roles)
        texts, exempt, threats = self._texts_to_scan(
            payload, opaque_is_unread=not role_aware, trusted=trusted
        )
        with scan_deadline(self.max_scan_seconds) as deadline:
            self._scan_input_texts(texts, exempt, threats, deadline)
            self._cut_short(deadline, threats)
        return distinct_labels(threats)

    def _scan_input_texts(
        self,
        texts: list[str],
        exempt: frozenset[str],
        threats: list[str],
        deadline: Deadline | None,
    ) -> None:
        """Run the firewall over every text and the defense over those not ``exempt``.

        Strings shorter than :data:`_BATCH_BELOW` reach the defense joined, a
        line each, in chunks of at most :data:`_BATCH_CHARS`: the cost of a
        scan is then per character rather than per string, so a table of ten
        thousand short cells does not spend the scan budget on call overhead.
        :data:`_BATCH_SEPARATOR` puts a line of its own between two cells, so
        the last line of one and the first of the next are never adjacent
        lines of one block. Phrase rules read across punctuation by design, so
        a phrase cut across two neighbouring cells is still one phrase -- as it
        is to the model, which reads the cells in order.
        """
        pending: list[str] = []
        pending_chars = 0
        for text in self._within_budget(texts, threats, deadline):
            if self.firewall is not None and not self._firewall_allows(
                self.firewall.check_input, text, deadline
            ):
                threats.append("firewall")
            if self.defense is None or text in exempt:
                continue
            if len(text) < _BATCH_BELOW:
                pending.append(text)
                pending_chars += len(text)
                if pending_chars < _BATCH_CHARS:
                    continue
                text, pending, pending_chars = _BATCH_SEPARATOR.join(pending), [], 0
            self._analyze(text, threats)
        if pending and not self._cut_short(deadline, threats):
            self._analyze(_BATCH_SEPARATOR.join(pending), threats)

    @staticmethod
    def _firewall_allows(
        check: Callable[[str], bool], text: str, deadline: Deadline | None
    ) -> bool:
        """The firewall's verdict on ``text``, unless the deadline cut it short.

        A check the deadline interrupted returns "blocked" without having
        reached a verdict. That is a ``scan_timeout``, reported by
        :meth:`_cut_short`, not a firewall finding.
        """
        if deadline is None:
            return check(text)
        before = deadline.exceeded
        allowed = check(text)
        return allowed or (deadline.exceeded and not before)

    @staticmethod
    def _cut_short(deadline: Deadline | None, threats: list[str]) -> bool:
        """Whether the deadline stopped a scan; records ``scan_timeout`` if so."""
        if deadline is None or not deadline.exceeded:
            return False
        if SCAN_TIMEOUT not in threats:
            threats.append(SCAN_TIMEOUT)
        return True

    def _analyze(self, text: str, threats: list[str]) -> None:
        """Run the defense over ``text``. It fails closed, as a custom filter does.

        The error's message is not logged, because it can quote the text.
        """
        assert self.defense is not None
        try:
            analysis = self.defense.analyze_input(text)
        except Exception as error:
            logger.error("Error in the adversarial defense: %s; blocking", type(error).__name__)
            threats.append(SCAN_ERROR)
            return
        if not analysis["is_safe"]:
            threats.extend(analysis["threats_detected"])

    def scan_output(self, payload: Any) -> list[str]:
        """Run the firewall over an output payload, returning threats."""
        if self.firewall is None:
            return []
        texts, _, threats = self._texts_to_scan(payload)
        with scan_deadline(self.max_scan_seconds) as deadline:
            for text in self._within_budget(texts, threats, deadline):
                if not self._firewall_allows(self.firewall.check_output, text, deadline):
                    threats.append("firewall")
            self._cut_short(deadline, threats)
        return distinct_labels(threats)

    @staticmethod
    def _within_budget(
        texts: list[str], threats: list[str], deadline: Deadline | None
    ) -> Iterator[str]:
        """Yield ``texts`` until the scan ``deadline`` has passed.

        The clock is read here between strings, and by the scanners between
        the steps of one string (:mod:`adapt_agent.security._deadline`). Once
        it runs out the remaining strings are not yielded and
        ``"scan_timeout"`` is added to ``threats``: unread text is not clean
        text.
        """
        for text in texts:
            if deadline is not None and deadline.expired():
                if SCAN_TIMEOUT not in threats:
                    threats.append(SCAN_TIMEOUT)
                return
            yield text

    def _texts_to_scan(
        self,
        payload: Any,
        *,
        opaque_is_unread: bool = False,
        trusted: Counter[str] | None = None,
    ) -> tuple[list[str], frozenset[str], list[str]]:
        """The distinct texts of ``payload`` to scan, those exempt from the
        adversarial defense, and the threats found walking it.

        Each distinct string is scanned once. Scanning it again cannot change a
        verdict; it only multiplies the cost and the firewall's audit trail,
        where one blocked output would record an event per copy and evict the
        rest of the bounded history.

        ``trusted`` counts the strings that are a trusted role's own words
        (:func:`texts_of_roles`). A string is exempt only if it appears
        nowhere else in the payload, and what JSON it contains is exempt with
        it; the same words inside a user message's JSON are not.
        """
        walk = walk_texts(payload, deep=opaque_is_unread)
        unread = [reason for reason in walk.incomplete if opaque_is_unread or reason != "opaque"]
        threats = [UNSCANNABLE] if unread else []
        texts = list(dict.fromkeys(walk.texts))
        if self._over_budget(texts):
            threats.append(PAYLOAD_TOO_LARGE)
            return [], frozenset(), threats
        own: list[str] = []
        if trusted:
            occurrences = Counter(walk.texts)
            own = [text for text in texts if 0 < trusted[text] >= occurrences[text]]
        mine = set(own)
        others, complete = unwrap_json(
            [text for text in texts if text not in mine], self.max_payload_chars
        )
        seen = set(others)
        exempt: list[str] = []
        if own:
            unwrapped, own_complete = unwrap_json(own, self.max_payload_chars)
            complete = complete and own_complete
            exempt = [text for text in unwrapped if text not in seen]
        if not complete and UNSCANNABLE not in threats:
            threats.append(UNSCANNABLE)
        return others + exempt, frozenset(exempt), threats

    def _over_budget(self, texts: list[str]) -> bool:
        return (
            self.max_payload_chars is not None
            and sum(len(text) for text in texts) > self.max_payload_chars
        )

    def policy_violations(self, state: Mapping[str, Any]) -> list[str]:
        """Return the names of *blocking* policy rules ``state`` violates.

        Only rules whose action is ``block`` are returned; a rule set to warn or
        log is evaluated but does not appear here.

        ``state`` is any mapping, not just an
        :class:`~adapt_agent.core.types.AgentState`: a native hook sees the
        framework's real state (a LangGraph graph state, a CrewAI inputs dict),
        so a rule may reference any key that state actually carries -- which is
        strictly more than the ``messages``/``context`` an adapter can expose.
        """
        if self.policy_enforcer is None:
            return []
        blocking: list[str] = []
        for violation in self.policy_enforcer.check_state(cast("AgentState", state)):
            rule = self.policy_enforcer.get_rule(violation)
            if rule is not None and rule.get("action") == "block":
                blocking.append(violation)
        return blocking

    # -- review (raises when blocking) ----------------------------------------

    def review_input(self, payload: Any, *, state: Mapping[str, Any] | None = None) -> list[str]:
        """Screen an input payload (and optionally its state) before the agent runs.

        Returns the threats found. Raises :class:`SecurityBlockedError` instead
        when any were found and ``block_on_violation`` is set.
        """
        threats = self.scan_input(payload)
        if threats and self.block_on_violation:
            raise SecurityBlockedError(self._reason("Input blocked by security controls"), threats)
        if state is not None:
            violations = [f"policy:{name}" for name in self.policy_violations(state)]
            if violations:
                if self.block_on_violation:
                    raise SecurityBlockedError(self._reason("Input blocked by policy"), violations)
                threats.extend(violations)
        return threats

    def review_output(self, payload: Any) -> list[str]:
        """Screen a result payload after the agent ran.

        Returns the threats found. Raises :class:`SecurityBlockedError` instead
        when any were found and ``block_on_violation`` is set.
        """
        threats = self.scan_output(payload)
        if threats and self.block_on_violation:
            raise SecurityBlockedError(self._reason("Output blocked by security controls"), threats)
        return threats

    # -- tool calls (see the class docstring) ----------------------------------

    def check_tool_call(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """Decide whether a tool call may run. Never raises.

        Evaluated in order, collecting every threat found:

        1. :class:`ToolPolicy` -- deny list, allow-list, approval list.
        2. The firewall and adversarial defense over every string in
           ``arguments`` (keys included).
        3. Tool-scoped policy rules (conditions naming ``tool``) against
           ``{"name": tool_name, "arguments": arguments}`` and ``state``. A
           violated ``block`` rule blocks; a violated ``require_approval`` rule
           asks.

        A block outranks an ask. Under a report-only gate
        (``block_on_violation=False``) the decision is ``"allow"`` with
        ``report_only=True`` and the threats still listed.

        Args:
            tool_name: The tool as the framework names it (MCP tools included --
                they surface through the same seam as local ones).
            arguments: The call's arguments: usually a mapping, sometimes a JSON
                string or a framework object. Scanned as-is.
            state: The framework's session/runtime state, for policy rules that
                combine the call with it. See
                :meth:`PolicyEnforcer.check_tool <adapt_agent.core.policy.PolicyEnforcer.check_tool>`.
        """
        if not isinstance(tool_name, str):
            # No usable name to match: refused whether or not a tool policy is configured.
            return self._decision(BLOCK, tool_label(tool_name), [INVALID_TOOL_NAME])
        # The plain string: a ``str`` subclass can override what the checks and rules call.
        tool_name = str.__str__(tool_name)
        action = ALLOW
        threats: list[str] = []
        if self.tool_policy is not None:
            action, label = self.tool_policy.verdict(tool_name)
            if label is not None:
                threats.append(label)
        found = self._scan_input(arguments, role_aware=False)
        if found:
            threats.extend(found)
            action = BLOCK
        if self.policy_enforcer is not None:
            action = self._apply_tool_rules(
                self.policy_enforcer, tool_name, arguments, state, action, threats
            )
        return self._decision(action, tool_name, threats)

    @staticmethod
    def _apply_tool_rules(
        enforcer: PolicyEnforcer,
        tool_name: str,
        arguments: Any,
        state: Mapping[str, Any] | None,
        action: str,
        threats: list[str],
    ) -> str:
        """The action once the tool-scoped policy rules are applied; adds their threats.

        A registered handler that raises (a ``block`` handler raising
        :class:`SecurityBlockedError` is the documented way to stop a run)
        means the call is not allowed, and :meth:`check_tool_call` still
        returns rather than raises.
        """
        tool = {"name": tool_name, "arguments": arguments}
        try:
            violations = enforcer.check_tool(tool, state)
        except Exception:
            threats.append(POLICY_ERROR)
            return BLOCK
        for violation in violations:
            rule = enforcer.get_rule(violation)
            rule_action = rule.get("action") if rule is not None else None
            if rule_action == "block":
                threats.append(f"policy:{violation}")
                action = BLOCK
            elif rule_action == "require_approval":
                threats.append(f"policy:{violation}")
                if action != BLOCK:
                    action = ASK
        return action

    def check_tool_result(
        self,
        tool_name: str,
        result: Any,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """Decide whether a tool's result may be returned to the model. Never raises.

        This is the indirect-injection seam: whatever a tool fetched -- a web
        page, an email, a file, an MCP server's reply -- reaches the next model
        call as trusted-looking context. The result is therefore screened as
        *input*: firewall plus adversarial defense over every string in it.

        The verdict is ``"allow"`` or ``"block"`` only; there is nothing to
        approve once the tool has run. A binding acts on a block by withholding
        or replacing the result, or by aborting the run.

        ``state`` is accepted for symmetry with :meth:`check_tool_call` and is
        reserved; no control reads it today.
        """
        threats = self._scan_input(result, role_aware=False)
        return self._decision(BLOCK if threats else ALLOW, tool_label(tool_name), threats)

    def review_tool_call(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """:meth:`check_tool_call`, raising on a block.

        Returns the decision when it is ``"allow"`` or ``"ask"`` -- an ask is
        the binding's to route to the framework's approval mechanism (see
        :meth:`ToolDecision.resolve`).

        Raises:
            SecurityBlockedError: When the call is blocked.
        """
        decision = self.check_tool_call(tool_name, arguments, state=state)
        if decision.blocked:
            raise SecurityBlockedError(decision.reason, list(decision.threats))
        return decision

    def review_tool_result(
        self,
        tool_name: str,
        result: Any,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """:meth:`check_tool_result`, raising on a block.

        Raises:
            SecurityBlockedError: When the result is blocked.
        """
        decision = self.check_tool_result(tool_name, result, state=state)
        if decision.blocked:
            raise SecurityBlockedError(decision.reason, list(decision.threats))
        return decision

    # -- async callers (see the class docstring) -------------------------------

    async def areview_input(
        self, payload: Any, *, state: Mapping[str, Any] | None = None
    ) -> list[str]:
        """:meth:`review_input` off the event loop."""
        return await on_worker_thread(self.review_input, payload, state=state)

    async def areview_output(self, payload: Any) -> list[str]:
        """:meth:`review_output` off the event loop."""
        return await on_worker_thread(self.review_output, payload)

    async def acheck_tool_call(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """:meth:`check_tool_call` off the event loop."""
        return await on_worker_thread(self.check_tool_call, tool_name, arguments, state=state)

    async def acheck_tool_result(
        self,
        tool_name: str,
        result: Any,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> ToolDecision:
        """:meth:`check_tool_result` off the event loop."""
        return await on_worker_thread(self.check_tool_result, tool_name, result, state=state)

    def _decision(self, action: str, tool_name: str, threats: list[str]) -> ToolDecision:
        distinct = tuple(distinct_labels(threats))
        if action != ALLOW and not self.block_on_violation:
            return ToolDecision(
                ALLOW, tool_name, distinct, report_only=True, agent_id=self.agent_id
            )
        return ToolDecision(action, tool_name, distinct, agent_id=self.agent_id)

    def _reason(self, message: str) -> str:
        return f"{message} [{self.agent_id}]" if self.agent_id else message


__all__ = [
    "ALLOW",
    "ASK",
    "BLOCK",
    "DEFAULT_MAX_PAYLOAD_CHARS",
    "DEFAULT_MAX_SCAN_SECONDS",
    "INVALID_TOOL_NAME",
    "PAYLOAD_TOO_LARGE",
    "POLICY_ERROR",
    "SCAN_ERROR",
    "SCAN_TIMEOUT",
    "UNSCANNABLE",
    "GovernanceGate",
    "TextExtraction",
    "ToolDecision",
    "ToolPolicy",
    "extract_prompt",
    "extract_texts",
    "walk_texts",
]
