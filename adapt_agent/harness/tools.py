"""Tools for the harness: ``@tool``, JSON Schema from type hints, argument checks.

A tool is a plain function (or ``async def``) whose signature is its contract::

    @tool
    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
        \"\"\"Current weather for a city. Call this when the user asks about the weather now.

        Args:
            city: The city name, e.g. "Leeds".
            unit: Temperature unit.
        \"\"\"

The schema the model sees is built from the parameters' type hints, and the
descriptions from the docstring (its summary, and a Google-style ``Args:``
section). Supported types: ``str``, ``int``, ``float``, ``bool``, ``None``,
``list[T]`` and other sequences, ``tuple``, ``set``, ``dict[str, T]``,
``Literal``, ``Enum``, ``Optional`` / unions, ``Annotated[T, "description"]``,
dataclasses, ``TypedDict``, and anything with ``model_json_schema()`` (a
Pydantic model, detected by that method so Pydantic is never imported).

A parameter annotated :class:`~adapt_agent.harness.run_context.RunContext`
(under any name) is not an argument: the harness fills it in with the run's
context, so it is left out of the schema and the argument checks, and an
argument the model sends under its name is refused.

**Arguments are checked before anything else.** Both Anthropic and OpenAI warn
that a model can produce invalid or incomplete arguments, so a call whose
arguments do not match the schema is not run: the model gets an error result
naming the bad fields and can try again. Valid arguments are then converted to
the annotated types (a dict to a dataclass, a value to an ``Enum``) before the
function is called.
"""

from __future__ import annotations

import asyncio
import collections.abc as abc
import contextlib
import copy
import dataclasses
import datetime
import decimal
import enum
import inspect
import itertools
import json
import math
import re
import types
import typing
from collections import deque
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from typing import (
    Annotated,
    Any,
    Literal,
    NamedTuple,
    TypeVar,
    Union,
    get_args,
    get_origin,
    overload,
)

from adapt_agent._threads import on_worker_thread
from adapt_agent.core.messages import ToolSpec
from adapt_agent.harness.run_context import RunContext, is_run_context
from adapt_agent.observability import redact_secrets
from adapt_agent.optimization.worlds import in_world
from adapt_agent.security._deadline import ScanDeadlineExceeded, check_deadline, scan_deadline

_F = TypeVar("_F", bound=Callable[..., Any])

#: Names both Anthropic and OpenAI accept for a tool.
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Most argument errors reported for one call; the rest are summarised.
_MAX_ERRORS = 8

#: Seconds one check of a value against a schema may take (see :func:`validate`).
_CHECK_SECONDS = 1.0

#: How the name of something secret ends, and a password written into a URL (see :func:`hidden`).
_SECRET_NAME = re.compile(
    r"((api|access|private|secret|auth|signing|encryption|ssh)[_-]?keys?|secrets?|token|jwt"
    r"|passwords?|passwd|passphrase|passcode|credentials?|creds|authorization|cookies?)$",
    re.IGNORECASE,
)
_URL_PASSWORD = re.compile(r"://[^/\s@:]*:[^/\s@]+@")

#: Stands for a default that is not shown (see :func:`plain`). Bytes that are not text have it too.
_UNSHOWN = "\ufffd"

#: In the text of a ``SecretStr``, and of others like it, in place of what they hold.
_MASKED = "***"

#: Most characters a default that is shown has, as JSON, and how deep it goes (see :class:`Room`).
_LONGEST_DEFAULT = 10_000
_DEEPEST_DEFAULT = 15

#: Where an object is, in its text (``<Client at 0x7f...>``).
_ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+")

#: What holds a number of items, of any kind.
_COLLECTIONS = (Mapping, list, tuple, set, frozenset, deque)

_UNION_TYPES: tuple[Any, ...] = (Union, types.UnionType)

_SEQUENCE_ORIGINS = (
    list,
    abc.Sequence,
    abc.MutableSequence,
    abc.Iterable,
    abc.Collection,
)
_SET_ORIGINS = (set, frozenset, abc.Set, abc.MutableSet)
_MAPPING_ORIGINS = (dict, abc.Mapping, abc.MutableMapping)

#: The JSON Schema type of each scalar class a hint may name.
_SCALAR_TYPES = {bool: "boolean", int: "integer", float: "number", str: "string"}

#: The kind of schema a bare container class takes (``list``, not ``list[int]``).
_BARE_CLASS_KINDS = (
    ((list, abc.Sequence, abc.Iterable), "sequence"),
    ((tuple,), "tuple"),
    ((set, frozenset), "set"),
    ((dict, abc.Mapping), "mapping"),
)

#: The kind of schema a subscripted hint takes, by its origin (``list`` for ``list[int]``).
_ORIGIN_KINDS: dict[Any, str] = {
    Annotated: "annotated",
    **dict.fromkeys(_UNION_TYPES, "union"),
    Literal: "literal",
    **dict.fromkeys(_SEQUENCE_ORIGINS, "sequence"),
    tuple: "tuple",
    **dict.fromkeys(_SET_ORIGINS, "set"),
    **dict.fromkeys(_MAPPING_ORIGINS, "mapping"),
}


class ToolDefinitionError(TypeError):
    """A function cannot be turned into a tool (an unsupported type hint, say)."""


class ToolFailed(Exception):
    """A tool's failure in the harness's own words, which the model is shown
    as they are; of any other error, only its class. Internal."""


@dataclasses.dataclass(eq=False)
class Tool:
    """A function the model may call.

    Usually made with :func:`tool`; construct one directly to supply your own
    ``input_schema``. Calling the ``Tool`` calls the function, so a decorated
    function is still usable (and testable) as itself.

    Args:
        fn: The function. ``async def`` functions are awaited; plain ones run
            on a worker thread so a slow tool does not stall the loop.
        name: The name the model calls it by (letters, digits, ``_`` and
            ``-``; at most 64 characters).
        description: What the tool does and when to call it. Tunable: the
            harness exposes it as a prompt parameter.
        input_schema: A JSON Schema object for the arguments.
        strict: Ask the provider to guarantee arguments that match the schema.
            The schema is then built in the form strict mode requires (every
            property listed as required, optional ones nullable).
        parallel_safe: The tool only reads, so calls to it that come one
            after another in a turn may run at the same time.
        timeout: Seconds the call may take before it is abandoned and the model
            is told it timed out. A plain function keeps running on its worker
            thread after that (Python cannot stop a thread), so a tool that must
            stop should enforce its own deadline.
        untrusted: The tool's results are untrusted content (a web page, an
            email): once one has passed the gate's result check, the run is
            tainted, and policy rules see it in ``state`` (see
            :mod:`adapt_agent.harness.taint`). The gate screens every result
            regardless.
        enabled: Whether an agent given the tool offers it from the start.
            ``False`` puts it in the agent's tool pool: it is not offered to
            the model, and a call to it is refused as a call to an unknown
            tool, until the ``<name>.tools`` parameter switches it on.
        deferred: A person, or a job elsewhere, answers the call: the harness
            never calls ``fn``. The gate checks the call as usual; once it
            passes, the run pauses with the call pending, and resumes with its
            result, which the gate's result check screens like any other (see
            :mod:`adapt_agent.harness.resume`). ``fn``'s signature still gives
            the schema.
        needs_approval: Every call to the tool needs a person's approval, as
            if the gate's ``ToolPolicy(require_approval=)`` named it. It can
            only tighten the gate: a call the gate refuses is still refused.
        read_only: The tool changes nothing, so a dry run
            (``agent.run(..., dry_run=True)``) runs it for real. Any other
            tool is not run in one.
        validation_schema: The schema arguments are checked against, when it
            differs from ``input_schema`` (a strict tool accepts omitted
            optional arguments).
        foreign_schema: Someone else wrote the schema, such as the MCP server
            that listed the tool, so its ``pattern``s are left for them to
            check: one can take Python's ``re`` hours over a few dozen
            characters, and nothing can stop it.
    """

    fn: Callable[..., Any]
    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool = False
    parallel_safe: bool = False
    timeout: float | None = None
    untrusted: bool = False
    enabled: bool = True
    deferred: bool = False
    needs_approval: bool = False
    read_only: bool = False
    validation_schema: dict[str, Any] | None = dataclasses.field(default=None, repr=False)
    foreign_schema: bool = False

    def __post_init__(self) -> None:
        self._check_options()
        self.input_schema = dict(self.input_schema)
        params = signature_params(self.fn)
        #: The parameters the run's context fills in; never arguments.
        self._context = tuple(
            key
            for key, param in params.items()
            if not key.startswith("**") and is_run_context(param.annotation)
        )
        self._params = {key: p for key, p in params.items() if key not in self._context}
        for schema in (self.input_schema, self.validation_schema or {}):
            listed = [key for key in self._context if key in (schema.get("properties") or {})]
            if listed:
                raise ToolDefinitionError(
                    f"tool {self.name!r}: {listed[0]!r} is filled in with the run's context, "
                    "so it cannot also be an argument in the schema"
                )

    def _check_options(self) -> None:
        """Refuse a name, timeout, flag or schema that is not of its kind."""
        if not isinstance(self.name, str) or not _TOOL_NAME.match(self.name):
            raise ToolDefinitionError(
                f"tool name {self.name!r} must be 1-64 letters, digits, '_' or '-'"
            )
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not self.timeout > 0
        ):
            raise ToolDefinitionError(f"timeout must be a positive number, not {self.timeout!r}")
        for flag in ("enabled", "deferred", "needs_approval", "read_only", "foreign_schema"):
            if not isinstance(getattr(self, flag), bool):
                raise ToolDefinitionError(
                    f"{flag} must be True or False, not {getattr(self, flag)!r}"
                )
        if not isinstance(self.input_schema, Mapping):
            raise ToolDefinitionError("input_schema must be a JSON Schema object (a mapping)")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"

    @property
    def takes_context(self) -> bool:
        """Whether the function has a parameter annotated ``RunContext``."""
        return bool(self._context)

    def spec(self) -> ToolSpec:
        """The tool as the model is told about it."""
        return ToolSpec(self.name, self.description, self.input_schema, self.strict)

    def copy(self) -> Tool:
        """A copy, so tuning one agent's description leaves another's alone."""
        return dataclasses.replace(
            self,
            input_schema=dict(self.input_schema),
            validation_schema=(
                None if self.validation_schema is None else dict(self.validation_schema)
            ),
        )

    def prepare(self, arguments: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        """Check ``arguments`` against the schema and convert them for the call.

        Returns ``(kwargs, [])`` when the call may go ahead, or ``(None,
        errors)``, each error naming a field and what was wrong with it (never
        the value itself). ``kwargs`` shares nothing with ``arguments``, so a
        tool that edits what it is given leaves the call as it was recorded.

        An argument named after a ``RunContext`` parameter is refused, even when
        ``**kwargs`` or a hand-written schema would accept it: the run's context
        is the harness's to give, never the model's.
        """
        arguments = copy.deepcopy(dict(arguments))
        if "_raw" in arguments and len(arguments) == 1 and "_raw" not in self._params:
            return None, ["the arguments were not a JSON object"]
        forged = [key for key in arguments if key in self._context]
        if forged:
            return None, [f"{key}: not an accepted field" for key in forged]
        schema = self.validation_schema or self.input_schema
        errors = validate(schema, dict(arguments), patterns=not self.foreign_schema)
        if errors:
            return None, errors
        kwargs: dict[str, Any] = {}
        for key, value in arguments.items():
            param = self._params.get(key)
            if param is None:
                kwargs[key] = value  # accepted by **kwargs or by a hand-written schema
                continue
            if (
                value is None
                and param.default is not inspect.Parameter.empty
                and not accepts_none(param.annotation)
            ):
                continue  # strict mode's "null" for an optional argument: use the default
            try:
                kwargs[key] = coerce(param.annotation, value)
            except Exception as exc:  # noqa: BLE001 - reported to the model, not raised
                return None, [f"{key}: {short_error(exc)}"]
        return kwargs, []

    def with_defaults(
        self, arguments: Mapping[str, Any], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """``arguments`` with the default of each one left out, as JSON data:
        what the tool will run with, for the gate to check and a person to see.

        ``kwargs`` is what :meth:`prepare` made of them. A default is the
        function's own, or for a function that is not here to ask (one in a
        dotfetch registry, say), the one the schema gives; a schema someone
        else wrote is not taken at its word. Fields left out of a dataclass or
        a Pydantic model are filled in too, by the names its schema gives them.
        Not shown are a default that looks like a secret, a field declared with
        ``repr=False`` (or ``exclude=True``) or worked out by its class
        (``init=False``), an object with no text of its own, and one that is
        very long.
        """
        schema = {} if self.foreign_schema else self.input_schema
        return dict(filled(arguments, Part(self._completed(kwargs)), schema))

    def _completed(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """``kwargs`` and the function's own default for each argument left out."""
        listed = self.input_schema.get("properties") or {}
        own = {
            key: own_default(param)
            for key, param in self._params.items()
            if param.default is not inspect.Parameter.empty and key in listed
        }
        return {**own, **kwargs}

    def prepare_as_seen(
        self, arguments: Mapping[str, Any], saw: Mapping[str, Any] | None
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """:meth:`prepare` for a call a person approved, who saw it as ``saw``
        (see :meth:`with_defaults`): the tool is given what they saw, or
        nothing.

        A default is made again here, so one that is made afresh for each call,
        or that the code has changed since, is another by now, and the call is
        given theirs. What counts is what the tool would receive, and nothing
        that is not shown may be lost on the way: with the defaults of today
        given in the same way, the call has to come out as it does without, and
        what they saw has to be of the same kinds as those.
        """
        today, problems = self.prepare(arguments)
        if today is None or saw is None:
            return today, problems
        now = to_jsonable(self.with_defaults(arguments, today))
        if same(now, saw):
            return today, []
        again, _ = self.prepare(arguments)
        for more in range(3):
            kwargs = self._prepare_until(arguments, now, saw, more)
            control = self._prepare_until(arguments, saw, now, more)
            if again is None or kwargs is None or control is None:
                continue
            one, two, other, twice = map(self._completed, (control, today, kwargs, again))
            with contextlib.suppress(Exception):  # an object that cannot be compared
                if alike(one, two, other, twice, {}):
                    return kwargs, []
        return None, ["the tool can no longer be given the values that were approved"]

    def _prepare_until(
        self, arguments: Mapping[str, Any], seen: Any, wanted: Any, more: int
    ) -> dict[str, Any] | None:
        """:meth:`prepare` for a call that is seen as ``seen``, given what it
        takes for it to be seen as ``wanted``; ``None`` if that cannot be done.

        It is given only the values that differ (with ``more``, see
        :func:`given_back`), as a type may convert or refuse a value it is given but
        not its own default, and then those that still do."""
        tried, trying = None, given_back(arguments, seen, wanted, more)
        while trying != tried:
            tried = trying
            kwargs, _ = self.prepare(tried)
            if kwargs is None:
                return None
            seen = to_jsonable(self.with_defaults(arguments, kwargs))
            if same(seen, wanted):
                return kwargs
            trying = given_back(tried, seen, wanted, more)
        return None

    async def ainvoke(
        self, kwargs: Mapping[str, Any], context: RunContext[Any] | None = None
    ) -> Any:
        """Run the tool with prepared arguments, honouring ``timeout``.

        ``context`` is given to each parameter annotated ``RunContext``.

        Raises:
            asyncio.TimeoutError: The call took longer than ``timeout``.
        """
        if self._context and context is not None:
            kwargs = {**kwargs, **dict.fromkeys(self._context, context)}
        call: Any
        if is_async_callable(self.fn):
            call = self.fn(**kwargs)
        else:
            call = on_worker_thread(in_world, self.fn, **kwargs)
        result = await (asyncio.wait_for(call, self.timeout) if self.timeout else call)
        if inspect.isawaitable(result):  # a plain function that returned a coroutine
            result = await (asyncio.wait_for(result, self.timeout) if self.timeout else result)
        return result


@overload
def tool(fn: _F, /) -> Tool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    parallel_safe: bool = False,
    timeout: float | None = None,
    untrusted: bool = False,
    enabled: bool = True,
    deferred: bool = False,
    needs_approval: bool = False,
    read_only: bool = False,
) -> Callable[[_F], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    parallel_safe: bool = False,
    timeout: float | None = None,
    untrusted: bool = False,
    enabled: bool = True,
    deferred: bool = False,
    needs_approval: bool = False,
    read_only: bool = False,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a :class:`Tool`, as ``@tool`` or ``@tool(...)``.

    Args:
        name: Defaults to the function's name.
        description: Defaults to the docstring's text before its ``Args:``
            section. A tool with neither is refused: the description is how
            the model knows when to call it.
        strict: See :class:`Tool`.
        parallel_safe: See :class:`Tool`.
        timeout: See :class:`Tool`.
        untrusted: See :class:`Tool`.
        enabled: See :class:`Tool`. ``@tool(enabled=False)`` declares a tool
            for an agent's tool pool.
        deferred: See :class:`Tool`. ``@tool(deferred=True)`` declares a tool
            a person, or a job elsewhere, answers.
        needs_approval: See :class:`Tool`. ``@tool(needs_approval=True)``
            declares a tool a person signs off, whatever the gate says.
        read_only: See :class:`Tool`. ``@tool(read_only=True)`` declares a tool
            a dry run may run.

    Raises:
        ToolDefinitionError: A parameter's type hint has no JSON Schema form,
            the function takes ``*args``, or there is no description.
    """

    def build(func: Callable[..., Any]) -> Tool:
        summary, arg_docs = parse_docstring(inspect.getdoc(func) or "")
        text = description if description is not None else summary
        if not text or not text.strip():
            raise ToolDefinitionError(
                f"tool {getattr(func, '__name__', func)!r} needs a description: write a "
                "docstring or pass description="
            )
        return Tool(
            fn=func,
            name=name or getattr(func, "__name__", ""),
            description=text.strip(),
            input_schema=function_schema(func, strict=strict, arg_docs=arg_docs),
            validation_schema=(
                function_schema(func, strict=True, arg_docs=arg_docs, lenient=True)
                if strict
                else None
            ),
            strict=strict,
            parallel_safe=parallel_safe,
            timeout=timeout,
            untrusted=untrusted,
            enabled=enabled,
            deferred=deferred,
            needs_approval=needs_approval,
            read_only=read_only,
        )

    return build(fn) if fn is not None else build


def as_tool(value: Tool | Callable[..., Any]) -> Tool:
    """``value`` if it is a :class:`Tool`, else ``tool(value)``."""
    return value if isinstance(value, Tool) else tool(value)


# -- schema generation ------------------------------------------------------------


def function_schema(
    fn: Callable[..., Any],
    *,
    strict: bool = False,
    arg_docs: Mapping[str, str] | None = None,
    lenient: bool = False,
) -> dict[str, Any]:
    """The JSON Schema for ``fn``'s parameters.

    Parameters without a default are required. In ``strict`` form every
    parameter is listed as required and the optional ones also accept
    ``null``, which the call turns back into the default. ``lenient`` is the
    form strict-mode arguments are *checked* against: optional parameters
    accept ``null`` but may also be left out, as a model without strict
    decoding may do. A parameter annotated ``RunContext`` is left out.
    """
    mode = "lenient" if lenient else "strict" if strict else "plain"
    params = signature_params(fn)
    if arg_docs is None:
        arg_docs = parse_docstring(inspect.getdoc(fn) or "")[1]
    defs: dict[str, Any] = {}
    extra = keyword_arguments_schema(fn, params, defs, mode)
    fields = parameter_fields(params, arg_docs, defs, mode)
    out = object_form(*properties_schema(fields, mode), additional=extra)
    if defs:
        out["$defs"] = defs
    return out


def keyword_arguments_schema(
    fn: Callable[..., Any], params: Mapping[str, inspect.Parameter], defs: dict[str, Any], mode: str
) -> Any:
    """What ``additionalProperties`` allows: nothing, unless ``fn`` takes ``**kwargs``.

    Raises:
        ToolDefinitionError: ``fn`` takes ``*args`` or a positional-only
            parameter, since a tool's arguments arrive by name.
    """
    extra: Any = False
    for param in inspect.signature(fn).parameters.values():
        refuse_unnamed_parameter(fn, param)
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            annotated = params.get(f"**{param.name}")
            if annotated is None or annotated.annotation is inspect.Parameter.empty:
                extra = True
            else:
                extra = type_schema(annotated.annotation, defs, mode, set())
    return extra


def refuse_unnamed_parameter(fn: Callable[..., Any], param: inspect.Parameter) -> None:
    name = getattr(fn, "__name__", fn)
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        raise ToolDefinitionError(
            f"tool {name!r} takes *{param.name}; a tool's "
            "arguments arrive by name, so use named parameters"
        )
    if param.kind is inspect.Parameter.POSITIONAL_ONLY:
        raise ToolDefinitionError(
            f"tool {name!r} has the positional-only parameter "
            f"{param.name!r}; a tool's arguments arrive by name"
        )


def parameter_fields(
    params: Mapping[str, inspect.Parameter],
    arg_docs: Mapping[str, str],
    defs: dict[str, Any],
    mode: str,
) -> Iterator[tuple[str, dict[str, Any], bool]]:
    """``(name, schema, optional)`` for each argument the model gives.

    ``**kwargs`` and the parameters the run's context fills in are left out.
    """
    for key, param in params.items():
        if key.startswith("**") or is_run_context(param.annotation):
            continue
        schema = type_schema(param.annotation, defs, mode, set())
        doc = arg_docs.get(key)
        if doc and "description" not in schema:
            schema = {**schema, "description": doc}
        yield key, schema, param.default is not inspect.Parameter.empty


def properties_schema(
    fields: Iterable[tuple[str, dict[str, Any], bool]], mode: str
) -> tuple[dict[str, Any], list[str]]:
    """``(properties, required)`` for an object's ``(name, schema, optional)`` fields.

    Outside the plain form an optional field also accepts ``null``; in the
    strict form every field is listed as required.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, schema, optional in fields:
        properties[name] = nullable(schema) if optional and mode != "plain" else schema
        if not optional or mode == "strict":
            required.append(name)
    return properties, required


def object_form(
    properties: dict[str, Any], required: list[str], *, additional: Any
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = additional
    return schema


def type_schema(tp: Any, defs: dict[str, Any], mode: str, seen: set[int]) -> dict[str, Any]:
    """The JSON Schema for the type hint ``tp``.

    ``defs`` collects the ``$defs`` a Pydantic model brings, ``mode`` is
    ``"plain"``, ``"strict"`` or ``"lenient"`` (see :func:`function_schema`),
    and ``seen`` holds the ids of the classes being expanded, to refuse a
    recursive type.
    """
    if tp is inspect.Parameter.empty or tp is Any or tp is object:
        return {}
    if tp is None or tp is type(None):
        return {"type": "null"}
    refuse_unschemable(tp)
    build = _SCHEMA_BUILDERS[schema_kind(tp)]
    return build(tp, get_args(tp), defs, mode, seen)


def refuse_unschemable(tp: Any) -> None:
    """Refuse ``RunContext`` inside another hint, and a hint left as a string.

    ``RunContext`` anywhere but a parameter of its own (in a union, a list or
    a field) would become an argument, and the model could forge a context.
    """
    if is_run_context(tp):
        raise ToolDefinitionError(
            "RunContext can only annotate a parameter of its own, not part of one "
            "(a union, a list or a field)"
        )
    if isinstance(tp, str):
        raise ToolDefinitionError(
            f"cannot resolve the type hint {tp!r}: a string annotation (or one under "
            "'from __future__ import annotations') must name a type the tool's module "
            "can import, not one defined inside a function"
        )


def schema_kind(tp: Any) -> str:
    """Which of :data:`_SCHEMA_BUILDERS` makes the schema for ``tp``."""
    origin = get_origin(tp)
    if origin is not None:
        return _ORIGIN_KINDS.get(origin, "class")
    if any(tp is scalar for scalar in _SCALAR_TYPES):
        return "scalar"
    for classes, kind in _BARE_CLASS_KINDS:
        if tp in classes:
            return kind
    return "class"


def annotated_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    schema = type_schema(args[0], defs, mode, seen)
    notes = [meta for meta in args[1:] if isinstance(meta, str)]
    return {**schema, "description": " ".join(notes)} if notes else schema


def union_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    members = [arg for arg in args if arg is not type(None)]
    schemas = [type_schema(arg, defs, mode, seen) for arg in members]
    if len(members) < len(args):
        schemas.append({"type": "null"})
    return schemas[0] if len(schemas) == 1 else {"anyOf": schemas}


def literal_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    return enum_schema(list(args))


def enum_schema(values: list[Any]) -> dict[str, Any]:
    """``{"enum": values}``, with their ``type`` when they all share one."""
    schema: dict[str, Any] = {"enum": values}
    kinds = {json_type(value) for value in values}
    if len(kinds) == 1 and None not in kinds:
        schema["type"] = kinds.pop()
    return schema


def scalar_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    return {"type": _SCALAR_TYPES[tp]}


def sequence_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    item = type_schema(args[0], defs, mode, seen) if args else {}
    return {"type": "array", "items": item} if item else {"type": "array"}


def tuple_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    if not args:
        return {"type": "array"}
    if len(args) == 2 and args[1] is Ellipsis:
        return {"type": "array", "items": type_schema(args[0], defs, mode, seen)}
    return {
        "type": "array",
        "prefixItems": [type_schema(arg, defs, mode, seen) for arg in args],
        "minItems": len(args),
        "maxItems": len(args),
    }


def set_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "array", "uniqueItems": True}
    if args:
        schema["items"] = type_schema(args[0], defs, mode, seen)
    return schema


def mapping_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object"}
    if len(args) == 2:
        if args[0] is not str:
            raise ToolDefinitionError(f"{tp!r}: JSON object keys are strings")
        value = type_schema(args[1], defs, mode, seen)
        schema["additionalProperties"] = value if value else True
    return schema


def class_schema(
    tp: Any, args: tuple[Any, ...], defs: dict[str, Any], mode: str, seen: set[int]
) -> dict[str, Any]:
    """The schema for an ``Enum``, a dataclass, a ``TypedDict`` or a Pydantic model."""
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return enum_schema([member.value for member in tp])
    if id(tp) in seen:
        raise ToolDefinitionError(f"{tp!r} refers to itself; recursive types are not supported")
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return dataclass_schema(tp, defs, mode, seen | {id(tp)})
    if is_typeddict(tp):
        return typeddict_schema(tp, defs, mode, seen | {id(tp)})
    model_schema = getattr(tp, "model_json_schema", None)
    if callable(model_schema):
        schema = dict(model_schema())
        nested = schema.pop("$defs", None)
        if isinstance(nested, Mapping):
            defs.update(nested)
        return schema
    raise ToolDefinitionError(f"no JSON Schema form for the type hint {tp!r}")


def dataclass_schema(tp: Any, defs: dict[str, Any], mode: str, seen: set[int]) -> dict[str, Any]:
    hints = type_hints(tp)
    fields = (
        (
            field.name,
            type_schema(hints.get(field.name, Any), defs, mode, seen),
            field_has_default(field),
        )
        for field in dataclasses.fields(tp)
        if field.init
    )
    return object_schema(*properties_schema(fields, mode), tp)


def typeddict_schema(tp: Any, defs: dict[str, Any], mode: str, seen: set[int]) -> dict[str, Any]:
    hints = type_hints(tp)
    required_keys = set(getattr(tp, "__required_keys__", hints))
    fields = (
        (key, type_schema(hint, defs, mode, seen), key not in required_keys)
        for key, hint in hints.items()
    )
    return object_schema(*properties_schema(fields, mode), tp)


#: The builder for each kind of type hint :func:`schema_kind` names.
_SCHEMA_BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {
    "annotated": annotated_schema,
    "union": union_schema,
    "literal": literal_schema,
    "scalar": scalar_schema,
    "sequence": sequence_schema,
    "tuple": tuple_schema,
    "set": set_schema,
    "mapping": mapping_schema,
    "class": class_schema,
}


def object_schema(properties: dict[str, Any], required: list[str], tp: Any) -> dict[str, Any]:
    schema = object_form(properties, required, additional=False)
    doc = inspect.getdoc(tp)
    generated = (
        dataclasses.is_dataclass(tp)
        and doc is not None
        and doc.startswith(f"{getattr(tp, '__name__', '')}(")
    )
    if doc and not generated and doc != inspect.getdoc(dict):
        schema["description"] = parse_docstring(doc)[0]
    return schema


def nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """``schema`` that also accepts ``null``."""
    if not schema or allows_null(schema):
        return schema
    note = schema.get("description")
    inner = {k: v for k, v in schema.items() if k != "description"}
    out: dict[str, Any] = {"anyOf": [inner, {"type": "null"}]}
    if note:
        out["description"] = note
    return out


def allows_null(schema: Mapping[str, Any]) -> bool:
    kind = schema.get("type")
    if kind == "null" or (isinstance(kind, list) and "null" in kind):
        return True
    return any(
        isinstance(option, Mapping) and allows_null(option) for option in schema.get("anyOf", ())
    )


def json_type(value: Any) -> str | None:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def is_typeddict(tp: Any) -> bool:
    return (
        isinstance(tp, type)
        and issubclass(tp, dict)
        and hasattr(tp, "__required_keys__")
        and hasattr(tp, "__annotations__")
    )


def type_hints(obj: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(obj, include_extras=True)
    except Exception as exc:  # noqa: BLE001 - an unresolvable forward reference
        raise ToolDefinitionError(f"cannot resolve the type hints of {obj!r}: {exc}") from exc


def signature_params(fn: Callable[..., Any]) -> dict[str, inspect.Parameter]:
    """Named parameters with their *resolved* annotations (``**kw`` as ``"**kw"``)."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    target = fn if inspect.isfunction(fn) or inspect.ismethod(fn) else type(fn).__call__
    try:
        hints = typing.get_type_hints(target, include_extras=True)
    except Exception:  # noqa: BLE001 - fall back to the raw annotations
        hints = {}
    out: dict[str, inspect.Parameter] = {}
    for param in signature.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        annotation = hints.get(param.name, param.annotation)
        key = f"**{param.name}" if param.kind is inspect.Parameter.VAR_KEYWORD else param.name
        out[key] = param.replace(annotation=annotation)
    return out


_SECTION = re.compile(
    r"^(Args|Arguments|Parameters|Params|Keyword Args|Returns?|Yields?|Raises|Examples?|"
    r"Notes?|Attributes|See Also|Warnings?|References)\s*:\s*$",
    re.IGNORECASE,
)
_ARG_LINE = re.compile(r"^(\s+)\*{0,2}([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


def parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """``(summary, {argument: description})`` from a Google-style docstring."""
    summary: list[str] = []
    arguments: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    indent: int | None = None
    for line in doc.splitlines():
        heading = _SECTION.match(line)
        if heading and not line[:1].isspace():
            section = heading.group(1).lower()
            current, indent = None, None
            continue
        if section is None:
            summary.append(line)
            continue
        if section not in ("args", "arguments", "parameters", "params", "keyword args"):
            continue
        match = _ARG_LINE.match(line)
        if match and (indent is None or len(match.group(1)) <= indent):
            indent = len(match.group(1))
            current = match.group(2)
            arguments[current] = match.group(3).strip()
        elif current is not None and line.strip():
            arguments[current] = f"{arguments[current]} {line.strip()}".strip()
    return "\n".join(summary).strip(), arguments


# -- validation -----------------------------------------------------------------


class _Whole(NamedTuple):
    """What stays the same throughout one check of a value."""

    schema: Mapping[str, Any]  #: The whole schema, which a ``$ref`` points into.
    patterns: bool  #: Whether to check a ``pattern``.


class _Problems(list[str]):
    """The first problems found, in words. The rest are only counted, as a
    server's schema can make any number of them, each as long as it likes."""

    more = 0

    def append(self, problem: str) -> None:
        if len(self) < _MAX_ERRORS:
            super().append(problem)
        else:
            self.more += 1


def validate(schema: Mapping[str, Any], value: Any, *, patterns: bool = True) -> list[str]:
    """Check ``value`` against a JSON Schema; return the problems found.

    Covers what tool schemas use: ``type``, ``enum``, ``const``,
    ``properties``, ``required``, ``additionalProperties``, ``items``,
    ``prefixItems``, ``minItems``/``maxItems``, ``uniqueItems``,
    ``minLength``/``maxLength``, ``pattern``, the numeric bounds, ``anyOf``,
    ``oneOf`` (as ``anyOf``), ``allOf`` and local ``$ref``. Unknown keywords
    are ignored. Messages name the field and the expected form, never the value.

    A schema this cannot read (an MCP server can list any schema at all) is
    one problem, so nothing passes: the value is refused, not the run ended.
    So is a check that takes over a second. A short schema can ask for endless
    work, such as an ``anyOf`` whose forms lead back to it, and the check holds
    the event loop, so no other time limit could end it.

    ``patterns=False`` leaves out each ``pattern``, for a schema someone else
    wrote: a search cannot be stopped, so the limit does not cover it.
    """
    errors = _Problems()
    try:
        with scan_deadline(_CHECK_SECONDS):
            check(schema, value, "", _Whole(schema, patterns), errors, 0)
    except ScanDeadlineExceeded:
        return ["the check against the schema took too long, so it was stopped"]
    except Exception as exc:
        return [f"the schema is malformed ({type(exc).__name__}), so nothing could be checked"]
    if errors.more:
        return [*errors, f"... and {errors.more} more"]
    return list(errors)


def check(schema: Any, value: Any, path: str, whole: _Whole, errors: list[str], depth: int) -> None:
    check_deadline()
    if not isinstance(schema, Mapping) or not schema:
        return
    if depth > 64:
        errors.append(f"{label(path)}: nested too deeply to check")
        return
    ref = schema.get("$ref")
    if isinstance(ref, str):
        check_ref(ref, value, path, whole, errors, depth)
        return
    if not matches_any_of(schema, value, whole, depth):
        errors.append(f"{label(path)}: matches none of the allowed forms")
        return
    for part in schema.get("allOf", ()) or ():
        check(part, value, path, whole, errors, depth + 1)
    problem = form_problem(schema, value)
    if problem:
        errors.append(f"{label(path)}: {problem}")
        return
    if isinstance(value, Mapping):
        check_object(schema, value, path, whole, errors, depth)
    elif isinstance(value, (list, tuple)):
        check_array(schema, value, path, whole, errors, depth)
    elif isinstance(value, str):
        check_string(schema, value, path, whole, errors)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        check_number(schema, value, path, errors)


def check_ref(
    ref: str, value: Any, path: str, whole: _Whole, errors: list[str], depth: int
) -> None:
    target = resolve(whole.schema, ref)
    if target is None:
        errors.append(f"{label(path)}: the schema refers to {ref!r}, which is not defined")
        return
    check(target, value, path, whole, errors, depth + 1)


def matches_any_of(schema: Mapping[str, Any], value: Any, whole: _Whole, depth: int) -> bool:
    """Whether ``value`` matches one of the schema's ``anyOf`` (or ``oneOf``) forms, if any."""
    options = schema.get("anyOf") or schema.get("oneOf")
    if not isinstance(options, list) or not options:
        return True
    return any(not problems(option, value, whole, depth) for option in options)


def form_problem(schema: Mapping[str, Any], value: Any) -> str | None:
    """What is wrong with ``value`` by the schema's ``enum``, ``const`` and ``type``, if any."""
    if "enum" in schema and not any(same(value, allowed) for allowed in schema["enum"]):
        return f"must be one of {short(schema['enum'])}"
    if "const" in schema and not same(value, schema["const"]):
        return f"must be {short(schema['const'])}"
    kind = schema.get("type")
    if kind is None:
        return None
    kinds = [kind] if isinstance(kind, str) else list(kind)
    if not any(is_type(value, k) for k in kinds):
        return f"expected {' or '.join(kinds)}, got {type_name(value)}"
    return None


def check_object(
    schema: Mapping[str, Any],
    value: Mapping[str, Any],
    path: str,
    whole: _Whole,
    errors: list[str],
    depth: int,
) -> None:
    properties = schema.get("properties") or {}
    for key in schema.get("required", ()) or ():
        if key not in value:
            errors.append(f"{join(path, key)}: missing (required)")
    extra = schema.get("additionalProperties", True)
    for key, item in value.items():
        check_deadline()  # ``properties`` may not be a mapping, and then each look reads it all
        if key in properties:
            check(properties[key], item, join(path, key), whole, errors, depth + 1)
        elif extra is False:
            errors.append(f"{join(path, str(key))}: not an accepted field")
        elif isinstance(extra, Mapping):
            check(extra, item, join(path, str(key)), whole, errors, depth + 1)


def check_array(
    schema: Mapping[str, Any],
    value: list[Any] | tuple[Any, ...],
    path: str,
    whole: _Whole,
    errors: list[str],
    depth: int,
) -> None:
    low, high = schema.get("minItems"), schema.get("maxItems")
    if isinstance(low, int) and len(value) < low:
        errors.append(f"{label(path)}: needs at least {low} items, got {len(value)}")
    if isinstance(high, int) and len(value) > high:
        errors.append(f"{label(path)}: takes at most {high} items, got {len(value)}")
    if schema.get("uniqueItems") and has_duplicates(value):
        errors.append(f"{label(path)}: items must be unique")
    prefix = schema.get("prefixItems")
    items = schema.get("items")
    for index, item in enumerate(value):
        part = prefix[index] if isinstance(prefix, list) and index < len(prefix) else items
        if isinstance(part, Mapping):
            check(part, item, f"{path}[{index}]", whole, errors, depth + 1)


def has_duplicates(values: list[Any] | tuple[Any, ...]) -> bool:
    """Whether two of ``values`` are equal as JSON."""
    if all(type(item) in (str, int, float) for item in values):
        return len(set(values)) < len(values)
    seen: list[Any] = []
    for item in values:  # pairwise, as the rest need not be hashable
        check_deadline()
        if any(same(item, other) for other in seen):
            return True
        seen.append(item)
    return False


def check_string(
    schema: Mapping[str, Any], value: str, path: str, whole: _Whole, errors: list[str]
) -> None:
    low, high = schema.get("minLength"), schema.get("maxLength")
    if isinstance(low, int) and len(value) < low:
        errors.append(f"{label(path)}: must be at least {low} characters")
    if isinstance(high, int) and len(value) > high:
        errors.append(f"{label(path)}: must be at most {high} characters")
    pattern = schema.get("pattern")
    if isinstance(pattern, str) and whole.patterns:
        try:
            matched = re.search(pattern, value) is not None
        except re.error:
            matched = True  # a pattern Python cannot read is not the model's fault
        if not matched:
            errors.append(f"{label(path)}: does not match the required pattern")


def check_number(schema: Mapping[str, Any], value: float, path: str, errors: list[str]) -> None:
    for key, test, word in (
        ("minimum", lambda v, b: v >= b, "at least"),
        ("maximum", lambda v, b: v <= b, "at most"),
        ("exclusiveMinimum", lambda v, b: v > b, "greater than"),
        ("exclusiveMaximum", lambda v, b: v < b, "less than"),
    ):
        bound = schema.get(key)
        if (
            isinstance(bound, (int, float))
            and not isinstance(bound, bool)
            and not test(value, bound)
        ):
            errors.append(f"{label(path)}: must be {word} {bound}")


def problems(schema: Any, value: Any, whole: _Whole, depth: int) -> list[str]:
    found = _Problems()
    check(schema, value, "", whole, found, depth + 1)
    return found


def resolve(root: Mapping[str, Any], ref: str) -> Any:
    if not ref.startswith("#"):
        return None
    node: Any = root
    for part in ref.lstrip("#").split("/"):
        if not part:
            continue
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def is_type(value: Any, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (
            isinstance(value, float) and math.isfinite(value) and value.is_integer()
        )
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "array":
        return isinstance(value, (list, tuple))
    if kind == "object":
        return isinstance(value, Mapping)
    return True  # an unknown type keyword constrains nothing


def type_name(value: Any) -> str:
    if value is None:
        return "null"
    return json_type(value) or (
        "array"
        if isinstance(value, (list, tuple))
        else "object" if isinstance(value, Mapping) else type(value).__name__
    )


def same(a: Any, b: Any) -> bool:
    """JSON equality: ``True`` is not ``1``, nor is ``[True]`` ``[1]``, which are
    equal in Python. ``1.0`` is ``1``."""
    try:
        return bool(a == b) and same_booleans(a, b)
    except Exception:  # noqa: BLE001
        return False


def same_booleans(a: Any, b: Any) -> bool:
    """Whether what is a boolean in ``a`` is one in ``b``, which equals it."""
    if isinstance(a, Mapping):
        return all(same_booleans(item, b[key]) for key, item in a.items())
    if isinstance(a, (list, tuple)):
        return all(map(same_booleans, a, b))
    return isinstance(a, bool) == isinstance(b, bool)


def label(path: str) -> str:
    return path or "arguments"


def join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def short_error(exc: BaseException, limit: int = 200) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


# -- converting validated arguments ----------------------------------------------


def coerce(tp: Any, value: Any) -> Any:
    """``value`` (valid JSON for ``tp``'s schema) converted to ``tp``."""
    if value is None or tp is inspect.Parameter.empty or tp is Any or isinstance(tp, str):
        return value
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is Annotated:
        return coerce(args[0], value)
    if origin in _UNION_TYPES:
        return coerce_union(args, value)
    if tp is int and isinstance(value, float):
        return int(value)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return tp(value)
    if isinstance(value, list):
        return coerce_array(tp, origin, args, value)
    if isinstance(value, dict):
        return coerce_object(tp, origin, args, value)
    return value


def coerce_union(args: tuple[Any, ...], value: Any) -> Any:
    """``value`` converted to the first member of the union whose schema it matches."""
    members = [arg for arg in args if arg is not type(None)]
    if len(members) == 1:
        return coerce(members[0], value)
    for member in members:
        if not validate(type_schema(member, {}, "plain", set()), value):
            return coerce(member, value)
    return value


def coerce_array(tp: Any, origin: Any, args: tuple[Any, ...], value: list[Any]) -> Any:
    if tp is tuple or origin is tuple:
        return coerce_tuple(args, value)
    item = args[0] if args else Any
    if tp in (set, frozenset) or origin in _SET_ORIGINS:
        kind = frozenset if (tp is frozenset or origin is frozenset) else set
        return kind(coerce(item, v) for v in value)
    return [coerce(item, v) for v in value]


def coerce_tuple(args: tuple[Any, ...], value: list[Any]) -> tuple[Any, ...]:
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(coerce(args[0], v) for v in value)
    if args:
        return tuple(coerce(a, v) for a, v in zip(args, value, strict=False))
    return tuple(value)


def coerce_object(tp: Any, origin: Any, args: tuple[Any, ...], value: dict[str, Any]) -> Any:
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        hints = type_hints(tp)
        fields = {f.name for f in dataclasses.fields(tp) if f.init}
        built = {
            key: coerce(hints.get(key, Any), item)
            for key, item in value.items()
            if key in fields and not (item is None and has_default(tp, key))
        }
        return tp(**built)
    validator = getattr(tp, "model_validate", None)
    if callable(validator):
        return validator(value)
    if (tp in (dict, abc.Mapping) or origin in _MAPPING_ORIGINS) and len(args) == 2:
        return {key: coerce(args[1], item) for key, item in value.items()}
    if is_typeddict(tp):
        hints = type_hints(tp)
        return {key: coerce(hints.get(key, Any), item) for key, item in value.items()}
    return value


def accepts_none(tp: Any) -> bool:
    """Whether ``None`` is a value of the annotation itself (``int | None``, ``Any``)."""
    if tp is inspect.Parameter.empty or tp is Any or tp is None or tp is type(None):
        return True
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is Annotated:
        return accepts_none(args[0])
    if origin in _UNION_TYPES:
        return any(accepts_none(arg) for arg in args)
    if origin is Literal:
        return None in args
    return False


def has_default(tp: Any, name: str) -> bool:
    return any(item.name == name and field_has_default(item) for item in dataclasses.fields(tp))


def field_has_default(field: dataclasses.Field[Any]) -> bool:
    return (
        field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING
    )


# -- filling in defaults ----------------------------------------------------------


class Part(NamedTuple):
    """A value a tool is given, the kind of class it is in, however deep, if any
    (``"dataclass"``, or ``"model"`` for one of Pydantic's), and whether it is
    ``private``."""

    value: Any
    owner: str = ""
    private: bool = False


def own_default(param: inspect.Parameter) -> Any:
    """What a function has for ``param`` if it is left out: for a ``Field(...)``,
    which Pydantic's ``validate_call`` allows, the default in it."""
    default = param.default
    return default.default if type(default).__name__ == "FieldInfo" else default


class Room:
    """How much of a default there is still room to show, and how deep. The
    ``depth`` it is at is not its own, as it is the call that has it there."""

    hide = True  # what is private, or a secret
    names: Container[str] | None = None  # the only ones to look at, if any

    def __init__(self, depth: int = 0) -> None:
        self.left = _LONGEST_DEFAULT
        self.deepest: float = depth + _DEEPEST_DEFAULT

    def has(self, size: int) -> bool:
        """Whether there is room for ``size`` more characters, which it takes."""
        self.left -= size
        return self.left >= 0


class Whole(Room):
    """Room for an item, to tell it from others: for the ``most`` values that a
    call gives one, however long or deep, and for as many more as a default that
    is shown has characters. What there is no room for takes none."""

    hide = False

    def __init__(self, most: int, names: Container[str] | None) -> None:
        super().__init__()
        # A value takes room twice: in its list or object, and on its own.
        self.left = 2 * (self.left + most)
        self.deepest = math.inf
        self.names = names

    def has(self, size: int) -> bool:
        return 2 * size <= self.left and super().has(size)


def filled(written: Any, made: Part, schema: Any, within: tuple[int, ...] = ()) -> Any:
    """``written``, arguments as JSON data, with a value for each field left out.

    ``made`` is what they were converted to, so it holds the defaults that
    apply. Where it is plain data and has none, ``schema``'s own ``default`` is
    used. ``null`` for a field whose default stood in for it counts as left out.
    What is private, or has a secret's name, is as it was written. ``within`` is
    where ``made`` is: the ids of the objects around it.
    """
    if not isinstance(written, (Mapping, list)):
        return written
    made = unwrapped(made)
    inner = parts(made)
    within = (*within, id(made.value))
    schema = schema if isinstance(schema, Mapping) else {}
    if isinstance(written, list) and isinstance(inner, list):
        pairs = zip(written, partners(written, made, inner), strict=True)
        names = item_names(made.value)[len(written) :]
        seen = shown(dict(zip(names, inner[len(written) :], strict=False)), within)
        rest = [seen.get(name, "...") for name in names]
        return [filled(item, part, schema.get("items"), within) for item, part in pairs] + rest
    if isinstance(written, Mapping) and isinstance(inner, dict):
        listed = schema.get("properties")
        listed = listed if isinstance(listed, Mapping) else {}
        if isinstance(made.value, Mapping):
            inner = {**stated(listed), **inner}
        return filled_in(written, inner, listed, within)
    return written


def filled_in(
    written: Mapping[str, Any],
    inner: Mapping[str, Part],
    listed: Mapping[str, Any],
    within: tuple[int, ...],
) -> dict[str, Any]:
    """:func:`filled` for the fields of one object, which has ``inner`` in it
    and is described by ``listed``, the properties in its schema."""
    left_out = {
        key: part
        for key, part in inner.items()
        if key not in written or (written[key] is None and part.value is not None)
    }
    given = {key: item for key, item in written.items() if key not in left_out}
    for key, item in given.items():
        part = inner.get(key, Part(None))
        if not part.private and not _SECRET_NAME.search(key):
            given[key] = filled(item, part, listed.get(key), within)
    return {**given, **shown(left_out, within)}


def stated(listed: Mapping[str, Any]) -> dict[str, Part]:
    """The defaults that a schema's properties, ``listed``, give themselves."""
    return {
        key: Part(item["default"])
        for key, item in listed.items()
        if isinstance(item, Mapping) and "default" in item
    }


def partners(written: list[Any], made: Part, inner: list[Part]) -> list[Part]:
    """What each item of ``written``, a list, became, as far as can be told.

    In a list that is in no class, that is the one in its place. A class may have
    sorted its own, converted the items or dropped doubles, and a set has no
    order. There an item is found by the values it gives, and only where those
    leave a doubt by all that it has once it is converted again, on its own. In a
    list as long as it was, those not found are the ones left over, in order.
    """
    unordered = isinstance(made.value, (set, frozenset))
    if item_names(made.value) or not (made.owner or unordered):
        return [*inner, *[Part(None)] * len(written)][: len(written)]
    if not any(isinstance(item, (Mapping, list)) for item in written):
        return [Part(None)] * len(written)
    items = Items(inner, [set(known_of(item)) for item in written])
    ordered = len(inner) == len(written) and not unordered
    if ordered and (items.are_as(items.wrote) or in_their_places(written, items)):
        return inner
    found = each_found([*map(items.with_all, items.wrote)], len(inner))
    found = found or certain(written, [*map(items.with_all, items.basics)], len(inner))
    found = found or found_again(written, items, ordered)
    rest = iter(sorted(items.everyone - {*found.values()}) if ordered else ())
    spots = [found[n] if n in found else next(rest, None) for n in range(len(written))]
    return [Part(None) if spot is None else inner[spot] for spot in spots]


class Items:
    """What the items of a list became, to be found by what is known of them,
    shown or not (see :func:`known_of`).

    ``said`` is what is known of each as it was written. Only the names in it are
    looked at, unless ``whole``: then it is all that the items have too."""

    def __init__(self, inner: list[Part], said: list[set[Any]], whole: bool = False) -> None:
        self.inner, self.said = inner, said
        self.most = max(map(len, said))
        given = {key for values in said for name, *_ in values for key in name}
        self.looks = (given, None) if whole else (given,)
        kinds = dict.fromkeys(type(part.value) for part in inner)
        self.kinds = [kind for kind in kinds if converts(kind)]
        self.held = [self.known(part) for part in inner]
        self.everyone = frozenset(range(len(inner)))
        self.holders: dict[Any, set[int]] = {}
        for spot, values in enumerate(self.held):
            for each in values:
                self.holders.setdefault(each, set()).add(spot)
        self.names = {name for name, *_ in self.holders}
        self.found: dict[frozenset[Any], frozenset[int]] = {}
        # Of the same places there is one set, not one for each item that may be there.
        self.sets: dict[frozenset[int], frozenset[int]] = {}
        rarest = sorted(self.holders, key=lambda each: len(self.holders[each]))
        self.ranks = {each: n for n, each in enumerate(rarest)}
        self.narrowed: dict[Any, Any] = {}
        # A ``null`` that none of these has is one that a default stood in for.
        self.wrote = [
            {each for each in values if each in self.holders or each[1] is not None}
            for values in said
        ]
        # Their class may drop a name, or sort a list in an item, and a set has no order.
        self.basics = [
            {each for each in values if each[0] in self.names and len(each) == 2}
            for values in self.wrote
        ]

    def known(self, part: Part) -> set[Any]:
        """What is known of an item: its class, and what it has. What is under a
        name that was written comes first, as there may not be room for all."""
        looks = (plain(part, Whole(self.most, names)) for names in self.looks)
        has = {each for look in looks for each in known_of(look)}
        return {((type,), type(part.value)), *has}

    def made_again(self, item: Any) -> list[set[Any]]:
        """All that is known of ``item`` once it is converted again, what it gives
        and the defaults: for each class of these that takes it."""
        made = []
        for kind in self.kinds:
            with contextlib.suppress(Exception):
                made.append(self.known(Part(coerce(kind, item))))
        return made or [set(known_of(item))]

    def matched(self, item: Any, wrote: set[Any]) -> tuple[frozenset[int], frozenset[int]]:
        """Where ``item``, which says ``wrote``, may be once it is converted again:
        by all that is then the same for one of these, or if none has all that,
        by what it says; and by that alone."""
        same, says = [], []
        for own in self.made_again(item):
            values = converted(wrote, own, self.names)
            says.append(self.with_all(values))
            same.append(self.with_all({*values, *(each for each in own if each in self.holders)}))
        return self.with_any(same) or self.with_any(says), self.with_any(says)

    def with_any(self, spots: list[frozenset[int]]) -> frozenset[int]:
        """The places that are in any of ``spots``."""
        key = frozenset(spots)
        if key not in self.found:
            self.found[key] = self.one_of(frozenset[int]().union(*key))
        return self.found[key]

    def one_of(self, spots: frozenset[int]) -> frozenset[int]:
        return self.sets.setdefault(spots, spots)

    def are_as(self, wrote: list[set[Any]]) -> bool:
        """Whether each has all the values that the one in its place gives."""
        return all(map(set.issubset, wrote, self.held))

    def with_all(self, values: Iterable[Any]) -> frozenset[int]:
        """Where those are that have all of ``values``. It begins with the values
        that the fewest have, and what is left after each of them is kept, as it
        may take many of them to tell one of many items from the rest."""
        key = frozenset(values)
        if key not in self.found:
            there = key <= self.ranks.keys()
            spots, further = self.everyone if there else frozenset[int](), self.narrowed
            rest = sorted(key, key=self.ranks.__getitem__, reverse=True) if there else []
            while rest and len(spots) > 32:
                each = rest.pop()
                if each not in further:
                    further[each] = spots & self.holders[each], {}
                spots, further = further[each]
            spots = spots.intersection(*map(self.holders.__getitem__, rest))
            self.found[key] = self.one_of(spots)
        return self.found[key]


def in_their_places(written: list[Any], items: Items) -> bool:
    """Whether a list is in the order it was written in for certain, though its
    class converted some of the values.

    The names of those do not count, nor does a ``null``, as a default may stand
    in for it."""
    changed = {each[0] for values in items.basics for each in values if each not in items.holders}
    kept = [
        items.with_all(each for each in values if each[0] not in changed and each[1] is not None)
        for values in items.basics
    ]
    found = certain(written, kept, len(kept))
    return bool(found) and all(n == spot for n, spot in found.items())


def certain(written: list[Any], could_be: list[frozenset[int]], many: int) -> dict[int, int]:
    """:func:`each_found`, if each item can be nowhere else, or only where another
    is that is written alike."""
    alone = all(
        len(spots) == len(places) and len({repr(written[n]) for n in places}) == 1
        for spots, places in places_of(could_be).items()
    )
    return each_found(could_be, many) if alone else {}


def each_found(could_be: list[frozenset[int]], many: int) -> dict[int, int]:
    """Where each item is, if there is one for each among the places where it
    ``could_be``, of which there are ``many``. Those are what the tool gets,
    whichever is whose. If there are not as many as there were, two may have
    become one, and each has to be the only one it can be. Otherwise, none is found."""
    fewer = many != len(could_be)
    if fewer and any(len(spots) != 1 for spots in could_be):
        return {}
    found = some_found(could_be, share=fewer)
    return found if len(found) == len(could_be) else {}


def some_found(could_be: list[frozenset[int]], share: bool) -> dict[int, int]:
    """Where the items are that can be told from the places where each
    ``could_be``. Those that could be the fewest go first, and two ``share`` a
    place only where they have to."""
    found: dict[int, int] = {}
    taken: set[int] = set()
    alike = places_of(could_be)
    for spots in sorted(filter(None, alike), key=len):
        free = sorted(spots - taken)[: len(alike[spots])]
        taken.update(free)
        rest = itertools.repeat(min(spots)) if share else ()
        found.update(zip(alike[spots], itertools.chain(free, rest), strict=False))
    return found


def places_of(sets: Iterable[Iterable[Any]]) -> dict[frozenset[Any], list[int]]:
    """Each of ``sets`` that is another, with the places where it is."""
    places: dict[frozenset[Any], list[int]] = {}
    for n, values in enumerate(sets):
        places.setdefault(frozenset(values), []).append(n)
    return places


def known_of(
    item: Any, where: tuple[Any, ...] = (), spot: tuple[int, ...] = ()
) -> Iterator[tuple[Any, ...]]:
    """What JSON data says: each plain value, however deep, after the names that
    lead to it, how many items a list has, and where there is an object. An empty
    one has a ``null`` in it, as it too may be filled in. What is in a list is
    there twice, the second time with its places, as its class may have sorted it."""
    name, value = where, item
    if isinstance(item, Mapping):
        name, value = (*where, dict), True
        for key, each in (item or {dict: None}).items():
            yield from known_of(each, (*where, key), spot)
    elif isinstance(item, list):
        name, value = (*where, len), len(item)
        for n, each in enumerate(item):
            yield from known_of(each, (*where, None), (*spot, n))
    elif isinstance(item, bool):
        name = (*where, bool)
    yield name, value
    if spot:
        yield name, value, spot


def converts(kind: type) -> bool:
    return dataclasses.is_dataclass(kind) or callable(getattr(kind, "model_validate", None))


def converted(wrote: set[Any], full: set[Any], names: set[Any]) -> set[Any]:
    """What an item says, ``wrote``, as it is in ``full``, all that is known of
    it: the same where it has not changed, and otherwise whatever is under its
    name. A value whose name is not there is left as it was if another item has
    the name, one of ``names``. A ``null`` that a default stood in for is not
    there at all, nor are the places in a list. Its class is there."""
    given = {each for each in wrote if len(each) == 2 and (each in full or each[1] is not None)}
    changed = {(type,), *(name for name, _ in given - full)}
    elsewhere = names - {name for name, *_ in full}
    lost = {each for each in given if each[0] in elsewhere}
    return given & full | {each for each in full if len(each) == 2 and each[0] in changed} | lost


def found_again(written: list[Any], given: Items, ordered: bool) -> dict[int, int]:
    """Where each item is, once it is converted again, by all that is then known
    of these, and not only what was ``given``. If there is not one for each, their
    list has changed or dropped some, and those found are the ones they could be."""
    items = Items(given.inner, given.said, whole=True)
    matched = {}
    for n, *others in places_of(items.said).values():
        matched.update(dict.fromkeys((n, *others), items.matched(written[n], items.wrote[n])))
    best, says = ([matched[n][by] for n in range(len(written))] for by in (0, 1))
    many = len(items.held)
    return each_found(best, many) or each_found(says, many) or some_found(best, share=not ordered)


def parts(made: Part) -> dict[str, Part] | list[Part] | None:
    """What a value holds: the fields of a dataclass or a Pydantic model, by the
    names its schema gives them, or the items of a mapping, a list or a set.
    ``None`` for any other value."""
    value, owner, _ = made
    fields = declared(value, in_model=owner == "model")
    if fields is not None:
        if owner != "model":
            owner = "dataclass" if dataclasses.is_dataclass(value) else "model"
        return {
            label: Part(getattr(value, name, None), owner, private)
            for name, (label, private) in fields.items()
        }
    if isinstance(value, Mapping):
        return {name_in_json(key): Part(item, owner) for key, item in value.items()}
    return [Part(item, owner) for item in value] if isinstance(value, _COLLECTIONS) else None


def unwrapped(part: Part) -> Part:
    """``part``, or what it stands for: the value of an enum's member, or the
    one field of a Pydantic root model."""
    value, private = part.value, part.private
    if isinstance(value, enum.Enum):
        return unwrapped(part._replace(value=value.value))
    if getattr(type(value), "__pydantic_root_model__", False):
        _, kept_back = (declared(value) or {}).get("root", ("root", False))
        return unwrapped(Part(value.root, "model", private or kept_back))
    return part


def name_in_json(key: Any) -> str:
    """What JSON has for a key of a mapping, such as ``true`` for ``True``."""
    name = key if type(key) is str else plain(Part(key), Room())
    return name if isinstance(name, str) else json.dumps(name)


def item_names(value: Any) -> tuple[str, ...]:
    """The names a named tuple has for its items; none for any other value."""
    return tuple(getattr(value, "_fields", ())) if isinstance(value, tuple) else ()


def declared(value: Any, in_model: bool = False) -> dict[str, tuple[str, bool]] | None:
    """The fields of a dataclass or a Pydantic model, and any it was given
    beyond those, each with the name its schema gives it and whether it is
    private: declared with ``repr=False``, or not a caller's to give.
    ``None`` for any other value.

    A dataclass's own names are those of its schema, unless Pydantic made it
    and it is ``in_model``, a part of a model. All of this is asked of its
    class, as an object may have an answer to any name."""
    kind = type(value)
    notes: Any = getattr(kind, "model_fields", None) or getattr(kind, "__pydantic_fields__", None)
    if dataclasses.is_dataclass(kind):
        fields = {f.name: (f.name, not (f.init and f.repr)) for f in dataclasses.fields(kind)}
    elif isinstance(notes, Mapping):
        in_model = True
        beyond = getattr(value, "model_extra", None) or ()
        fields = {name: (name, False) for name in (*beyond, *notes)}
    else:
        return None
    for name in fields.keys() & (notes or {}).keys():
        label, private = noted(name, getattr(value, name, None), notes[name], in_model)
        fields[name] = label, private or fields[name][1]
    return fields


def noted(name: str, value: Any, note: Any, in_model: bool) -> tuple[str, bool]:
    """What a schema calls the field ``name``, going by Pydantic's ``note`` of
    it, and whether it is private: declared with ``repr=False`` or
    ``exclude=True``, or a secret that the schema's name for it hides."""
    label = name_in_schema(name, note.validation_alias) if in_model else name
    secret = label != name and hidden(name, value)
    return label, bool(not note.repr or note.exclude or secret)


def name_in_schema(name: str, alias: Any) -> str:
    """What a Pydantic model's schema calls its field ``name``: ``alias``, or the
    first name among several."""
    paths = [getattr(each, "path", [each]) for each in getattr(alias, "choices", [alias])]
    return next((path[0] for path in paths if len(path) == 1 and path[0] is not None), name)


def shown(inner: Mapping[str, Part], within: tuple[int, ...] = ()) -> dict[str, Any]:
    """The defaults in ``inner`` as JSON data, without those that are
    :func:`hidden` or too long to show. ``within`` is where they are (see
    :func:`filled`)."""
    items = {}
    for key, part in inner.items():
        room = Room(len(within))
        item = plain(part, room, within)
        if room.left >= 0 and not hidden(key, item):
            items[key] = item
    return items


def plain(part: Part, room: Room, within: tuple[int, ...] = ()) -> Any:
    """A value as JSON data, as a call would give it, with ``_UNSHOWN`` for what
    is private, for what it is itself ``within``, for what there is no ``room``
    for and for an object that cannot be looked into. In a room that does not
    ``hide`` it, what is private is there too."""
    with contextlib.suppress(Exception):
        part = unwrapped(part)
        value = part.value
        closed = (room.hide and part.private) or id(value) in within or len(within) > room.deepest
        if closed or not room.has(len(value) if isinstance(value, _COLLECTIONS) else 1):
            return _UNSHOWN
        return looked_into(part, room, (*within, id(value)))
    return _UNSHOWN


def looked_into(part: Part, room: Room, within: tuple[int, ...]) -> Any:
    """What a value holds, or the value if it holds no others, for :func:`plain`."""
    inner = parts(part)
    if inner is None:
        item = scalar(part.value)
        if not room.hide:
            return in_itself(part.value, room, within) if item == _UNSHOWN else item
        return item if room.has(len(str(item))) else _UNSHOWN
    if isinstance(inner, dict):
        names = room.names or inner
        items = {
            key: plain(each, room, within) if key in names else _UNSHOWN
            for key, each in inner.items()
        }
        return {key: item for key, item in items.items() if not (room.hide and hidden(key, item))}
    return as_listed(part.value, [plain(each, room, within) for each in inner], room.hide)


def in_itself(value: Any, room: Room, within: tuple[int, ...]) -> Any:
    """What tells an object from others whose text is not shown: the secret, of
    one that masks it as a ``SecretStr`` does, or its text without an address."""
    secret = getattr(type(value), "get_secret_value", None)
    return plain(Part(secret(value)), room, within) if secret else _ADDRESS.sub("", str(value))


def scalar(value: Any) -> Any:
    """A value that holds no others, as JSON data: a number for a ``Decimal``,
    and a text for a date, a path or any other object whose class gives it one.
    ``_UNSHOWN`` for an object without, and for one that masks what it is."""
    simple = value is None or isinstance(value, (str, int, float, bytes, bytearray))
    if not simple and type(value).__str__ is object.__str__:
        return _UNSHOWN
    if type(value).__module__ != "builtins" and _MASKED in repr(value):
        return _UNSHOWN
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal) and value.is_finite():
        near = float(value)
        return near if decimal.Decimal(repr(near)) == value else str(value)
    return to_jsonable(value) if simple else str(value)


def as_listed(value: Any, items: list[Any], hide: bool) -> list[Any]:
    """``items``, those of ``value``, as they are shown: sorted for a set, as its
    own order is not the same after a restart, and with ``hide``, ``...`` for one
    of a named tuple that is :func:`hidden`."""
    if isinstance(value, (set, frozenset)):
        return sorted(items, key=json.dumps)
    names = (item_names(value) if hide else ()) or [""] * len(items)
    return [
        "..." if name and hidden(name, item) else item
        for name, item in zip(names, items, strict=True)
    ]


def hidden(name: str, item: Any) -> bool:
    """Whether ``item``, JSON data kept under ``name``, is not to be shown, or
    looks like a secret by its name or its form. For a list or a mapping,
    whether anything in it is."""
    if isinstance(item, (list, Mapping)):
        items = item.values() if isinstance(item, Mapping) else item
        return any(hidden(name, each) for each in items)
    if isinstance(item, bool) or not isinstance(item, (str, int, float)) or not item:
        return False
    text = str(item)
    secret = _SECRET_NAME.search(name) or _URL_PASSWORD.search(text)
    return secret is not None or _UNSHOWN in text or redact_secrets(text) != text


def given_back(written: Any, now: Any, saw: Any, more: int) -> Any:
    """``written``, what a call gives, and each value in ``saw`` that is
    another in ``now``: two views of the call with its defaults filled in.

    Of an object the call leaves out, that is only the values that differ. With
    ``more`` it is the others too, as its class may not know them or need them:
    1 for all but a ``null``, 2 for all."""
    if written is not None and same(now, saw):
        return written
    if isinstance(now, Mapping) and isinstance(saw, Mapping):
        own = written if isinstance(written, Mapping) else {}
        rest = more if written is None else 0
        wanted = {
            key: given_back(own.get(key), now.get(key), item, more)
            for key, item in saw.items()
            if key not in now or not same(now[key], item) or rest > (item is None)
        }
        return {**own, **wanted}
    if isinstance(now, list) and isinstance(saw, list) and len(now) == len(saw):
        items = [*written] if isinstance(written, list) else []
        items += [None] * (len(saw) - len(items))
        return [given_back(*each, more) for each in zip(items, now, saw, strict=True)]
    return saw


def alike(one: Any, two: Any, other: Any, again: Any, met: dict[tuple[int, ...], Any]) -> bool:
    """Whether ``one`` is what ``two`` is, in all that they hold, shown or not,
    and ``other``, which was made in the same way as ``one``, holds as much.

    What is made afresh each time may differ. There ``one`` is not what
    ``other`` is, nor is ``two`` what ``again`` is. ``met`` has those looked at
    so far, as an object may lead back to itself."""
    these = one, two, other, again
    key = tuple(map(id, these))
    if not of_one_kind(one, two) or not of_one_kind(other, one):
        return False
    if key in met or one is two is other:
        return True
    met[key] = these
    its, inner, others, agains = map(inside, these)
    if its is None or inner is None:
        return equal(one, two) or not (equal(one, other) or equal(two, again))
    return (
        its.keys() == inner.keys()
        and len(its) == len(others or ())
        and all(
            alike(its[k], item, (others or {}).get(k, its[k]), (agains or {}).get(k, item), met)
            for k, item in inner.items()
        )
    )


def of_one_kind(given: Any, default: Any) -> bool:
    """Whether ``given`` is of the class ``default`` is of. If that is plain
    data, such as 0 for a ``Decimal``, it can be of any: a type converts what
    it is given, but not what it has for a default."""
    return type(given) is type(default) or isinstance(default, (str, int, float, *_COLLECTIONS))


def inside(value: Any) -> dict[Any, Any] | None:
    """All that a value holds, shown or not: the items of a collection, or the
    attributes of an object. ``None`` for one that has none, or whose class
    says when two of them are equal."""
    if isinstance(value, (set, frozenset)):
        return {json.dumps(plain(Part(item), Room())): item for item in value}
    if isinstance(value, _COLLECTIONS):
        return dict(value) if isinstance(value, Mapping) else dict(enumerate(value))
    if declared(value) is None and type(value).__eq__ is not object.__eq__:
        return None
    state = object.__getstate__(value)
    held = state if isinstance(state, tuple) else (state,)
    found = {key: item for each in held if isinstance(each, dict) for key, item in each.items()}
    # Which fields of a Pydantic model were given is not a part of what it is.
    found.pop("__pydantic_fields_set__", None)
    return found or None


def equal(one: Any, two: Any) -> bool:
    """Whether two values that hold no others are equal; by their text, but for
    an address, if their class does not say, and as JSON data if ``two`` is that."""
    if isinstance(two, (str, int, float)):
        return same(plain(Part(one), Room()), two)
    if type(one).__eq__ is object.__eq__:
        return _ADDRESS.sub("", repr(one)) == _ADDRESS.sub("", repr(two))
    return bool(one == two)


def is_async_callable(fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)  # noqa: B004 - an instance's async __call__
    )


# -- results ----------------------------------------------------------------------


def render_result(value: Any) -> tuple[str, Any]:
    """``(text the model is shown, JSON-safe form)`` for a tool's return value.

    A string is sent as it is. Anything else is sent as JSON: dataclasses and
    objects with ``model_dump()`` are converted first, and what JSON cannot hold
    becomes text.
    """
    if isinstance(value, str):
        return value, value
    safe = to_jsonable(value)
    return json.dumps(safe, ensure_ascii=False, default=str), safe


def to_jsonable(value: Any, _depth: int = 0) -> Any:
    """``value`` as plain JSON data (dicts, lists, strings, numbers, booleans, ``None``)."""
    if _depth > 32:
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value, _depth + 1)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: to_jsonable(getattr(value, f.name), _depth + 1)
            for f in dataclasses.fields(value)
        }
    return structure_to_jsonable(value, _depth)


def structure_to_jsonable(value: Any, depth: int) -> Any:
    """A model (by ``model_dump()``), mapping or collection as JSON data; anything else as text."""
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        try:
            return to_jsonable(dump(mode="json"), depth + 1)
        except Exception:  # noqa: BLE001 - fall through to str()
            pass
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v, depth + 1) for v in value]
    return str(value)


__all__ = [
    "Tool",
    "ToolDefinitionError",
    "ToolFailed",
    "as_tool",
    "function_schema",
    "render_result",
    "to_jsonable",
    "tool",
    "validate",
]
