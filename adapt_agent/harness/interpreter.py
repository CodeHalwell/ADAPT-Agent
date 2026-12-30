"""A code interpreter: the model writes Python, and a sandbox runs it.

A :class:`CodeInterpreter` goes in an agent's ``tools`` beside its own tools::

    from adapt_agent.core import GovernanceGate, ToolPolicy
    from adapt_agent.harness import Agent, CodeInterpreter, tool

    @tool(read_only=True)
    def order_total(order_id: str) -> float:
        \"\"\"What an order came to, in pounds.\"\"\"
        return TOTALS[order_id]

    agent = Agent(
        model="anthropic",
        tools=[CodeInterpreter(tools=[order_total])],
        gate=GovernanceGate(tool_policy=ToolPolicy(allow=["run_code", "order_total"])),
    )

The model is offered one tool, ``run_code``. Its code can call the interpreter's
own ``tools`` as plain Python functions, so one call to the model can add up a
hundred orders without a hundred turns, and without the orders in the context.

The code runs in `Monty <https://github.com/pydantic/monty>`_, a Python
interpreter written in Rust. It is not CPython: it runs a subset of the
language, in a process of its own, with no third-party packages, files,
environment variables or network. The interpreter's ``tools`` are the only way
out of it.

**A call the code makes is a tool call like any other.** It passes the hooks,
the argument checks, the gate's checks of the call and of its result, and the
approver, under the tool's own name, and counts against ``max_tool_calls`` and
the budget. A call that is refused or fails raises ``RuntimeError`` in the code,
with the words the model would have been shown. It is recorded after the
``run_code`` call it came from, with that call's id before its own
(``"c1/1"``). The code cannot wait for a person, so under ``approve=DEFER`` a
call that needs approval is refused.

**What the code gives back is screened too**, tracebacks included, as it can put
together text that no single result held.

**One sandbox a run.** Variables last from one ``run_code`` call to the next, and
end with the run: the next run of a session, or a resumed one, starts afresh.
Code that runs out of time or memory loses them as well, and the model is told.

Monty is an optional extra (``pip install "adapt-agent[monty]"``), imported only
when a :class:`CodeInterpreter` is made.
"""

from __future__ import annotations

import builtins
import copy
import dataclasses
import datetime
import decimal
import functools
import importlib
import inspect
import json
import keyword
import pathlib
import typing
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any

from adapt_agent.exceptions import AdaptError
from adapt_agent.harness.sources import Listing, Opening, ToolSource, tool_offer, usable_name
from adapt_agent.harness.subagents import AgentTool
from adapt_agent.harness.tools import (
    Tool,
    ToolDefinitionError,
    ToolFailed,
    as_tool,
    hidden,
    render_result,
    resolve,
    signature_params,
    type_schema,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind

#: What the model is told about the tool, before the functions its code can call.
DESCRIPTION = """\
Run Python code in a sandbox. The result is what the code prints, then the value \
of its last expression. Use it for calculations, and to work through data without \
reading all of it: print only what you need.

The sandbox runs a subset of Python. It has json, re, math, datetime, statistics, \
collections, itertools and a few more standard modules, but no third-party \
packages, files or network. There is no yield or del, and a method of a built-in \
type can only be called, not passed on: write key=lambda k: d[k], not key=d.get. \
Variables last from one call to the next while you work on a request."""

#: What introduces the functions in the tool's description.
FUNCTIONS = """\
The code can call these functions by name, without importing or awaiting them, but \
not through map() or a key= argument. A call that fails raises RuntimeError."""

#: The first line of the result of code that raised an error.
ERROR_NOTE = "[the code raised an error]"

#: Comes before what code that raised an error had printed.
PRINTED_NOTE = "[it had printed]"

#: Ends the first result from a new sandbox that took the place of another.
RESTARTED_NOTE = "[the interpreter was restarted: variables from earlier calls are gone]"

#: The arguments of the tool: the code.
INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "The Python code to run."}},
    "required": ["code"],
    "additionalProperties": False,
}

#: The most characters read out of one value from the sandbox.
MAX_DATA = 1_000_000

#: What an item of a list or a dict counts as, in characters: reading one takes as long.
_ITEM = 10

#: How deep a value from the sandbox may nest.
MAX_DEPTH = 64

#: The most bits of an integer Python will write out (``sys.int_info``'s 4300 digits).
_MAX_BITS = 14_000

#: The values from the sandbox, other than plain data, that are read as their text.
_AS_TEXT = (
    datetime.date,
    datetime.time,
    datetime.timedelta,
    datetime.tzinfo,
    decimal.Decimal,
    pathlib.PurePath,
)

#: Runs one call the code makes: returns the tool's value, or raises ``ToolFailed``.
Caller = Callable[[Tool, dict[str, Any]], Awaitable[Any]]


class CodeInterpreterError(AdaptError):
    """The sandbox for a run could not be started."""


def sdk() -> Any:
    """Monty, checked to be a release the harness works with: 1.0 or later, as
    the ``monty`` extra asks. The 0.x releases answer calls in another way."""
    try:
        monty = importlib.import_module("pydantic_monty")
    except ImportError as exc:
        raise ImportError(
            'CodeInterpreter needs the "pydantic-monty" package: pip install "adapt-agent[monty]"'
        ) from exc
    version = str(getattr(monty, "__version__", "0"))
    if version.partition(".")[0] == "0":
        raise ImportError(
            'CodeInterpreter needs version 1 or later of the "pydantic-monty" package, but '
            f'{version} is installed: pip install "adapt-agent[monty]"'
        )
    return monty


@dataclasses.dataclass(eq=False)
class CodeInterpreter(ToolSource):
    """A tool that runs the model's Python in a sandbox: an item ``Agent(tools=...)`` takes.

    An agent keeps its own copy, so tuning one agent's leaves another's alone.

    Args:
        tools: What the code can call, each a
            :class:`~adapt_agent.harness.tools.Tool` or a plain function. The
            model sees them only in this tool's description: to offer one
            directly as well, give it to the agent too. Sub-agents, deferred
            tools, and sources such as an MCP server cannot be called from code.
        name: The name the model calls the interpreter by.
        description: What the model is told about it. A listing of ``tools`` is
            added to the end. Tunable as ``<agent>.<name>.description``, and
            each tool's own as ``<agent>.<name>.tool.<tool>.description``.
        max_seconds: How long the code of one call may run. The time its calls
            to ``tools`` take is not counted: they have their own ``timeout``,
            and the run's ``max_seconds`` bounds them all.
        max_memory_mb: The most memory the code may use, in megabytes.
        max_output_chars: The most the model is shown of what the code printed,
            of its last value, and of an error, each.

    Raises:
        ImportError: Monty is not installed.
        ToolDefinitionError: Code could not call one of ``tools``.
    """

    tools: Iterable[Tool | Callable[..., Any]] = ()
    _: dataclasses.KW_ONLY
    name: str = "run_code"
    description: str = dataclasses.field(default=DESCRIPTION, repr=False)
    max_seconds: float = 10.0
    max_memory_mb: int = 128
    max_output_chars: int = 20_000

    kind = "CodeInterpreter"
    noun = "code interpreter"

    def __post_init__(self) -> None:
        sdk()
        if not isinstance(self.name, str) or not usable_name(self.name):
            raise ValueError(f"name must be 1-64 letters, digits, '_' or '-', not {self.name!r}")
        check_text("description", self.description)
        for label in ("max_seconds", "max_memory_mb", "max_output_chars"):
            check_positive(label, getattr(self, label), whole=label != "max_seconds")
        #: The interpreter's own copies of its tools, by the name the code calls each by.
        self.functions: dict[str, Tool] = own_functions(self.tools)
        self.tools = tuple(self.functions.values())
        self.untrusted = any(each.untrusted for each in self.functions.values())

    def __copy__(self) -> CodeInterpreter:
        return dataclasses.replace(self)  # with copies of the tools too

    @property
    def prefix(self) -> str:
        """The name of its one tool."""
        return self.name

    def offers(self, name: str) -> bool:
        return name == self.name

    async def load(self, opening: Opening) -> Listing:
        """Its one tool, with a sandbox of its own that closes when the run's turns end.

        Raises:
            CodeInterpreterError: The sandbox could not be started.
        """
        try:
            pool = await opening.connections.enter_async_context(sdk().AsyncMonty(max_processes=1))
        except Exception as exc:  # noqa: BLE001 - named, chained, and raised
            raise CodeInterpreterError(
                f"the sandbox for {self.name!r} could not be started ({type(exc).__name__})"
            ) from exc
        sandbox = Sandbox(self, pool, restarted=opening.earlier is not None)
        opening.connections.push_async_callback(sandbox.close)
        offer = tool_offer(
            self.name,
            name=self.name,
            description=described(self.description, self.functions.values()),
            input_schema=INPUT_SCHEMA,
            build=functools.partial(self._tool, sandbox),
            screened=False,  # all of it is the user's own text
        )
        return Listing([offer])

    def _tool(self, sandbox: Sandbox, shown: Mapping[str, Any]) -> CodeTool:
        return CodeTool(
            fn=outside_a_run,
            name=shown["name"],
            description=shown["description"],
            input_schema=copy.deepcopy(INPUT_SCHEMA),
            untrusted=self.untrusted,
            read_only=all(each.read_only for each in self.functions.values()),
            sandbox=sandbox,
        )

    def parameters(self, prefix: str) -> list[Parameter]:
        """``<prefix>.description``, and ``<prefix>.tool.<tool>.description`` for each tool."""
        return [
            description_parameter(self, f"{prefix}.description"),
            *(
                description_parameter(each, f"{prefix}.tool.{name}.description")
                for name, each in self.functions.items()
            ),
        ]


@dataclasses.dataclass(eq=False)
class CodeTool(Tool):
    """The tool a :class:`CodeInterpreter` offers a run. The loop runs it, as
    it alone can check the calls the code makes. Internal."""

    sandbox: Any = dataclasses.field(default=None, repr=False)


def outside_a_run(code: str) -> str:
    raise RuntimeError(
        "a code interpreter runs only as a tool of a harness Agent, whose gate checks the "
        "calls the code makes"
    )


# -- the interpreter's settings -----------------------------------------------------


def check_text(label: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def check_positive(label: str, value: Any, *, whole: bool) -> None:
    kinds = int if whole else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not value > 0:
        kind = "integer" if whole else "number"
        raise ValueError(f"{label} must be a positive {kind}, not {value!r}")


def own_functions(tools: Iterable[Tool | Callable[..., Any]]) -> dict[str, Tool]:
    """Copies of ``tools``, by name, once each is known to be one code can call."""
    functions: dict[str, Tool] = {}
    for item in tools:
        if isinstance(item, ToolSource):
            raise ToolDefinitionError(
                f"code cannot call the tools of a {item.kind}; give it to the agent instead"
            )
        each = as_tool(item).copy()
        problem = uncallable(each)
        if problem:
            raise ToolDefinitionError(f"code cannot call the tool {each.name!r}: {problem}")
        if each.name in functions:
            raise ValueError(f"two of the interpreter's tools are named {each.name!r}")
        functions[each.name] = each
    return functions


def uncallable(tool: Tool) -> str | None:
    """Why the code in a sandbox could not call ``tool``, if it could not."""
    if not tool.name.isidentifier() or keyword.iskeyword(tool.name):
        return "its name is not one a Python function can have"
    if hasattr(builtins, tool.name):
        return "Python has a built-in function of that name"
    if isinstance(tool, AgentTool):
        return "it is a sub-agent"
    if tool.deferred:
        return "it is deferred, and the code cannot wait for its result"
    if not tool.enabled:
        return "it has enabled=False, and an interpreter has no pool to keep it in"
    return None


def description_parameter(holder: CodeInterpreter | Tool, label: str) -> Parameter:
    def set_value(value: Any) -> None:
        holder.description = check_text(label, value)

    return Parameter(
        name=label,
        kind=ParameterKind.PROMPT,
        value=holder.description,
        getter=lambda: holder.description,
        setter=set_value,
        metadata={"source": "attr:description"},
    )


# -- the sandbox --------------------------------------------------------------------


class Sandbox:
    """One run's Python session. Internal.

    A session that ran out of time or memory, crashed, or was left part-way
    through some code cannot be used again, so another takes its place, and the
    next result says so.
    """

    def __init__(self, source: CodeInterpreter, pool: Any, *, restarted: bool):
        self._monty = sdk()
        self._pool = pool
        self._functions = source.functions
        self._limit = source.max_output_chars
        self._limits = {
            "max_feed_duration_secs": float(source.max_seconds),
            "max_memory": source.max_memory_mb * 1_000_000,
        }
        self._session: Any = None
        self._restarted = restarted

    async def run(self, code: str, call: Caller) -> str:
        """Run ``code`` and return what the model is shown of it.

        An error in the code is part of that, not an error of the tool's: the
        gate has to screen it, as the code chose what it says.
        """
        monty = self._monty
        printed = Printed(self._limit)
        try:
            value = await self._feed(code, printed, call)
            parts = [printed.text, cut(as_text(value), self._limit)]
        except (monty.MontyRuntimeError, monty.MontySyntaxError) as exc:
            parts = [ERROR_NOTE, cut(exc.display().rstrip(), self._limit)]
            parts += [PRINTED_NOTE, printed.text] if printed.text else []
        except monty.MontyError as exc:
            parts = [ERROR_NOTE, f"The interpreter stopped ({type(exc).__name__})."]
        if self._restarted:
            parts.append(RESTARTED_NOTE)
            self._restarted = False
        return "\n".join(part for part in parts if part)

    async def close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            await session.__aexit__(None, None, None)

    async def _feed(self, code: str, printed: Printed, call: Caller) -> Any:
        """The value of ``code``'s last expression. The session is given up if
        the code ended in any way that leaves it unusable, a cancelled run or a
        block by the gate included."""
        monty = self._monty
        if self._session is None:
            self._session = await self._new_session()
        try:
            state = await self._session.feed_start(code, print_callback=printed)
            while not isinstance(state, monty.MontyComplete):
                state = await self._step(state, call)
            return state.output
        except (monty.MontyRuntimeError, monty.MontySyntaxError) as exc:
            if isinstance(exc.exception(), (TimeoutError, MemoryError)):
                await self._give_up()
            raise
        except BaseException:
            await self._give_up()
            raise

    async def _new_session(self) -> Any:
        session = self._pool.checkout(limits=self._limits, os_policy={"sleep": "zero"})
        await session.__aenter__()
        return session

    async def _give_up(self) -> None:
        self._restarted = True
        await self.close()

    async def _step(self, state: Any, call: Caller) -> Any:
        """Answer what the code is waiting for, and run it on to the next such place."""
        if isinstance(state, self._monty.AsyncNameLookupSnapshot):
            name = state.variable_name
            if name in self._functions:
                return await state.resume(value=reference(name))
            return await state.resume()  # a NameError
        if state.is_os_function:
            return await state.resume_auto()  # refused: there are no files to open, say
        answer = await self._answer(state, call)
        if not state.allow_eager_await:
            return await state.resume(answer)
        waiting = await state.resume({"future": ...})  # the code awaits the call
        return await waiting.resume({state.call_id: answer})

    async def _answer(self, state: Any, call: Caller) -> dict[str, Any]:
        """What a call the code makes comes to: a value, or an error to raise in the code."""
        name = state.function_name
        tool = self._functions.get(name)
        if tool is None:
            return raising("NameError", f"name {name!r} is not defined")
        try:
            arguments = named_arguments(tool, state.args, state.kwargs)
        except (TypeError, ValueError) as exc:
            return raising(type(exc).__name__, str(exc))
        try:
            value = await call(tool, arguments)
        except ToolFailed as failure:
            return raising("RuntimeError", str(failure))
        return {"return_value": sendable(value)}


class Printed:
    """What some code prints, kept up to ``limit`` characters: a loop can print gigabytes."""

    def __init__(self, limit: int):
        self._limit = limit
        self._kept = ""
        self._length = 0

    def __call__(self, stream: str, text: str) -> None:
        self._length += len(text)
        if len(self._kept) < self._limit:
            self._kept += text[: self._limit - len(self._kept)]

    @property
    def text(self) -> str:
        kept = self._kept.rstrip("\n")
        return kept if self._length <= self._limit else truncated(kept, self._length)


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else truncated(text[:limit], len(text))


def truncated(kept: str, length: int) -> str:
    return f"{kept}\n[truncated: {len(kept)} of {length} characters shown]"


def raising(kind: str, message: str) -> dict[str, Any]:
    """The answer to a call that raises an error in the code."""
    return {"exc_type": kind, "message": message}


def reference(name: str) -> Callable[..., Any]:
    """Stands for a function the code names without calling it there and then
    (``f = order_total``). Monty reads only its name; the call comes later."""

    def function(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    function.__name__ = name
    return function


# -- values, in and out of the sandbox ----------------------------------------------


def sendable(value: Any) -> Any:
    """A tool's value as the JSON data the gate screened, which any sandbox can take."""
    text = json.dumps(render_result(value)[1], ensure_ascii=False, default=str)
    return json.loads(text.encode("utf-8", "replace"))


def named_arguments(tool: Tool, args: Sequence[Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of a call as the code wrote it, by name, as JSON data.

    Raises:
        TypeError: An argument has no name, or is given twice.
        ValueError: One is too big.
    """
    names = list(tool.input_schema.get("properties") or {})
    if len(args) > len(names):
        raise TypeError(f"{tool.name}() takes {len(names)} arguments but {len(args)} were given")
    named = dict(zip(names, args, strict=False))
    twice = sorted(named.keys() & kwargs.keys())
    if twice:
        raise TypeError(f"{tool.name}() got multiple values for argument {twice[0]!r}")
    given: dict[str, Any] = plain({**named, **kwargs})
    return given


def as_text(value: Any) -> str:
    """The value of some code's last expression as the model is shown it: text
    as it is, ``None`` as nothing, and anything else as JSON."""
    if value is None:
        return ""
    try:
        shown = plain(value)
    except ValueError as exc:
        return f"[{exc}]"
    return shown if isinstance(shown, str) else json.dumps(shown, ensure_ascii=False)


def plain(value: Any) -> Any:
    """``value``, from the sandbox, as plain JSON data.

    The code can build a list of a few items that stands for more of them than
    there are atoms, by putting one list in another ten times over, thirty deep.
    So what is read is counted as it is read, and a value that is too big is
    refused rather than written out.

    Raises:
        ValueError: It holds more than :data:`MAX_DATA` characters (an item
            counts as ten, and an integer as its digits too), nests deeper than :data:`MAX_DEPTH`, or has too
            long an integer.
    """
    return Reader().read(value)


class Reader:
    """One reading of a value from the sandbox (see :func:`plain`)."""

    def __init__(self) -> None:
        self._left = MAX_DATA

    def read(self, value: Any, depth: int = 0) -> Any:
        if depth > MAX_DEPTH:
            raise ValueError("the value nests too deeply to read")
        if isinstance(value, Mapping):
            self._count(_ITEM * len(value))
            return {self._key(key): self.read(item, depth + 1) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            self._count(_ITEM * len(value))
            return [self.read(item, depth + 1) for item in value]
        attributes = getattr(value, "attributes", None)
        if isinstance(attributes, Mapping):  # an instance of a class the code defined
            return self.read(attributes, depth + 1)
        return self._scalar(value)

    def _key(self, key: Any) -> str:
        found = self._scalar(key)
        return found if isinstance(found, str) else json.dumps(found)

    def _scalar(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, float)):
            return value
        if isinstance(value, int):
            if value.bit_length() > _MAX_BITS:
                raise ValueError("the value has an integer too long to read")
            self._count(value.bit_length() // 3)  # no fewer than its digits, bar the first
            return value
        text = scalar_text(value)
        self._count(len(text))
        return text

    def _count(self, size: int) -> None:
        self._left -= size
        if self._left < 0:
            raise ValueError("the value is too big to read: use less of it")


def scalar_text(value: Any) -> str:
    """The text of a value that is not a number or a container. One of a kind
    not known here is only named, since its own text could be any size."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return str(value) if isinstance(value, _AS_TEXT) else f"<{type(value).__name__}>"


# -- what the model is told -----------------------------------------------------------


def described(text: str, functions: Iterable[Tool]) -> str:
    """The interpreter's description: ``text``, then each function its code can
    call, as a Python stub."""
    stubs = [stub(each) for each in functions]
    return "\n\n".join([text, FUNCTIONS, *stubs]) if stubs else text


def stub(tool: Tool) -> str:
    """``tool`` as the start of a Python function: its signature, and a
    docstring with its description and its parameters'."""
    schema = tool.input_schema
    required = set(schema.get("required") or ())
    defaults = {name: param.default for name, param in signature_params(tool.fn).items()}
    listed: list[str] = []
    notes: list[str] = []
    for name, field in (schema.get("properties") or {}).items():
        default = "" if name in required else f" = {default_text(name, defaults.get(name, ...))}"
        listed.append(f"{name}: {hint(field, schema)}{default}")
        if isinstance(field, Mapping) and field.get("description"):
            notes.append(f"{name}: {field['description']}")
    if schema.get("additionalProperties", True) is not False:
        listed.append("**kwargs")
    returns = return_hint(tool.fn)
    arrow = f" -> {returns}" if returns else ""
    doc = "\n\n".join(part for part in (tool.description, "\n".join(notes)) if part)
    body = "\n".join(f"    {line}".rstrip() for line in f'"""{doc}"""'.splitlines())
    return f"def {tool.name}({', '.join(listed)}){arrow}:\n{body}"


def default_text(name: str, default: Any) -> str:
    """``default`` as the signature shows it; not one that looks like a secret."""
    simple = default is None or isinstance(default, (str, int, float))
    return repr(default) if simple and not hidden(name, default) else "..."


def return_hint(fn: Callable[..., Any]) -> str | None:
    """What ``fn`` says it returns, as the code gets it (a dataclass as a dict);
    ``None`` if it does not say, or that has no JSON form."""
    target = fn if inspect.isroutine(fn) else type(fn).__call__
    defs: dict[str, Any] = {}
    try:
        returned = typing.get_type_hints(target, include_extras=True)["return"]
        schema = type_schema(returned, defs, "plain", set())
    except Exception:  # noqa: BLE001 - the signature then leaves it out
        return None
    return hint(schema, {"$defs": defs})


#: The Python type of each JSON Schema type that has no parts.
_HINTS = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "null": "None",
}


def hint(schema: Any, whole: Mapping[str, Any], depth: int = 0) -> str:
    """A JSON Schema as a type hint, for a model to read. ``whole`` is the
    schema a ``$ref`` points into."""
    if not isinstance(schema, Mapping) or not schema or depth > 8:
        return "Any"
    if isinstance(schema.get("$ref"), str):
        return hint(resolve(whole, schema["$ref"]), whole, depth + 1)
    if "enum" in schema:
        return f"Literal[{', '.join(repr(value) for value in schema['enum'])}]"
    forms = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(forms, list):
        return " | ".join(dict.fromkeys(hint(form, whole, depth + 1) for form in forms))
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(_HINTS.get(str(each), str(each)) for each in kind)
    if kind == "array":
        items = schema.get("items")
        return f"list[{hint(items, whole, depth + 1)}]" if items else "list"
    if kind == "object":
        return object_hint(schema, whole, depth)
    return _HINTS.get(str(kind), "Any")


def object_hint(schema: Mapping[str, Any], whole: Mapping[str, Any], depth: int) -> str:
    """``{'id': str, 'note'?: str}`` for an object with known fields, else ``dict[str, ...]``."""
    fields = schema.get("properties")
    if isinstance(fields, Mapping) and fields:
        required = set(schema.get("required") or ())
        shown = (
            f"{name!r}{'' if name in required else '?'}: {hint(field, whole, depth + 1)}"
            for name, field in fields.items()
        )
        return "{" + ", ".join(shown) + "}"
    values = schema.get("additionalProperties")
    return f"dict[str, {hint(values, whole, depth + 1)}]" if isinstance(values, Mapping) else "dict"


__all__ = [
    "ERROR_NOTE",
    "PRINTED_NOTE",
    "RESTARTED_NOTE",
    "CodeInterpreter",
    "CodeInterpreterError",
    "CodeTool",
]
