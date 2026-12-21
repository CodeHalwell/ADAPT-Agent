"""MCP toolsets: tools from a Model Context Protocol server, under the gate.

An :class:`MCPServer` goes in an agent's ``tools`` beside its own tools::

    from adapt_agent.core import GovernanceGate, ToolPolicy
    from adapt_agent.harness import Agent, MCPServer

    files = MCPServer.stdio(
        "npx", ["-y", "@modelcontextprotocol/server-filesystem", "/srv/docs"],
        name="files",
        tools=["read_text_file", "list_directory"],
    )
    agent = Agent(
        model="anthropic",
        tools=[files],
        gate=GovernanceGate(tool_policy=ToolPolicy(allow=["mcp__files__*"])),
    )

At the start of each run, after the gate has screened the input, the harness
connects to each server, lists its tools once, and offers each as a tool named
``mcp__<server>__<tool>``, so :class:`~adapt_agent.core.ToolPolicy` globs such
as ``"mcp__files__*"`` apply. The tool set is then fixed for the run. The
connection closes when the run ends, however it ends.

**A server's tools are untrusted input.** Before a tool is offered, the gate's
input check screens what the model would read about it: its name, its
description and its input schema. A tool the check blocks is left out of the
run (with ``on_block="raise"`` the run ends instead), logged, and recorded in
:attr:`RunResult.decisions <adapt_agent.harness.result.RunResult.decisions>` as
a verdict with ``phase="description"``. A report-only gate keeps the tool and
records what it found. Each call then passes the same checks as any other tool
call: the arguments are validated against the server's schema and checked by
the gate before they are sent, and the result is screened before the model
sees it. MCP tools are marked ``untrusted=True`` by default.

An agent's parameters never connect to a server, so they know its tools only by
its allowlist. For a server given one, ``<name>.tools`` can switch off the tools
it names (a tool switched off is not offered, and a call to it is refused as a
call to an unknown tool), and ``<name>.tool.mcp__<server>__<tool>.description``
sets the description offered for one. That text is applied when the tools load
at a run's start, once the gate has screened the server's own.

A result is shown to the model as text. Text blocks are passed on as they are;
images, audio and binary resources are described by their type and size, never
sent as data; an embedded text resource is shown with its URI; and a result the
server marks as an error says so in its first line.

The MCP SDK is an optional extra (``pip install "adapt-agent[mcp]"``), imported
only when an :class:`MCPServer` is made.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import importlib.metadata
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any

from adapt_agent.core.governance import ALLOW, BLOCK, GovernanceGate, ToolDecision
from adapt_agent.exceptions import AdaptError, SecurityBlockedError
from adapt_agent.harness.result import GateVerdict
from adapt_agent.harness.tools import Tool, to_jsonable

logger = logging.getLogger(__name__)

#: What every MCP tool's name starts with: ``mcp__<server>__<tool>``.
PREFIX = "mcp__"

#: A server's name, with single underscores only, so ``mcp__<server>__<tool>`` splits one way.
_SERVER_NAME = re.compile(r"^[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*$")

#: A harness tool name (see :class:`~adapt_agent.harness.tools.Tool`).
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Most pages of tools read from one server before the listing is refused.
_MAX_PAGES = 100

#: The MCP SDK's own HTTP timeouts; reads get longer, as a server may hold a stream open.
_HTTP_TIMEOUT = 30.0
_HTTP_READ_TIMEOUT = 300.0

#: Returns an async context manager that yields a connected client (see :class:`MCPServer`).
Connector = Callable[[], AbstractAsyncContextManager[Any]]


class MCPServerError(AdaptError):
    """An MCP server could not be reached, or would not list its tools."""


def import_sdk(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            'MCPServer needs the MCP SDK, the "mcp" package: pip install "adapt-agent[mcp]"'
        ) from exc


def sdk() -> Any:
    """The MCP SDK's top-level module, checked to be a version the harness
    works with: 2 or later, as the ``mcp`` extra asks (``mcp.Client`` arrived
    in 2.0). Another package can bring an older one into the environment, and
    without this check it would surface as a failed connection."""
    mcp = import_sdk("mcp")
    if not hasattr(mcp, "Client"):
        try:
            installed = f"version {importlib.metadata.version('mcp')} is"
        except importlib.metadata.PackageNotFoundError:
            installed = "an older version is"
        raise ImportError(
            'MCPServer needs version 2 or later of the MCP SDK, the "mcp" package, but '
            f'{installed} installed: pip install "adapt-agent[mcp]"'
        )
    return mcp


@dataclasses.dataclass(frozen=True, eq=False)
class MCPServer:
    """An MCP server whose tools an :class:`~adapt_agent.harness.Agent` may use.

    Usually made with :meth:`stdio` or :meth:`http`. Construct one directly to
    connect another way: ``connect`` is called at the start of each run and
    returns an async context manager that yields a connected client (an
    ``mcp.Client``, or anything with its ``list_tools(cursor=...)`` and
    ``call_tool(name, arguments)``).

    Args:
        name: The server's name, the middle of each tool's name
            (``mcp__<name>__<tool>``): letters, digits and ``-``, with single
            underscores between them.
        connect: See above.
        tools: The server's own tool names that the agent may use (an
            allowlist); ``None`` for all of them.
        timeout: Seconds each tool call may take (see
            :class:`~adapt_agent.harness.tools.Tool`).
        untrusted: Mark the tools' results as untrusted. ``True`` by default:
            the server, not your code, decides what they say.
        transport: A label for the transport, shown in ``repr``.
    """

    name: str
    connect: Connector = dataclasses.field(repr=False)
    tools: tuple[str, ...] | None = None
    timeout: float | None = None
    untrusted: bool = True
    transport: str = "custom"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _SERVER_NAME.match(self.name):
            raise ValueError(
                f"MCP server name {self.name!r} must be letters, digits and '-', with single "
                "underscores between them"
            )
        if not callable(self.connect):
            raise TypeError("connect must be a callable returning an async context manager")
        if self.tools is not None:
            if isinstance(self.tools, str) or not all(isinstance(t, str) for t in self.tools):
                raise TypeError("tools must be a list of the server's tool names")
            object.__setattr__(self, "tools", tuple(dict.fromkeys(self.tools)))
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not self.timeout > 0
        ):
            raise ValueError(f"timeout must be a positive number, not {self.timeout!r}")

    def __repr__(self) -> str:
        # Never the command, URL, environment or headers: they can hold credentials.
        allowed = "" if self.tools is None else f", tools={list(self.tools)!r}"
        return f"MCPServer(name={self.name!r}, transport={self.transport!r}{allowed})"

    @classmethod
    def stdio(
        cls,
        command: str,
        args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        *,
        name: str,
        tools: Iterable[str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        untrusted: bool = True,
    ) -> MCPServer:
        """A server the harness starts as a subprocess and talks to over its
        standard input and output. Each run starts its own process, and stops
        it when the run ends.

        Args:
            command: The program to run.
            args: Its arguments.
            env: Environment variables for the server. The MCP SDK adds a few
                basics (such as ``PATH`` and ``HOME``); the rest of your
                environment is not passed on.
            name: See :class:`MCPServer`.
            tools: See :class:`MCPServer`.
            cwd: The server's working directory.
            timeout: See :class:`MCPServer`.
            untrusted: See :class:`MCPServer`.

        Raises:
            ImportError: The MCP SDK is not installed, or is older than
                version 2.
        """
        sdk()
        argv = [str(arg) for arg in args]
        environment = None if env is None else {str(k): str(v) for k, v in env.items()}

        def connect() -> AbstractAsyncContextManager[Any]:
            mcp = sdk()
            stdio = import_sdk("mcp.client.stdio")
            params = mcp.StdioServerParameters(command=command, args=argv, env=environment, cwd=cwd)
            return mcp.Client(stdio.stdio_client(params), cache=None)  # type: ignore[no-any-return]

        return cls(
            name=name,
            connect=connect,
            tools=None if tools is None else tuple(tools),
            timeout=timeout,
            untrusted=untrusted,
            transport="stdio",
        )

    @classmethod
    def http(
        cls,
        url: str,
        headers: Mapping[str, str] | None = None,
        *,
        name: str,
        tools: Iterable[str] | None = None,
        timeout: float | None = None,
        untrusted: bool = True,
    ) -> MCPServer:
        """A server reached over streamable HTTP. Each run opens its own
        connection, and closes it when the run ends.

        Args:
            url: The server's MCP endpoint, such as ``"https://example.com/mcp"``.
            headers: HTTP headers sent with every request (an
                ``Authorization`` header, say).
            name: See :class:`MCPServer`.
            tools: See :class:`MCPServer`.
            timeout: See :class:`MCPServer`.
            untrusted: See :class:`MCPServer`.

        Raises:
            ImportError: The MCP SDK is not installed, or is older than
                version 2.
        """
        sdk()
        if not isinstance(url, str) or not url:
            raise ValueError("url must be a non-empty string")
        sent = {str(k): str(v) for k, v in (headers or {}).items()}

        @contextlib.asynccontextmanager
        async def connect() -> AsyncIterator[Any]:
            mcp = sdk()
            httpx2 = import_sdk("httpx2")
            transport = import_sdk("mcp.client.streamable_http")
            timeouts = httpx2.Timeout(_HTTP_TIMEOUT, read=_HTTP_READ_TIMEOUT)
            async with httpx2.AsyncClient(headers=sent, timeout=timeouts) as http:
                stream = transport.streamable_http_client(url, http_client=http)
                async with mcp.Client(stream, cache=None) as client:
                    yield client

        return cls(
            name=name,
            connect=connect,
            tools=None if tools is None else tuple(tools),
            timeout=timeout,
            untrusted=untrusted,
            transport="http",
        )

    async def list_tools(self, *, gate: GovernanceGate | None = None) -> list[Tool]:
        """The tools a run would be offered, without running an agent.

        Connects, lists the server's tools, applies the allowlist, screens each
        tool with ``gate``'s input check exactly as a run does (a tool it blocks
        is left out), and disconnects. The tools are for inspection: their
        names, descriptions and schemas. Calling one raises, as its connection
        has closed.

        Args:
            gate: The gate to screen with, normally the agent's. Without one, a
                gate with no controls is used and every tool is kept.
        """
        screen = gate if gate is not None else GovernanceGate()
        async with connections() as stack:
            tools, _ = await open_toolsets([self], stack, screen, taken=())
        return tools


@contextlib.asynccontextmanager
async def connections(label: str = "") -> AsyncIterator[contextlib.AsyncExitStack]:
    """An exit stack for MCP connections that closes them however the block ends.

    They are closed as if nothing had gone wrong, so an error raised in the
    block comes out as it is: closed with it, the MCP SDK's task groups would
    wrap it in an exception group. A connection that fails to close is logged,
    not raised, so it never hides the block's own error or result.
    """
    stack = contextlib.AsyncExitStack()
    try:
        yield stack
    finally:
        try:
            await stack.aclose()
        except Exception as exc:  # noqa: BLE001 - logged; the block's outcome stands
            logger.warning(
                "%sclosing an MCP connection failed (%s)", who(label), type(exc).__name__
            )


async def open_toolsets(
    servers: Sequence[MCPServer],
    stack: contextlib.AsyncExitStack,
    gate: GovernanceGate,
    *,
    taken: Collection[str],
    on_block: str = "continue",
) -> tuple[list[Tool], list[GateVerdict]]:
    """Connect to ``servers`` and load their tools, for one run.

    Each connection is entered on ``stack``, so it closes when the stack does.
    Returns the tools to offer, in the servers' order, and the gate's verdicts
    on the descriptions it found something in. A tool whose name is ``taken``
    (or is already another MCP tool's) is left out.

    Raises:
        MCPServerError: A server could not be reached or would not list its tools.
        SecurityBlockedError: The gate blocked a description and ``on_block``
            is ``"raise"``.
    """
    agent = str(getattr(gate, "agent_id", "") or "")
    names = set(taken)
    tools: list[Tool] = []
    verdicts: list[GateVerdict] = []
    for server in servers:
        link = await connect(server, stack)
        listed = await listing(server, link.client)
        loaded, found = await load_listed(server, link, listed, gate, names, on_block, agent)
        tools.extend(loaded)
        verdicts.extend(found)
        warn_missing(server, listed, agent)
    return tools, verdicts


async def load_listed(
    server: MCPServer,
    link: _Link,
    listed: list[Any],
    gate: GovernanceGate,
    names: set[str],
    on_block: str,
    agent: str,
) -> tuple[list[Tool], list[GateVerdict]]:
    """The tools to offer from one server's listing, with the gate's verdicts.

    Each tool loaded has its name added to ``names``, so no later tool takes it.
    """
    tools: list[Tool] = []
    verdicts: list[GateVerdict] = []
    for item in listed:
        mcp_name = listed_name(item)
        if mcp_name is None:
            continue
        if server.tools is not None and mcp_name not in server.tools:
            continue  # not on the allowlist
        loaded, verdict = await load(server, link, item, mcp_name, gate, names, on_block, agent)
        if verdict is not None:
            verdicts.append(verdict)
        if loaded is not None:
            names.add(loaded.name)
            tools.append(loaded)
    return tools, verdicts


def listed_name(item: Any) -> str | None:
    """The server's own name for a listed tool; ``None`` if it gave none."""
    name = field(item, "name")
    return name if isinstance(name, str) else None


def warn_missing(server: MCPServer, listed: list[Any], agent: str) -> None:
    """Log the names on ``server``'s allowlist that it did not list."""
    seen = {listed_name(item) for item in listed}
    missing = [t for t in server.tools or () if t not in seen]
    if missing:
        logger.warning(
            "%sMCP server %r has no tools named %s; check its tools= list",
            who(agent),
            server.name,
            ", ".join(repr(t) for t in missing),
        )


def tool_name(server: str, tool: str) -> str:
    """The name a run offers ``server``'s tool ``tool`` under:
    ``mcp__<server>__<tool>``, with each character a tool name cannot hold
    made ``_``. Known without connecting, so an agent can name the tools on a
    server's allowlist before any run."""
    return PREFIX + server + "__" + re.sub(r"[^A-Za-z0-9_-]", "_", tool)


def usable_name(name: str) -> bool:
    """Whether ``name`` can be a tool's name (at most 64 letters, digits, ``_``
    or ``-``); a run leaves out an MCP tool whose name cannot."""
    return bool(_TOOL_NAME.match(name))


class _Link:
    """A server's client for one run; ``None`` once the connection has closed."""

    def __init__(self, server: str, client: Any):
        self.server = server
        self.client: Any = client

    def close(self) -> None:
        self.client = None


async def connect(server: MCPServer, stack: contextlib.AsyncExitStack) -> _Link:
    try:
        client = await stack.enter_async_context(server.connect())
    except Exception as exc:  # noqa: BLE001 - named, chained, and raised
        raise MCPServerError(
            f"could not connect to MCP server {server.name!r} ({type(exc).__name__})"
        ) from exc
    link = _Link(server.name, client)
    stack.callback(link.close)  # runs before the connection itself closes
    return link


async def listing(server: MCPServer, client: Any) -> list[Any]:
    """Every tool the server lists, across its pages."""
    listed: list[Any] = []
    cursor: str | None = None
    try:
        for _ in range(_MAX_PAGES):
            page = await client.list_tools(cursor=cursor)
            listed.extend(field(page, "tools") or ())
            cursor = field(page, "next_cursor", "nextCursor")
            if not cursor:
                return listed
    except Exception as exc:  # noqa: BLE001 - named, chained, and raised
        raise MCPServerError(
            f"MCP server {server.name!r} would not list its tools ({type(exc).__name__})"
        ) from exc
    raise MCPServerError(f"MCP server {server.name!r} listed more than {_MAX_PAGES} pages of tools")


async def load(
    server: MCPServer,
    link: _Link,
    item: Any,
    mcp_name: str,
    gate: GovernanceGate,
    names: Collection[str],
    on_block: str,
    agent: str,
) -> tuple[Tool | None, GateVerdict | None]:
    """One listed tool: the :class:`Tool` to offer (``None`` to leave it out),
    and the gate's verdict on it when the screen found something."""
    name = tool_name(server.name, mcp_name)
    why = ""
    schema = field(item, "input_schema", "inputSchema")
    if not _TOOL_NAME.match(name):
        why = f"{name!r} is not a usable tool name (at most 64 letters, digits, '_' or '-')"
    elif name in names:
        why = f"the name {name!r} is already taken"
    elif not isinstance(schema, Mapping):
        why = "it has no input schema"
    if why:
        logger.warning(
            "%sleft out MCP tool %r of server %r: %s", who(agent), mcp_name, server.name, why
        )
        return None, None
    description = field(item, "description")
    # What the model would read about the tool. The server wrote all of it.
    shown = {
        "name": name,
        "description": description if isinstance(description, str) else "",
        "input_schema": to_jsonable(schema),
    }
    try:
        threats = await gate.areview_input(shown)
    except SecurityBlockedError as exc:
        if on_block == "raise":
            raise
        found = tuple(dict.fromkeys(exc.threats))
        logger.warning(
            "%sleft out MCP tool %r: the gate blocked its description (%s)",
            who(agent),
            name,
            ", ".join(found) or "blocked",
        )
        return None, GateVerdict(
            "description", "", ToolDecision(BLOCK, name, found, agent_id=agent)
        )
    verdict = None
    if threats:  # a report-only gate: the tool is kept, and what it found recorded
        found = tuple(dict.fromkeys(threats))
        verdict = GateVerdict(
            "description", "", ToolDecision(ALLOW, name, found, report_only=True, agent_id=agent)
        )
    return tool(server, link, mcp_name, shown), verdict


def tool(server: MCPServer, link: _Link, mcp_name: str, shown: Mapping[str, Any]) -> Tool:
    """The :class:`Tool` that calls ``mcp_name`` on the server, offered with
    the name, description and schema the gate screened."""

    async def call(**arguments: Any) -> str:
        client = link.client
        if client is None:
            raise MCPServerError(
                f"the connection to MCP server {link.server!r} has closed; a run connects "
                "at its start"
            )
        return render_result(await client.call_tool(mcp_name, arguments))

    return Tool(
        fn=call,
        name=shown["name"],
        description=shown["description"],
        input_schema=copy.deepcopy(dict(shown["input_schema"])),
        timeout=server.timeout,
        untrusted=server.untrusted,
    )


# -- results ----------------------------------------------------------------------


#: The first line of a result the server marked as an error.
ERROR_NOTE = "[the MCP tool reported an error]"


def render_result(result: Any) -> str:
    """An MCP ``CallToolResult`` as the text the model is shown.

    Text blocks are passed on as they are. Images, audio and binary resources
    are described by type and size, never passed on as data. An embedded text
    resource is shown with its URI, and a resource link by its name and URI.
    With no content blocks, the structured content is shown as JSON. A result
    the server marked as an error starts with :data:`ERROR_NOTE`.
    """
    parts = [render_block(block) for block in field(result, "content") or ()]
    text = "\n".join(part for part in parts if part)
    if not text:
        structured = field(result, "structured_content", "structuredContent")
        if structured is not None:
            text = json.dumps(to_jsonable(structured), ensure_ascii=False)
    if field(result, "is_error", "isError") is True:
        return f"{ERROR_NOTE}\n{text}" if text else ERROR_NOTE
    return text


def render_block(block: Any) -> str:
    kind = field(block, "type")
    if kind == "text":
        text = field(block, "text")
        return text if isinstance(text, str) else ""
    if kind in ("image", "audio"):
        mime = field(block, "mime_type", "mimeType") or "unknown type"
        return f"[{kind}: {mime}, {decoded_size(field(block, 'data'))} bytes, not shown]"
    if kind == "resource":
        return render_resource(field(block, "resource"))
    if kind == "resource_link":
        label = field(block, "name") or ""
        return f"[resource link: {label} {field(block, 'uri') or '(no uri)'}]".replace("  ", " ")
    return f"[{kind if isinstance(kind, str) else 'unknown'} content, not shown]"


def render_resource(resource: Any) -> str:
    """An embedded resource: its text with its URI, or a blob described by type and size."""
    uri = field(resource, "uri") or "(no uri)"
    mime = field(resource, "mime_type", "mimeType")
    text = field(resource, "text")
    if isinstance(text, str):
        return f"[resource {uri}" + (f" ({mime})" if mime else "") + f"]\n{text}"
    size = decoded_size(field(resource, "blob"))
    return f"[resource {uri}: {mime or 'unknown type'}, {size} bytes, not shown]"


def decoded_size(data: Any) -> int:
    """The size in bytes of base64 ``data``, without decoding it."""
    if not isinstance(data, str):
        return 0
    return len("".join(data.split()).rstrip("=")) * 3 // 4


def field(obj: Any, *names: str) -> Any:
    """The first of ``names`` ``obj`` has, as an attribute or a key; ``None`` if none.

    MCP SDK 2 spells fields in snake case and 1 in camel case, so both are
    listed where they differ.
    """
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj:
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
    return None


def who(agent: str) -> str:
    return f"{agent}: " if agent else ""


__all__ = [
    "ERROR_NOTE",
    "PREFIX",
    "Connector",
    "MCPServer",
    "MCPServerError",
    "connections",
    "open_toolsets",
    "render_result",
    "tool_name",
    "usable_name",
]
