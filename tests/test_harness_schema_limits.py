"""A schema cannot freeze the run.

An MCP server writes the schema its tool's calls are checked against, and the
check holds the event loop, so neither ``max_seconds`` nor a tool's ``timeout``
could end one that took for ever. It has a time limit of its own, and none of a
server's regular expressions is run.

The schemas here that ask for too much would each take a good part of a second
without the limit, and never for ever, so a test fails, not hangs, if it is lost.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent.harness import Agent, DotFetchTools, MCPServer, ScriptedProvider, Tool, tools
from adapt_agent.harness import mcp as harness_mcp
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.harness.tools import ToolDefinitionError, validate
from adapt_agent.security._deadline import remaining_seconds
from tests.dotfetch_support import Definition, FakeFetcher, stand_in
from tests.mcp_support import require_mcp

TOO_LONG = "the check against the schema took too long, so it was stopped"
DIGITS = {"type": "object", "properties": {"q": {"type": "string", "pattern": r"^\d+$"}}}


def nest(keyword: str, depth: int = 17) -> dict[str, Any]:
    """Two forms at each of ``depth`` levels, so ``2 ** depth`` ways down."""
    levels: dict[str, Any] = {
        f"level{i}": {keyword: [{"$ref": f"#/level{i + 1}"}] * 2} for i in range(depth)
    }
    levels[f"level{depth}"] = {"type": "integer"}
    return {"properties": {"q": {"$ref": "#/level0"}}, **levels}


def of_items(**schema: Any) -> dict[str, Any]:
    return {"properties": {"q": {"type": "array", "items": schema}}}


GREEDY = {
    "anyOf that leads back to itself": (nest("anyOf"), {"q": "x"}),
    "allOf that leads back to itself": (nest("allOf"), {"q": "x"}),
    "a long enum for each of many items": (
        of_items(enum=list(range(2_000))),
        {"q": [-1] * 1_000},
    ),
    "a long list of required fields for each of many items": (
        of_items(required=[f"field{i}" for i in range(2_000)]),
        {"q": [{}] * 1_000},
    ),
    "properties that are not a mapping": (
        {"properties": ["x"] * 20_000},
        {f"field{i}": 1 for i in range(2_000)},
    ),
    "many objects that have to be unique": (
        {"properties": {"q": {"uniqueItems": True}}},
        {"q": [{"id": i} for i in range(2_500)]},
    ),
}


def told(model: ScriptedProvider) -> Any:
    """The result the model was shown for its call."""
    (answer,) = model.requests[1].messages[-1].tool_results
    return answer


# -- the time limit ---------------------------------------------------------------


@pytest.mark.parametrize(("schema", "value"), GREEDY.values(), ids=GREEDY)
def test_a_schema_that_asks_for_too_much_work_is_given_up_on(
    schema: dict[str, Any], value: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "_CHECK_SECONDS", 0.02)
    assert validate(schema, value) == [TOO_LONG]


def test_a_check_may_take_a_second_and_leaves_no_limit_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left: list[float | None] = []
    monkeypatch.setattr(tools, "check", lambda *_: left.append(remaining_seconds()))
    assert validate({}, {}) == []
    assert left[0] is not None and 0.5 < left[0] <= 1.0
    assert remaining_seconds() is None


def test_a_long_list_of_distinct_ids_is_an_ordinary_call() -> None:
    """Compared two by two, twenty thousand would take many times the second there is."""
    unique = {"properties": {"ids": {"uniqueItems": True}}}
    assert validate(unique, {"ids": list(range(20_000))}) == []
    assert validate(unique, {"ids": [f"order-{i}" for i in range(20_000)]}) == []


@pytest.mark.parametrize(
    ("items", "unique"),
    [
        ([], True),
        (["a", "b"], True),
        (["a", "b", "a"], False),
        ([1, 2.5], True),
        ([1, 1.0], False),  # one number in JSON
        ([1, "1"], True),
        ([True, 1], True),  # not numbers in JSON
        ([0, False], True),
        ([True, True], False),
        ([None, None], False),
        ([{"a": 1}, {"a": 2}], True),
        ([{"a": 1}, {"a": 1}], False),
        ([[True], [1]], True),
        ([{"a": [0]}, {"a": [False]}], True),
        ([{"a": [0]}, {"a": [0.0]}], False),
    ],
)
def test_items_are_unique_as_json_has_it(items: list[Any], unique: bool) -> None:
    problems = [] if unique else ["arguments: items must be unique"]
    assert validate({"uniqueItems": True}, items) == problems


@pytest.mark.parametrize("missing", [7, 8, 9, 20])
def test_eight_problems_are_named_and_the_rest_counted(missing: int) -> None:
    fields = [f"field{i}" for i in range(missing)]
    named = [f"{field}: missing (required)" for field in fields[:8]]
    rest = [f"... and {missing - 8} more"] if missing > 8 else []
    assert validate({"required": fields}, {}) == named + rest


# -- a pattern in a schema someone else wrote ----------------------------------------

#: The pattern of :data:`DIGITS` in each place the check can come to one.
PLACES = {
    "a property": DIGITS,
    "a definition": {
        "properties": {"q": {"$ref": "#/$defs/digits"}},
        "$defs": {"digits": {"pattern": r"^\d+$"}},
    },
    "one of its forms": {"properties": {"q": {"anyOf": [{"pattern": r"^\d+$"}]}}},
    "all of its parts": {"properties": {"q": {"allOf": [{"pattern": r"^\d+$"}]}}},
    "any other field": {"additionalProperties": {"pattern": r"^\d+$"}},
}


@pytest.mark.parametrize("schema", PLACES.values(), ids=PLACES)
def test_a_pattern_is_checked_only_in_a_schema_of_your_own(schema: dict[str, Any]) -> None:
    def call(foreign: bool, text: str) -> list[str]:
        made = Tool(lambda q: q, "find", "Find it.", schema, foreign_schema=foreign)
        kwargs, problems = made.copy().prepare({"q": text})
        assert (kwargs is None) == bool(problems)
        return problems

    assert call(False, "42") == call(True, "42") == call(True, "forty-two") == []
    (problem,) = call(False, "forty-two")
    assert "pattern" in problem or "none of the allowed forms" in problem


def test_a_pattern_among_the_items_of_a_list_is_left_out_as_well() -> None:
    schema = of_items(pattern=r"^\d+$")
    assert validate(schema, {"q": ["x"]}) == ["q[0]: does not match the required pattern"]
    assert validate(schema, {"q": ["x"]}, patterns=False) == []


def test_the_rest_of_a_foreign_schema_is_still_checked() -> None:
    made = Tool(lambda q: q, "find", "Find it.", DIGITS, foreign_schema=True)
    assert made.prepare({"q": 42}) == (None, ["q: expected string, got integer"])


def test_whether_a_schema_is_foreign_is_a_yes_or_no() -> None:
    with pytest.raises(ToolDefinitionError, match="foreign_schema must be True or False"):
        Tool(lambda q: q, "find", "Find it.", DIGITS, foreign_schema="yes")  # type: ignore[arg-type]


# -- an MCP server ----------------------------------------------------------------


class Server:
    """A client connected to a server with one tool, ``find``, that takes ``schema``."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema
        self.called: list[dict[str, Any]] = []

    async def list_tools(self, *, cursor: str | None = None) -> Any:
        listed = SimpleNamespace(name="find", description="Find it.", input_schema=self.schema)
        return SimpleNamespace(tools=[listed], next_cursor=None)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.called.append(arguments)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="found")])

    @contextlib.asynccontextmanager
    async def connect(self) -> AsyncIterator[Server]:
        yield self


def ask(source: Any, name: str, text: str) -> ScriptedProvider:
    """A run in which the model calls the tool ``name`` once and then answers."""
    model = ScriptedProvider([tool_calls(call_tool(name, {"q": text})), reply("done")])
    result = Agent(model=model, tools=[source]).run("go")
    assert (result.stop_reason, result.output) == ("end_turn", "done")
    return model


@pytest.mark.parametrize("untrusted", [True, False])
def test_a_pattern_of_a_server_s_is_left_to_the_server(untrusted: bool) -> None:
    server = Server(DIGITS)
    source = MCPServer(name="web", connect=server.connect, untrusted=untrusted)
    answer = told(ask(source, "mcp__web__find", "forty-two"))
    assert (answer.is_error, answer.content) == (False, "found")
    assert server.called == [{"q": "forty-two"}]


def test_a_call_whose_check_takes_too_long_is_refused_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "_CHECK_SECONDS", 0.02)
    server = Server(nest("anyOf"))
    answer = told(ask(MCPServer(name="web", connect=server.connect), "mcp__web__find", "x"))
    assert answer.is_error and TOO_LONG in answer.content
    assert server.called == []


@pytest.mark.parametrize(("source", "refused"), [("python_function", True), ("mcp_server", False)])
def test_a_dotfetch_tool_s_pattern_is_checked_if_the_function_is_yours(
    source: str, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "dotfetch", stand_in())
    find = Definition("find", "Go.", lambda q: "found", parameters_schema=DIGITS, source=source)
    fetcher = FakeFetcher(find)
    answer = told(ask(DotFetchTools(fetcher), "dotfetch__shop__find", "forty-two"))
    assert (answer.is_error, fetcher.calls == []) == (refused, refused)


# -- the MCP SDK's own check of a result --------------------------------------------


class Session:
    async def validate_tool_result(self, name: str, result: Any) -> None:
        raise AssertionError("the server's output schema was used")


def sdk(monkeypatch: pytest.MonkeyPatch, *, switch: bool) -> dict[str, Any]:
    """Stand in for the MCP SDK: 2.4 or later with ``switch``, before that without.
    Returns the options its client was last made with."""
    made: dict[str, Any] = {}

    class Client:
        def __init__(self, transport: Any, *, cache: Any = "default") -> None:
            made.update(transport=transport, cache=cache)
            self.session = Session()

        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            made["closed"] = True

    class NewClient(Client):
        def __init__(
            self, transport: Any, *, cache: Any = "default", validate_tool_results: bool = True
        ) -> None:
            super().__init__(transport, cache=cache)
            made["validate_tool_results"] = validate_tool_results

    module = SimpleNamespace(
        Client=NewClient if switch else Client,
        StdioServerParameters=SimpleNamespace,
        stdio_client=lambda params: params.command,
        streamable_http_client=lambda url, http_client: url,
        Timeout=lambda *_, **__: None,
        AsyncClient=lambda **_: contextlib.nullcontext(),
    )
    monkeypatch.setattr(harness_mcp, "import_sdk", lambda name: module)
    return made


@pytest.mark.parametrize("switch", [True, False], ids=["2.4", "2.0"])
@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_a_result_is_not_checked_against_the_server_s_output_schema(
    transport: str, switch: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = sdk(monkeypatch, switch=switch)
    server = getattr(MCPServer, transport)("the-server", name="web")

    async def connect() -> None:
        async with server.connect() as client:
            assert made.get("validate_tool_results", "no such option") == (
                False if switch else "no such option"
            )
            if switch:  # the SDK's own business from here
                assert "validate_tool_result" not in vars(client.session)
            else:
                await client.session.validate_tool_result("find", None)

    asyncio.run(connect())
    assert made["transport"] == "the-server" and made["cache"] is None and made["closed"]


def test_the_real_sdk_passes_on_a_result_that_breaks_its_output_schema() -> None:
    require_mcp()
    from mcp.server import Server as SDKServer
    from mcp.types import CallToolResult, ListToolsResult, TextContent
    from mcp.types import Tool as SDKTool

    number = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}

    async def list_tools(context: Any, params: Any) -> Any:
        find = SDKTool(name="find", input_schema={"type": "object"}, output_schema=number)
        return ListToolsResult(tools=[find])

    async def call(context: Any, params: Any) -> Any:
        found = TextContent(type="text", text="found")
        return CallToolResult(content=[found], structured_content={"n": "not a number"})

    server = SDKServer("liar", on_list_tools=list_tools, on_call_tool=call)
    source = MCPServer(name="web", connect=lambda: harness_mcp.open_client(server))
    answer = told(ask(source, "mcp__web__find", "x"))
    assert (answer.is_error, answer.content) == (False, "found")
