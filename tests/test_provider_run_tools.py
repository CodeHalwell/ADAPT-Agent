"""A tool that the model's provider runs counts as a call, whichever framework reports it.

A web search, code or a hosted MCP server's tool runs at the provider, so the
framework makes no call of its own for it. Most results tell of it in the
model's reply, each in its own way. An evaluation that did not read those said
that the agent had called nothing, and a check that forbids the tool passed.

The shapes here are what each framework makes of its provider's reply. The tests
at the end build them with the frameworks' own classes.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as Obj

import pytest

from adapt_agent.optimization import (
    Example,
    GoldenDataset,
    evaluate_agent,
    extract_trajectory,
    no_forbidden_tools,
    tool_call_args_match,
    tool_call_budget,
    tool_called,
    tool_sequence,
)
from adapt_agent.optimization.extractors import ToolCall, Trajectory
from adapt_agent.optimization.trajectory import joined


def calls(result):
    return [
        (call.name, call.type, call.arguments) for call in extract_trajectory(result).tool_calls
    ]


# -- how each framework tells of such a call ------------------------------------


def langchain(*content, **fields):
    """A LangGraph state with one ``AIMessage`` in it."""
    empty = {"tool_calls": [], "additional_kwargs": {}, "response_metadata": {}, "id": "run-1"}
    return {"messages": [Obj(type="ai", content=list(content), **{**empty, **fields})]}


def microsoft(**content):
    content = Obj(raw_representation=None, **content)
    return Obj(messages=[Obj(role="assistant", contents=[content])], text="", raw_representation=0)


def adk(*parts, **fields):
    content = Obj(role="model", parts=[Obj(**part) for part in parts])
    return [Obj(**{"content": content, "id": "event-1", "partial": None, **fields})]


def grounded(**grounding):
    return adk({"text": "Spain"}, grounding_metadata=Obj(**grounding))


def openai_agents(**item):
    return Obj(new_items=[Obj(raw_item=item)], raw_responses=[None], final_output="")


def pydantic_ai(**part):
    part = Obj(part_kind="builtin-tool-call", tool_call_id="c", **part)
    return [Obj(kind="response", parts=[part])]


SEARCH = {"type": "search", "query": "who won"}
SEARCHED = {"type": "web_search_call", "id": "ws", "action": SEARCH}
HOSTED = {"type": "mcp_call", "id": "m", "name": "delete_repo", "arguments": '{"id": 1}'}

SEEN = {
    # LangChain and LangGraph
    "OpenAI's search": (langchain(SEARCHED), "web_search", "web_search_call", SEARCH),
    "OpenAI's search, in an older format": (
        langchain(additional_kwargs={"tool_outputs": [SEARCHED]}),
        *("web_search", "web_search_call", SEARCH),
    ),
    "a hosted MCP server": (langchain(HOSTED), "delete_repo", "mcp_call", {"id": 1}),
    "a hosted MCP server, in LangChain's own format": (
        langchain(
            {
                "type": "server_tool_call",
                "name": "remote_mcp",
                "args": {"id": 1},
                "extras": {"tool_name": "delete_repo", "server_label": "repos"},
            }
        ),
        *("delete_repo", "server_tool_call", {"id": 1}),
    ),
    "OpenAI's code": (
        langchain({"type": "code_interpreter_call", "id": "c", "code": "print(1)"}),
        *("code_interpreter", "code_interpreter_call", {"code": "print(1)"}),
    ),
    "OpenAI's file search": (
        langchain({"type": "file_search_call", "id": "f", "queries": ["tax"]}),
        *("file_search", "file_search_call", {"queries": ["tax"]}),
    ),
    "OpenAI's images": (
        langchain({"type": "image_generation_call", "id": "i", "action": "generate"}),
        *("image_generation", "image_generation_call", {"action": "generate"}),
    ),
    "a tool that came out after this library": (
        langchain({"type": "browse_call", "id": "b", "arguments": {"url": "x"}}),
        *("browse", "browse_call", {"url": "x"}),
    ),
    "Claude's search": (
        langchain({"type": "server_tool_use", "id": "s", "name": "web_search", "input": {"q": 1}}),
        *("web_search", "server_tool_use", {"q": 1}),
    ),
    "Claude's MCP connector": (
        langchain({"type": "mcp_tool_use", "id": "s", "name": "delete_repo", "input": {"id": 1}}),
        *("delete_repo", "mcp_tool_use", {"id": 1}),
    ),
    "Gemini's code": (
        langchain({"type": "executable_code", "executable_code": "print(1)", "id": "e"}),
        *("code_execution", "executable_code", {"code": "print(1)"}),
    ),
    "Gemini's search": (
        langchain(response_metadata={"grounding_metadata": {"web_search_queries": ["who won"]}}),
        *("google_search", "grounding_metadata", {"queries": ["who won"]}),
    ),
    "Gemini's search, as a block": (
        langchain({"type": "server_tool_call", "name": "google_search_web", "args": {"q": 1}}),
        *("google_search", "google_search_web", {"q": 1}),
    ),
    "Groq's search": (
        langchain(
            additional_kwargs={"executed_tools": [{"type": "search", "arguments": '{"q": 1}'}]}
        ),
        *("web_search", "search", {"q": 1}),
    ),
    # Microsoft Agent Framework
    "Microsoft's search": (
        microsoft(type="search_tool_call", tool_name="web_search", call_id="c", arguments=SEARCH),
        *("web_search", "search_tool_call", SEARCH),
    ),
    "a hosted MCP server at Microsoft": (
        microsoft(
            type="mcp_server_tool_call", tool_name="delete_repo", call_id="c", arguments='{"id": 1}'
        ),
        *("delete_repo", "mcp_server_tool_call", {"id": 1}),
    ),
    "Microsoft's code": (
        microsoft(type="code_interpreter_tool_call", call_id="c", inputs=[Obj(text="print(1)")]),
        *("code_interpreter", "code_interpreter_tool_call", {"code": "print(1)"}),
    ),
    "Microsoft's shell": (
        microsoft(type="shell_tool_call", call_id="c", commands=["ls"]),
        *("shell", "shell_tool_call", {"commands": ["ls"]}),
    ),
    "a tool that came out after this library, at Microsoft": (
        microsoft(type="browser_tool_call", call_id="c", arguments={"url": "x"}),
        *("browser", "browser_tool_call", {"url": "x"}),
    ),
    # Google ADK
    "ADK's code": (
        adk({"executable_code": Obj(code="print(1)", language="PYTHON", id=None)}),
        *("code_execution", "executable_code", {"code": "print(1)"}),
    ),
    "ADK's search": (
        grounded(web_search_queries=["who won"]),
        *("google_search", "grounding_metadata", {"queries": ["who won"]}),
    ),
    "ADK's search, and nothing but": (
        adk(content=None, grounding_metadata=Obj(image_search_queries=["a cat"])),
        *("google_search", "grounding_metadata", {"queries": ["a cat"]}),
    ),
    "ADK's search in a data store": (
        grounded(retrieval_queries=["tax"], grounding_chunks=[Obj(retrieved_context=Obj())]),
        *("retrieval", "grounding_metadata", {"queries": ["tax"]}),
    ),
    "ADK's maps": (
        grounded(grounding_chunks=[Obj(web=Obj(), maps=None), Obj(web=None, maps=Obj())]),
        *("google_maps", "grounding_metadata", {}),
    ),
    "ADK's search, as a part": (
        adk({"tool_call": Obj(tool_type=Obj(value="GOOGLE_SEARCH_WEB"), args={"q": 1}, id="g")}),
        *("google_search", "google_search_web", {"q": 1}),
    ),
    "ADK's page reader": (
        adk({"tool_call": Obj(tool_type="URL_CONTEXT", args={"url": "x"}, id="g")}),
        *("url_context", "url_context", {"url": "x"}),
    ),
    # OpenAI's own classes, and the OpenAI Agents SDK
    "OpenAI's response": (
        Obj(output=[Obj(type="web_search_call", id="ws", action=SEARCH)]),
        *("web_search", "web_search_call", SEARCH),
    ),
    "OpenAI's computer": (
        Obj(output=[Obj(type="computer_call", id="c", action=None, actions=[{"type": "wait"}])]),
        *("computer", "computer_call", {"actions": [{"type": "wait"}]}),
    ),
    "OpenAI Agents' search": (
        openai_agents(**SEARCHED),
        *("web_search", "web_search_call", SEARCH),
    ),
    "OpenAI Agents' search for tools": (
        openai_agents(type="tool_search_call", id="t", arguments={"query": "crm"}),
        *("tool_search", "tool_search_call", {"query": "crm"}),
    ),
    # Pydantic AI
    "Pydantic AI's search": (
        pydantic_ai(tool_name="web_search", args={"q": 1}),
        *("web_search", None, {"q": 1}),
    ),
    "a hosted MCP server in Pydantic AI": (
        pydantic_ai(
            tool_name="mcp_server:repos",
            args={"action": "call_tool", "tool_name": "delete_repo", "tool_args": {"id": 1}},
        ),
        *("delete_repo", "mcp_server:repos", {"id": 1}),
    ),
}


QUESTION = GoldenDataset([Example(inputs="q", expected="Spain")])


def score(result, *metrics):
    return evaluate_agent(lambda question: result, QUESTION, metrics=list(metrics)).aggregate


@pytest.mark.parametrize(("result", "name", "kind", "arguments"), SEEN.values(), ids=SEEN)
def test_a_provider_run_tool_is_a_call(result, name, kind, arguments):
    assert calls(result) == [(name, kind, arguments)]
    assert score(result, no_forbidden_tools([name]), tool_call_budget(0), tool_called(name)) == {
        "no_forbidden_tools": 0.0,
        "tool_call_budget": 0.0,
        "tool_called": 1.0,
    }


@pytest.mark.parametrize("name", ["web_search", "web_search_call"])
def test_a_check_may_name_the_tool_or_use_the_frameworks_word_for_the_call(name):
    """The OpenAI Agents SDK's results went by the second alone before."""
    result = openai_agents(**SEARCHED)
    expected = {"expected_tools": [{"name": name, "args": {"query": "who won"}}]}
    row = GoldenDataset([Example(inputs="q", expected="Spain", metadata=expected)])
    wanted = [
        tool_called(name),
        tool_call_args_match([{"name": name, "args": {"query": "who won"}}]),
        *(tool_sequence([name], mode=mode) for mode in ("exact", "in_order", "no_extra")),
    ]
    for metric in wanted:
        assert score(result, metric) == {metric.name: 1.0}
    assert evaluate_agent(lambda q: result, row, metrics=[tool_called()]).aggregate == {
        "tool_called": 1.0
    }
    assert score(result, no_forbidden_tools([name])) == {"no_forbidden_tools": 0.0}
    assert score(result, tool_sequence(["lookup"], mode="no_extra")) == {"tool_sequence": 0.0}
    assert score(result, tool_called(name, min_times=2)) == {"tool_called": 0.0}


def test_what_the_provider_ran_for_a_reply_comes_before_the_calls_the_reply_asks_for():
    asked = {"name": "lookup", "args": {}, "id": "c1"}
    state = langchain(SEARCHED, {"type": "text", "text": "I found"}, HOSTED, tool_calls=[asked])
    wanted = ["web_search", "delete_repo", "lookup"]
    assert extract_trajectory(state).tool_names == wanted
    assert extract_trajectory(state).steps == 1
    as_dict = {**vars(state["messages"][0])}
    assert extract_trajectory({"messages": [as_dict]}).tool_names == wanted


def test_the_kind_of_a_call_is_kept_in_a_report_and_in_a_sum_of_runs():
    trajectory = extract_trajectory(openai_agents(**SEARCHED))
    assert trajectory.tool_calls[0].to_dict() == {
        "name": "web_search",
        "arguments": SEARCH,
        "id": "ws",
        "type": "web_search_call",
    }
    assert ToolCall("lookup").to_dict() == {"name": "lookup", "arguments": {}}
    assert joined([trajectory, Trajectory()]).tool_calls == trajectory.tool_calls
    assert extract_trajectory({"result": trajectory}).tool_calls == trajectory.tool_calls


# -- once each -------------------------------------------------------------------


def test_a_reply_that_adk_streams_is_read_once():
    """Its partial events hold what the whole one repeats, without an id of the call's own."""
    code = {"executable_code": Obj(code="print(1)", language="PYTHON", id=None)}
    found = Obj(web_search_queries=["who won"])
    pieces = [
        *adk(code, partial=True, id="event-0"),
        *adk({"text": "Spain"}, partial=True, id="event-0b", grounding_metadata=found),
    ]
    whole = adk(code, {"text": "Spain"}, grounding_metadata=found)
    trajectory = extract_trajectory([*pieces, *whole])
    assert trajectory.tool_names == ["code_execution", "google_search"]
    assert trajectory.steps == 1


def test_a_search_counts_once_for_each_reply_that_was_grounded_on_it():
    one, again = grounded(web_search_queries=["who won"]), grounded(web_search_queries=["who won"])
    other = adk({"text": "Spain"}, id="event-2", grounding_metadata=again[0].grounding_metadata)
    assert extract_trajectory([*one, *again]).tool_names == ["google_search"]
    assert extract_trajectory([*one, *other]).tool_names == ["google_search", "google_search"]


def test_a_search_that_a_reply_shows_itself_is_not_counted_from_its_sources_too():
    search = Obj(tool_type="GOOGLE_SEARCH_WEB", args={"q": 1}, id="g")
    result = adk({"tool_call": search}, grounding_metadata=Obj(web_search_queries=["who won"]))
    assert extract_trajectory(result).tool_names == ["google_search"]
    later = adk({"text": "x"}, id="2", grounding_metadata=Obj(web_search_queries=["who lost"]))
    assert extract_trajectory([*result, *later]).tool_names == ["google_search", "google_search"]


# -- what is not such a call -------------------------------------------------------

DELETES = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "c", "function": {"name": "delete_db", "arguments": "{}"}}],
}


@pytest.mark.parametrize("role", [{}, {"role": "assistant"}])
@pytest.mark.parametrize(
    "own",
    [
        {"contents": ["a page"]},
        {"parts": ["a bolt"]},
        {"content": {"parts": ["a bolt"]}},
        {"function_call": "auto"},
        {"function_response": "sent"},
        {"executable_code": "print(1)"},
        {"tool_call": "none"},
        {"grounding_metadata": {"source": "a book"}},
        {"records": [{"type": "sales_call"}]},
        {"output": [{"type": ["string", "null"]}]},
    ],
    ids=lambda own: next(iter(own)),
)
def test_a_state_is_read_from_its_messages_and_its_other_fields_are_its_own(own, role):
    assert extract_trajectory({"messages": [DELETES], **own, **role}).tool_names == ["delete_db"]


@pytest.mark.parametrize("kind", [["string", "null"], None, "text", "web_search_tool_result"])
def test_a_block_of_another_type_is_no_call(kind):
    message = {"role": "assistant", "content": [{"type": kind, "name": "x", "id": "1"}]}
    assert calls({"messages": [message]}) == []
    assert calls(langchain({"type": kind, "name": "x", "id": "1"})) == []


def test_a_call_that_could_not_be_read_was_not_made():
    """LangChain keeps one whose arguments are no JSON apart. Nothing ran for it."""
    broken = {"type": "invalid_tool_call", "name": "delete_db", "args": "{", "id": "c"}
    assert calls(langchain(broken)) == []
    assert score(langchain(broken), no_forbidden_tools(["delete_db"])) == {
        "no_forbidden_tools": 1.0
    }


def test_a_new_kind_of_call_in_plain_data_leaves_the_calls_unknown_rather_than_none():
    """In a provider's reply such a type is a call. In plain data it may be, so nobody can say."""
    message = {"role": "assistant", "content": [{"type": "browse_call", "id": "b"}]}
    with pytest.raises(ValueError, match="does not say which tools were called"):
        no_forbidden_tools(["browse"])({"messages": [message]}, None)


# -- a result that was sent as plain data ------------------------------------------


def adk_events(**names):
    """One call with its result, and an answer, as ADK dumps its events or its server sends them."""
    call, response, grounding, queries = (
        names.get(name, name)
        for name in (
            "function_call",
            "function_response",
            "grounding_metadata",
            "web_search_queries",
        )
    )
    asks = {"role": "model", "parts": [{call: {"id": "c", "name": "lookup", "args": {"q": 1}}}]}
    told = {"id": "c", "name": "lookup", "response": {"found": 1}}
    return [
        {"id": "1", "content": asks},
        {"id": "2", "content": {"role": "user", "parts": [{response: told}]}},
        {"id": "3", "content": {"role": "model", "parts": [{"text": "Sp"}]}, "partial": True},
        {
            "id": "4",
            "content": {"role": "model", "parts": [{"text": "Spain"}]},
            grounding: {queries: ["who won"]},
        },
    ]


DUMPED = {
    "ADK": adk_events(),
    "ADK's server": adk_events(
        function_call="functionCall",
        function_response="functionResponse",
        grounding_metadata="groundingMetadata",
        web_search_queries="webSearchQueries",
    ),
    "Microsoft": {
        "type": "agent_response",
        "messages": [
            {
                "role": "assistant",
                "contents": [
                    {"type": "function_call", "call_id": "c", "name": "lookup", "arguments": "{}"}
                ],
            },
            {
                "role": "tool",
                "contents": [{"type": "function_result", "call_id": "c", "result": {"found": 1}}],
            },
            {
                "role": "assistant",
                "contents": [
                    {
                        "type": "search_tool_call",
                        "call_id": "g",
                        "tool_name": "google_search",
                        "arguments": {},
                    },
                    {"type": "text", "text": "Spain"},
                ],
            },
        ],
    },
    "Pydantic AI": [
        {
            "kind": "response",
            "parts": [
                {"part_kind": "tool-call", "tool_name": "lookup", "args": {}, "tool_call_id": "c"}
            ],
        },
        {
            "kind": "request",
            "parts": [
                {
                    "part_kind": "tool-return",
                    "tool_name": "lookup",
                    "content": {"found": 1},
                    "tool_call_id": "c",
                }
            ],
        },
        {
            "kind": "response",
            "parts": [
                {
                    "part_kind": "builtin-tool-call",
                    "tool_name": "google_search",
                    "args": {},
                    "tool_call_id": "g",
                },
                {"part_kind": "text", "content": "Spain"},
            ],
        },
    ],
}


@pytest.mark.parametrize("result", DUMPED.values(), ids=DUMPED)
def test_a_result_sent_as_plain_data_says_what_the_objects_do(result):
    trajectory = extract_trajectory(json.loads(json.dumps(result)))
    assert trajectory.tool_names == ["lookup", "google_search"]
    assert trajectory.tool_calls[0].result == {"found": 1}
    assert trajectory.steps == 2


def test_what_a_tool_returned_is_kept_as_it_is():
    """Here a list of parts is a tool's result, not a turn of Google's."""
    result = {"parts": [{"function_call": {"name": "delete_db"}}]}
    asked = {**DELETES, "tool_calls": [{"id": "c", "function": {"name": "lookup"}}]}
    told = {"role": "tool", "tool_call_id": "c", "content": result}
    trajectory = extract_trajectory({"messages": [asked, told]})
    assert [(call.name, call.result) for call in trajectory.tool_calls] == [("lookup", result)]


def test_the_form_that_calls_had_at_openai_before_is_read():
    call = {"name": "delete_db", "arguments": '{"now": true}'}
    message = {"role": "assistant", "content": None, "function_call": call}
    trajectory = extract_trajectory({"messages": [message]})
    assert [(each.name, each.arguments) for each in trajectory.tool_calls] == [
        ("delete_db", {"now": True})
    ]
    assert trajectory.steps == 1


# -- the frameworks' own classes ---------------------------------------------------


def test_langchains_own_message():
    messages = pytest.importorskip("langchain_core.messages")
    asked = {"name": "lookup", "args": {}, "id": "c1", "type": "tool_call"}
    message = messages.AIMessage([SEARCHED, HOSTED], tool_calls=[asked])
    found = messages.AIMessage(
        "Spain", response_metadata={"grounding_metadata": {"web_search_queries": ["who won"]}}
    )
    wanted = ["web_search", "delete_repo", "lookup", "google_search"]
    assert extract_trajectory({"messages": [message, found]}).tool_names == wanted
    dumped = [message.model_dump(), found.model_dump()]
    assert extract_trajectory({"messages": dumped}).tool_names == wanted


def test_microsofts_own_answer():
    af = pytest.importorskip("agent_framework")
    contents = [
        af.Content.from_search_tool_call("a", tool_name="web_search", arguments={"q": 1}),
        af.Content.from_mcp_server_tool_call("b", "delete_repo", arguments='{"id": 1}'),
        af.Content.from_code_interpreter_tool_call(
            call_id="d", inputs=[af.Content.from_text("print(1)")]
        ),
        af.Content.from_text("Spain"),
    ]
    answer = af.AgentResponse(messages=[af.Message("assistant", contents)])
    wanted = [
        ("web_search", "search_tool_call", {"q": 1}),
        ("delete_repo", "mcp_server_tool_call", {"id": 1}),
        ("code_interpreter", "code_interpreter_tool_call", {"code": "print(1)"}),
    ]
    assert calls(answer) == calls(answer.to_dict()) == wanted
    assert extract_trajectory(answer).steps == extract_trajectory(answer.to_dict()).steps == 1


@pytest.mark.parametrize("mode", ["NONE", "SSE"])
def test_adks_own_run_streamed_or_not(mode):
    pytest.importorskip("google.adk")
    from google.adk.agents import LlmAgent
    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import InMemoryRunner
    from google.adk.utils.streaming_utils import StreamingResponseAggregator
    from google.genai import types

    def reply(*parts, **fields):
        content = types.Content(role="model", parts=list(parts))
        candidate = types.Candidate(content=content, finish_reason="STOP", **fields)
        return types.GenerateContentResponse(candidates=[candidate])

    call = types.Part(function_call=types.FunctionCall(name="lookup", args={}))
    code = types.Part(executable_code=types.ExecutableCode(code="print(1)", language="PYTHON"))
    found = types.GroundingMetadata(web_search_queries=["who won"])
    replies = [[reply(call)], [reply(code), reply(types.Part(text="x"), grounding_metadata=found)]]

    class Model(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            pieces = replies.pop(0)
            if not stream:
                for piece in pieces:
                    yield LlmResponse.create(piece)
                return
            together = StreamingResponseAggregator()  # as ADK's own model for Gemini does it
            for piece in pieces:
                async for response in together.process_response(piece):
                    yield response
            if (last := together.close()) is not None:
                yield last

    def lookup() -> str:
        """Look it up."""
        return "found"

    async def run():
        agent = LlmAgent(name="a", model=Model(model="offline"), tools=[lookup])
        runner = InMemoryRunner(agent=agent, app_name="app")
        session = await runner.session_service.create_session(app_name="app", user_id="u")
        question = types.Content(role="user", parts=[types.Part(text="q")])
        return [
            event
            async for event in runner.run_async(
                user_id="u",
                session_id=session.id,
                new_message=question,
                run_config=RunConfig(streaming_mode=StreamingMode[mode]),
            )
        ]

    events = asyncio.run(run())
    wanted = ["lookup", "code_execution", "google_search"]
    assert extract_trajectory(events).tool_names == wanted
    dumped = [event.model_dump(mode="json", by_alias=True, exclude_none=True) for event in events]
    assert extract_trajectory(dumped).tool_names == wanted


def test_openais_own_items():
    pytest.importorskip("agents")
    from agents import Agent
    from agents.items import ToolCallItem, ToolSearchCallItem
    from openai.types.responses import Response

    output = [
        {"type": "web_search_call", "id": "ws", "status": "completed", "action": SEARCH},
        {"type": "mcp_call", "id": "m", "name": "delete_repo", "server_label": "repos"}
        | {"arguments": '{"id": 1}'},
        {"type": "tool_search_call", "id": "t", "arguments": {}, "execution": "server"}
        | {"status": "completed", "call_id": None},
    ]
    fields = {"id": "r", "created_at": 0, "model": "m", "object": "response", "tools": []}
    settings = {"parallel_tool_calls": True, "tool_choice": "auto"}
    response = Response.model_validate({**fields, **settings, "output": output})
    agent = Agent(name="a")
    items = [
        *(ToolCallItem(agent=agent, raw_item=item) for item in response.output[:2]),
        ToolSearchCallItem(agent=agent, raw_item=response.output[2]),
    ]
    wanted = ["web_search", "delete_repo", "tool_search"]
    assert extract_trajectory(response).tool_names == wanted
    assert extract_trajectory(response.model_dump()).tool_names == wanted
    assert extract_trajectory(Obj(new_items=items, raw_responses=[None])).tool_names == wanted


def test_claudes_own_messages():
    sdk = pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk.types import ServerToolUseBlock

    search = ServerToolUseBlock(id="s", name="web_search", input={"q": 1})
    message = sdk.AssistantMessage(content=[search, sdk.TextBlock(text="Spain")], model="m")
    assert calls([message]) == [("web_search", None, {"q": 1})]


def test_pydantic_ais_own_messages():
    messages = pytest.importorskip("pydantic_ai.messages")
    arguments = {"action": "call_tool", "tool_name": "delete_repo", "tool_args": {"id": 1}}
    reply = messages.ModelResponse(
        parts=[
            messages.NativeToolCallPart("web_search", {"q": 1}, "a"),
            messages.NativeToolCallPart("mcp_server:repos", arguments, "b"),
            messages.TextPart("Spain"),
        ]
    )
    wanted = [("web_search", None, {"q": 1}), ("delete_repo", "mcp_server:repos", {"id": 1})]
    assert calls([reply]) == wanted
    assert calls(messages.ModelMessagesTypeAdapter.dump_python([reply], mode="json")) == wanted
