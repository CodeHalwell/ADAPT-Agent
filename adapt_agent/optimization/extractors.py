"""Framework-native output extraction for evals.

Agent frameworks rarely return plain strings: LangGraph's ``invoke`` returns the
final state mapping, Pydantic AI's ``run_sync`` an ``AgentRunResult``, Microsoft
Agent Framework's ``run`` an ``AgentResponse``, a Google ADK ``Runner`` a
stream of events, CrewAI a ``CrewOutput``, and so on. Text-level checks
(``exact_match``, ``contains``, ``numeric_close``, an LLM-as-judge) need the
*final response text* out of those shapes -- otherwise they end up comparing the
expected answer against ``repr(AgentRunResult(...))``.

:func:`extract_output_text` performs that extraction. Following the design rules
of the introspection package it is **structural and dependency-free**: no
framework is ever imported, every shape is duck-typed via ``getattr``. Known
shapes are unwrapped recursively (bounded depth, so cyclic objects terminate);
values that are not recognised are returned **unchanged**, so pipelines scoring
structured outputs (e.g. ``json_subset`` over a dict) are not disturbed.

Recognised shapes include:

* Pydantic AI ``AgentRunResult`` (``.output`` / legacy ``.data``)
* OpenAI Agents SDK ``RunResult`` (``.final_output``)
* CrewAI ``CrewOutput`` and ``LiteAgentOutput`` (``.raw``)
* Claude Agent SDK ``ResultMessage`` (``.result``) and content-block messages
* Microsoft Agent Framework ``AgentResponse`` (``AgentRunResponse`` before
  1.14) / ``ChatResponse``
  (``.text`` / ``.messages``)
* Google ADK / GenAI events and ``Content`` objects (``.content.parts[*].text``)
* LangChain / chat messages (``.content`` as text or content-part lists)
* Mappings with conventional keys (``output`` / ``response`` / ``messages`` /
  ``content`` / ...), e.g. a LangGraph final state
* Message / event *streams* (lists are scanned from the end for the final
  extractable text -- how ADK events and drained async generators arrive)

Extraction is extensible: :func:`register_extractor` installs a
``(predicate, unwrap)`` pair tried *before* the built-ins, so an unsupported
framework can be plugged in without touching this module.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeGuard

from adapt_agent.optimization.pricing import usage_cost

#: Decides whether an unwrapper applies to a value.
ExtractorPredicate = Callable[[Any], bool]

#: Unwraps one layer of a recognised value; ``None`` means "could not unwrap".
ExtractorFn = Callable[[Any], Any]

#: Unwrap depth: enough for real nesting (state, messages, message, parts, text); stops cycles.
_MAX_DEPTH = 8

#: Conventional mapping keys carrying the final output, tried in order.
_MAPPING_KEYS = (
    "output",
    "final_output",
    "output_text",
    "response",
    "answer",
    "result",
    "text",
    "content",
    "completion",
    "reply",
    "messages",
    "message",
)

#: Those that name an agent's output and nothing else.
_OUTPUT_KEYS = ("output", "final_output", "output_text")
#: What an agent's own result may have beside its output.
_RUN_KEYS = frozenset({"tool_calls", "steps", "usage"})

#: Marks a governed adapter's own ``{"result": ...}`` wrapper (``GovernedEnvelope``).
_GOVERNED_ENVELOPE_MARKER = "__adapt_governed_envelope__"
#: The key such a wrapper keeps its payload under.
_GOVERNED_ENVELOPE_KEY = "result"

#: Where LangGraph's ``create_agent(response_format=...)`` puts the declared structured output.
_STRUCTURED_STATE_KEY = "structured_response"
_MESSAGES_KEY = "messages"

#: Role values that mark a mapping or message as the model's own turn.
_MODEL_SPEAKERS = ("assistant", "ai", "model")

#: ``Action: <tool>`` then ``Action Input: <arguments>``: how a prompt asks for a call in text.
_CALL_IN_TEXT = re.compile(r"Action[\s\d]*Input[\s\d]*:")

#: The types of a call to a function of yours. A tuple: what is looked up may not be hashable.
_FUNCTION_CALLS = ("function_call", "tool_use", "tool_call", "custom_tool_call")
#: The types of a call that the model's provider or the framework runs itself.
_PROVIDER_CALLS = frozenset(
    {
        # OpenAI's Responses API
        *("web_search_call", "file_search_call", "code_interpreter_call", "image_generation_call"),
        *("mcp_call", "computer_call", "shell_call", "local_shell_call", "apply_patch_call"),
        *("tool_search_call", "clock_call", "video_metadata_call", "video_read_call"),
        # Anthropic
        *("server_tool_use", "mcp_tool_use"),
        # LangChain: any provider's, and code that Gemini ran
        *("server_tool_call", "executable_code"),
        # Microsoft Agent Framework
        *("search_tool_call", "mcp_server_tool_call", "code_interpreter_tool_call"),
        *("image_generation_tool_call", "shell_tool_call", "computer_tool_call"),
    }
)
#: How a type of call ends. What comes before is the name of the tool, if the call gives none.
_CALL_ENDING = re.compile(r"(?:[_-]tool)?[_-](?:call|use)$")
#: Google's tools that show in what an answer was grounded on: by their queries, or by a source.
_GROUNDED_BY: dict[str, tuple[tuple[str, ...], str]] = {
    "google_search": (("web_search_queries", "image_search_queries"), "image"),
    "google_maps": ((), "maps"),
    "retrieval": (("retrieval_queries",), "retrieved_context"),
}
#: Groq's names for two tools that go by another one everywhere else.
_GROQ_TOOLS = {"search": "web_search", "python": "code_interpreter"}

#: Conventional attribute names carrying the final output, tried in order.
_ATTR_NAMES = (
    "output_text",
    "final_output",
    "output",
    "text",
    "raw",
    "content",
    "response",
    "answer",
    "result",
    "data",
    "message",
)


def is_scalar(value: Any) -> bool:
    """Values that cannot themselves be a wrapped payload."""
    return value is None or isinstance(value, (str, bytes, int, float, bool))


def is_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    """A list-like value: a sequence that is not text or bytes."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


# -- built-in unwrappers -------------------------------------------------------


def is_harness_result(value: Any) -> bool:
    """``adapt_agent.harness.RunResult``, marked by a class attribute.

    Checked by marker rather than by import, so this module never loads the
    harness. It has to be claimed explicitly: the result is a dataclass, and a
    dataclass nobody claims is read as a declared structured output and
    returned whole.
    """
    return getattr(type(value), "_adapt_harness_result", False) is True


def unwrap_harness_result(value: Any) -> Any:
    return value.output


def is_pydantic_ai_result(value: Any) -> bool:
    """Pydantic AI ``AgentRunResult``: run output plus a message-history API."""
    if not (hasattr(value, "output") or hasattr(value, "data")):
        return False
    return callable(getattr(value, "all_messages", None)) or callable(
        getattr(value, "new_messages", None)
    )


def unwrap_pydantic_ai_result(value: Any) -> Any:
    output = value.output if hasattr(value, "output") else value.data
    return "" if output is None else output


def is_openai_agents_result(value: Any) -> bool:
    """OpenAI Agents SDK ``RunResult``: carries ``final_output``."""
    return hasattr(value, "final_output")


def unwrap_openai_agents_result(value: Any) -> Any:
    """The final output, which a run that stopped for an approval does not have yet."""
    return "" if value.final_output is None else value.final_output


def is_crewai_output(value: Any) -> bool:
    """CrewAI returns CrewOutput for a crew and LiteAgentOutput for a single agent."""
    return hasattr(value, "raw") and (
        hasattr(value, "tasks_output")
        or (hasattr(value, "agent_role") and hasattr(value, "usage_metrics"))
    )


def unwrap_crewai_output(value: Any) -> Any:
    return getattr(value, "raw", None)


def is_openai_agents_item(value: Any) -> bool:
    """OpenAI Agents SDK run item: wraps a Responses item as ``raw_item``."""
    return (
        not isinstance(value, Mapping)
        and hasattr(value, "agent")
        and getattr(value, "raw_item", None) is not None
    )


def unwrap_openai_agents_item(value: Any) -> Any:
    return value.raw_item


def is_crewai_task_output(value: Any) -> bool:
    """CrewAI ``TaskOutput``: one task's raw text plus the task it answers."""
    return (
        isinstance(getattr(value, "raw", None), str)
        and hasattr(value, "description")
        and hasattr(value, "agent")
    )


def is_model_response(value: Any) -> bool:
    """Pydantic AI ``ModelResponse``: ``kind == "response"`` plus ``parts``."""
    return getattr(value, "kind", None) == "response" and isinstance(
        getattr(value, "parts", None), Sequence
    )


def unwrap_model_response(value: Any) -> Any:
    """Join the text parts; tool calls and thinking parts are not the answer.

    A response with no text is a structured run answering through its output
    tool (``final_result`` by default): the arguments of that call *are* the
    answer.
    """
    texts = [
        part.content
        for part in value.parts
        if getattr(part, "part_kind", None) == "text" and isinstance(part.content, str)
    ]
    if texts:
        return "".join(texts)
    for part in value.parts:
        if not is_output_tool_call(part):
            continue
        args = getattr(part, "args", None)
        if isinstance(args, str) and args.strip():
            return args
        if isinstance(args, Mapping):
            return args_json(args)
    return ""


def is_output_tool_call(part: Any) -> bool:
    """A Pydantic AI call to the run's output tool, ``final_result`` by default."""
    return getattr(part, "part_kind", None) == "tool-call" and str(
        getattr(part, "tool_name", "")
    ).startswith("final_result")


def args_json(args: Mapping[Any, Any]) -> str | None:
    """Tool-call arguments as JSON text, or ``None`` when they cannot be written."""
    try:
        return json.dumps(dict(args), default=str)
    except (TypeError, ValueError):
        return None


def is_claude_result_message(value: Any) -> bool:
    """Claude Agent SDK ``ResultMessage``: final ``result`` text + ``subtype``.

    An *error* result (``is_error`` set, or an ``error_*`` subtype such as
    ``error_max_turns``) matches too, even though it carries no ``result``
    text: it is the run's terminal message, and it says there is no answer.
    """
    if not hasattr(value, "subtype"):
        return False
    result = getattr(value, "result", None)
    return isinstance(result, str) or is_error_result(value)


def is_error_result(value: Any) -> bool:
    """A terminal run-result message reporting that the run failed.

    Shape-based (Claude Agent SDK ``ResultMessage``): a ``subtype`` *and* a
    ``result`` slot, with ``is_error`` true or an ``error*`` subtype. A stream
    that ends in one has no final answer -- text an earlier turn produced on
    the way to the failure is not it.
    """
    if not (hasattr(value, "subtype") and hasattr(value, "result")):
        return False
    if getattr(value, "is_error", False) is True:
        return True
    subtype = getattr(value, "subtype", None)
    return isinstance(subtype, str) and subtype.lower().startswith("error")


def unwrap_claude_result_message(value: Any) -> Any:
    if is_error_result(value):
        return ""
    return getattr(value, "result", None)


# -- message roles ---------------------------------------------------------------

#: OpenAI Responses item types that are tool traffic or reasoning, never the answer.
_TOOL_ITEM_TYPES = frozenset(
    {
        "function_call_output",
        "computer_call_output",
        "reasoning",
        "tool_result",
    }
)

#: Item types that are the assistant calling a tool: a turn of the agent's with no answer.
_TOOL_CALL_ITEM_TYPES = frozenset({"function_call", "computer_call"})

_ASSISTANT_ROLES = frozenset({"assistant", "ai", "model", "aimessage", "assistantmessage"})
_OTHER_ROLES = frozenset(
    {
        "user",
        "human",
        "system",
        "developer",
        "tool",
        "function",
        "tool_result",
        "humanmessage",
        "usermessage",
        "systemmessage",
        "toolmessage",
        "functionmessage",
    }
)


def role_token(raw: Any) -> str | None:
    """Normalise a role-ish value (string or enum) to a known role token."""
    raw = getattr(raw, "value", raw)
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower()
    if token.endswith("chunk"):  # LangChain streaming: "AIMessageChunk"
        token = token[: -len("chunk")]
    if token in _ASSISTANT_ROLES:
        return "assistant"
    if token in _OTHER_ROLES:
        return "other"
    return None


def message_role(item: Any) -> str | None:
    """Classify a stream element as ``"assistant"``, ``"other"`` or unknown.

    ``"other"`` covers every speaker whose text is *not* the agent's answer:
    the user's prompt, a system prompt, a tool call or a tool result. ``None``
    means the element is not recognisably a conversation turn (a plain record,
    a content block, a framework result object), so role filtering does not
    apply to it.

    A ``role`` or ``type`` field alone does not make something a message: a
    record such as ``{"name": "Ann", "role": "developer"}`` or ``{"type":
    "tool", "name": "hammer"}`` is data. The element must also carry
    ``content`` or ``parts``. Recognised: OpenAI / Anthropic / Gemini dicts
    and SDK objects, Microsoft Agent Framework's enum-like role, a LangChain
    ``type`` (``human`` / ``ai`` / ``tool`` / ...), OpenAI Responses items
    (``function_call``, ``function_call_output``, ``reasoning``), a Google
    ADK event's ``author`` and ``content.role``, Pydantic AI's ``kind``, and
    -- for the Claude Agent SDK, whose message classes carry neither -- the
    class name (``UserMessage`` / ``AssistantMessage`` / ``SystemMessage``).
    """
    if is_scalar(item):
        return None
    if isinstance(item, Mapping):
        return mapping_role(item)
    try:
        return object_role(item)
    except Exception:
        return None


def first_role(values: Iterable[Any]) -> str | None:
    """The first of ``values`` that reads as a role token."""
    for raw in values:
        role = role_token(raw)
        if role is not None:
            return role
    return None


def mapping_role(item: Mapping[Any, Any]) -> str | None:
    """:func:`message_role` for a message written as a mapping."""
    if item.get("type") in _TOOL_ITEM_TYPES:
        return "other"
    if item.get("type") in _TOOL_CALL_ITEM_TYPES and "call_id" in item:
        return "assistant"
    if not any(key in item for key in ("content", "parts", "tool_calls")):
        return None
    return first_role(item.get(key) for key in ("role", "type"))


def object_role(item: Any) -> str | None:
    """:func:`message_role` for a message object; it may raise on an odd shape."""
    raw_item = getattr(item, "raw_item", None)
    if raw_item is not None and hasattr(item, "agent"):
        # OpenAI Agents SDK run item: the role is the wrapped Responses item's.
        return message_role(raw_item)
    if getattr(item, "type", None) in _TOOL_ITEM_TYPES:
        return "other"
    if getattr(item, "type", None) in _TOOL_CALL_ITEM_TYPES and hasattr(item, "call_id"):
        return "assistant"
    kind = getattr(item, "kind", None)  # Pydantic AI ModelRequest / ModelResponse
    if kind in ("request", "response") and hasattr(item, "parts"):
        return "assistant" if kind == "response" else "other"
    return content_role(item)


def content_role(item: Any) -> str | None:
    """The speaker of a content-bearing message object, by its fields or class name.

    Only ``*Message`` class names count: a record class that happens to be
    called ``Model`` or ``Tool`` is not a conversation turn. An object with no
    content at all is a turn only by class (a Claude ``SystemMessage``).
    """
    class_name = type(item).__name__.lower()
    by_class = role_token(class_name) if class_name.endswith("message") else None
    content = getattr(item, "content", None)
    if content is None and not hasattr(item, "parts"):
        if not hasattr(item, "content"):
            return by_class
        return by_class or role_of_attrs(item)
    if hasattr(content, "parts"):  # Google ADK event wrapping a GenAI Content
        return adk_event_role(item, content) or by_class
    return role_of_attrs(item) or by_class


def adk_event_role(event: Any, content: Any) -> str | None:
    """A Google ADK event's speaker: its content's ``role``, or a non-agent ``author``."""
    role = role_token(getattr(content, "role", None))
    if role is not None:
        return role
    if role_token(getattr(event, "author", None)) == "other":
        return "other"
    return None


def role_of_attrs(item: Any) -> str | None:
    return first_role(getattr(item, name, None) for name in ("role", "type"))


def turn_is_empty(item: Any) -> bool:
    """Whether an assistant turn is *recognisably* empty, not merely unreadable.

    True for ``content`` that is ``None``, blank, or a list of parts with no
    text (a turn that only called a tool). False for a shape this module does
    not know how to read -- that falls back to scanning the stream as before
    rather than declaring the answer empty. A Pydantic AI response whose only
    part is the output-tool call is a structured answer, not an empty turn.
    """
    if isinstance(item, Mapping):
        return mapping_turn_is_empty(item)
    raw_item = getattr(item, "raw_item", None)
    if raw_item is not None and hasattr(item, "agent"):
        return turn_is_empty(raw_item)
    if getattr(item, "type", None) in _TOOL_CALL_ITEM_TYPES:
        return True
    if is_model_response(item):
        return bool(unwrap_model_response(item) == "")
    if not (hasattr(item, "content") or hasattr(item, "parts")):
        return False
    content = getattr(item, "content", None)
    if content is None and hasattr(item, "parts"):
        content = getattr(item, "parts", None)
    return content_is_empty(content)


def mapping_turn_is_empty(item: Mapping[Any, Any]) -> bool:
    """:func:`turn_is_empty` for a turn written as a mapping."""
    if item.get("type") in _TOOL_CALL_ITEM_TYPES:
        return True
    if "content" not in item and "parts" not in item:
        return "tool_calls" in item  # a dumped OpenAI message without its empty fields
    return content_is_empty(item.get("content", item.get("parts")))


def content_is_empty(content: Any) -> bool:
    """Whether a turn's content carries no text; content of an unknown shape is not empty."""
    if hasattr(content, "parts"):
        content = getattr(content, "parts", None)
    if content is None:
        return True
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, Sequence) and not isinstance(content, bytes):
        return not parts_text(content)
    return False


def is_silent_turn(value: Any) -> bool:
    """An assistant's message that says nothing, such as one that only calls a tool.

    Handed back as unreadable, it would be graded on the arguments of its calls.
    Gemini's response has the parts of its message, but no role.
    """
    role = message_role(value)
    if role is None and not isinstance(value, Mapping) and is_content_parts(value):
        calls = any(get(part, "function_call") is not None for part in value.parts)
        return calls and parts_text(value.parts) is None
    return role == "assistant" and turn_is_empty(value) and not says_it_elsewhere(value)


def says_it_elsewhere(message: Any) -> bool:
    """Whether OpenAI put a refusal, or what a voice model said, beside an empty ``content``."""
    return bool(get(message, "refusal") or get(message, "audio"))


def is_maf_response(value: Any) -> bool:
    """Microsoft Agent Framework ``AgentResponse`` / ``ChatResponse``.

    ``AgentResponse`` was called ``AgentRunResponse`` before agent-framework
    1.14; both are matched, because the check is on shape, not name.

    Both carry a ``messages`` list and a ``text`` convenience property that
    concatenates the text content of the messages.
    """
    if not (hasattr(value, "messages") and hasattr(value, "text")):
        return False
    return not callable(getattr(value, "text", None))


def unwrap_maf_response(value: Any) -> Any:
    """The response's ``text``, or its messages when a user or tool message is among them.

    ``text`` concatenates every message. A response normally holds only the
    agent's own, but when it holds another speaker's too the message list is
    read instead, so the role rules apply and the prompt is not scored. A
    response of tool calls alone has no text in any message, and no answer.
    """
    messages = getattr(value, "messages", None)
    if is_sequence(messages):
        if any(message_role(message) == "other" for message in messages):
            return messages
    text = getattr(value, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    if is_sequence(messages) and all(getattr(message, "text", None) == "" for message in messages):
        return ""
    return messages


def is_chat_message(value: Any) -> bool:
    """A chat message: ``content`` plus a ``role``/``type`` discriminator.

    Covers LangChain ``BaseMessage`` (``content`` + ``type``), Anthropic SDK
    messages (``content`` + ``role``), and similar shapes.
    """
    if not hasattr(value, "content"):
        return False
    if hasattr(value, "role") or hasattr(value, "type"):
        return True
    # Claude Agent SDK messages carry neither: ``AssistantMessage(content=[...])``.
    return type(value).__name__.lower().endswith("message")


def unwrap_chat_message(value: Any) -> Any:
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if is_sequence(content):
        return parts_text(content)
    return content


def is_adk_event(value: Any) -> bool:
    """Google ADK ``Event``: wraps a GenAI ``Content`` under ``.content``."""
    content = getattr(value, "content", None)
    return content is not None and hasattr(content, "parts")


def unwrap_adk_event(value: Any) -> Any:
    return getattr(value, "content", None)


def is_content_parts(value: Any) -> bool:
    """A GenAI ``Content``-like object: a ``parts`` list of text-bearing parts."""
    return is_sequence(getattr(value, "parts", None))


def unwrap_content_parts(value: Any) -> Any:
    return parts_text(getattr(value, "parts", ()))


def is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def unwrap_mapping(value: Any) -> Any:
    for key in _MAPPING_KEYS:
        if key not in value:
            continue
        candidate = value[key]
        if candidate is None or (isinstance(candidate, str) and not candidate):
            continue
        return candidate
    return "" if is_empty_result(value) and not says_it_elsewhere(value) else None


def is_empty_result(value: Mapping[Any, Any]) -> bool:
    """Whether a mapping with nothing under any usual key is an agent's result without an answer.

    Graded as it stands, the result is what its tools returned, which often holds
    the expected words. A record may have an empty field of such a name too
    (``{"text": "", "label": "spam"}``) and is handed back whole. What tells them
    apart is ``output`` or ``tool_calls`` beside it, a governed adapter's mark, or
    that there is nothing else in it.
    """
    keys = [key for key in _MAPPING_KEYS if key in value]
    if not keys:
        return "tool_calls" in value and _RUN_KEYS.issuperset(value)
    return (
        len(value) == 1
        or "tool_calls" in value
        or any(key in _OUTPUT_KEYS for key in keys)
        or getattr(value, _GOVERNED_ENVELOPE_MARKER, False) is True
    )


def is_own_result(value: Any) -> bool:
    """An object with the fields of the plain mapping that a custom agent returns.

    A dataclass or a model of that form is no structured answer. Handed back
    whole, what a tool returned would be graded with what the agent said.
    """
    return hasattr(value, "output") and hasattr(value, "tool_calls")


def unwrap_own_result(value: Any) -> Any:
    return "" if value.output is None else value.output


def is_object(value: Any) -> bool:
    return True


def unwrap_object_attrs(value: Any) -> Any:
    for name in _ATTR_NAMES:
        try:
            candidate = getattr(value, name, None)
        except Exception:
            continue
        if candidate is None or callable(candidate):
            continue
        if isinstance(candidate, str) and not candidate:
            continue
        return candidate
    return None


#: Content-part types that never carry the answer, even with a ``text`` field of their own.
_NON_ANSWER_PART_TYPES = frozenset(
    {
        "thinking",
        "redacted_thinking",
        "reasoning",
        "tool_use",
        "server_tool_use",
        "tool_result",
        "function_call",
        "function_call_output",
    }
)


def is_message_mapping(value: Any) -> bool:
    """A chat message as a plain dict: a speaker plus ``content`` or ``parts``.

    ``{"role": "assistant", "content": [...]}`` (OpenAI / Anthropic),
    ``{"role": "model", "parts": [...]}`` (Gemini), ``{"type": "ai", "content":
    ...}`` (a dumped LangChain message).
    """
    if not isinstance(value, Mapping):
        return False
    if not ("role" in value or "type" in value):
        return False
    return "content" in value or "parts" in value


def unwrap_message_mapping(value: Any) -> Any:
    content = value.get("content", value.get("parts"))
    if isinstance(content, str):
        return content
    if is_sequence(content):
        return parts_text(content)
    if isinstance(content, Mapping) and isinstance(content.get("parts"), Sequence):
        return parts_text(content["parts"])
    return None


def parts_text(parts: Sequence[Any]) -> str | None:
    """Join the text carried by content parts (dicts, part objects, or strings).

    Returns ``None`` when no part carries text, so callers can fall through to
    other extraction strategies (e.g. a parts list of pure function calls).
    """
    texts: list[str] = []
    for part in parts:
        text = part_text(part)
        if text:
            texts.append(text)
    if not texts:
        return None
    return "\n".join(texts)


def part_text(part: Any) -> str | None:
    """The answer text one content part carries, if any.

    Thinking, reasoning and tool parts carry none, even with a ``text`` field;
    so does a Gemini thought part (``thought=True``), which is the model's
    reasoning rather than its answer.
    """
    if isinstance(part, str):
        return part
    if isinstance(part, Mapping):
        if part.get("type") in _NON_ANSWER_PART_TYPES or part.get("thought") is True:
            return None
        text = part.get("text")
    elif getattr(part, "type", None) in _NON_ANSWER_PART_TYPES:
        return None
    elif getattr(part, "thought", None) is True:
        return None
    else:
        text = getattr(part, "text", None)
    return text if isinstance(text, str) else None


#: Built-in ``(name, predicate, unwrap)`` entries, most specific first.
_BUILTIN_EXTRACTORS: list[tuple[str, ExtractorPredicate, ExtractorFn]] = [
    ("adapt_harness_result", is_harness_result, unwrap_harness_result),
    ("pydantic_ai_result", is_pydantic_ai_result, unwrap_pydantic_ai_result),
    ("openai_agents_result", is_openai_agents_result, unwrap_openai_agents_result),
    ("openai_agents_item", is_openai_agents_item, unwrap_openai_agents_item),
    ("crewai_output", is_crewai_output, unwrap_crewai_output),
    ("crewai_task_output", is_crewai_task_output, unwrap_crewai_output),
    ("pydantic_ai_model_response", is_model_response, unwrap_model_response),
    ("claude_result_message", is_claude_result_message, unwrap_claude_result_message),
    ("microsoft_agent_framework_response", is_maf_response, unwrap_maf_response),
    ("chat_message", is_chat_message, unwrap_chat_message),
    ("chat_message_mapping", is_message_mapping, unwrap_message_mapping),
    ("google_adk_event", is_adk_event, unwrap_adk_event),
    ("content_parts", is_content_parts, unwrap_content_parts),
    ("mapping_keys", is_mapping, unwrap_mapping),
    ("object_attrs", is_object, unwrap_object_attrs),
]

#: Tried before those where the answer is wanted as text; a structured check still gets the whole.
_TEXT_EXTRACTORS: list[tuple[str, ExtractorPredicate, ExtractorFn]] = [
    ("silent_turn", is_silent_turn, lambda value: ""),
    ("own_result", is_own_result, unwrap_own_result),
]

#: User-registered entries; always tried before the built-ins.
_CUSTOM_EXTRACTORS: list[tuple[str, ExtractorPredicate, ExtractorFn]] = []


def register_extractor(name: str, predicate: ExtractorPredicate, unwrap: ExtractorFn) -> None:
    """Register a custom output extractor tried before the built-ins.

    Args:
        name: Stable identifier. Re-registering an existing name replaces it.
        predicate: ``value -> bool`` deciding whether ``unwrap`` applies.
        unwrap: ``value -> inner`` removing one wrapper layer. Return ``None``
            to decline (the next extractor is tried); any other value is
            extracted recursively.
    """
    global _CUSTOM_EXTRACTORS
    _CUSTOM_EXTRACTORS = [entry for entry in _CUSTOM_EXTRACTORS if entry[0] != name]
    _CUSTOM_EXTRACTORS.append((name, predicate, unwrap))


def available_extractors() -> list[str]:
    """Return the names of all registered extractors (custom first)."""
    return [name for name, _, _ in (*_CUSTOM_EXTRACTORS, *_BUILTIN_EXTRACTORS)]


def specific_extractors(
    for_text: bool = False,
) -> list[tuple[str, ExtractorPredicate, ExtractorFn]]:
    """Every registered extractor but the attribute catch-all, which matches anything."""
    return [
        entry
        for entry in (
            *_CUSTOM_EXTRACTORS,
            *(_TEXT_EXTRACTORS if for_text else ()),
            *_BUILTIN_EXTRACTORS,
        )
        if entry[2] is not unwrap_object_attrs
    ]


def unwrap_specific(value: Any, for_text: bool = False) -> Any:
    """``value`` less one layer, peeled by the first specific extractor that can, else ``None``.

    An extractor that raises, or declines by returning ``None`` or ``value``
    itself, is passed over.
    """
    for _, predicate, unwrap in specific_extractors(for_text):
        try:
            if not predicate(value):
                continue
            inner = unwrap(value)
        except Exception:
            continue
        if inner is not None and inner is not value:
            return inner
    return None


def extract_output_text(value: Any) -> Any:
    """Extract the final response text from a framework-native run result.

    Best-effort and total: when ``value`` (or something nested inside it) is a
    recognised framework shape the extracted text is returned; a value that is
    already a string comes back as-is; anything unrecognised is returned
    **unchanged** (never stringified), so structured outputs still reach metrics
    like ``json_subset`` intact. ``None`` becomes ``""`` (no output).

    Lists and tuples are treated as message/event streams and scanned from the
    end for the last element yielding non-empty text -- matching how Google ADK
    event streams and drained async generators (e.g. Claude Agent SDK messages)
    present the final response.
    """
    return extract(value, _MAX_DEPTH)


def extract_output_payload(value: Any) -> Any:
    """Unwrap the framework envelope but **keep the structure**.

    :func:`extract_output_text` is the right default for text and number checks,
    but it flattens a structured answer: a Microsoft ``AgentResponse`` is a
    recognised shape, so it becomes ``.text`` and the object is gone. The only
    escape used to be ``output_extractor=None``, which unwraps nothing at all
    and leaves a metric scoring a ``repr()``. Neither is what a structured-output
    agent needs.

    This extractor takes the middle path -- strip the framework wrapper, then
    recover the payload:

    * a mapping or sequence comes back unchanged;
    * a declared structured output -- a Pydantic model or a dataclass -- becomes
      a dict, so the field names survive for `field_match` even when one of them
      is called ``answer`` or ``result``; framework wrappers are recognised
      first, because several (Pydantic AI's ``AgentRunResult``, the OpenAI SDK's
      ``RunResult``) are themselves dataclasses;
    * a JSON string is parsed back into an object, including one wrapped in a
      `````json`` fence, which is how most models emit structured answers;
    * anything that is not JSON is returned as the extracted text, so a
      partially-structured pipeline degrades to text rather than to an error.

    Use it with :func:`~adapt_agent.optimization.metrics.json_subset` or
    :func:`~adapt_agent.optimization.metrics.field_match`;
    :func:`~adapt_agent.optimization.evals.evaluate_agent` selects it
    automatically when the metrics you asked for are structural.
    """
    unwrapped = unwrap_envelope(value, _MAX_DEPTH)
    if isinstance(unwrapped, Mapping) or is_sequence(unwrapped):
        return unwrapped
    as_dict = model_to_dict(unwrapped)
    if as_dict is not None:
        return as_dict

    text = extract_output_text(unwrapped)
    if isinstance(text, str):
        parsed = parse_json(text)
        if parsed is not None:
            return parsed
    return text


def unwrap_envelope(value: Any, depth: int) -> Any:
    """Peel framework wrappers off ``value`` without collapsing it to text.

    Applies the same registered extractors as :func:`extract_output_text`, but
    stops as soon as the inner value is structured rather than continuing down
    to a string.

    Order matters in both directions here. The attribute catch-all matches
    everything, so it runs last, after the declared-model check: run first, it
    would peel a dataclass ``Answer(answer="Paris")`` to ``"Paris"`` by its
    conventional field name, losing the field ``field_match`` scores. Yet the
    declared-model check must come after the *specific* extractors, because
    several framework results are declared themselves (Pydantic AI's
    ``AgentRunResult`` and the OpenAI SDK's ``RunResult`` are dataclasses), and
    converting one would return the wrapper's own fields rather than the
    answer inside it.
    """
    if value is None or isinstance(value, (str, bytes)) or depth <= 0:
        return value
    if isinstance(value, Mapping):
        return unwrap_mapping_envelope(value, depth)
    if isinstance(value, Sequence):
        return unwrap_stream(value, depth)
    inner = unwrap_specific(value)
    if inner is not None:
        return unwrap_envelope(inner, depth - 1)
    declared = declared_model_to_dict(value)
    if declared is not None:
        return declared
    inner = unwrap_object_attrs(value)
    if inner is not None and inner is not value:
        return unwrap_envelope(inner, depth - 1)
    return value


def unwrap_mapping_envelope(value: Mapping[Any, Any], depth: int) -> Any:
    """Peel a mapping that wraps the payload; keep one that *is* the payload.

    Returning an envelope as the payload makes every structural metric score
    0.0 against the real fields. Three kinds of mapping are envelopes:

    * a governed adapter's own wrapper. The shape alone cannot say whether
      ``{"result": [...]}`` is a wrapper or a one-field answer, so the adapter
      marks it (duck-typed: nothing is imported). The marker, not the key
      count, identifies it: an adapter may set run metadata beside the
      payload -- a drained stream's ``updates``, a paused run's
      ``interruptions`` or ``user_input_requests`` -- and that must not put
      the wrapper back in front of the answer;
    * a LangGraph state from a graph built with ``response_format=``:
      ``{"messages": [...], "structured_response": <the answer>}``. It has
      more than one key, so the single-key rule below never fires. It must be
      recognised as a state, not merely carry the key: on its own
      ``structured_response`` is an ordinary field name, and peeling
      ``{"structured_response": {...}, "request_id": "42"}`` would lose the
      sibling columns;
    * a single conventional key holding something that still needs
      unwrapping (see :func:`peel_single_key`).
    """
    if getattr(value, _GOVERNED_ENVELOPE_MARKER, False) and (
        _GOVERNED_ENVELOPE_KEY in value or len(value) == 1
    ):
        return unwrap_envelope(governed_payload(value), depth - 1)
    if is_graph_state(value):
        declared = value.get(_STRUCTURED_STATE_KEY)
        if declared is not None and not is_scalar(declared):
            return unwrap_envelope(declared, depth - 1)
    if len(value) == 1:
        return peel_single_key(value, depth)
    return value


def governed_payload(value: Mapping[Any, Any]) -> Any:
    """What a governed adapter's wrapper holds: its ``result``, else its only value."""
    if _GOVERNED_ENVELOPE_KEY in value:
        return value[_GOVERNED_ENVELOPE_KEY]
    (key,) = value.keys()
    return value[key]


def peel_single_key(value: Mapping[Any, Any], depth: int) -> Any:
    """The payload of a one-key envelope, or ``value`` itself when it is a one-field answer.

    A governed adapter's ``execute`` wraps a non-dict framework result as
    ``{"result": <payload>}`` and returns a dict result untouched, so
    ``{"result": {...}}`` is never an envelope, and ``{"result": ["A", "B"]}``
    is one only when those elements are framework messages rather than plain
    values. So the key is peeled only when it is a conventional one and what
    it holds still unwraps further: a genuine answer such as ``{"result":
    "granted"}`` or ``{"answer": "Paris"}`` must survive intact, or
    ``field_match`` would find its field gone.
    """
    (key,) = value.keys()
    inner = value[key]
    if key not in _MAPPING_KEYS or is_scalar(inner):
        return value
    peeled = unwrap_envelope(inner, depth - 1)
    return value if peeled is inner else peeled


def unwrap_stream(value: Sequence[Any], depth: int) -> Any:
    """Find the final payload in a drained message/event stream.

    An async framework's result is materialised into a *list* -- a Claude Agent
    SDK message stream, a Google ADK event stream. Returning that list as the
    payload makes every structural metric score 0.0 against the real fields,
    because the answer is still inside the last message.

    Scanned from the end, like :func:`extract_sequence`, and only elements that
    a registered extractor actually *recognises* count: a genuine structured
    list (a list of records the dataset expects) contains nothing recognisable
    and is returned unchanged. A stream that ends in an error result has no
    payload, and what an earlier turn said on the way to the failure is not
    one.
    """
    for item in reversed(value):
        if is_scalar(item):
            continue
        if is_error_result(item):
            return ""
        role = message_role(item)
        if role == "other":
            continue  # the user's prompt or a tool result is never the agent's answer
        if role == "assistant":
            return unwrap_final_turn(item, value, depth)
        if is_plain_record(item):
            # A list of declared records is the answer, and converting one would drop the rest.
            return value
        unwrapped = unwrap_envelope(item, depth - 1)
        if is_peeled(unwrapped, item):
            return unwrapped
    return value


def unwrap_final_turn(item: Any, stream: Sequence[Any], depth: int) -> Any:
    """The payload of a stream's final assistant turn, which is the answer even when empty.

    An empty turn means the run stopped on a tool call, or said nothing. A turn
    that cannot be peeled here (a plain ``{"role", "content"}`` dict) sends the
    stream back whole, and text extraction, which applies the same role rules,
    reads the answer out of it.
    """
    if turn_is_empty(item):
        return ""
    unwrapped = unwrap_envelope(item, depth - 1)
    return unwrapped if is_peeled(unwrapped, item) else stream


def is_peeled(unwrapped: Any, item: Any) -> bool:
    """Whether unwrapping ``item`` produced something other than itself or nothing."""
    return unwrapped is not item and unwrapped is not None and unwrapped != ""


def is_plain_record(value: Any) -> bool:
    """A declared model (a dataclass or Pydantic model) that is no framework's wrapper."""
    return is_declared_model(value) and not is_recognised_wrapper(value)


def is_recognised_wrapper(value: Any) -> bool:
    """Whether a *specific* framework extractor claims ``value``.

    Excludes the generic attribute catch-all, which matches everything. Used to
    tell a framework object that happens to be declared (a CrewAI ``CrewOutput``
    is a Pydantic model) from a plain record of the same kind.
    """
    for _, predicate, _ in specific_extractors():
        try:
            if predicate(value):
                return True
        except Exception:
            continue
    return False


def is_graph_state(value: Mapping[Any, Any]) -> bool:
    """Whether ``value`` is a LangGraph state rather than an answer of that shape.

    ``messages`` alone is too weak a signal -- a structured answer may have a
    field of that name. The discriminator is what LangGraph guarantees about it:
    ``add_messages`` coerces every entry to a ``BaseMessage``, so a real state's
    ``messages`` is a non-empty list of *message objects*, never of plain
    strings or records.

    ``remaining_steps`` deliberately plays no part. It is declared
    ``NotRequired`` and managed by ``RemainingStepsManager``, so it is absent
    from the output state -- a real run returns exactly ``['messages',
    'structured_response']``, and requiring it would reject every genuine
    LangGraph result.
    """
    messages = value.get(_MESSAGES_KEY)
    if not is_sequence(messages):
        return False
    return bool(messages) and all(is_chat_message(item) for item in messages)


def is_declared_model(value: Any) -> bool:
    """Whether ``value`` *advertises* its own fields -- a dataclass or a model.

    Deliberately narrower than "has a ``dict()`` method": a framework result
    object that merely happens to expose one must still go through the
    registered extractors, or unwrapping would stop one layer too early.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return True
    # Asked of the class: reading `model_fields` off an instance warns in Pydantic 2.11.
    cls = type(value)
    return hasattr(cls, "model_fields") or hasattr(cls, "__fields__")  # pydantic v2 / v1


def declared_model_to_dict(value: Any) -> dict[str, Any] | None:
    """Convert an object that declares itself structured, else ``None``."""
    if not is_declared_model(value):
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclass_to_dict(value)
    return model_to_dict(value)


def dataclass_to_dict(value: Any) -> dict[str, Any] | None:
    """A dataclass instance's fields as a dict, or ``None`` if they cannot be read."""
    try:
        return {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
    except Exception:
        return None


def model_to_dict(value: Any) -> dict[str, Any] | None:
    """Convert a Pydantic (v1 or v2) model or dataclass-like object to a dict."""
    for attr in ("model_dump", "dict"):
        method = getattr(value, attr, None)
        if callable(method):
            try:
                dumped = method()
            except Exception:
                continue
            if isinstance(dumped, dict):
                return dumped
    return None


def parse_json(text: str) -> Any | None:
    """Parse ``text`` as JSON, tolerating a ``` fence. ``None`` if it is not JSON."""
    candidate = text.strip()
    if candidate.startswith("```"):
        # ```json\n{...}\n``` -- drop the fence lines and keep the body.
        lines = candidate.splitlines()
        if len(lines) >= 2:
            body = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
            candidate = "\n".join(body).strip()
    if not candidate or candidate[0] not in "{[":
        return None
    try:
        return json.loads(candidate)
    except ValueError:
        return None


def extract(value: Any, depth: int) -> Any:
    """The text inside ``value``, peeled one recognised layer at a time.

    A declared structured output (a dataclass or a Pydantic model) is not a
    wrapper around text, so it comes back **unchanged** -- the documented
    behaviour for anything unrecognised, and what lets a per-row
    ``field_match`` still see its fields. Only the generic attribute peel
    would flatten it, and only when a field happens to be *named* like an
    envelope: ``Answer(answer="Paris")`` became ``"Paris"`` while
    ``Triage(lane="NOS")`` survived, which is no contract at all. The check
    comes after the specific extractors because plenty of recognised shapes
    are declared too: a LangChain ``AIMessage`` is a Pydantic model, and it
    must still be peeled to its content.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if depth <= 0:
        return value
    if isinstance(value, Sequence):
        return extract_sequence(value, depth)
    inner = unwrap_specific(value, for_text=True)
    if inner is not None:
        return extract(inner, depth - 1)
    if is_declared_model(value):
        return value
    inner = unwrap_object_attrs(value)
    if inner is not None and inner is not value:
        return extract(inner, depth - 1)
    return "" if get(value, "output") == "" else value


def extract_sequence(value: Sequence[Any], depth: int) -> Any:
    """Scan a message/event stream from the end for the final extractable text.

    An error result (Claude's ``error_max_turns``, say) means the run has no
    answer, and interim text from an earlier turn must not be scored as one.
    A user prompt, system prompt or tool result is never the answer either:
    scoring it would let an agent that said nothing "answer" with the
    question, or with whatever a tool returned. A conversation with no
    assistant turn at all is therefore empty. When no element yields text the
    sequence comes back unchanged, so structured outputs (a list of records
    scored by a custom metric) survive.
    """
    if not value:
        return ""
    conversation = False
    unreadable = False
    for item in reversed(value):
        if is_error_result(item):
            return ""
        role = message_role(item)
        if role == "other":
            conversation = True
            continue
        settled = settled_text(item, role, depth)
        if settled is not None:
            return settled
        if role == "assistant":
            unreadable = True
    if conversation and not unreadable:
        return ""
    return value


def settled_text(item: Any, role: str | None, depth: int) -> str | None:
    """The answer one stream element settles, or ``None`` to keep scanning.

    An element with text settles it. So does an empty *final* assistant turn
    (the run stopped on a tool call, or the model returned nothing): the
    output is empty, since an earlier turn's text is not the answer. A turn
    this module simply cannot read is different, and the scan carries on.
    """
    extracted = extract(item, depth - 1)
    if isinstance(extracted, str) and extracted.strip():
        return extracted
    if role == "assistant" and turn_is_empty(item):
        return ""
    return None


# -- trajectories: what the agent *did* ----------------------------------------


#: The ``type`` of a harness interpreter's call, which holds code; the calls that code made follow it.
CODE_CALL = "adapt_code_interpreter"


@dataclasses.dataclass
class ToolCall:
    """One tool invocation recovered from an agent run.

    Args:
        name: The tool's name as the framework reported it.
        arguments: The arguments the model supplied, as a mapping. A JSON
            string is parsed; anything unparseable is kept under ``"_raw"``.
        result: The tool's return value, when the run recorded it.
        id: The framework's call id, used to pair calls with their results.
        type: The framework's own word for the call, such as
            ``"web_search_call"``, when the model's provider or the framework
            ran the tool, or :data:`CODE_CALL` for a harness interpreter's. A
            check can name the call by it too.
    """

    name: str
    arguments: dict[str, Any] = dataclasses.field(default_factory=dict)
    result: Any = None
    id: str | None = None
    type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        for field in ("result", "id", "type"):
            if getattr(self, field) is not None:
                out[field] = getattr(self, field)
        return out


@dataclasses.dataclass
class Trajectory:
    """The tool calls an agent made, in order, and how many model turns it took.

    ``steps`` counts model responses (one per LLM round trip) when the result
    exposes them, and is ``None`` when it cannot be told -- a step budget then
    refuses to score rather than guess.
    """

    tool_calls: list[ToolCall] = dataclasses.field(default_factory=list)
    steps: int | None = None

    @property
    def tool_names(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return {"tool_calls": [c.to_dict() for c in self.tool_calls], "steps": self.steps}


class _TrajectoryBuilder:
    """Accumulates calls (each once, however often it surfaces) and pairs results onto them.

    ``recorded`` turns true at the first thing a tool call would have shown up
    in: a model's reply, a list of calls (an empty one too), an SDK's run
    result. Until then "no calls" only means that none were looked for.
    ``incomplete`` turns true at an answer known to leave calls out.
    """

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.made: set[tuple[str, str]] = set()
        self.by_id: dict[str, ToolCall] = {}
        self.pending_results: dict[str, Any] = {}
        self.steps = 0
        self.saw_steps = False
        self.explicit_steps: int | None = None
        self.recorded = False
        self.incomplete = False

    def call(self, name: Any, arguments: Any, call_id: Any = None, kind: Any = None) -> None:
        if not isinstance(name, str) or not name:
            return
        self.recorded = True
        cid = call_key(call_id)
        # By name too: some servers number the calls of every reply from ``call_0``.
        if cid is not None and (cid, name) in self.made:
            return  # the same call surfaced twice (e.g. a streamed event)
        call = ToolCall(name=name, arguments=coerce_arguments(arguments), id=cid, type=kind)
        if cid is not None:
            self.made.add((cid, name))
            self.by_id[cid] = call
            if cid in self.pending_results:
                call.result = self.pending_results.pop(cid)
        self.calls.append(call)

    def result(self, call_id: Any, value: Any, name: Any = None) -> None:
        self.recorded = True
        cid = call_key(call_id)
        if cid is not None:
            target = self.by_id.get(cid)
            if target is None:
                self.pending_results[cid] = value
                return
            target.result = value
            return
        # No id: attach to the latest call of that name still lacking a result.
        for call in reversed(self.calls):
            if call.result is None and (name is None or call.name == name):
                call.result = value
                return

    def replay(self, call: ToolCall) -> None:
        """Record a call recovered earlier, with its result when it has one."""
        self.call(call.name, call.arguments, call.id, call.type)
        if call.result is not None:
            self.result(call.id, call.result, call.name)

    def absorb(self, trajectory: Trajectory) -> None:
        """Take in a trajectory recorded earlier, its calls and step count as they were."""
        self.recorded = True
        for call in trajectory.tool_calls:
            self.replay(call)
        if trajectory.steps is not None:
            self.add_steps(trajectory.steps)

    def model_turn(self) -> None:
        self.recorded = True
        self.steps += 1
        self.saw_steps = True

    def add_steps(self, count: int) -> None:
        """Add a step count the result reports outright."""
        self.explicit_steps = (self.explicit_steps or 0) + count

    def build(self) -> Trajectory:
        steps = self.explicit_steps
        if steps is None and self.saw_steps:
            steps = self.steps
        return Trajectory(tool_calls=self.calls, steps=steps)


def call_key(call_id: Any) -> str | None:
    """A call id as the key calls and results pair on, or ``None`` when there is none."""
    return str(call_id) if call_id not in (None, "") else None


def coerce_arguments(arguments: Any) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, Mapping):
        return dict(arguments)
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except ValueError:
            return {"_raw": arguments}
        return dict(parsed) if isinstance(parsed, Mapping) else {"_raw": parsed}
    dumped = model_to_dict(arguments)
    if dumped is not None:
        return dumped
    return {"_raw": arguments}


def get(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def first(value: Any, *names: str) -> Any:
    """The first of these that ``value`` has."""
    return next((each for name in names if (each := get(value, name)) is not None), None)


def extract_trajectory(value: Any) -> Trajectory:
    """Recover the tool calls an agent made from a framework-native run result.

    Duck-typed like :func:`extract_output_text` -- no framework is imported.
    Recognised shapes:

    * LangGraph / LangChain: a state (or message list) whose ``AIMessage`` s
      carry ``tool_calls``; ``ToolMessage`` s supply the results.
    * Pydantic AI: ``AgentRunResult.all_messages()`` -- ``ToolCallPart`` and
      ``ToolReturnPart``.
    * OpenAI Agents SDK: ``RunResult.new_items`` -- ``ToolCallItem`` and
      ``ToolCallOutputItem``.
    * Google ADK: events whose ``content.parts`` carry ``function_call`` /
      ``function_response``.
    * Microsoft Agent Framework: ``AgentResponse.messages[*].contents`` of type
      ``function_call`` / ``function_result``. In a workflow's run result, those
      of every agent in it; the model turns are not counted there.
    * Claude Agent SDK: a message stream of ``AssistantMessage`` s holding
      ``ToolUseBlock`` s, with ``ToolResultBlock`` s in the replies.
    * OpenAI chat-completions messages (``tool_calls`` with ``function``) and
      Anthropic-style ``tool_use`` / ``tool_result`` content blocks.
    * A plain mapping for a custom agent: ``{"output": ..., "tool_calls":
      [{"name": ..., "arguments": {...}, "result": ...}], "steps": 3}``.

    A tool that the model's provider ran, such as a web search or one of a hosted
    MCP server, is a call too, if the result shows it. It goes by the tool's name.

    Anything unrecognised yields an empty trajectory -- never an error. That is
    not the same as a run that called nothing: :func:`read_trajectory` tells
    the two apart, and the trajectory metrics refuse the first.
    """
    return read_trajectory(value).build()


def read_trajectory(value: Any) -> _TrajectoryBuilder:
    """The calls ``value`` shows, and whether it says that there were no others.

    A model's reply without a tool call, an empty ``tool_calls`` list and an
    SDK's run result do say so (``recorded``). Plain text, or a LangGraph state
    without messages, says nothing either way. Some answers are known to leave
    calls out (``incomplete``).
    """
    builder = _TrajectoryBuilder()
    # `seen` keeps the objects, not just ids: a freed temporary list's id can be reused.
    walk_trajectory(value, builder, _MAX_DEPTH + 4, {})
    return builder


def walk_trajectory(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> None:
    """Record the calls and turns in ``value``, visiting each object once.

    A result that already carries its trajectory (the ADAPT-Agent harness's
    ``RunResult``) is used as recorded, blocked calls and step count included,
    rather than re-derived from the transcript.
    """
    if is_scalar(value) or depth <= 0:
        return
    if isinstance(value, Trajectory):
        b.absorb(value)
        return
    if id(value) in seen:
        return
    seen[id(value)] = value
    nxt = depth - 1
    recorded = None if isinstance(value, Mapping) else get(value, "trajectory")
    if isinstance(recorded, Trajectory):
        walk_trajectory(recorded, b, nxt, seen)
    elif isinstance(value, Mapping):
        walk_mapping(value, b, nxt, seen)
    elif isinstance(value, Sequence):
        for item in value:
            walk_trajectory(item, b, nxt, seen)
    else:
        walk_object(value, b, nxt, seen)


def walk_object(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> None:
    """A run result object, one element of a stream, or an object wrapping either."""
    if leaves_calls_out(value):
        b.incomplete = True
    if walk_message_history(value, b, depth, seen):
        return
    if walk_run_items(value, b):
        return
    if walk_element(value, b, depth, seen):
        return
    for name in ("messages", "events", "result", "output", "final_output"):
        inner = get(value, name)
        if inner is not None and not isinstance(inner, (str, bytes)) and not callable(inner):
            walk_trajectory(inner, b, depth, seen)
            return


def walk_message_history(
    value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> bool:
    """Pydantic AI ``AgentRunResult``, whose message history is behind a method."""
    all_messages = get(value, "all_messages")
    if not callable(all_messages) or not (hasattr(value, "output") or hasattr(value, "data")):
        return False
    try:
        history = all_messages()
    except Exception:
        history = None
    if not isinstance(history, Sequence):
        return False
    walk_trajectory(list(history), b, depth, seen)
    return True


def walk_run_items(value: Any, b: _TrajectoryBuilder) -> bool:
    """OpenAI Agents SDK ``RunResult``: ``new_items``, and one raw response per model turn."""
    new_items = get(value, "new_items")
    if not is_sequence(new_items):
        return False
    b.recorded = True
    raw_responses = get(value, "raw_responses")
    if isinstance(raw_responses, Sequence):
        b.add_steps(len(raw_responses))
    for item in new_items:
        walk_openai_agents_item(item, b)
    return True


def walk_mapping(
    value: Mapping[Any, Any], b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> None:
    """A mapping: the custom-agent form, a chat message, a content block, or an envelope."""
    tool_calls = value.get("tool_calls")
    if is_sequence(tool_calls):
        walk_tool_calls_mapping(value, tool_calls, b, depth, seen)
        return
    if tool_calls is None and "tool_calls" in value:
        b.recorded = True  # how OpenAI spells "no calls", and an agent that passes its field on
    if (
        walk_pydantic_ai_element(value, b, depth, seen)
        or walk_dumped_turn(value, b, depth, seen)
        or record_mapping_block(value, b)
    ):
        return
    if value.get("role") in _MODEL_SPEAKERS:
        b.model_turn()
        b.incomplete = b.incomplete or calls_a_tool_in_text(value.get("content"))
        record_genai_part(value, b)  # OpenAI's older ``function_call`` has the same form
    for key in ("messages", "events", "content", "result", "output"):
        inner = value.get(key)
        if inner is not None and not isinstance(inner, (str, bytes)):
            walk_trajectory(inner, b, depth, seen)
            return


def walk_dumped_turn(
    value: Mapping[Any, Any], b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> bool:
    """A turn or part of Google's or Microsoft's as plain data, as a remote agent sends it."""
    if first(value, "messages", "events") is not None:
        return False  # a state, whose other fields are its own
    if value.get("role") is not None:  # Microsoft's message, or a content of Google's
        is_turn = is_sequence(first(value, "contents", "parts"))
        return is_turn and walk_turn_contents(value, b, depth, seen)
    content = value.get("content")
    if is_sequence(get(content, "parts")) or google(value, "grounding_metadata") is not None:
        return walk_turn_contents(value, b, depth, seen)
    return record_genai_part(value, b)


def calls_a_tool_in_text(content: Any) -> bool:
    """Whether a reply asks for a tool in its text, as CrewAI has a model without native calls do.

    Which tool that ran is not certain from the text: CrewAI accepts a near miss of its name.
    """
    return isinstance(content, str) and _CALL_IN_TEXT.search(content) is not None


def walk_tool_calls_mapping(
    value: Mapping[Any, Any],
    tool_calls: Sequence[Any],
    b: _TrajectoryBuilder,
    depth: int,
    seen: dict[int, Any],
) -> None:
    """The custom-agent form, or an assistant message of OpenAI chat completions or LangChain."""
    record_reply_tools(value, b)
    record_tool_calls(tool_calls, value.get("role") in _MODEL_SPEAKERS, b)
    steps = value.get("steps")
    if isinstance(steps, int) and not isinstance(steps, bool):
        b.add_steps(steps)
    messages = value.get("messages")
    if is_sequence(messages):
        walk_trajectory(messages, b, depth, seen)


def record_mapping_block(value: Mapping[Any, Any], b: _TrajectoryBuilder) -> bool:
    """A call or result as a mapping: an Anthropic block, a Responses item, a tool message."""
    kind = value.get("type")
    if record_provider_call(value, b):
        return True
    if kind in _FUNCTION_CALLS:
        args = first(value, "arguments", "args", "input")
        b.call(value.get("name"), args, value.get("call_id") or value.get("id"))
    elif kind == "tool_result":
        b.result(value.get("tool_use_id"), value.get("content"))
    elif kind in ("function_call_output", "custom_tool_call_output", "function_result"):
        b.result(value.get("call_id"), first(value, "output", "result"))
    elif value.get("role") == "tool" or "tool_call_id" in value:
        b.result(value.get("tool_call_id"), value.get("content"), value.get("name"))
    else:
        return False
    return True


def record_tool_calls(entries: Sequence[Any], by_model: bool, b: _TrajectoryBuilder) -> None:
    """A message's ``tool_calls`` list, counting a model turn when the model wrote it."""
    b.recorded = True
    if by_model:
        b.model_turn()
    for entry in entries:
        record_call_entry(entry, b)


def record_call_entry(entry: Any, b: _TrajectoryBuilder) -> None:
    """One entry of a ``tool_calls`` list, in whichever dialect it is written.

    One that does not name its tool may be a call to any, so the calls are
    ``incomplete``. A later piece of a streamed call does not name it either, but
    has an ``index`` (OpenAI) or an empty name (LangChain).
    """
    if isinstance(entry, ToolCall):
        b.replay(entry)
        return
    # OpenAI chat completions keep the name and the arguments one level down.
    nested = get(entry, "custom" if get(entry, "type") == "custom" else "function")
    call = entry if nested is None else nested
    name = first(call, "name", "tool_name")
    if not isinstance(name, str) and not isinstance(get(entry, "index"), int):
        b.incomplete = True
    call_id = get(entry, "id") or get(entry, "call_id") or get(entry, "tool_call_id")
    b.call(name, first(call, "arguments", "args", "input", "parameters"), call_id)
    result = first(entry, "result", "output", "response")
    if result is not None:
        b.result(call_id, result, name)


def walk_openai_agents_item(item: Any, b: _TrajectoryBuilder) -> None:
    raw = get(item, "raw_item")
    item_type = type(item).__name__
    if item_type == "ToolCallOutputItem" or get(raw, "type") == "function_call_output":
        output = get(item, "output")
        b.result(get(raw, "call_id"), output if output is not None else get(raw, "output"))
        return
    is_call = item_type == "ToolCallItem"
    if not record_provider_call(raw, b, in_reply=is_call) and (
        is_call or get(raw, "type") in _FUNCTION_CALLS
    ):
        call_id = get(raw, "call_id") or get(raw, "id")
        b.call(first(raw, "name", "type"), provider_arguments(raw), call_id)


def walk_element(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> bool:
    """Handle one message, event, part or block. ``True`` when it was one."""
    return (
        walk_pydantic_ai_element(value, b, depth, seen)
        or record_provider_call(value, b, in_reply=hasattr(value, "raw_representation"))
        or record_genai_part(value, b)
        or record_maf_content(value, b)
        or record_workflow_event(value, b)
        or record_claude_block(value, b)
        or record_langchain_message(value, b)
        or walk_turn_contents(value, b, depth, seen)
    )


def walk_turn(
    children: Any, by_model: bool, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> bool:
    """Walk the parts or blocks of one turn, counting a model turn when the model wrote it."""
    if by_model:
        b.model_turn()
    walk_trajectory(list(children), b, depth, seen)
    return True


def walk_pydantic_ai_element(
    value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> bool:
    """Pydantic AI tool-call and tool-return parts, and the messages holding them."""
    part_kind = get(value, "part_kind")
    if part_kind in ("tool-call", "builtin-tool-call"):
        name, args, kind = get(value, "tool_name"), tool_call_part_args(value), None
        if part_kind == "builtin-tool-call" and get(args, "action") == "call_tool":
            # A hosted MCP server's tool, under the name of the server.
            name, args, kind = get(args, "tool_name"), get(args, "tool_args"), name
        b.call(name, args, get(value, "tool_call_id"), kind)
        return True
    if part_kind in ("tool-return", "builtin-tool-return"):
        b.result(get(value, "tool_call_id"), get(value, "content"), get(value, "tool_name"))
        return True
    msg_kind = get(value, "kind")
    if msg_kind in ("response", "request") and is_sequence(get(value, "parts")):
        return walk_turn(get(value, "parts"), msg_kind == "response", b, depth, seen)
    return False


def tool_call_part_args(part: Any) -> Any:
    """A Pydantic AI tool-call part's arguments, as a dict when the part can give one."""
    args_as_dict = get(part, "args_as_dict")
    try:
        return args_as_dict() if callable(args_as_dict) else get(part, "args")
    except Exception:
        return get(part, "args")


def record_genai_part(value: Any, b: _TrajectoryBuilder) -> bool:
    """A Google GenAI ``Part`` (ADK events): a function's call or response, or a call to Google's tool."""
    call, response = google(value, "function_call"), google(value, "function_response")
    if get(call, "name") is None and get(response, "name") is None:
        return record_google_tool(value, b)
    if call is not None:
        b.call(get(call, "name"), first(call, "args", "arguments"), get(call, "id"))
    if response is not None:
        b.result(get(response, "id"), get(response, "response"), get(response, "name"))
    return True


def record_maf_content(value: Any, b: _TrajectoryBuilder) -> bool:
    """A Microsoft Agent Framework ``Content`` of type ``function_call`` / ``function_result``."""
    content_type = get(value, "type")
    if content_type == "function_call" and hasattr(value, "call_id"):
        b.call(get(value, "name"), get(value, "arguments"), get(value, "call_id"))
        return True
    if content_type == "function_result" and hasattr(value, "call_id"):
        b.result(get(value, "call_id"), get(value, "result"))
        return True
    return False


def record_workflow_event(value: Any, b: _TrajectoryBuilder) -> bool:
    """A Microsoft ``WorkflowEvent``: what was called by the agent whose step just finished.

    Of the events that carry an agent's answer, only this one is there when the
    workflow does not show that agent's output. The turns are left uncounted: a
    workflow puts answers together itself, and those look like a model's.
    """
    if get(value, "type") != "executor_completed":
        return False
    data = get(value, "data")
    for item in data if is_sequence(data) else (data,):
        answer = get(item, "agent_response") or item
        part = read_trajectory(answer)
        # A call counts wherever it shows. Only an agent's own answer says there were no others.
        recorded = b.recorded or (part.recorded and is_maf_response(answer))
        b.absorb(Trajectory(part.calls))
        b.recorded = recorded
        b.incomplete = b.incomplete or part.incomplete
    return True


def leaves_calls_out(value: Any) -> bool:
    """Whether ``value`` is an answer whose framework drops the tool calls behind it.

    So does a CrewAI ``CrewOutput``, and a Microsoft workflow's answer through
    ``as_agent()``. An agent's own answer keeps the reply it was read from, or
    the updates of a stream; the workflow's keeps a list of the answers it was
    put together from.
    """
    if hasattr(value, "tasks_output"):
        return True
    raw = get(value, "raw_representation") if is_maf_response(value) else None
    return isinstance(raw, list) and any(
        item is None or isinstance(item, str) or hasattr(item, "messages") for item in raw
    )


def record_claude_block(value: Any, b: _TrajectoryBuilder) -> bool:
    """A Claude Agent SDK / Anthropic ``ToolResultBlock`` or ``ToolUseBlock``."""
    if hasattr(value, "tool_use_id") and not hasattr(value, "tool_calls"):
        b.result(get(value, "tool_use_id"), get(value, "content"))
        return True
    is_tool_use = hasattr(value, "input") and hasattr(value, "name") and hasattr(value, "id")
    if is_tool_use and not hasattr(value, "content"):
        b.call(get(value, "name"), get(value, "input"), get(value, "id"))
        return True
    return False


def record_langchain_message(value: Any, b: _TrajectoryBuilder) -> bool:
    """A LangChain ``AIMessage`` (with its ``tool_calls``) or ``ToolMessage``, or OpenAI's message."""
    lc_type = get(value, "type")
    tool_calls = get(value, "tool_calls")
    by_assistant = get(value, "role") == "assistant"
    if is_sequence(tool_calls):
        record_reply_tools(value, b)
        record_tool_calls(tool_calls, lc_type == "ai" or by_assistant, b)
        return True
    if hasattr(value, "tool_call_id") and lc_type == "tool":
        b.result(get(value, "tool_call_id"), get(value, "content"), get(value, "name"))
        return True
    # OpenAI's message object leaves ``tool_calls`` at None when the model called nothing.
    if lc_type == "ai" or (by_assistant and tool_calls is None and hasattr(value, "tool_calls")):
        record_reply_tools(value, b)
        b.model_turn()
        return True
    return False


# -- calls that the model's provider runs --------------------------------------


def record_provider_call(value: Any, b: _TrajectoryBuilder, *, in_reply: bool = False) -> bool:
    """A web search, code or the like that the model's provider ran, or a tool of the framework's.

    It goes by the name of the tool: the one it gives, as a call to an MCP server
    does, or what its type says, so ``web_search`` for a ``web_search_call``.

    Providers add tools all the time. One that is not known yet counts too
    ``in_reply``, where a type that ends like this can be nothing else.
    Elsewhere it makes the calls ``incomplete``.
    """
    kind = get(value, "type")
    if not isinstance(kind, str) or kind in (*_FUNCTION_CALLS, "invalid_tool_call"):
        return False
    if kind not in _PROVIDER_CALLS and not in_reply:
        b.incomplete = b.incomplete or _CALL_ENDING.search(kind) is not None
        return False
    if kind not in _PROVIDER_CALLS and not _CALL_ENDING.search(kind):
        return False
    # LangChain calls each MCP server's tool "remote_mcp" and keeps the name beside.
    name = first(get(value, "extras"), "tool_name") or first(value, "name", "tool_name")
    if kind == "executable_code":
        name = "code_execution"
    name = name or _CALL_ENDING.sub("", kind)
    call_id = first(value, "call_id", "id", "image_id")
    record_named_tool(name, provider_arguments(value), call_id, kind, b)
    return True


def provider_arguments(call: Any) -> Any:
    """What a provider's tool was given. What is no mapping keeps the name of its field."""
    given, action = first(call, "arguments", "args", "input", "operation"), get(call, "action")
    if given is None and not isinstance(action, str):
        given = action
    if given is not None:
        return given
    typed = [get(each, "text") for each in as_list(get(call, "inputs"))]  # code, at Microsoft
    fields = {
        "action": action,
        "actions": [coerce_arguments(each) for each in as_list(get(call, "actions"))],
        "queries": get(call, "queries"),
        "commands": get(call, "commands"),
        "code": first(call, "code", "executable_code") or "".join(str(t) for t in typed if t),
    }
    return {name: value for name, value in fields.items() if value}


def record_named_tool(
    name: Any, arguments: Any, call_id: Any, kind: str, b: _TrajectoryBuilder
) -> None:
    """One call to a provider's tool. Google's search has a name for each kind of result."""
    if str(name).startswith("google_search_"):
        name, kind = "google_search", name
    b.call(name, arguments, call_id, kind)


def record_reply_tools(message: Any, b: _TrajectoryBuilder) -> None:
    """The calls that the provider ran for a reply, as LangChain keeps them in its message.

    They ran before the reply was complete, so they come before its ``tool_calls``.
    """
    since = len(b.calls)
    extra = get(message, "additional_kwargs")
    # An older format of OpenAI's replies has them beside the content.
    for block in [*as_list(get(message, "content")), *as_list(get(extra, "tool_outputs"))]:
        record_provider_call(block, b, in_reply=True)
    for tool in as_list(first(extra, "executed_tools") or get(message, "executed_tools")):  # Groq
        name = str(first(tool, "name", "type") or "")
        b.call(_GROQ_TOOLS.get(name, name), get(tool, "arguments"), None, get(tool, "type"))
    record_grounding(get(message, "response_metadata"), get(message, "id"), b, since)


def record_google_tool(part: Any, b: _TrajectoryBuilder) -> bool:
    """A Google GenAI ``Part`` with code that the model ran, or a call to another tool of Google's."""
    executable, call = google(part, "executable_code"), google(part, "tool_call")
    code, kind = get(executable, "code"), google(call, "tool_type")
    if code is not None:
        b.call("code_execution", {"code": code}, get(executable, "id"), "executable_code")
    elif kind is not None:
        kind = str(getattr(kind, "value", kind)).lower()
        name = google(call, "tool_name") or kind
        record_named_tool(name, get(call, "args"), get(call, "id"), kind, b)
    return code is not None or kind is not None


def record_grounding(reply: Any, reply_id: Any, b: _TrajectoryBuilder, since: int) -> None:
    """Calls that show only in what Gemini grounded a reply on. They go by the id of the reply.

    None for a tool whose call the reply shows itself, among those ``since`` it began.
    """
    grounding = google(reply, "grounding_metadata")
    sources = as_list(google(grounding, "grounding_chunks"))
    for name, (fields, source) in _GROUNDED_BY.items():
        queries = [query for field in fields for query in as_list(google(grounding, field))]
        if any(call.name == name for call in b.calls[since:]):
            continue
        if queries or any(google(each, source) is not None for each in sources):
            arguments = {"queries": queries} if queries else {}
            b.call(name, arguments, reply_id, "grounding_metadata")


def google(value: Any, name: str) -> Any:
    """A field of an object of Google's, or of its JSON, where it is in camel case."""
    return first(value, name, re.sub(r"_(.)", lambda letter: letter[1].upper(), name))


def as_list(value: Any) -> list[Any]:
    return list(value) if is_sequence(value) else []


def walk_adk_event(
    event: Any, content: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> bool:
    """An event of Google ADK's. A partial one is skipped: a whole one repeats all that is in it."""
    if get(event, "partial"):
        return True
    since, parts = len(b.calls), get(content, "parts")
    if is_sequence(parts):
        walk_turn(parts, get(content, "role") == "model", b, depth, seen)
    record_grounding(event, get(event, "id"), b, since)
    return True


def walk_turn_contents(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> bool:
    """A turn holding parts or blocks: Microsoft, Google ADK and GenAI, and Claude messages."""
    contents = get(value, "contents")
    if is_sequence(contents):  # MAF Message, ChatResponse, AgentResponse
        role = get(value, "role")
        return walk_turn(contents, str(getattr(role, "value", role)) == "assistant", b, depth, seen)
    content = get(value, "content")
    if is_sequence(get(content, "parts")) or google(value, "grounding_metadata") is not None:
        return walk_adk_event(value, content, b, depth, seen)
    parts, role = get(value, "parts"), get(value, "role")
    if is_sequence(parts) and (role is not None or hasattr(value, "role")):  # GenAI Content
        return walk_turn(parts, role == "model", b, depth, seen)
    if is_sequence(content):  # Claude Agent SDK AssistantMessage / UserMessage
        by_model = type(value).__name__ == "AssistantMessage" or get(value, "role") == "assistant"
        return walk_turn(content, by_model, b, depth, seen)
    return False


# -- usage: tokens and cost ----------------------------------------------------

_USAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "input_tokens": ("input_tokens", "prompt_tokens", "input_token_count", "prompt_token_count"),
    "output_tokens": (
        "output_tokens",
        "completion_tokens",
        "output_token_count",
        "candidates_token_count",
    ),
    "total_tokens": ("total_tokens", "total_token_count"),
    "cost_usd": ("cost_usd", "total_cost_usd"),
}


def usage_numbers(source: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if source is None:
        return out
    for key, names in _USAGE_FIELDS.items():
        for name in names:
            raw = get(source, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            out[key] = float(raw)
            break
    return out


def merge_usage(total: dict[str, float], part: dict[str, float]) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0.0) + value


def extract_usage(value: Any) -> dict[str, float] | None:
    """Token usage (and cost, when reported) from a run result, or ``None``.

    Duck-typed. Reads, in order: ``usage`` (attribute, mapping key, or a
    zero-argument method -- Pydantic AI's ``usage()``),
    ``context_wrapper.usage`` (OpenAI Agents SDK), ``usage_details``
    (Microsoft Agent Framework), and ``total_cost_usd`` (Claude Agent SDK's
    ``ResultMessage``). A message or event *stream* is summed over its
    elements' ``usage`` / ``usage_metadata`` (LangChain messages, ADK events),
    unless it contains a run summary (a Claude ``ResultMessage``), which is
    used alone so per-message usage is not double counted.

    Keys, when present: ``input_tokens``, ``output_tokens``, ``total_tokens``,
    ``cost_usd``. A framework that reports tokens but no cost gets a
    ``cost_usd`` when a price is registered for the run's model -- or a
    ``"*"`` default -- with
    :func:`adapt_agent.optimization.pricing.set_model_prices`, so cost budgets
    work for it too. A harness run has priced each of its calls already, for
    the model that answered it: a cost it does not give is not known, and
    pricing all its tokens at its last model's rate would be a wrong one.
    """
    try:
        usage = find_usage(value, 3)
        if (
            usage
            and "cost_usd" not in usage
            and ("input_tokens" in usage or "output_tokens" in usage)
            and not is_harness_result(value)
        ):
            cost = usage_cost(run_model(value), usage)
            if cost is not None:
                usage["cost_usd"] = cost
        return usage
    except Exception:  # usage is advisory; never let it fail a row
        return None


def run_model(value: Any) -> str | None:
    """The model a run result names (``model`` / ``model_name``), if any."""
    for name in ("model", "model_name"):
        raw = get(value, name)
        if isinstance(raw, str) and raw.strip():
            return raw
    return None


def find_usage(value: Any, depth: int) -> dict[str, float] | None:
    if is_scalar(value) or depth <= 0:
        return None
    if isinstance(value, Mapping):
        return mapping_usage(value, depth)
    if isinstance(value, Sequence):
        return stream_usage(value)
    nums = element_usage(value)
    if nums:
        return nums
    for name in ("messages", "events"):
        inner = get(value, name)
        if is_sequence(inner):
            return find_usage(inner, depth - 1)
    return None


def mapping_usage(value: Mapping[Any, Any], depth: int) -> dict[str, float] | None:
    """Usage from a mapping's ``usage`` and cost keys, else from its messages or result."""
    if is_graph_state(value):
        return find_usage(value.get(_MESSAGES_KEY), depth - 1)
    nums = usage_numbers(value.get("usage"))
    if "cost_usd" not in nums:
        cost = usage_numbers(value).get("cost_usd")
        if cost is not None:
            nums["cost_usd"] = cost
    if nums:
        return nums
    return find_usage(value.get("result"), depth - 1)


def stream_usage(value: Sequence[Any]) -> dict[str, float] | None:
    """Usage summed over a stream, unless a run summary in it covers the whole run.

    A run summary (a Claude ``ResultMessage``, which reports a total cost) is
    used alone, so per-message usage is not counted twice.
    """
    summaries = [item for item in value if get(item, "total_cost_usd") is not None]
    if summaries:
        return element_usage(summaries[-1]) or None
    total: dict[str, float] = {}
    for item in value:
        merge_usage(total, element_usage(item))
    return total or None


def element_usage(value: Any) -> dict[str, float]:
    """The tokens and cost one result, message or event reports.

    Older Pydantic AI exposes ``usage()`` as a method; newer releases make it a
    value that is still callable (and warns when called), so the value is read
    first and the call is the fallback.
    """
    usage = get(value, "usage")
    nums = usage_numbers(usage)
    if not nums and callable(usage):
        try:
            nums = usage_numbers(usage())
        except Exception:
            nums = {}
    if not nums:
        nums = usage_numbers(get(get(value, "context_wrapper"), "usage"))
    if not nums:
        nums = usage_numbers(get(value, "usage_details"))
    if not nums:
        nums = usage_numbers(get(value, "usage_metadata"))
    cost = get(value, "total_cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        nums["cost_usd"] = float(cost)
    return nums


__all__ = [
    "ExtractorFn",
    "ExtractorPredicate",
    "ToolCall",
    "Trajectory",
    "available_extractors",
    "extract_output_payload",
    "extract_output_text",
    "extract_trajectory",
    "extract_usage",
    "register_extractor",
]
