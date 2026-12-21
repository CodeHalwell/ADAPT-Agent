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
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from adapt_agent.optimization.pricing import usage_cost

#: Decides whether an unwrapper applies to a value.
ExtractorPredicate = Callable[[Any], bool]

#: Unwraps one layer of a recognised value. Returning ``None`` means "could not
#: unwrap" and the next registered extractor is tried.
ExtractorFn = Callable[[Any], Any]

#: Maximum unwrap depth. Generous for real framework nesting (a state mapping ->
#: message list -> message -> content parts -> text is depth five) while
#: guaranteeing termination on cyclic or degenerate structures.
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

#: Where LangGraph's ``create_agent`` / ``create_react_agent(response_format=...)`` put the
#: declared structured output -- see ``AgentStateWithStructuredResponse``.
#: Attribute marking a governed adapter's own ``{"result": ...}`` wrapper. See
#: ``adapt_agent.adapters._governed.GovernedEnvelope``: the shape alone cannot
#: say whether such a mapping is a wrapper or a one-field answer, so the
#: producer says. Duck-typed, so this module imports no adapter.
_GOVERNED_ENVELOPE_MARKER = "__adapt_governed_envelope__"
#: The key such a wrapper keeps its payload under.
_GOVERNED_ENVELOPE_KEY = "result"

_STRUCTURED_STATE_KEY = "structured_response"
_MESSAGES_KEY = "messages"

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
    if hasattr(value, "output"):
        return getattr(value, "output", None)
    return getattr(value, "data", None)


def is_openai_agents_result(value: Any) -> bool:
    """OpenAI Agents SDK ``RunResult``: carries ``final_output``."""
    return hasattr(value, "final_output")


def unwrap_openai_agents_result(value: Any) -> Any:
    return getattr(value, "final_output", None)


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
    """Join the text parts; tool calls and thinking parts are not the answer."""
    texts = [
        part.content
        for part in value.parts
        if getattr(part, "part_kind", None) == "text" and isinstance(part.content, str)
    ]
    if texts:
        return "".join(texts)
    # A structured run answers through its output tool (``final_result`` by
    # default): the arguments of that call *are* the answer.
    for part in value.parts:
        if getattr(part, "part_kind", None) != "tool-call":
            continue
        if not str(getattr(part, "tool_name", "")).startswith("final_result"):
            continue
        args = getattr(part, "args", None)
        if isinstance(args, str) and args.strip():
            return args
        if isinstance(args, Mapping):
            try:
                return json.dumps(dict(args), default=str)
            except (TypeError, ValueError):
                return None
    return ""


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

#: Item ``type`` values that are tool traffic or reasoning, never the answer
#: (OpenAI Responses input/output items). Specific enough to need no
#: ``content`` beside them.
_TOOL_ITEM_TYPES = frozenset(
    {
        "function_call_output",
        "computer_call_output",
        "reasoning",
        "tool_result",
    }
)

#: Item ``type`` values that are the *assistant* calling a tool: a turn of the
#: agent's that carries no answer. A run whose last assistant item is one of
#: these stopped on a tool call.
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
    if item is None or isinstance(item, (str, bytes, int, float, bool)):
        return None
    if isinstance(item, Mapping):
        if item.get("type") in _TOOL_ITEM_TYPES:
            return "other"
        if item.get("type") in _TOOL_CALL_ITEM_TYPES and "call_id" in item:
            return "assistant"
        if not ("content" in item or "parts" in item):
            return None
        for key in ("role", "type"):
            role = role_token(item.get(key))
            if role is not None:
                return role
        return None
    try:
        raw_item = getattr(item, "raw_item", None)
        if raw_item is not None and hasattr(item, "agent"):
            # OpenAI Agents SDK run item (MessageOutputItem, ToolCallItem, ...):
            # the role is the wrapped Responses item's.
            return message_role(raw_item)
        if getattr(item, "type", None) in _TOOL_ITEM_TYPES:
            return "other"
        if getattr(item, "type", None) in _TOOL_CALL_ITEM_TYPES and hasattr(item, "call_id"):
            return "assistant"
        kind = getattr(item, "kind", None)  # Pydantic AI ModelRequest / ModelResponse
        if kind in ("request", "response") and hasattr(item, "parts"):
            return "assistant" if kind == "response" else "other"
        class_name = type(item).__name__.lower()
        # Only ``*Message`` class names: a record class that happens to be
        # called ``Model`` or ``Tool`` is not a conversation turn.
        by_class = role_token(class_name) if class_name.endswith("message") else None
        content = getattr(item, "content", None)
        if content is None and not hasattr(item, "parts"):
            # No content at all: a Claude ``SystemMessage`` is still a turn
            # (by class), anything else is not a message.
            return by_class if not hasattr(item, "content") else (by_class or role_of_attrs(item))
        if hasattr(content, "parts"):  # Google ADK event wrapping a GenAI Content
            role = role_token(getattr(content, "role", None))
            if role is not None:
                return role
            if role_token(getattr(item, "author", None)) == "other":
                return "other"
            return by_class
        return role_of_attrs(item) or by_class
    except Exception:
        return None


def role_of_attrs(item: Any) -> str | None:
    for name in ("role", "type"):
        role = role_token(getattr(item, name, None))
        if role is not None:
            return role
    return None


def turn_is_empty(item: Any) -> bool:
    """Whether an assistant turn is *recognisably* empty, not merely unreadable.

    True for ``content`` that is ``None``, blank, or a list of parts with no
    text (a turn that only called a tool). False for a shape this module does
    not know how to read -- that falls back to scanning the stream as before
    rather than declaring the answer empty.
    """
    raw_item = None if isinstance(item, Mapping) else getattr(item, "raw_item", None)
    if raw_item is not None and hasattr(item, "agent"):
        return turn_is_empty(raw_item)
    item_type = item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)
    if item_type in _TOOL_CALL_ITEM_TYPES:
        return True
    if not isinstance(item, Mapping) and is_model_response(item):
        # Pydantic AI: a response whose only part is the output-tool call is
        # a structured answer, not an empty turn.
        return bool(unwrap_model_response(item) == "")
    if isinstance(item, Mapping):
        if "content" not in item and "parts" not in item:
            return False
        content: Any = item.get("content", item.get("parts"))
    else:
        if not (hasattr(item, "content") or hasattr(item, "parts")):
            return False
        content = getattr(item, "content", None)
        if content is None and hasattr(item, "parts"):
            content = getattr(item, "parts", None)
    if hasattr(content, "parts"):
        content = getattr(content, "parts", None)
    if content is None:
        return True
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, Sequence) and not isinstance(content, bytes):
        return not parts_text(content)
    return False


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
    messages = getattr(value, "messages", None)
    # ``text`` concatenates every message. A response normally holds only the
    # agent's own, but if a user or tool message is in there the message list
    # is read instead, so the role rules apply and the prompt is not scored.
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        if any(message_role(message) == "other" for message in messages):
            return messages
    text = getattr(value, "text", None)
    if isinstance(text, str) and text.strip():
        return text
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
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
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
    parts = getattr(value, "parts", None)
    return isinstance(parts, Sequence) and not isinstance(parts, (str, bytes))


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
    return None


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


#: Content-part ``type`` values that never carry the answer, even when the
#: part has a ``text`` field of its own.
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
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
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
        if isinstance(part, str):
            text: Any = part
        elif isinstance(part, Mapping):
            if part.get("type") in _NON_ANSWER_PART_TYPES or part.get("thought") is True:
                continue
            text = part.get("text")
        else:
            # A Gemini thought part carries ``text`` too (``thought=True``);
            # it is the model's reasoning, not its answer.
            if getattr(part, "type", None) in _NON_ANSWER_PART_TYPES:
                continue
            if getattr(part, "thought", None) is True:
                continue
            text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            texts.append(text)
    if not texts:
        return None
    return "\n".join(texts)


# Built-in entries, most-specific first. Each is (name, predicate, unwrap); an
# unwrap returning ``None`` means "no extraction" and the next entry is tried.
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
    if isinstance(unwrapped, Mapping) or (
        isinstance(unwrapped, Sequence) and not isinstance(unwrapped, (str, bytes))
    ):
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
    """
    if value is None or isinstance(value, (str, bytes)) or depth <= 0:
        return value
    if isinstance(value, Mapping):
        # A governed adapter marks its own wrapper, so the ambiguity below does
        # not arise for one: `{"result": [...]}` from `execute` is definitively
        # an envelope, while the identical shape from an agent is definitively
        # an answer. Nothing is imported -- the marker is duck-typed.
        # The marker, not the key count, is what identifies it: an adapter may
        # set run metadata beside the payload -- a drained stream's `updates`,
        # a paused run's `interruptions` or `user_input_requests` -- and that
        # must not put the wrapper back in front of the answer.
        if getattr(value, _GOVERNED_ENVELOPE_MARKER, False):
            if _GOVERNED_ENVELOPE_KEY in value:
                return unwrap_envelope(value[_GOVERNED_ENVELOPE_KEY], depth - 1)
            if len(value) == 1:
                (key,) = value.keys()
                return unwrap_envelope(value[key], depth - 1)
        # A governed adapter returns an envelope -- ``execute`` wraps a non-dict
        # framework result as ``{"result": <payload>}``. Returning that as the
        # payload makes every structural metric score 0.0 against the real
        # fields. Peel a *single* conventional key, and only when what it holds
        # is itself structured: an envelope wraps a payload, whereas a genuine
        # one-field answer like ``{"result": "granted"}`` or ``{"answer":
        # "Paris"}`` holds a scalar and must survive intact, or `field_match`
        # would find its field gone.
        # LangGraph is the exception to the multi-key rule: a graph built with
        # ``response_format=`` returns a *state* -- ``{"messages": [...],
        # "structured_response": <the answer>}`` -- so the single-key test below
        # never fires and every field metric would score 0.0 against the state
        # rather than the answer inside it. The state must be recognised as one,
        # not merely carry the key: on its own ``structured_response`` is an
        # ordinary field name, and peeling ``{"structured_response": {...},
        # "request_id": "42"}`` would lose the sibling columns -- the mistake the
        # multi-key rule exists to avoid.
        if is_graph_state(value):
            declared = value.get(_STRUCTURED_STATE_KEY)
            if declared is not None and not is_scalar(declared):
                return unwrap_envelope(declared, depth - 1)
        if len(value) == 1:
            (key,) = value.keys()
            inner = value[key]
            if key in _MAPPING_KEYS and not is_scalar(inner):
                # An envelope wraps something that still needs unwrapping. If
                # the value inside is already the final payload, the mapping is
                # a one-field *answer* and peeling it deletes the column a
                # metric scores. This matches what the governed adapter
                # actually builds: `execute` returns a dict result untouched
                # and wraps only a non-dict, so `{"result": {...}}` is never an
                # envelope, and `{"result": ["A", "B"]}` is one only when those
                # elements are framework messages rather than plain values.
                peeled = unwrap_envelope(inner, depth - 1)
                if peeled is not inner:
                    return peeled
        return value
    if isinstance(value, Sequence):
        return unwrap_stream(value, depth)
    for _, predicate, unwrap in (*_CUSTOM_EXTRACTORS, *_BUILTIN_EXTRACTORS):
        if unwrap is unwrap_object_attrs:
            # The catch-all matches everything, so it runs last -- after the
            # declared-model check below. Order matters in both directions and
            # each side has a real failure: run it first and a dataclass
            # ``Answer(answer="Paris")`` is peeled to ``"Paris"`` by its
            # conventional field name, losing the field `field_match` scores;
            # run the declared-model check ahead of the *specific* extractors
            # instead and framework results are mangled, because several are
            # themselves declared -- Pydantic AI's ``AgentRunResult`` and the
            # OpenAI SDK's ``RunResult`` are dataclasses, so the payload would
            # come back as the wrapper's own fields (``output``, ``_state``,
            # ...) rather than the answer inside it.
            continue
        try:
            if not predicate(value):
                continue
            inner = unwrap(value)
        except Exception:
            continue
        if inner is None or inner is value:
            continue
        return unwrap_envelope(inner, depth - 1)
    # No framework wrapper recognised. A *declared* structured output -- a
    # Pydantic model or dataclass -- is the payload itself, so convert it
    # rather than letting the catch-all peel one of its fields.
    declared = declared_model_to_dict(value)
    if declared is not None:
        return declared
    inner = unwrap_object_attrs(value)
    if inner is not None and inner is not value:
        return unwrap_envelope(inner, depth - 1)
    return value


def unwrap_stream(value: Sequence[Any], depth: int) -> Any:
    """Find the final payload in a drained message/event stream.

    An async framework's result is materialised into a *list* -- a Claude Agent
    SDK message stream, a Google ADK event stream. Returning that list as the
    payload makes every structural metric score 0.0 against the real fields,
    because the answer is still inside the last message.

    Scanned from the end, like :func:`extract_sequence`, and only elements that
    a registered extractor actually *recognises* count: a genuine structured
    list (a list of records the dataset expects) contains nothing recognisable
    and is returned unchanged.
    """
    for item in reversed(value):
        if item is None or isinstance(item, (str, bytes, int, float, bool)):
            continue
        if is_error_result(item):
            # The run failed: there is no payload, and what an earlier turn
            # said on the way to the failure is not one.
            return ""
        role = message_role(item)
        if role == "other":
            # The user's prompt or a tool result is never the agent's answer.
            continue
        if role == "assistant":
            # The final assistant turn *is* the answer, even when it is empty.
            # When it cannot be peeled here (a plain ``{"role", "content"}``
            # dict), the stream goes back whole and text extraction -- which
            # applies the same role rules -- reads the answer out of it.
            if turn_is_empty(item):
                return ""  # the run stopped on a tool call, or said nothing
            unwrapped = unwrap_envelope(item, depth - 1)
            if unwrapped is item or unwrapped is None or unwrapped == "":
                return value
            return unwrapped
        if is_declared_model(item) and not is_recognised_wrapper(item):
            # A list of declared *records* is the answer, not a stream with the
            # answer in its last element. Converting one and returning it would
            # silently drop every other row.
            return value
        unwrapped = unwrap_envelope(item, depth - 1)
        if unwrapped is not item and unwrapped is not None and unwrapped != "":
            return unwrapped
    return value


def is_scalar(value: Any) -> bool:
    """Values that cannot themselves be a wrapped payload."""
    return value is None or isinstance(value, (str, bytes, int, float, bool))


def is_recognised_wrapper(value: Any) -> bool:
    """Whether a *specific* framework extractor claims ``value``.

    Excludes the generic attribute catch-all, which matches everything. Used to
    tell a framework object that happens to be declared (a CrewAI ``CrewOutput``
    is a Pydantic model) from a plain record of the same kind.
    """
    for _, predicate, unwrap in (*_CUSTOM_EXTRACTORS, *_BUILTIN_EXTRACTORS):
        if unwrap is unwrap_object_attrs:
            continue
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
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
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
    # Asked of the *class*: reading `model_fields` off an instance is deprecated
    # in Pydantic 2.11 and warns on every call, once per scored row.
    cls = type(value)
    return hasattr(cls, "model_fields") or hasattr(cls, "__fields__")  # pydantic v2 / v1


def declared_model_to_dict(value: Any) -> dict[str, Any] | None:
    """Convert an object that declares itself structured, else ``None``."""
    if not is_declared_model(value):
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
        except Exception:
            return None
    return model_to_dict(value)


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
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if depth <= 0:
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return extract_sequence(value, depth)
    for _, predicate, unwrap in (*_CUSTOM_EXTRACTORS, *_BUILTIN_EXTRACTORS):
        if unwrap is unwrap_object_attrs:
            continue  # the catch-all runs last, after the declared-model check
        try:
            if not predicate(value):
                continue
            inner = unwrap(value)
        except Exception:
            continue
        if inner is None or inner is value:
            continue
        return extract(inner, depth - 1)
    # A declared structured output is not a wrapper around text, so it comes
    # back **unchanged** -- the documented behaviour for anything unrecognised,
    # and what lets a per-row `field_match` still see its fields. Only the
    # generic attribute peel would flatten it, and only when a field happens to
    # be *named* like an envelope: `Answer(answer="Paris")` became `"Paris"`
    # while `Triage(lane="NOS")` survived, which is no contract at all. The
    # check sits after the specific extractors because plenty of recognised
    # shapes are declared too -- a LangChain `AIMessage` is a Pydantic model,
    # and it must still be peeled to its content.
    if is_declared_model(value):
        return value
    inner = unwrap_object_attrs(value)
    if inner is not None and inner is not value:
        return extract(inner, depth - 1)
    return value


def extract_sequence(value: Sequence[Any], depth: int) -> Any:
    """Scan a message/event stream from the end for the final extractable text."""
    if not value:
        return ""
    conversation = False
    unreadable = False
    for item in reversed(value):
        if is_error_result(item):
            # The run ended in an error result (e.g. Claude ``error_max_turns``):
            # there is no answer, and interim text from an earlier turn must
            # not be scored as one.
            return ""
        role = message_role(item)
        if role == "other":
            # A user prompt, system prompt or tool result is never the answer.
            # Scoring it would let an agent that said nothing "answer" with
            # the question, or with whatever a tool returned.
            conversation = True
            continue
        extracted = extract(item, depth - 1)
        if isinstance(extracted, str) and extracted.strip():
            return extracted
        if role == "assistant" and turn_is_empty(item):
            # The *final* assistant turn is the answer. If it is empty (the
            # run stopped on a tool call, or the model returned nothing), the
            # output is empty -- an earlier turn's text is not the answer.
            # A turn this module simply cannot read is different: the scan
            # carries on, as it always did.
            return ""
        if role == "assistant":
            unreadable = True
    if conversation and not unreadable:
        # A conversation with no assistant turn at all: the agent said nothing.
        return ""
    # No element yielded text: hand the sequence back unchanged so structured
    # outputs (e.g. a list of records scored by a custom metric) survive.
    return value


# -- trajectories: what the agent *did* ----------------------------------------


@dataclasses.dataclass
class ToolCall:
    """One tool invocation recovered from an agent run.

    Args:
        name: The tool's name as the framework reported it.
        arguments: The arguments the model supplied, as a mapping. A JSON
            string is parsed; anything unparseable is kept under ``"_raw"``.
        result: The tool's return value, when the run recorded it.
        id: The framework's call id, used to pair calls with their results.
    """

    name: str
    arguments: dict[str, Any] = dataclasses.field(default_factory=dict)
    result: Any = None
    id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        if self.result is not None:
            out["result"] = self.result
        if self.id is not None:
            out["id"] = self.id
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
    """Accumulates calls (deduplicated by id) and pairs results onto them."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.by_id: dict[str, ToolCall] = {}
        self.pending_results: dict[str, Any] = {}
        self.steps = 0
        self.saw_steps = False
        self.explicit_steps: int | None = None

    def call(self, name: Any, arguments: Any, call_id: Any = None) -> None:
        if not isinstance(name, str) or not name:
            return
        cid = str(call_id) if call_id not in (None, "") else None
        if cid is not None and cid in self.by_id:
            return  # the same call surfaced twice (e.g. a streamed event)
        call = ToolCall(name=name, arguments=coerce_arguments(arguments), id=cid)
        if cid is not None:
            self.by_id[cid] = call
            if cid in self.pending_results:
                call.result = self.pending_results.pop(cid)
        self.calls.append(call)

    def result(self, call_id: Any, value: Any, name: Any = None) -> None:
        cid = str(call_id) if call_id not in (None, "") else None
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

    def model_turn(self) -> None:
        self.steps += 1
        self.saw_steps = True

    def build(self) -> Trajectory:
        steps = self.explicit_steps if self.explicit_steps is not None else None
        if steps is None and self.saw_steps:
            steps = self.steps
        return Trajectory(tool_calls=self.calls, steps=steps)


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
      ``function_call`` / ``function_result``.
    * Claude Agent SDK: a message stream of ``AssistantMessage`` s holding
      ``ToolUseBlock`` s, with ``ToolResultBlock`` s in the replies.
    * OpenAI chat-completions messages (``tool_calls`` with ``function``) and
      Anthropic-style ``tool_use`` / ``tool_result`` content blocks.
    * A plain mapping for a custom agent: ``{"output": ..., "tool_calls":
      [{"name": ..., "arguments": {...}, "result": ...}], "steps": 3}``.

    Anything unrecognised yields an empty trajectory -- never an error -- so a
    trajectory metric scores the *absence* of calls, which it reports.
    """
    builder = _TrajectoryBuilder()
    # `seen` holds the objects themselves, not just their ids: walking creates
    # temporary lists, and a freed temporary's id can be reused by the next one.
    walk_trajectory(value, builder, _MAX_DEPTH + 4, {})
    return builder.build()


def walk_trajectory(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> None:
    if value is None or isinstance(value, (str, bytes, int, float, bool)) or depth <= 0:
        return
    if isinstance(value, Trajectory):
        for call in value.tool_calls:
            b.call(call.name, call.arguments, call.id)
            if call.result is not None:
                b.result(call.id, call.result, call.name)
        if value.steps is not None:
            b.explicit_steps = (b.explicit_steps or 0) + value.steps
        return
    if id(value) in seen:
        return
    seen[id(value)] = value
    nxt = depth - 1

    # A result that already carries its trajectory (the ADAPT-Agent harness's
    # RunResult): use it as recorded, blocked calls and step count included,
    # rather than re-deriving it from the transcript.
    recorded = None if isinstance(value, Mapping) else get(value, "trajectory")
    if isinstance(recorded, Trajectory):
        walk_trajectory(recorded, b, nxt, seen)
        return

    if isinstance(value, Mapping):
        walk_mapping(value, b, nxt, seen)
        return
    if isinstance(value, Sequence):
        for item in value:
            walk_trajectory(item, b, nxt, seen)
        return

    # Pydantic AI AgentRunResult: the message history is behind a method.
    all_messages = get(value, "all_messages")
    if callable(all_messages) and (hasattr(value, "output") or hasattr(value, "data")):
        try:
            history = all_messages()
        except Exception:
            history = None
        if isinstance(history, Sequence):
            walk_trajectory(list(history), b, nxt, seen)
            return

    # OpenAI Agents SDK RunResult.
    new_items = get(value, "new_items")
    if isinstance(new_items, Sequence) and not isinstance(new_items, (str, bytes)):
        raw_responses = get(value, "raw_responses")
        if isinstance(raw_responses, Sequence):
            b.explicit_steps = (b.explicit_steps or 0) + len(raw_responses)
        for item in new_items:
            walk_openai_agents_item(item, b)
        return

    # One element of a message/event/part stream.
    if walk_element(value, b, nxt, seen):
        return

    # Envelopes: a result object carrying the run under a conventional name.
    for name in ("messages", "events", "result", "output", "final_output"):
        inner = get(value, name)
        if inner is not None and not isinstance(inner, (str, bytes)) and not callable(inner):
            walk_trajectory(inner, b, nxt, seen)
            return


def walk_mapping(
    value: Mapping[Any, Any], b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]
) -> None:
    # Custom-agent form and OpenAI chat-completions assistant messages.
    tool_calls = value.get("tool_calls")
    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
        if value.get("role") in ("assistant", "ai", "model"):
            b.model_turn()
        for entry in tool_calls:
            record_call_entry(entry, b)
        steps = value.get("steps")
        if isinstance(steps, int) and not isinstance(steps, bool):
            b.explicit_steps = (b.explicit_steps or 0) + steps
        messages = value.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            walk_trajectory(messages, b, depth, seen)
        return
    kind = value.get("type")
    if kind in ("tool_use", "server_tool_use"):
        b.call(value.get("name"), value.get("input"), value.get("id"))
        return
    if kind == "tool_result":
        b.result(value.get("tool_use_id"), value.get("content"))
        return
    if kind == "function_call":
        b.call(value.get("name"), value.get("arguments"), value.get("call_id") or value.get("id"))
        return
    if kind == "function_call_output":
        b.result(value.get("call_id"), value.get("output"))
        return
    role = value.get("role")
    if role == "tool" or "tool_call_id" in value:
        b.result(value.get("tool_call_id"), value.get("content"), value.get("name"))
        return
    if role in ("assistant", "ai", "model"):
        b.model_turn()
    for key in ("messages", "events", "content", "result", "output"):
        inner = value.get(key)
        if inner is not None and not isinstance(inner, (str, bytes)):
            walk_trajectory(inner, b, depth, seen)
            return


def record_call_entry(entry: Any, b: _TrajectoryBuilder) -> None:
    """One entry of a ``tool_calls`` list, in whichever dialect it is written."""
    if isinstance(entry, ToolCall):
        b.call(entry.name, entry.arguments, entry.id)
        if entry.result is not None:
            b.result(entry.id, entry.result, entry.name)
        return
    function = get(entry, "function")
    if function is not None:  # OpenAI chat-completions
        b.call(get(function, "name"), get(function, "arguments"), get(entry, "id"))
        return
    args = None
    for key in ("arguments", "args", "input", "parameters"):
        args = get(entry, key)
        if args is not None:
            break
    call_id = get(entry, "id") or get(entry, "call_id") or get(entry, "tool_call_id")
    b.call(get(entry, "name") or get(entry, "tool_name"), args, call_id)
    for key in ("result", "output", "response"):
        result = get(entry, key)
        if result is not None:
            b.result(call_id, result, get(entry, "name"))
            break


def walk_openai_agents_item(item: Any, b: _TrajectoryBuilder) -> None:
    raw = get(item, "raw_item")
    item_type = type(item).__name__
    if item_type == "ToolCallOutputItem" or get(raw, "type") == "function_call_output":
        output = get(item, "output")
        b.result(get(raw, "call_id"), output if output is not None else get(raw, "output"))
        return
    if item_type == "ToolCallItem" or get(raw, "type") == "function_call":
        name = get(raw, "name") or get(raw, "type")
        args = get(raw, "arguments")
        if args is None:
            args = get(raw, "action") or get(raw, "query")
        b.call(name, args, get(raw, "call_id") or get(raw, "id"))


def walk_element(value: Any, b: _TrajectoryBuilder, depth: int, seen: dict[int, Any]) -> bool:
    """Handle one message, event, part or block. ``True`` when it was one."""
    # Pydantic AI message parts.
    part_kind = get(value, "part_kind")
    if part_kind in ("tool-call", "builtin-tool-call"):
        args_as_dict = get(value, "args_as_dict")
        try:
            args = args_as_dict() if callable(args_as_dict) else get(value, "args")
        except Exception:
            args = get(value, "args")
        b.call(get(value, "tool_name"), args, get(value, "tool_call_id"))
        return True
    if part_kind in ("tool-return", "builtin-tool-return"):
        b.result(get(value, "tool_call_id"), get(value, "content"), get(value, "tool_name"))
        return True
    # Pydantic AI messages: ModelResponse / ModelRequest with `parts`.
    msg_kind = get(value, "kind")
    if msg_kind in ("response", "request") and isinstance(get(value, "parts"), Sequence):
        if msg_kind == "response":
            b.model_turn()
        walk_trajectory(list(get(value, "parts")), b, depth, seen)
        return True

    # Google GenAI Part (ADK events): function_call / function_response.
    function_call = get(value, "function_call")
    function_response = get(value, "function_response")
    if function_call is not None or function_response is not None:
        if function_call is not None:
            b.call(get(function_call, "name"), get(function_call, "args"), get(function_call, "id"))
        if function_response is not None:
            b.result(
                get(function_response, "id"),
                get(function_response, "response"),
                get(function_response, "name"),
            )
        return True

    # Microsoft Agent Framework Content.
    content_type = get(value, "type")
    if content_type == "function_call" and hasattr(value, "call_id"):
        b.call(get(value, "name"), get(value, "arguments"), get(value, "call_id"))
        return True
    if content_type == "function_result" and hasattr(value, "call_id"):
        b.result(get(value, "call_id"), get(value, "result"))
        return True

    # Claude Agent SDK / Anthropic blocks.
    if hasattr(value, "tool_use_id") and not hasattr(value, "tool_calls"):
        b.result(get(value, "tool_use_id"), get(value, "content"))
        return True
    if hasattr(value, "input") and hasattr(value, "name") and hasattr(value, "id"):
        if not hasattr(value, "content"):
            b.call(get(value, "name"), get(value, "input"), get(value, "id"))
            return True

    # LangChain messages: AIMessage.tool_calls / ToolMessage.
    lc_type = get(value, "type")
    tool_calls = get(value, "tool_calls")
    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
        if lc_type == "ai" or get(value, "role") == "assistant":
            b.model_turn()
        for entry in tool_calls:
            record_call_entry(entry, b)
        return True
    if hasattr(value, "tool_call_id") and lc_type == "tool":
        b.result(get(value, "tool_call_id"), get(value, "content"), get(value, "name"))
        return True
    if lc_type == "ai":
        b.model_turn()
        return True

    # MAF Message (role + contents) and ChatResponse/AgentResponse.
    contents = get(value, "contents")
    if isinstance(contents, Sequence) and not isinstance(contents, (str, bytes)):
        role = get(value, "role")
        if str(getattr(role, "value", role)) == "assistant":
            b.model_turn()
        walk_trajectory(list(contents), b, depth, seen)
        return True

    # ADK Event (author + content.parts) and GenAI Content.
    content = get(value, "content")
    if content is not None and isinstance(get(content, "parts"), Sequence):
        if get(content, "role") == "model" and not get(value, "partial"):
            b.model_turn()
        walk_trajectory(list(get(content, "parts") or ()), b, depth, seen)
        return True
    parts = get(value, "parts")
    if (
        isinstance(parts, Sequence)
        and not isinstance(parts, (str, bytes))
        and hasattr(value, "role")
    ):
        if get(value, "role") == "model":
            b.model_turn()
        walk_trajectory(list(parts), b, depth, seen)
        return True

    # Claude Agent SDK AssistantMessage / UserMessage: `content` block lists.
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        if type(value).__name__ == "AssistantMessage" or get(value, "role") == "assistant":
            b.model_turn()
        walk_trajectory(list(content), b, depth, seen)
        return True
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
    work for it too.
    """
    try:
        usage = find_usage(value, 3)
        if (
            usage
            and "cost_usd" not in usage
            and ("input_tokens" in usage or "output_tokens" in usage)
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
    if value is None or isinstance(value, (str, bytes, int, float, bool)) or depth <= 0:
        return None
    if isinstance(value, Mapping):
        if is_graph_state(value):
            return find_usage(value.get(_MESSAGES_KEY), depth - 1)
        usage = value.get("usage")
        nums = usage_numbers(usage) if usage is not None else {}
        if "cost_usd" not in nums:
            nums.update({k: v for k, v in usage_numbers(value).items() if k == "cost_usd"})
        if nums:
            return nums
        inner = value.get("result")
        return find_usage(inner, depth - 1) if inner is not None else None
    if isinstance(value, Sequence):
        summaries = [item for item in value if get(item, "total_cost_usd") is not None]
        if summaries:
            return element_usage(summaries[-1]) or None
        total: dict[str, float] = {}
        for item in value:
            merge_usage(total, element_usage(item))
        return total or None
    nums = element_usage(value)
    if nums:
        return nums
    for name in ("messages", "events"):
        inner = get(value, name)
        if isinstance(inner, Sequence) and not isinstance(inner, (str, bytes)):
            return find_usage(inner, depth - 1)
    return None


def element_usage(value: Any) -> dict[str, float]:
    usage = get(value, "usage")
    nums = usage_numbers(usage)
    if not nums and callable(usage):
        # Older Pydantic AI exposes `usage()` as a method; newer releases make
        # it a value that is still callable (and warns when called), so the
        # value is read first and the call is the fallback.
        try:
            nums = usage_numbers(usage())
        except Exception:
            nums = {}
    if not nums:
        wrapper = get(value, "context_wrapper")
        nums = usage_numbers(get(wrapper, "usage")) if wrapper is not None else {}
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
