"""What each native binding governs, and what it cannot.

One table, kept here so the documentation cannot drift from it:
``docs/integrations.md`` carries :func:`render_markdown`'s output verbatim and a
test compares the two. Change a binding's reach, change its row.

Each cell is ``(reach, note)``. ``reach`` is one of:

* ``"yes"`` -- governed before the effect happens (the tool does not run, the
  model does not read it, the caller does not see it);
* ``"partial"`` -- governed with a limit the note states;
* ``"no"`` -- the framework gives the binding no seam; the note says what to do.
"""

from __future__ import annotations

from typing import Final

Cell = tuple[str, str]

SURFACES: Final[tuple[tuple[str, str], ...]] = (
    ("model_input", "Model input"),
    ("model_output", "Model output"),
    ("tool_call", "Tool call"),
    ("tool_result", "Tool result"),
    ("hosted_tools", "Provider-hosted tools"),
    ("stream", "Streamed output"),
    ("other_agents", "Sub-agents, handoffs"),
)

_REACH: Final[dict[str, str]] = {"yes": "Yes", "partial": "Partly", "no": "No"}

COVERAGE: Final[dict[str, tuple[str, dict[str, Cell]]]] = {
    "langgraph": (
        "LangGraph (`governance_middleware`)",
        {
            "model_input": ("yes", "every model call; not the system prompt"),
            "model_output": ("yes", "every model response"),
            "tool_call": ("yes", "policy, arguments, tool-scoped rules"),
            "tool_result": ("partial", "content yes; `ToolMessage.artifact` no"),
            "hosted_tools": (
                "no",
                "a provider's server-side tool never reaches the `ToolNode` (pinned by "
                "a test); do not bind one",
            ),
            "stream": (
                "partial",
                "`screen_stream=True` holds each message; off by default, and tokens "
                "then precede a block",
            ),
            "other_agents": (
                "partial",
                "middleware is per agent; add `governance_callback_handler()` for the "
                "whole run (abort-only)",
            ),
        },
    ),
    "pydantic_ai": (
        "Pydantic AI (`governance_capability`)",
        {
            "model_input": ("yes", "prompt, history, tool returns; not instructions"),
            "model_output": ("yes", "text, thinking, structured output"),
            "tool_call": ("yes", "policy, arguments, tool-scoped rules"),
            "tool_result": ("yes", "local, MCP and deferred results"),
            "hosted_tools": (
                "partial",
                "offered only if the `ToolPolicy` allows the name; arguments unseen, "
                "return screened after the model read it",
            ),
            "stream": ("yes", "`buffer_streams=True` (default) holds the response"),
            "other_agents": (
                "partial",
                "a delegate agent's run does not inherit the capability; give it one",
            ),
        },
    ),
    "crewai": (
        "CrewAI (`governance_hooks`)",
        {
            "model_input": ("yes", "kickoff inputs and every model call"),
            "model_output": ("yes", "every model response and task output"),
            "tool_call": ("yes", "policy, arguments, tool-scoped rules"),
            "tool_result": ("yes", "replaced or raised"),
            "hosted_tools": (
                "no",
                "a tool the model provider runs has no CrewAI hook (reasoned from "
                "CrewAI's hook surface; unverified by a test); do not configure one",
            ),
            "stream": (
                "partial",
                "chunks cannot be held; `CrewAIAdapter` drains the stream before returning",
            ),
            "other_agents": (
                "partial",
                "every crew, agent and flow inside the `with` block; A2A delegation is not hooked",
            ),
        },
    ),
    "openai_agents": (
        "OpenAI Agents SDK (`govern_tools` + `governance_run_hooks`)",
        {
            "model_input": (
                "yes",
                "every agent's model call, with the run hooks; `governance_guardrails` "
                "alone covers the entry agent",
            ),
            "model_output": (
                "partial",
                "the final answer (output guardrail); each response as input to the next "
                "call; `govern_stream` for streams",
            ),
            "tool_call": (
                "partial",
                "function, MCP, shell, patch and custom tools fully; a `SandboxAgent`'s own "
                "tools as they start, so a block ends the run; `ComputerTool` and "
                "`LocalShellTool` by name only",
            ),
            "tool_result": (
                "partial",
                "function and MCP results replaced or raised; shell, apply-patch, custom "
                "and computer results can only abort",
            ),
            "hosted_tools": (
                "no",
                "web search, file search, code interpreter, image generation and hosted "
                "MCP run at OpenAI; `govern_tools` warns; leave them off the agent",
            ),
            "stream": (
                "partial",
                "`govern_stream()` / `run_streamed` hold each response; a bare streamed "
                "run is fail-open",
            ),
            "other_agents": (
                "partial",
                "handoff targets and agents-as-tools are governed by `govern_tools`; a "
                "nested `as_tool` run does not inherit run hooks",
            ),
        },
    ),
    "claude_agent": (
        "Claude Agent SDK (`governance_hooks`)",
        {
            "model_input": (
                "partial",
                "the user prompt (`UserPromptSubmit`), where a file named with `@` is judged "
                "as a `Read` call; tool results at `PostToolUse`; not the text of such a "
                "file, nor the transcript the CLI keeps",
            ),
            "model_output": (
                "partial",
                "no hook sees assistant text; `ClaudeAgentSDKAdapter` screens the drained "
                "result",
            ),
            "tool_call": ("yes", "built-in and MCP tools, at `PreToolUse`"),
            "tool_result": (
                "partial",
                "replaced at `PostToolUse`; a built-in tool may reject the replacement",
            ),
            "hosted_tools": (
                "partial",
                "the CLI's web tools reach `PreToolUse` like any other tool (a deny "
                "stops them: verified against a live CLI); their results are not verified",
            ),
            "stream": (
                "no",
                "an assistant message already streamed cannot be recalled; use the adapter",
            ),
            "other_agents": ("yes", "hooks cover the main agent and every sub-agent"),
        },
    ),
    "google_adk": (
        "Google ADK (`governance_plugin`)",
        {
            "model_input": ("yes", "the user message and every model request"),
            "model_output": ("yes", "every model response"),
            "tool_call": ("yes", "policy, arguments, tool-scoped rules"),
            "tool_result": ("yes", "function tools, `AgentTool`, `McpToolset`"),
            "hosted_tools": (
                "no",
                "a model-side built-in tool (search, code execution) fires no tool "
                "callback (pinned by a test); leave it off the agent",
            ),
            "stream": (
                "partial",
                "`buffer_stream=True` holds SSE output (off by default); live / bidi "
                "output is screened per event but never held, so text before a "
                "match completes is delivered",
            ),
            "other_agents": (
                "partial",
                "every agent in the `App`; an `AgentTool` with `include_plugins=False` " "is not",
            ),
        },
    ),
    "agent_framework": (
        "Microsoft Agent Framework (`governance_bundle`)",
        {
            "model_input": ("yes", "the caller's input and every model call"),
            "model_output": ("yes", "every model response's text"),
            "tool_call": ("yes", "policy, arguments, tool-scoped rules"),
            "tool_result": ("yes", "function and MCP tools"),
            "hosted_tools": (
                "no",
                "provider-hosted tools bypass function middleware; `mcp_tool_options()` "
                "for MCP, otherwise leave them off",
            ),
            "stream": ("yes", "`buffer_streams=True` (default) holds the response"),
            "other_agents": (
                "partial",
                "one bundle per agent, or per run; a workflow needs it on each agent",
            ),
        },
    ),
}


def render_markdown() -> str:
    """The coverage table as GitHub-flavoured markdown."""
    header = ["Binding", *(title for _, title in SURFACES)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for title, cells in COVERAGE.values():
        row = [title]
        for key, _ in SURFACES:
            reach, note = cells[key]
            row.append(f"**{_REACH[reach]}** — {note}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


__all__ = ["COVERAGE", "SURFACES", "render_markdown"]
