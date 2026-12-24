"""A governed agent harness: a tool-calling loop ADAPT-Agent owns.

**Experimental.** This package is outside the recorded public API while it
settles, so it may change in any release.

The seven framework integrations govern a loop someone else wrote. Here the
loop is ADAPT-Agent's own, so the gate sits at every crossing -- the input,
each tool call, each tool result, each call that needs approval, and the final
answer -- at fixed points user code cannot skip. Every run returns a
:class:`RunResult` that the evaluation stack scores directly, and the agent
declares its tunable parameters, so the same object is run, evaluated and
optimised::

    from adapt_agent.core import GovernanceGate, ToolPolicy
    from adapt_agent.harness import Agent, tool

    @tool
    def lookup_order(order_id: str) -> dict:
        \"\"\"The status of an order. Call this before discussing any order.\"\"\"
        return {"order_id": order_id, "status": "shipped"}

    agent = Agent(
        model="anthropic",
        system_prompt="You are a concise support agent.",
        tools=[lookup_order],
        gate=GovernanceGate(tool_policy=ToolPolicy(allow=["lookup_order"])),
    )
    result = agent.run("Where is order 1042?")
    result.output, result.trajectory.tool_names, result.cost_usd

:class:`ScriptedProvider` (in :mod:`adapt_agent.harness.testing`) runs the
same loop offline, from a script of model turns.
"""

from adapt_agent.core.messages import CallTokens, Message, ModelResponse, ToolSpec
from adapt_agent.harness.agent import Agent, Approver
from adapt_agent.harness.budget import Budget
from adapt_agent.harness.collecting import (
    Collected,
    Group,
    RewardCheckError,
    ScoredRun,
    acollect,
    check_reward,
    collect,
)
from adapt_agent.harness.comparing import Comparison, compare
from adapt_agent.harness.composition import (
    Composition,
    CompositionResult,
    handoff,
    parallel,
    sequence,
)
from adapt_agent.harness.composition_resume import CompositionCheckpoint
from adapt_agent.harness.context import ClearToolResults, ServerCompaction, Summarize
from adapt_agent.harness.context_providers import ContextProvider
from adapt_agent.harness.decisions import (
    Choice,
    ChoiceAnswer,
    Decision,
    DecisionModel,
    Score,
    ScoreAnswer,
    ScriptedDecisions,
    SystemOne,
    YesNo,
    YesNoAnswer,
)
from adapt_agent.harness.dotfetch import DotFetchError, DotFetchSkills, DotFetchTools
from adapt_agent.harness.events import (
    Event,
    RunFinished,
    Summarized,
    TextEvent,
    TextWithheld,
    ToolFinished,
    ToolStarted,
)
from adapt_agent.harness.hooks import HookContext, Hooks, ModelRequest
from adapt_agent.harness.interpreter import CodeInterpreter, CodeInterpreterError
from adapt_agent.harness.loop import WITHHELD
from adapt_agent.harness.mcp import MCPServer, MCPServerError
from adapt_agent.harness.memory import Memory
from adapt_agent.harness.output import RetryOutput
from adapt_agent.harness.policy import Sample, SampledPolicy
from adapt_agent.harness.result import (
    GateVerdict,
    Offered,
    PendingCall,
    Retrieval,
    RoutingDecision,
    RunResult,
    Summary,
)
from adapt_agent.harness.resume import DEFER, Checkpoint
from adapt_agent.harness.rewards import Grade, Reward
from adapt_agent.harness.rollout import Rollout, SampledCall, Segment
from adapt_agent.harness.routing import Ask, Route, Router
from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.runlog import RunLog
from adapt_agent.harness.session import Session, SessionBusyError, SessionSaveError
from adapt_agent.harness.stores import FileStore, MemoryStore, SQLiteStore, Store
from adapt_agent.harness.subagents import AgentTool
from adapt_agent.harness.testing import ScriptedPolicy, ScriptedProvider
from adapt_agent.harness.tools import Tool, ToolDefinitionError, tool
from adapt_agent.harness.tuning import TuningReport

__all__ = [
    "DEFER",
    "WITHHELD",
    "Agent",
    "AgentTool",
    "Approver",
    "Ask",
    "Budget",
    "CallTokens",
    "Checkpoint",
    "Choice",
    "ChoiceAnswer",
    "ClearToolResults",
    "CodeInterpreter",
    "CodeInterpreterError",
    "Collected",
    "Comparison",
    "Composition",
    "CompositionCheckpoint",
    "CompositionResult",
    "ContextProvider",
    "Decision",
    "DecisionModel",
    "DotFetchError",
    "DotFetchSkills",
    "DotFetchTools",
    "Event",
    "FileStore",
    "GateVerdict",
    "Grade",
    "Group",
    "HookContext",
    "Hooks",
    "MCPServer",
    "MCPServerError",
    "Memory",
    "MemoryStore",
    "Message",
    "ModelRequest",
    "ModelResponse",
    "Offered",
    "PendingCall",
    "Retrieval",
    "RetryOutput",
    "Reward",
    "RewardCheckError",
    "Rollout",
    "Route",
    "Router",
    "RoutingDecision",
    "RunContext",
    "RunFinished",
    "RunLog",
    "RunResult",
    "SQLiteStore",
    "Sample",
    "SampledCall",
    "SampledPolicy",
    "Score",
    "ScoreAnswer",
    "ScoredRun",
    "ScriptedDecisions",
    "ScriptedPolicy",
    "ScriptedProvider",
    "Segment",
    "ServerCompaction",
    "Session",
    "SessionBusyError",
    "SessionSaveError",
    "Store",
    "Summarize",
    "Summarized",
    "Summary",
    "SystemOne",
    "TextEvent",
    "TextWithheld",
    "Tool",
    "ToolDefinitionError",
    "ToolFinished",
    "ToolSpec",
    "ToolStarted",
    "TuningReport",
    "YesNo",
    "YesNoAnswer",
    "acollect",
    "check_reward",
    "collect",
    "compare",
    "handoff",
    "parallel",
    "sequence",
    "tool",
]
