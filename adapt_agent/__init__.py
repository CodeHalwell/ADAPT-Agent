"""
ADAPT-Agent: Adversarial Defense & Policy Training for LLM Agents

A comprehensive library for LLM agent optimization and security.
"""

__version__ = "0.8.0"

# Core exports
# Framework adapters
from adapt_agent.adapters import BaseAdapter

# Adversarial defense
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.core import (
    GovernanceGate,
    MemorySystem,
    Middleware,
    PolicyEnforcer,
    ToolDecision,
    ToolPolicy,
    TrustManager,
)
from adapt_agent.core.types import (
    Adapter,
    Agent,
    AgentMessage,
    AgentState,
    PolicyRule,
    SecurityEvent,
    TrustScore,
)

# Evaluation, observability, optimization
from adapt_agent.evaluation import AgentEvaluator
from adapt_agent.observability import AgentObserver
from adapt_agent.optimization import (
    AgentOptimizer,
    AgentWorkflow,
    ComponentOptimizer,
    CoordinateAscentOptimizer,
    EvaluationHarness,
    Example,
    GoldenDataset,
    LLMJudge,
    ModelProvider,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    get_provider,
    make_default_optimizer,
)

# Patches
from adapt_agent.patches import PatchManager

# Security exports
from adapt_agent.security import (
    Firewall,
    TaintLevel,
    TaintSource,
    TaintTracker,
)

__all__ = [
    "__version__",
    # Core
    "TrustManager",
    "PolicyEnforcer",
    "MemorySystem",
    "Middleware",
    # Governance gate and tool-call governance
    "GovernanceGate",
    "ToolPolicy",
    "ToolDecision",
    # Types
    "Agent",
    "Adapter",
    "AgentMessage",
    "AgentState",
    "TrustScore",
    "PolicyRule",
    "SecurityEvent",
    # Security
    "Firewall",
    "TaintTracker",
    "TaintLevel",
    "TaintSource",
    # Adversarial / evaluation / observability / optimization
    "AdversarialDefense",
    "AgentEvaluator",
    "AgentObserver",
    "AgentOptimizer",
    # Dataset-driven optimization & evaluation
    "GoldenDataset",
    "Example",
    "EvaluationHarness",
    "LLMJudge",
    "ModelProvider",
    "get_provider",
    "OptimizableAgent",
    "AgentWorkflow",
    "Parameter",
    "ParameterKind",
    "ComponentOptimizer",
    "CoordinateAscentOptimizer",
    "make_default_optimizer",
    # Patches & adapters
    "PatchManager",
    "BaseAdapter",
]
