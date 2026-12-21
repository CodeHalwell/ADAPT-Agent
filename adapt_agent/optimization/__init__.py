"""Agent optimization: evaluate against a golden dataset and improve in place.

This subsystem turns *any* agent -- a single "mega" agent, six specialist
agents, an orchestrator with sub-agents, or a multi-step workflow, across any
supported framework -- into a tunable unit, measures it against a golden
dataset, and searches for a better configuration of its prompts, few-shot
examples, models, hyperparameters, routing knobs, and tool allow-lists.

The pieces:

* :class:`AgentOptimizer` -- runtime performance-metrics collector (legacy /
  observability helper).
* :class:`Parameter` / :class:`SearchSpace` -- the tunable knobs.
* :class:`OptimizableAgent` -- wraps your agent code as ``run`` + a search space.
* :class:`AgentWorkflow` -- composes sequences, parallel branches, chats and graphs.
* :class:`GoldenDataset` / :class:`Example` -- the evaluation data.
* :class:`LLMJudge` -- model-graded scoring *and* prompt improvement, used at
  every stage and backed by a pluggable completion function (no LLM dependency).
* metrics + :class:`EvaluationHarness` -- scoring and aggregation.
* proposers + optimizers -- candidate generation and search strategies.

Quick start::

    from adapt_agent.optimization import (
        GoldenDataset, EvaluationHarness, LLMJudge, OptimizableAgent,
        CoordinateAscentOptimizer, exact_match, extract_output_text,
    )

    data = GoldenDataset.from_list([{"input": "2+2", "expected": "4"}, ...])
    judge = LLMJudge(complete=my_llm)            # my_llm: str -> str
    harness = EvaluationHarness([exact_match(), judge.as_metric()],
                                primary_metric="llm_judge", output_extractor=extract_output_text)
    agent = OptimizableAgent.from_agent(my_pydantic_ai_agent)
    result = CoordinateAscentOptimizer(harness, judge=judge).optimize(agent, data)
    print(result)   # baseline vs best, with the best config applied in place
"""

from adapt_agent.optimization.calibration import JudgeCalibration, calibrate_judge
from adapt_agent.optimization.components import ComponentOptimizer
from adapt_agent.optimization.config import (
    TrainingConfig,
    TrainingConfigError,
    load_training_config,
    run_training,
)
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evals import evaluate_agent
from adapt_agent.optimization.evaluation import (
    EvaluationHarness,
    EvaluationReport,
    ExampleResult,
    HungAgentError,
    RowTimeoutError,
    RunPausedError,
    aresolve_runner,
    resolve_runner,
)
from adapt_agent.optimization.extractors import (
    ToolCall,
    Trajectory,
    available_extractors,
    extract_output_payload,
    extract_output_text,
    extract_trajectory,
    extract_usage,
    register_extractor,
)
from adapt_agent.optimization.judge import CompletionFn, JudgeVerdict, LLMJudge, VerdictCache
from adapt_agent.optimization.metrics import (
    BUILTIN_METRICS,
    Metric,
    MetricNotApplicable,
    checks,
    contains,
    exact_match,
    field_match,
    field_metrics,
    get_metric,
    jaccard,
    json_subset,
    levenshtein_ratio,
    numeric_close,
    regex_match,
    token_f1,
)
from adapt_agent.optimization.optimizers import (
    DEFAULT_NONDETERMINISTIC_REPEATS,
    BootstrapFewShotOptimizer,
    CoordinateAscentOptimizer,
    EvolutionaryOptimizer,
    GridSearchOptimizer,
    OptimizationResult,
    Optimizer,
    PipelineOptimizer,
    RandomSearchOptimizer,
    Trial,
    TunedConfig,
    load_tuned_config,
    make_default_optimizer,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind, SearchSpace
from adapt_agent.optimization.performance import AgentOptimizer
from adapt_agent.optimization.pricing import set_model_prices, usage_cost
from adapt_agent.optimization.proposers import (
    CandidateProposer,
    FewShotProposer,
    LLMProposer,
    LLMToolProposer,
    NumericProposer,
    PromptMutationProposer,
    ProposalContext,
    Proposer,
    ToolAblationProposer,
    default_proposers,
)
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    CallableProvider,
    EchoProvider,
    ModelProvider,
    OpenAIProvider,
    RateLimiter,
    as_provider,
    available_providers,
    get_provider,
    register_provider,
)
from adapt_agent.optimization.reporting import (
    RunComparison,
    compare_runs,
    load_results,
    results_document,
    to_json,
    to_junit,
)
from adapt_agent.optimization.retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    is_transient_error,
)
from adapt_agent.optimization.runners import (
    adk_runner,
    claude_agent_runner,
    framework_runner,
    langgraph_inputs,
    openai_agents_runner,
)
from adapt_agent.optimization.significance import (
    PairedComparison,
    compare_rows,
    min_detectable_effect,
)
from adapt_agent.optimization.target import OptimizableAgent, wrap
from adapt_agent.optimization.trajectory import (
    no_forbidden_tools,
    tool_call_args_match,
    tool_call_budget,
    tool_called,
    tool_sequence,
    tools_offered,
)
from adapt_agent.optimization.workflow import AgentWorkflow

__all__ = [
    "JudgeCalibration",
    "RateLimiter",
    "VerdictCache",
    "calibrate_judge",
    "set_model_prices",
    "usage_cost",
    "DEFAULT_NONDETERMINISTIC_REPEATS",
    "PairedComparison",
    "compare_rows",
    "min_detectable_effect",
    # legacy runtime metrics
    "AgentOptimizer",
    # parameters
    "Parameter",
    "ParameterKind",
    "SearchSpace",
    # data
    "Example",
    "GoldenDataset",
    # judge
    "LLMJudge",
    "JudgeVerdict",
    "CompletionFn",
    # providers (provider-agnostic model access)
    "ModelProvider",
    "CallableProvider",
    "EchoProvider",
    "AnthropicProvider",
    "OpenAIProvider",
    "get_provider",
    "as_provider",
    "available_providers",
    "register_provider",
    # metrics
    "Metric",
    "MetricNotApplicable",
    "exact_match",
    "contains",
    "regex_match",
    "token_f1",
    "jaccard",
    "numeric_close",
    "json_subset",
    "field_match",
    "field_metrics",
    "levenshtein_ratio",
    "checks",
    "get_metric",
    "BUILTIN_METRICS",
    # evaluation
    "EvaluationHarness",
    "EvaluationReport",
    "ExampleResult",
    "HungAgentError",
    "RowTimeoutError",
    "RunPausedError",
    "resolve_runner",
    "aresolve_runner",
    "RetryPolicy",
    "DEFAULT_RETRY_POLICY",
    "is_transient_error",
    "evaluate_agent",
    # framework output extraction / runners
    "extract_output_text",
    "extract_output_payload",
    "register_extractor",
    "available_extractors",
    "framework_runner",
    "langgraph_inputs",
    "adk_runner",
    "openai_agents_runner",
    "claude_agent_runner",
    # trajectory (tool-call) evals
    "ToolCall",
    "Trajectory",
    "extract_trajectory",
    "extract_usage",
    "tool_called",
    "tool_call_args_match",
    "tool_sequence",
    "no_forbidden_tools",
    "tool_call_budget",
    "tools_offered",
    # result export / run comparison
    "RunComparison",
    "compare_runs",
    "load_results",
    "results_document",
    "to_json",
    "to_junit",
    # target
    "OptimizableAgent",
    "AgentWorkflow",
    "wrap",
    # proposers
    "Proposer",
    "ProposalContext",
    "CandidateProposer",
    "NumericProposer",
    "PromptMutationProposer",
    "FewShotProposer",
    "LLMProposer",
    "ToolAblationProposer",
    "LLMToolProposer",
    "default_proposers",
    # optimizers
    "Optimizer",
    "OptimizationResult",
    "load_tuned_config",
    "TunedConfig",
    "Trial",
    "GridSearchOptimizer",
    "RandomSearchOptimizer",
    "ComponentOptimizer",
    "CoordinateAscentOptimizer",
    "BootstrapFewShotOptimizer",
    "EvolutionaryOptimizer",
    "PipelineOptimizer",
    "make_default_optimizer",
    # declarative training config
    "TrainingConfig",
    "TrainingConfigError",
    "load_training_config",
    "run_training",
]
