#!/usr/bin/env python3
"""Mutation check for the security-critical modules.

Coverage says a line *ran* under test; it does not say a test would notice if
the line were wrong. This script answers the second question for the code that
matters most. It re-introduces one security bug at a time (a "mutant") into a
scratch copy of the repository and runs the test suite against it:

* the suite **fails**  -> the mutant is *killed*: some test pins that guarantee;
* the suite **passes** -> the mutant *survived*: the guarantee is untested, and
  a change that removed it -- by a person or by an automated agent -- would
  merge green.

Two kinds of mutant live in :data:`MUTANTS`:

* **Historical** ones re-open a vulnerability that was actually found and fixed
  in this repository. Each cites its entry in ``.jules/sentinel.md``. They are
  the regression contract: a fixed bug stays fixed only while a test fails when
  it comes back.
* **Structural** ones break a guarantee that has not (yet) been broken in
  anger -- the governance gate skipping a scan, a fail-closed path failing open.

The list is hand-written on purpose. A generic mutation tool flips operators
everywhere and reports hundreds of survivors of no security consequence; this
is a short, reviewable statement of *which* bugs the suite promises to catch.

A mutant may name the test files that judge it (:attr:`Mutant.tests`); the
rest run the whole suite. That keeps the check inside CI's time budget without
changing what a kill means -- a selection can only miss a kill, which shows up
as a survivor, never invent one.

When a guard is refactored its mutant's ``old`` text stops matching. That is
reported as **stale** and fails the run, so the list cannot rot silently into
checking nothing. ``tests/test_mutation_check.py`` checks the same thing on
every ordinary test run.

Usage::

    python scripts/mutation_check.py              # run everything
    python scripts/mutation_check.py --list       # show the mutants
    python scripts/mutation_check.py --only fw-   # ids starting with a prefix
    python scripts/mutation_check.py --shard 1/2  # every second one; CI runs both halves
    python scripts/mutation_check.py -j 4         # parallel workers

Exit status is non-zero if any mutant survives or is stale, or if the
unmutated suite does not pass (in which case every "kill" would be meaningless).
"""

from __future__ import annotations

import argparse
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The fast tests *about this script*; never part of a mutant's verdict.
_SELF_TEST = "tests/test_mutation_check.py"

_FIREWALL = "adapt_agent/security/firewall.py"
_TAINT = "adapt_agent/security/taint_tracker.py"
_GATE = "adapt_agent/core/governance.py"
_POLICY = "adapt_agent/core/policy.py"
_TRUST = "adapt_agent/core/trust.py"
_MEMORY = "adapt_agent/core/memory.py"
_MIDDLEWARE = "adapt_agent/core/middleware.py"
_DEFENSE = "adapt_agent/adversarial/__init__.py"
_TEXT = "adapt_agent/security/_text.py"
_DEADLINE = "adapt_agent/security/_deadline.py"
_CLASSIFIER = "adapt_agent/adversarial/classifier.py"
_JUDGE = "adapt_agent/optimization/judge.py"
_CREDENTIALS = "adapt_agent/optimization/_credentials.py"
_THREADS = "adapt_agent/_threads.py"
_NUMBERS = "adapt_agent/optimization/number_reading.py"
_OBSERVER = "adapt_agent/observability/__init__.py"
_OTEL = "adapt_agent/observability/otel.py"
_PATCHES = "adapt_agent/patches/__init__.py"
_HARNESS_LOOP = "adapt_agent/harness/loop.py"
_HARNESS_RESUME = "adapt_agent/harness/resume.py"
_HARNESS_COMPOSITION = "adapt_agent/harness/composition.py"
_HARNESS_SOURCES = "adapt_agent/harness/sources.py"
_HARNESS_DOTFETCH = "adapt_agent/harness/dotfetch.py"
_HARNESS_INTERPRETER = "adapt_agent/harness/interpreter.py"
_HARNESS_MCP = "adapt_agent/harness/mcp.py"
_HARNESS_TOOLS = "adapt_agent/harness/tools.py"
_HARNESS_ROUTING = "adapt_agent/harness/routing.py"
_HARNESS_ROLLOUT = "adapt_agent/harness/rollout.py"
_HARNESS_REWARDS = "adapt_agent/harness/rewards.py"
_HARNESS_COLLECTING = "adapt_agent/harness/collecting.py"
_HARNESS_COMPARING = "adapt_agent/harness/comparing.py"
_PROVIDERS = "adapt_agent/optimization/providers.py"
_OPTIMIZERS = "adapt_agent/optimization/optimizers.py"
_RUNNERS = "adapt_agent/optimization/runners.py"
_PARAMETERS = "adapt_agent/optimization/parameters.py"
_TRAINING_CONFIG = "adapt_agent/optimization/config.py"
_EXTRACTORS = "adapt_agent/optimization/extractors.py"
_TRAJECTORY = "adapt_agent/optimization/trajectory.py"
_REPORTING = "adapt_agent/optimization/reporting.py"
_GOVERNED = "adapt_agent/adapters/_governed.py"

#: Stands in for a forgotten gate call: accepts anything, finds no threats, raises nothing.
_NO_OP = "(lambda *a, **k: [])("

#: Stands in for a forgotten tool check with a real "allow", as a hook that stopped asking would.
_ALLOW_TOOL = (
    "(lambda name, *a, **k: __import__('adapt_agent.core.governance', fromlist=['_'])"
    ".ToolDecision('allow', name))("
)


#: Awaitable twins of the two above: a sync stand-in would crash the ``await``, not skip the check.
_ANO_OP = "(lambda *a, **k: __import__('asyncio').sleep(0))("
_AALLOW_TOOL = (
    "(lambda name, *a, **k: __import__('asyncio').sleep(0, "
    "__import__('adapt_agent.core.governance', fromlist=['_']).ToolDecision('allow', name)))("
)


def tests(*names: str) -> tuple[str, ...]:
    return tuple(f"tests/test_{name}.py" for name in names)


# Test selections for :attr:`Mutant.tests`: a budget, not a hint at which assertion matters.
_TESTS_TOOLS = tests(
    "tool_governance", "policy", "policy_hardening", "governance_properties", "mutant_kills"
)
_TESTS_GATE = tests(
    "tool_governance",
    "policy",
    "policy_hardening",
    "governance_properties",
    "extract_texts_hardening",
    "governed_adapters",
    "async_governance",
    "rejection_leaves_no_trace",
    "adapters",
    "structured_evals",
    "core",
    "security",
    "security_deadline",
    "integrations",
    "fix_security_gate",
    "fix_security_classifier",
)
_TESTS_POLICY = tests(
    "policy",
    "policy_hardening",
    "taint_tracker",
    "trust",
    "security",
    "governance_properties",
    "core",
    "fix_security_gate",
)
# Wall-clock linearity tests go last, so their flakes cannot use up the confirmation attempts.
_TESTS_LONG_REFERENCES = tests("long_character_references")
_TESTS_DETECTOR = tests(
    "adversarial_extra",
    "firewall_extra",
    "security",
    "core",
    "governance_properties",
    "mutant_kills",
    "security_deadline",
    "detector_precision",
    "llm_classifier",
    "fix_security_gate",
    "detector_scan_time",
    "detector_hardening",
    "fix_security_detector",
    "fix_security_classifier",
    "adversarial",
)
_TESTS_OBSERVER = tests(
    "observability",
    "observability_extra",
    "observability_hardening",
    "observability_otel",
    "governance_properties",
    "fix_security_observability",
)
_TESTS_MEMORY = tests("memory", "core", "governance_properties", "fix_security_gate")
_TESTS_MIDDLEWARE = tests(
    "middleware", "core", "adapters", "governed_adapters", "fix_security_gate"
)
_TESTS_PATCHES = tests("patches", "policy_hardening", "fix_security_gate")
_TESTS_OPTIMIZER_GATE = tests(
    "optimize_optimizers", "optimizer_significance", "cli_optimize", "optimization"
)
_TESTS_AGENT_RUNS = tests("agent_runs")
_TESTS_STEPS_ONCE = tests("workflow_steps_counted_once")
_TESTS_PROVIDER_RUN = tests("provider_run_tools")
_TESTS_DATASET_KEPT = tests("dataset_kept_as_it_was")
_TESTS_EMPTY_ANSWERS = tests("empty_answers")
_TESTS_JUDGE = tests("judge_reply_time", "optimize_judge")
_TESTS_JUDGE_NAMES = tests("judges_without_a_name")
_TESTS_JUDGE_QUOTATIONS = tests("judge_quotations")
_TESTS_LONG_MARKS = tests("long_mark_runs")
_TESTS_JUDGE_COST = tests("judge_reliability_and_cost")
_TESTS_MODEL_ADDRESSES = tests("model_addresses")
_TESTS_NUMBERS = tests("number_reading")
_TESTS_PROVIDER_KEYS = tests("fix_llm_plumbing")
_TESTS_THREADS = tests("async_governance")
_TESTS_OPTIMIZER = tests(
    "eval_reporting",
    "evaluation",
    "optimization",
    "optimize_evaluation",
    "optimize_retry",
    "optimize_judge",
    "optimize_introspect_claude_agent",
    "optimize_runners",
)


# Two evaluation runs compared, and the CI gate on the comparison.
_TESTS_REGRESSION_GATE = tests(
    "eval_reporting",
    "cli_gating",
    "cli_review_fixes",
    "audit_llm_plumbing",
    "fix_llm_plumbing",
    "scoring_replay_fixes",
)


def binding_tests(framework: str, *extra: str) -> tuple[str, ...]:
    """A binding's SDK-free tests plus the shared adapter suites.

    ``test_real_<framework>`` is left out on purpose. CI's mutation job
    installs no framework, so there it would only skip; anywhere it does run,
    it could credit a kill CI will never see. A binding guarantee observable
    only through the real SDK therefore has no mutant here: the LangGraph
    callback handler's tool-call check, the Pydantic AI capability's approval
    check and tool block/withhold, and the CrewAI hooks' tool-call check and
    refusal.
    """
    return tests(
        f"integrations_{framework}",
        "integrations",
        "governed_adapters",
        "adapters",
        "mutant_kills",
        *extra,
    )


_TESTS_CLAUDE = binding_tests("claude_agent", "claude_hooks_stubbed", "claude_mentions_stubbed")
_TESTS_HARNESS = tests("harness", "harness_properties")
_TESTS_HARNESS_PROGRESS = tests("harness_progress_rules")
_TESTS_HARNESS_MCP = tests("harness_mcp")
_TESTS_SCHEMA_LIMITS = tests("harness_schema_limits")
_TESTS_HARNESS_DOTFETCH = tests("harness_dotfetch")
_TESTS_HARNESS_INTERPRETER = tests("harness_interpreter")
_TESTS_HARNESS_ROUTING = tests("harness_routing")
_TESTS_HARNESS_ROUTING_AND_OUTPUT = tests("harness_routing", "harness_output")
_TESTS_HARNESS_DECISIONS = tests("harness_decisions")
_TESTS_HARNESS_ROLLOUT = tests("harness_rollout")
_TESTS_HARNESS_REWARDS = tests("harness_rewards")
_TESTS_HARNESS_COMPARING = tests("harness_comparing")
_TESTS_HARNESS_BATCHING = tests("harness_batching")
_TESTS_HARNESS_REPEATS = tests("harness_repeats")
_TESTS_COST_OBJECTIVE = tests("optimize_cost_objective")
_TESTS_NOISY_WINNER = tests("optimize_noisy_winner")
_TESTS_SIGNIFICANCE = tests("optimizer_significance")
_TESTS_COST_REPRICED = tests("optimize_extractors", "harness_routing", "harness_optimize")
_TESTS_HARNESS_OPTIMIZE = tests("harness_optimize")
_TESTS_HARNESS_TAINT = tests("harness_taint")
# Run-level hooks, context providers and memory.
_TESTS_HARNESS_MEMORY = tests("harness_memory")
_TESTS_HARNESS_COMPOSITION = tests("harness_composition")
# A composition as one optimisation target, and paused runs in evaluation.
_TESTS_HARNESS_COMPOSITION_TUNING = tests("harness_composition_tuning")
# Where the harness features meet: sub-agents with taint, spend and tuning.
_TESTS_HARNESS_MEET = tests(
    "harness_integration", "harness_subagents", "harness_taint", "harness_optimize"
)
# Pausing, deferred tools, checkpoints and resuming.
_TESTS_HARNESS_RESUME = ("tests/test_harness_resume.py",)
# Dry runs: the model and the gate run, and no tool that changes anything.
_TESTS_HARNESS_DRY_RUN = ("tests/test_harness_dry_run.py",)
# Pausing through sub-agents: nested waiting calls, keys and the parent's checkpoint.
_TESTS_HARNESS_NESTED_PAUSE = ("tests/test_harness_nested_pause.py",)
# Pausing a composition, its checkpoint, and carrying it on.
_TESTS_HARNESS_COMPOSITION_PAUSE = ("tests/test_harness_composition_pause.py",)
_TESTS_PROVIDER_CONTRACTS = tests("provider_sdk_contracts", "optimize_providers")
_TESTS_LANGGRAPH = binding_tests("langgraph")
_TESTS_LANGGRAPH_APPROVALS = tests("langgraph_approvals_stubbed")
_TESTS_CREWAI = binding_tests("crewai")
_TESTS_OPENAI = binding_tests("openai_agents", "openai_hooks_stubbed", "openai_every_call_stubbed")
_TESTS_ADK = binding_tests("google_adk")
_TESTS_MAF = binding_tests("agent_framework")
_BINDING_TESTS = {
    "agent_framework": _TESTS_MAF,
    "claude_agent": _TESTS_CLAUDE,
    "crewai": _TESTS_CREWAI,
    "google_adk": _TESTS_ADK,
    "langgraph": _TESTS_LANGGRAPH,
    "openai_agents": _TESTS_OPENAI,
    "pydantic_ai": binding_tests("pydantic_ai"),
}


def hook_mutants() -> tuple[Mutant, ...]:
    """One mutant per place a native integration calls the governance gate.

    Each framework hook is a few lines whose entire job is to make that call.
    A hook that silently stops making it still imports, still registers, and
    still returns the framework's expected shape -- it just governs nothing.
    """
    sites = (
        ("agent-framework", "agent_framework", "resolved.review_input,", "input"),
        ("agent-framework", "agent_framework", "resolved.review_output,", "output"),
        ("claude-agent", "claude_agent", "resolved.review_input(", "input"),
        ("crewai", "crewai", "resolved.review_input(", "input"),
        ("crewai", "crewai", "resolved.review_output(", "output"),
        ("crewai-task", "crewai", "gate.scan_output(", "output"),
        ("google-adk", "google_adk", "review_history(", "input"),
        ("google-adk", "google_adk", "resolved.review_output(", "output"),
        ("langgraph", "langgraph", "gate.review_input(", "input"),
        ("langgraph", "langgraph", "gate.review_output(", "output"),
        ("openai-guardrail", "openai_agents", "resolved.scan_input(", "input"),
        ("openai-guardrail", "openai_agents", "resolved.scan_output(", "output"),
        ("openai-hooks", "openai_agents", "review_history(", "input"),
        ("openai-hooks", "openai_agents", "resolved.review_output(", "output"),
        ("pydantic-ai", "pydantic_ai", "resolved.review_output(", "output"),
    )
    return tuple(
        Mutant(
            f"hook-{name}-{direction}",
            f"adapt_agent/integrations/{module}.py",
            call,
            # A call site gets a call; a function passed to on_worker_thread gets a function.
            _NO_OP[:-1] + "," if call.endswith(",") else _NO_OP,
            f"the {name} hook screens its {direction}",
            tests=_BINDING_TESTS[module],
        )
        for name, module, call, direction in sites
    )


@dataclass(frozen=True)
class Mutant:
    """One re-introduced bug.

    Attributes:
        id: Short stable identifier (used by ``--only``).
        path: File to mutate, relative to the repository root.
        old: Text that must occur **exactly once** in the file.
        new: What replaces it.
        why: The guarantee this mutant breaks, in a few words.
        history: The ``.jules/sentinel.md`` heading this re-opens, if any.
        also: Further journal headings that record the same fix.
        extra: Further ``(old, new)`` edits in the same file, for a bug that
            cannot be re-introduced by changing one place. Each ``old`` must
            also occur exactly once.
        tests: Test files to run against this mutant instead of the whole
            suite. Empty (the default) runs everything. A narrower selection
            never makes a kill weaker -- a listed test still has to fail, and
            reproducibly -- it can only turn a kill elsewhere into a reported
            survivor, so a list that is too short shows up as a failing run,
            never as a false pass. It exists to keep the full check inside CI's
            time budget, and covers every file that exercises the code the
            mutant touches, not only the test known to kill it.
    """

    id: str
    path: str
    old: str
    new: str
    why: str
    history: str = ""
    also: tuple[str, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()
    tests: tuple[str, ...] = ()

    @property
    def edits(self) -> tuple[tuple[str, str], ...]:
        """Every ``(old, new)`` replacement this mutant makes."""
        return ((self.old, self.new), *self.extra)

    def apply(self, source: str) -> str:
        for old, new in self.edits:
            source = source.replace(old, new)
        return source

    @property
    def reopens(self) -> tuple[str, ...]:
        """Every journal heading this mutant re-opens."""
        return ((self.history,) if self.history else ()) + self.also


MUTANTS: tuple[Mutant, ...] = (
    # ------------------------------------------------------------------ firewall
    Mutant(
        "fw-filter-fail-open",
        _FIREWALL,
        """                logger.error("Error in custom filter: %s", e)
                return False, "custom_filter_error", None""",
        """                logger.error("Error in custom filter: %s", e)
                continue""",
        "a custom filter that raises must block",
        "2026-04-21 - Fail-Closed Firewall Design",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-whitelist-waives-cap",
        _FIREWALL,
        "if self.max_content_length is not None and len(content) > self.max_content_length:",
        "if (not (self.whitelist_mode and any(p.fullmatch(content) for p in self._allowed_patterns))"
        " and self.max_content_length is not None and len(content) > self.max_content_length):",
        "no allowed pattern can waive the length cap",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-length-cap",
        _FIREWALL,
        "len(content) > self.max_content_length:",
        "len(content) > 2 * self.max_content_length:",
        "oversize content is blocked before any regex runs",
        "2026-04-26 - Firewall Resource Exhaustion / Unbounded Growth",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-events-unbounded",
        _FIREWALL,
        "self._security_events: deque[SecurityEvent] = deque(maxlen=max_events)",
        "self._security_events: deque[SecurityEvent] = deque()",
        "the security-event log is bounded",
        "2026-04-26 - Firewall Resource Exhaustion / Unbounded Growth",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-allow-search",
        _FIREWALL,
        """            check_deadline()
            try:
                if pattern.fullmatch(content):""",
        """            check_deadline()
            try:
                if pattern.search(content):""",
        "an allowed pattern must match the whole content",
        "2024-05-18 - [Firewall Whitelist Bypass via regex search]",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-allow-before-block",
        _FIREWALL,
        "        if self.whitelist_mode:\n            allowed = self._allowed_match(content)",
        "        if True:\n            allowed = self._allowed_match(content)",
        "by default an allowed pattern never overrides a block",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-error-text-leak",
        _FIREWALL,
        '"error": "An error occurred",',
        '"error": str(detail),',
        "exception text is not copied into event metadata",
        "2024-05-24 - [Information Leakage in Event Metadata]",
        extra=(
            (
                'return False, "custom_filter_error", None',
                'return False, "custom_filter_error", str(e)',
            ),
        ),
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-snippet-raw",
        _FIREWALL,
        "        scrubbed = self.sanitize(visible)\n",
        "        scrubbed = visible\n",
        "a blocked secret is redacted in the event that records it",
        "2024-05-14 - Exposed sensitive data in firewall events",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-truncate-then-sanitize",
        _FIREWALL,
        "        scrubbed = self.sanitize(visible)\n",
        "        scrubbed = self.sanitize(self._truncate_escaped(visible, _SNIPPET_CHARS))\n",
        "sanitise the whole string, then truncate",
        "2024-07-02 - Prevent Partial Secret Leakage via Early Truncation",
        also=("2024-05-25 - Firewall Partial Secret Leakage",),
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-snippet-newlines",
        _TEXT,
        "    if _LOG_UNSAFE_RE.search(bounded) is None:\n        return bounded",
        "    if True:\n        return bounded",
        "newlines are escaped in stored snippets",
        "2024-07-01 - Prevent log poisoning in firewall security events",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-description-newlines",
        _FIREWALL,
        '"description": self._truncate_escaped(description, _MAX_DESCRIPTION_LENGTH),',
        '"description": description,',
        "newlines are escaped in an event's description",
        "2024-11-09 - Log Poisoning in Firewall Security Events",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-description-unbounded",
        _FIREWALL,
        '"description": self._truncate_escaped(description, _MAX_DESCRIPTION_LENGTH),',
        '"description": description[:10000].replace("\\n", "\\\\n").replace("\\r", "\\\\r"),',
        "an escaped description stays within its length bound",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-truncate-overflow",
        _TEXT,
        "        if used + len(piece) > max_length:\n            break",
        "        if False:\n            break",
        "an escaped snippet never exceeds its length bound",
        "2024-10-27 - Fix flawed truncation logic for escapes",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-redos-guard",
        _FIREWALL,
        "        risk = backtracking_risk(pattern, flags)",
        "        risk = None",
        "obviously catastrophic patterns are rejected",
        "2024-05-23 - ReDoS in Heuristic Regex Guard",
        tests=_TESTS_DETECTOR,
    ),
    # ------------------------------------------------------------- taint tracker
    Mutant(
        "taint-sources-unbounded",
        _TAINT,
        "if len(self._taint_sources) > self.max_tracked_items:",
        "if False:",
        "tracked taint sources are bounded",
        "2026-05-09 - Dictionary Bounding for DoS Prevention",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "taint-data-unbounded",
        _TAINT,
        "if len(self._tainted_data) > self.max_tracked_items:",
        "if False:",
        "tracked tainted items are bounded",
        "2026-05-09 - Dictionary Bounding for DoS Prevention",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "taint-propagation-unbounded",
        _TAINT,
        "deque(maxlen=max_propagations)",
        "deque()",
        "the propagation log is bounded",
        "2026-05-02 - List Bounding for DoS Prevention",
        tests=_TESTS_POLICY,
    ),
    # ------------------------------------------------------------ governance gate
    Mutant(
        "gate-output-unscanned",
        _GATE,
        """            for text in self._within_budget(texts, threats, deadline):
                if not self._firewall_allows(self.firewall.check_output, text, deadline):""",
        """            for text in []:
                if not self._firewall_allows(self.firewall.check_output, text, deadline):""",
        "agent output is screened",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-defense-ignored",
        _GATE,
        'if not analysis["is_safe"]:',
        "if False:",
        "an adversarial-defense finding blocks the input",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-policy-skipped",
        _GATE,
        "        if state is not None:\n            violations = [f",
        "        if False:\n            violations = [f",
        "blocking policy rules are enforced on input",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-warn-rules-block",
        _GATE,
        'if rule is not None and rule.get("action") == "block":',
        "if rule is not None:",
        "only action=block rules block",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-report-only-ignored",
        _GATE,
        "        if threats and self.block_on_violation:\n            raise SecurityBlockedError("
        'self._reason("Input blocked by security controls"), threats)',
        "        if threats and False:\n            raise SecurityBlockedError("
        'self._reason("Input blocked by security controls"), threats)',
        "a threat in the input raises when blocking is on",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-dict-keys",
        _GATE,
        "if isinstance(k, str) and k:",
        "if False:",
        "dict keys are scanned, not only values",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-walk-depth",
        _GATE,
        "_MAX_WALK_DEPTH = 20",
        "_MAX_WALK_DEPTH = 6",
        "the scan reaches a real nested tool result",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-structured-fields",
        _GATE,
        "        if fields is None:\n            return False",
        "        if True:\n            return False",
        "fields of a structured output are scanned",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-tool-responses",
        _GATE,
        '    "function_response",\n    "tool_response",\n    "response",\n)',
        ")",
        "tool results returning to the model are scanned",
        tests=_TESTS_GATE,
    ),
    # --------------------------------------------------------------------- policy
    Mutant(
        "policy-fail-closed-ignored",
        _POLICY,
        """            return self.fail_closed
        return outcome == "violation"

    def get_rule_stats""",
        """            return False
        return outcome == "violation"

    def get_rule_stats""",
        "fail_closed=True turns an unevaluable rule into a violation",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-default-fail-open",
        _POLICY,
        "        fail_closed: bool = True,\n        strict_lookups",
        "        fail_closed: bool = False,\n        strict_lookups",
        "an unevaluable rule is a violation unless fail-open is asked for",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-depth-guard",
        _POLICY,
        "if depth > MAX_EVAL_DEPTH:",
        "if depth > 10**9:",
        "condition evaluation depth is bounded",
        "2024-05-25 - AST Evaluation Depth Limit",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-length-guard",
        _POLICY,
        "if len(condition) > 1024:",
        "if len(condition) > 10**9:",
        "condition length is bounded before parsing",
        "2024-05-24 - DoS Vulnerability in AST parsing",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-node-guard",
        _POLICY,
        "if node_count > MAX_CONDITION_NODES:",
        "if node_count > 10**9:",
        "condition node count is bounded",
        "2024-05-24 - DoS Vulnerability in AST parsing",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-allows-calls",
        _POLICY,
        "    ast.Subscript,\n)",
        "    ast.Subscript,\n    ast.Call,\n)",
        "function calls are rejected in conditions",
        "2026-05-05 - AST Whitelisting vs Arbitrary eval()",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-allows-attributes",
        _POLICY,
        "    ast.Subscript,\n)",
        "    ast.Subscript,\n    ast.Attribute,\n)",
        "attribute access is rejected in conditions",
        "2026-05-05 - AST Whitelisting vs Arbitrary eval()",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-allows-pow",
        _POLICY,
        "        ast.Div: operator.truediv,\n",
        "        ast.Div: operator.truediv,\n        ast.Pow: operator.pow,\n",
        "unbounded arithmetic (**) is rejected in conditions",
        "2026-05-05 - AST Whitelisting vs Arbitrary eval()",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-unknown-names",
        _POLICY,
        "if isinstance(node, ast.Name) and node.id not in CONDITION_NAMES:",
        "if False:",
        "a rule naming an unknown variable is rejected at registration",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-violations-unbounded",
        _POLICY,
        "deque(maxlen=max_violations)",
        "deque()",
        "the violation log is bounded",
        "2026-05-02 - List Bounding for DoS Prevention",
        tests=_TESTS_POLICY,
    ),
    # ---------------------------------------------------------------------- trust
    Mutant(
        "trust-self-reported",
        _TRUST,
        """        # SECURITY: never read state["trust_score"]: an agent could self-assign maximum trust.""",
        """        if "trust_score" in state:
            factors["self_reported"] = state["trust_score"]""",
        "an agent cannot raise its own trust score",
        "2026-05-18 - Privilege Escalation via Unvalidated Trust Input",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "trust-agents-unbounded",
        _TRUST,
        "if len(self._trust_scores) > self.max_agents:",
        "if False:",
        "tracked agents are bounded",
        "2026-05-09 - Dictionary Bounding for DoS Prevention",
        tests=_TESTS_POLICY,
    ),
    # --------------------------------------------------------------------- memory
    Mutant(
        "memory-long-term-unbounded",
        _MEMORY,
        "if len(self._long_term) > self.long_term_capacity:",
        "if False:",
        "long-term memory holds at most its capacity",
        "2025-05-10 - [Memory Exhaustion DoS in MemorySystem]",
        tests=_TESTS_MEMORY,
    ),
    # ------------------------------------------------------------- 0.7.0 fixes
    Mutant(
        "defense-decode-exhaustion-silent",
        _DEFENSE,
        "        if exhausted:\n            findings.append(",
        "        if False:\n            findings.append(",
        "encoded content past the decode budget is reported, not passed",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-min-confidence-ignored",
        _DEFENSE,
        "            if counted is None:\n                advisories.append(threat)\n                continue",
        "            if counted is None:\n                counted = matching[0]",
        "min_confidence='high' turns low-confidence findings into advisories",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "gate-json-strings-not-unwrapped",
        _GATE,
        "        others, complete = unwrap_json(\n            [text for text in texts if text not in mine], self.max_payload_chars\n        )",
        "        others, complete = [text for text in texts if text not in mine], True",
        "a JSON-encoded string is scanned as the strings inside it",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-scan-timeout-silent",
        _GATE,
        "                if SCAN_TIMEOUT not in threats:\n"
        "                    threats.append(SCAN_TIMEOUT)\n"
        "                return",
        "                return",
        "text left unread when the scan budget runs out is reported",
        # The same report is made where a scan is cut short inside a string.
        extra=(
            (
                "        if SCAN_TIMEOUT not in threats:\n"
                "            threats.append(SCAN_TIMEOUT)\n"
                "        return True",
                "        return True",
            ),
        ),
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-trusted-roles-on-tool-results",
        _GATE,
        "threats = self._scan_input(result, role_aware=False)",
        "threats = self._scan_input(result, role_aware=True)",
        "a tool result cannot claim a trusted role",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-opaque-object-clean",
        _GATE,
        '            self.reasons.setdefault("opaque", None)',
        "            pass",
        "an object that gives up no text but holds unread objects is not clean",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-own-attributes-unread",
        _GATE,
        "            if isinstance(inner, _PLAIN_VALUE_BASES):\n                self.walk(inner, depth)",
        "            if isinstance(inner, _PLAIN_VALUE_BASES):\n                pass",
        "an object's own string attributes are scanned",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "tool-policy-non-string-name-raises",
        _GATE,
        "        if not isinstance(tool_name, str):\n            # Nothing a pattern can be matched against: refuse, don't raise.\n            return BLOCK, INVALID_TOOL_NAME",
        "        if False:\n            return BLOCK, INVALID_TOOL_NAME",
        "a non-string tool name is blocked, never raised or allowed",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "policy-bool-passes-numeric-limit",
        _POLICY,
        "        if op_type in _ORDERING_OPS and (",
        "        if False and (",
        "a bool is not a quantity: ordering one is an evaluation error",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-strict-lookups-ignored",
        _POLICY,
        "            if self.strict_lookups:",
        "            if False:",
        "under strict_lookups a missing key is an evaluation error",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "fw-custom-filter-snippet-quoted",
        _FIREWALL,
        '                description="Content blocked by custom filter",\n                metadata={"content_snippet": self._redact_snippet(content, opaque=True)},',
        '                description="Content blocked by custom filter",\n                metadata={"content_snippet": self._redact_snippet(content)},',
        "a custom-filter block stores a fingerprint, not the content",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "memory-search-returns-live-records",
        _MEMORY,
        '                results.append({k: v for k, v in item.items() if k != "_seq"})',
        "                results.append(item)",
        "search results are copies of the stored records",
        tests=_TESTS_MEMORY,
    ),
    Mutant(
        "memory-listing-counts-as-access",
        _MEMORY,
        "        counts = bool(query.strip())",
        "        counts = True",
        "an empty query lists items without counting an access",
        tests=_TESTS_MEMORY,
    ),
    Mutant(
        "middleware-none-return-propagates",
        _MIDDLEWARE,
        "        if not isinstance(returned, dict):",
        "        if False:",
        "a stage that does not return the data is a stage failure",
        tests=_TESTS_MIDDLEWARE,
    ),
    Mutant(
        "patch-applied-once-for-all-targets",
        _PATCHES,
        "        held = self._applied.get(patch_id, {}).get(id(target))\n        if held is None:\n            return False",
        "        held = self._applied.get(patch_id)\n        if not held:\n            return False\n        return True",
        "a patch is tracked per target",
        tests=_TESTS_PATCHES,
    ),
    Mutant(
        "patch-version-requirement-unenforced",
        _PATCHES,
        "            if not self._version_allows(patch_id, patch, version):",
        "            if False:",
        "a patch outside its version requirement is not applied",
        tests=_TESTS_PATCHES,
    ),
    Mutant(
        "observer-foreign-error-text-recorded",
        _OBSERVER,
        "exc if self.record_error_messages else describe_error(",
        "exc if True else describe_error(",
        "a foreign exception's message is not recorded unless asked for",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-tool-error-text-exported",
        _OBSERVER,
        "            description = self._error_text(exc)\n        elif error_type is not None:",
        "            description = self._clean(exc)\n        elif error_type is not None:",
        "a failed tool's message is not put on its span unless asked for",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "otel-ended-span-left-current",
        _OTEL,
        "            handle._active._ended = True\n        self._unwind()",
        "            handle._active._ended = True",
        "an ended span is not left as the current span",
        tests=_TESTS_OBSERVER,
    ),
    # ----------------------------------------------------------------- middleware
    Mutant(
        "middleware-priority",
        _MIDDLEWARE,
        """        self._pre_middleware.sort(
            key=lambda m: func_priorities.get(m, 0),
            reverse=True,""",
        """        self._pre_middleware.sort(
            key=lambda m: func_priorities.get(m, 0),
            reverse=False,""",
        "higher-priority (security) middleware runs first",
        "2026-05-12 - Middleware Priority Inversion",
        tests=_TESTS_MIDDLEWARE,
    ),
    # --------------------------------------------------------- adversarial defense
    Mutant(
        "defense-custom-patterns",
        _DEFENSE,
        '        if custom is not None:\n            findings.append(_Finding("custom_pattern"',
        '        if False:\n            findings.append(_Finding("custom_pattern"',
        "registered custom patterns are actually matched",
        "2026-05-13 - Broken Custom Attack Pattern Enforcement",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-long-reference-raises",
        _DEFENSE,
        "    return html.unescape(_LONG_REFERENCE_RE.sub(shortened_reference, text))",
        "    return html.unescape(text)",
        "a number of thousands of digits in a page does not end the scan",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "defense-long-reference-zeros-kept",
        _DEFENSE,
        '    return "&#" + (match[1].lstrip("0")[:8] or "0")',
        '    return "&#" + match[1][:8]',
        "a long number is read without the zeros in front, not cut",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "defense-reference-seven-digits",
        _DEFENSE,
        '_CHARACTER_REF_RE = re.compile(r"&(?:#[0-9]+|',
        '_CHARACTER_REF_RE = re.compile(r"&(?:#[0-9]{1,7}|',
        "zeros in front of a character's number do not hide a role marker",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "defense-reference-six-hex-digits",
        _DEFENSE,
        "#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]{1,31});?",
        "#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});?",
        "nor do they in front of a hexadecimal one",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "defense-line-break-with-zeros",
        _DEFENSE,
        "|0*+(?P<decimal>[0-9]{0,7}));?",
        "|(?P<decimal>[0-9]{1,7}));?",
        "a line break written with zeros still begins a line",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "gate-defense-error-raised",
        _GATE,
        '        except Exception as error:\n            logger.error("Error in the adversarial defense',
        '        except ZeroDivisionError as error:\n            logger.error("Error in the adversarial defense',
        "a defense that fails does not end the run",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "gate-defense-error-passes",
        _GATE,
        "            threats.append(SCAN_ERROR)\n",
        "",
        "a text the defense failed on is not passed",
        tests=_TESTS_LONG_REFERENCES,
    ),
    Mutant(
        "defense-length-cap",
        _DEFENSE,
        "        if self.max_content_length is not None and len(input_text) > self.max_content_length:\n"
        "            indicator = (",
        "        if False:\n            indicator = (",
        "oversize input is refused before analysis",
        "2026-05-23 - AdversarialDefense Resource Exhaustion",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-jailbreak-dropped",
        _DEFENSE,
        '_THREAT_ORDER = ("prompt_injection", "jailbreak", "role_spoofing", "custom_pattern")',
        '_THREAT_ORDER = ("prompt_injection", "role_spoofing", "custom_pattern")',
        "a detected jailbreak marks the input unsafe",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-injection-dropped",
        _DEFENSE,
        '_THREAT_ORDER = ("prompt_injection", "jailbreak", "role_spoofing", "custom_pattern")',
        '_THREAT_ORDER = ("jailbreak", "role_spoofing", "custom_pattern")',
        "a detected injection marks the input unsafe",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-attacks-unbounded",
        _DEFENSE,
        "deque(maxlen=max_attacks)",
        "deque()",
        "the detected-attack log is bounded",
        "2026-05-02 - List Bounding for DoS Prevention",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-content-newlines",
        _DEFENSE,
        '"content": escape_for_log(content, _SNIPPET_LENGTH),',
        '"content": content[:_SNIPPET_LENGTH],',
        "newlines are escaped in a recorded attack's content",
        "2024-06-06 - Log Poisoning Vulnerability in Adversarial Defense",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-indicator-newlines",
        _DEFENSE,
        '"indicator": escape_for_log(indicator, _SNIPPET_LENGTH),',
        '"indicator": indicator[:_SNIPPET_LENGTH],',
        "newlines are escaped in a recorded attack's indicator",
        "2024-11-07 - Log Poisoning in Adversarial Attack Indicators",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-result-newlines",
        _DEFENSE,
        """            "input": escape_for_log(input_text, _SNIPPET_LENGTH),
            "threats_detected": threats,""",
        """            "input": input_text[:_SNIPPET_LENGTH],
            "threats_detected": threats,""",
        "newlines are escaped in the returned analysis snippet",
        "2024-10-27 - Fix log poisoning in AdversarialDefense analysis results",
        tests=_TESTS_DETECTOR,
    ),
    # ------------------------------------------------------------------- observer
    Mutant(
        "observer-logs-unbounded",
        _OBSERVER,
        "deque(maxlen=max_logs)",
        "deque()",
        "the in-memory log is bounded",
        "2026-05-02 - List Bounding for DoS Prevention",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-trace-events-unbounded",
        _OBSERVER,
        'if len(self._traces[trace_id]["events"]) > self.max_events_per_trace:',
        "if False:",
        "events per trace are bounded",
        "2026-05-07 - AgentObserver Nested List and Dictionary Bounding for DoS Prevention",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-metric-names-unbounded",
        _OBSERVER,
        "if len(self._metrics) > self.max_metric_names:",
        "if False:",
        "distinct metric names are bounded",
        "2026-05-07 - AgentObserver Nested List and Dictionary Bounding for DoS Prevention",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-message-length",
        _OBSERVER,
        '"message": self._clean(message, self.max_text_length),',
        '"message": self._clean(message, 10**12),',
        "a logged message is length-bounded",
        "2024-05-29 - [Memory Exhaustion DoS in Logging]",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-message-newlines",
        _OBSERVER,
        '"message": self._clean(message, self.max_text_length),',
        '"message": message[: self.max_text_length],',
        "newlines are escaped in a logged message",
        "2024-06-25 - [Log Poisoning Vulnerability in AgentObserver]",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-description-newlines",
        _OBSERVER,
        '"description": self._clean(description, self.max_text_length),',
        '"description": description[: self.max_text_length],',
        "newlines are escaped in an event description",
        "2024-06-25 - [Log Poisoning Vulnerability in AgentObserver]",
        tests=_TESTS_OBSERVER,
    ),
    # ----------------------------------------------------------- governed adapter
    Mutant(
        "gov-input-not-refused",
        _GOVERNED,
        "        if threats and self._adapter.block_on_violation:",
        "        if False:",
        "the adapter refuses an input its controls flagged",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-policy-not-refused",
        _GOVERNED,
        "        if blocking and adapter.block_on_violation:",
        "        if False:",
        "the adapter refuses an input a blocking rule matched",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-output-not-refused",
        _GOVERNED,
        "        if out_threats and adapter.block_on_violation:",
        "        if False:",
        "the adapter refuses an output its firewall flagged",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-refused-request-becomes-state",
        _GOVERNED,
        "        candidate_state = adapter.extract_state(input_data)",
        "        candidate_state = self._last_state = adapter.extract_state(input_data)",
        "a refused request never becomes the agent's state",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-output-block-recorded-as-success",
        _GOVERNED,
        """        except BaseException as exc:  # CancelledError derives from BaseException
            self._trace_error(trace_id, exc)
            raise""",
        """        except BaseException:  # CancelledError derives from BaseException
            if adapter.observer is not None:
                adapter.observer.end_trace(trace_id, status="completed")
            raise""",
        "an output block closes its span as an error, not a success",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "policy-boolop-returns-bool",
        _POLICY,
        """                if result:
                    return result
            return result""",
        """                if result:
                    return True
            return False""",
        "`or` yields its operand, as in Python",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-missed-lookup-untracked",
        _POLICY,
        "            context[_MISSED_LOOKUP] = True",
        "            pass",
        "a lookup of an absent key is counted as unresolved",
        tests=_TESTS_POLICY,
    ),
    # ------------------------------------------------------------------ optimizer
    Mutant(
        "opt-proposer-judge-ignored",
        _OPTIMIZERS,
        "return self.proposer_judge if self.proposer_judge is not None else self.judge",
        "return self.judge",
        "a separate proposer judge does the rewriting",
        tests=_TESTS_OPTIMIZER_GATE,
    ),
    Mutant(
        "opt-judge-fence-spaces-given-back",
        _JUDGE,
        r"<\s*+/?\s*+(?:",
        r"<\s*/?\s*(?:",
        "spaces after a < in the text being judged are read once",
        tests=_TESTS_JUDGE,
    ),
    Mutant(
        "opt-judge-deep-reply-raises",
        _JUDGE,
        "        except (ValueError, RecursionError):\n            continue\n        verdict",
        "        except ValueError:\n            continue\n        verdict",
        "a reply nested too deep to read is a grading error like any other",
        tests=_TESTS_JUDGE,
    ),
    Mutant(
        "opt-judge-copy-accepted",
        _JUDGE,
        "return None if copied(text, found[-1], key, row) else found[-1].verdict",
        "return found[-1].verdict",
        "a verdict that the row graded holds as well is not the judge's",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-sentence-accepted",
        _JUDGE,
        "if not found or not _VERDICT_TAIL_RE.match(text, found[-1].end):",
        "if not found:",
        "a verdict with words after it on its line is a sentence about one",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-copy-in-other-order",
        _JUDGE,
        "return words_of(text[start:end]) in source or all(",
        "return words_of(text[start:end]) in source or not all(",
        "a copy with its fields in another order is still one",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-copy-word-for-word",
        _JUDGE,
        "return words_of(text[start:end]) in source or all(",
        "return all(",
        "a copy is noticed by its words too, however its values are parsed",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-bare-verdict-refused",
        _JUDGE,
        r'if not any(re.search(r"[^\W\d_]", stringify(part)) for part in [around, *said]):',
        "if False:",
        "a bare score that is the whole reply may match the row by chance",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-tags-are-words",
        _JUDGE,
        'around = _TAG_RE.sub("", text[:start] + text[end:])',
        "around = text[:start] + text[end:]",
        "tags around a bare score are no words of the judge's",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-escapes-hide-copy",
        _JUDGE,
        "plain = fold_for_matching(_ESCAPE_RE.sub(character, text))",
        "plain = fold_for_matching(text)",
        "a copy may spell out what the row escapes",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-unseen-characters-hide-copy",
        _JUDGE,
        "plain = fold_for_matching(_ESCAPE_RE.sub(character, text))",
        "plain = _ESCAPE_RE.sub(character, text)",
        "a copy may leave out characters that nobody sees",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-fields-uncapped",
        _JUDGE,
        "fields = itertools.islice(verdict.items(), _FIELDS_COMPARED)",
        "fields = iter(verdict.items())",
        "a verdict with thousands of fields is not looked up field by field",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-other-rating-ignored",
        _JUDGE,
        "if found and contradictory(stripped, found, scale):",
        'if any(each.verdict["score"] != found[-1].verdict["score"] for each in found):',
        "an object and a rating line that disagree are no grade",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-rating-above-ignored",
        _JUDGE,
        "lines = text[: found[0].start].splitlines()[:1] + text[found[0].end :].splitlines()",
        "lines = text[found[0].end :].splitlines()",
        "a rating on the first line counts against the object below it",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-rating-below-ignored",
        _JUDGE,
        "lines = text[: found[0].start].splitlines()[:1] + text[found[0].end :].splitlines()",
        "lines = text[: found[0].start].splitlines()[:1]",
        "a rating below the object counts against it",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-rounded-rating-refused",
        _JUDGE,
        "abs(rating - value) > _ROUNDING * scale",
        "rating != value",
        "17/20 and 8 out of 10 are the same grade, rounded",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-quoted-first-line",
        _JUDGE,
        "if first is not None and first_words not in source:",
        "if first is not None:",
        "a rating copied from the row is not the judge's, on the first line",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-quoted-last-line",
        _JUDGE,
        "return None if last is None or words_of(lines[-1]) in source else last",
        "return last",
        "a rating copied from the row is not the judge's, on the last line",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-score-in-sentence",
        _JUDGE,
        'match = _SCORE_TEXT_RE.match(_EMPHASIS_RE.sub("", raw))',
        "match = _BARE_SCORE_RE.search(raw)",
        "a number in a sentence is not the score it is given as",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-quoted-kind-lost",
        _JUDGE,
        'kind = "unparseable" if extract_verdict(raw, top_value) is None else "quoted"',
        'kind = "unparseable"',
        "a grading error says that the verdict was a quotation",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-only-response-compared",
        _JUDGE,
        'row = "".join(shown.values())',
        'row = shown["output_block"]',
        "a verdict in the question or the reference is no grade either",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-first-winner-wins",
        _JUDGE,
        'if any(each.verdict["winner"] != found[-1].verdict["winner"] for each in found):',
        "if False:",
        "two different winners in a reply are none",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-any-reference",
        _JUDGE,
        "&(?:#[0-9]{1,15}(?![0-9])",
        "&(?:#[0-9]+(?![0-9])",
        "an answer is graded whatever character references it holds",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-judge-quoted-winner-in-prose",
        _JUDGE,
        "return None if all(words_of(m[0]) in source for m in found) else found[0][1].upper()",
        "return found[0][1].upper()",
        "a sentence copied from a response names no winner",
        tests=_TESTS_JUDGE_QUOTATIONS,
    ),
    Mutant(
        "opt-shared-judge-unflagged",
        _OPTIMIZERS,
        "if not any(same(rewriting, j) for j in scoring):",
        "if True:",
        "a judge that both writes and scores is reported",
        tests=_TESTS_OPTIMIZER_GATE,
    ),
    Mutant(
        "opt-gate-never-rejects",
        _OPTIMIZERS,
        "if refusal is not None:\n            # Leave the baseline applied:",
        "if False:\n            # Leave the baseline applied:",
        "a config that regresses on held-out data is not applied",
        tests=_TESTS_OPTIMIZER_GATE,
    ),
    Mutant(
        "opt-gate-leaves-config-applied",
        _OPTIMIZERS,
        "            # Leave the baseline applied: the agent is exactly as it was given.\n",
        "            target.apply(best_config)\n",
        "a rejected config is removed from the live agent",
        tests=_TESTS_OPTIMIZER_GATE,
    ),
    Mutant(
        "opt-gate-trusts-partial-scores",
        "adapt_agent/optimization/significance.py",
        "        if result.transient or primary in result.transient_metrics:\n"
        "            continue\n",
        "        if result.transient or primary in result.transient_metrics:\n"
        "            pass\n",
        "a throttled held-out row is left out of both sides, not scored as a zero",
        tests=_TESTS_OPTIMIZER_GATE,
    ),
    # ------------------------------------------- governance gate: tool calls
    Mutant(
        "gate-tool-deny-ignored",
        _GATE,
        "        if matches(tool_name, self.deny) or matches(stripped, self.deny):\n"
        "            return BLOCK",
        "        if False:\n            return BLOCK",
        "a denied tool is refused",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-allowlist-ignored",
        _GATE,
        "        if self.allow is not None and not matches(tool_name, self.allow):",
        "        if False:",
        "a tool outside a configured allow-list is refused",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-approval-list-ignored",
        _GATE,
        "        if matches(tool_name, self.require_approval) or matches(stripped, self.require_approval):\n"
        "            return ASK",
        "        if False:\n            return ASK",
        "a tool on the approval list pauses for a human",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-arguments-unscanned",
        _GATE,
        "        found = self._scan_input(arguments, role_aware=False)",
        "        found = []",
        "a tool call's arguments are screened",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-policy-block-ignored",
        _GATE,
        '            if rule_action == "block":\n'
        '                threats.append(f"policy:{violation}")\n'
        "                action = BLOCK\n",
        '            if rule_action == "block":\n'
        '                threats.append(f"policy:{violation}")\n',
        "a violated tool-scoped block rule blocks the call",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-policy-approval-ignored",
        _GATE,
        "                if action != BLOCK:\n                    action = ASK",
        "                if False:\n                    action = ASK",
        "a violated require_approval rule asks",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-ask-outranks-block",
        _GATE,
        "                if action != BLOCK:\n                    action = ASK",
        "                if True:\n                    action = ASK",
        "a block outranks an ask",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-result-unscanned",
        _GATE,
        "        threats = self._scan_input(result, role_aware=False)\n",
        "        threats = []\n",
        "a tool's result is screened before it reaches the model",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-ask-fails-open",
        _GATE,
        "        if self.action == ASK and not approvals_supported:\n            return BLOCK",
        "        if self.action == ASK and not approvals_supported:\n            return ALLOW",
        "an ask with no approval mechanism fails closed",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "gate-tool-report-only-blocks",
        _GATE,
        "        if action != ALLOW and not self.block_on_violation:",
        "        if False:",
        "a report-only gate allows and still lists the threats",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "policy-tool-rule-in-check-message",
        _POLICY,
        "        rules = self._scoped_rules(tool_rules=False)\n"
        '        return self._apply_rules(rules, {"message": message}',
        "        rules = list(self._rules.items())\n"
        '        return self._apply_rules(rules, {"message": message}',
        "a tool-scoped rule is not evaluated by check_message",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "policy-tool-rule-in-check-state",
        _POLICY,
        "        rules = self._scoped_rules(tool_rules=False)\n"
        '        return self._apply_rules(rules, {"state": state}',
        "        rules = list(self._rules.items())\n"
        '        return self._apply_rules(rules, {"state": state}',
        "a tool-scoped rule is not evaluated by check_state",
        tests=_TESTS_TOOLS,
    ),
    Mutant(
        "policy-check-tool-runs-every-rule",
        _POLICY,
        "self._apply_rules(self._scoped_rules(tool_rules=True), context",
        "self._apply_rules(list(self._rules.items()), context",
        "check_tool evaluates only tool-scoped rules",
        tests=_TESTS_TOOLS,
    ),
    # -------------------------------------- governance gate: text extraction
    Mutant(
        "gate-incomplete-not-reported",
        _GATE,
        "        threats = [UNSCANNABLE] if unread else []",
        "        threats = []",
        "a payload the walk could not finish is flagged unscannable",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-opaque-refuses-run-input",
        _GATE,
        'if opaque_is_unread or reason != "opaque"]',
        "]",
        "an object holding a client and no text does not refuse a run's input or output",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-depth-silent",
        _GATE,
        "        if depth > self.max_depth:\n"
        '            self.reasons.setdefault("depth", None)\n'
        "            return",
        "        if depth > self.max_depth:\n            return",
        "hitting the depth limit makes the walk incomplete",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-visited-set-removed",
        _GATE,
        "        if key in self.seen:\n            return\n",
        "",
        "a cyclic payload is walked once, not forever",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-node-budget-removed",
        _GATE,
        "        if len(self.seen) > self.max_nodes:\n            raise _BudgetExhausted\n",
        "",
        "the walk stops at its node budget",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-texts-not-deduplicated",
        _GATE,
        "        texts = list(dict.fromkeys(walk.texts))",
        "        texts = list(walk.texts)",
        "a repeated string is scanned once",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-payload-budget-ignored",
        _GATE,
        "            and sum(len(text) for text in texts) > self.max_payload_chars",
        "            and False",
        "a payload over max_payload_chars is refused",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-maf-contents",
        _GATE,
        '    "contents",\n',
        "",
        "a Microsoft Agent Framework message's contents are scanned",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-middleware-output-unscreened",
        _GOVERNED,
        "        if rewritten_threats and adapter.block_on_violation:",
        "        if False:",
        "input rewritten by pre-middleware is screened again",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-dual-stream-async-first",
        _GOVERNED,
        "        if isinstance(value, Iterable):\n"
        "            return list(value)\n"
        "        return run_coro",
        "        return run_coro",
        "a dual sync/async stream is drained synchronously",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-input-refusal-unrecorded",
        _GOVERNED,
        '            self._refused(threats, stage="input")\n',
        "",
        "an input refusal is recorded on the observer",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gov-policy-refusal-unrecorded",
        _GOVERNED,
        '            self._refused(policy_threats, stage="policy")\n',
        "",
        "a policy refusal is recorded on the observer",
        tests=_TESTS_GATE,
    ),
    # -------------------------------------------------- policy, taint, trust
    Mutant(
        "policy-action-unvalidated",
        _POLICY,
        "        if action not in VALID_ACTIONS:\n"
        '            raise ValueError(f"Invalid action {action!r}; expected one of {sorted(VALID_ACTIONS)}")\n'
        "        if severity",
        "        if False:\n"
        '            raise ValueError(f"Invalid action {action!r}; expected one of {sorted(VALID_ACTIONS)}")\n'
        "        if severity",
        "a rule with an unknown action is rejected",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-require-approval-anywhere",
        _POLICY,
        "if action == REQUIRE_APPROVAL and TOOL_SCOPE not in",
        "if False and TOOL_SCOPE not in",
        "require_approval is accepted only on a tool-scoped rule",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-handler-aborts-loop",
        _POLICY,
        "        except Exception:\n            logger.exception(",
        "        except KeyError:\n            logger.exception(",
        "a raising violation handler does not stop the other rules",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-mult-sequences",
        _POLICY,
        "if bin_op_type is ast.Mult and not (",
        "if False and not (",
        "sequence repetition is rejected in conditions",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-nonfinite-compare",
        _POLICY,
        "if non_finite(left) or non_finite(right):",
        "if False:",
        "a comparison with NaN or inf is unevaluable",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-depth-not-checked-at-registration",
        _POLICY,
        "if max_eval_depth(tree) > MAX_EVAL_DEPTH:",
        "if False:",
        "an over-deep condition is rejected at registration",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "policy-history-live-state",
        _POLICY,
        '"data": self._summarise(data),',
        '"data": data,',
        "a recorded violation keeps a summary, not the live state",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "taint-evicted-reads-clean",
        _TAINT,
        "self._remember_floor(oldest_data, self._derived_level(oldest_data))",
        "pass",
        "an evicted item keeps its taint level",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "taint-downgrade-allowed",
        _TAINT,
        "if floor is not None and self._LEVEL_PRIORITY[level] < self._LEVEL_PRIORITY[floor]:",
        "if False:",
        "a taint level cannot be lowered",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "taint-empty-mark-counts",
        _TAINT,
        "if not source_ids:\n            return",
        "if False:\n            return",
        "marking with no sources changes nothing",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "trust-nan-delta",
        _TRUST,
        "if not math.isfinite(delta):",
        "if False:",
        "a NaN or inf trust delta is rejected",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "trust-evicts-distrusted",
        _TRUST,
        "threshold = max(self.distrust_floor, self.initial_trust)",
        "threshold = 0.0",
        "eviction never forgets a distrusted agent",
        tests=_TESTS_POLICY,
    ),
    # ------------------------------------------------- detector and firewall
    Mutant(
        "defense-scanner-dead-alternatives",
        _DEFENSE,
        "live = frozenset(term for term, last in self._last.items() if last > start)",
        "live = frozenset(self._last)",
        "the phrase scanner drops alternatives that ended",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-stack-keeps-descendants",
        _DEFENSE,
        "cut = bisect.bisect_left(self._removable_sequences, closed)",
        "cut = len(self._removable)",
        "closing a scope removes its descendants",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-no-default-cap",
        _DEFENSE,
        "max_content_length: int | None = DEFAULT_MAX_CONTENT_LENGTH,",
        "max_content_length: int | None = None,",
        "the detector has a default input cap",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-invisible-not-stripped",
        _TEXT,
        'return unicodedata.category(char) in ("Cf", "Mn", "Me")',
        "return False",
        "invisible characters are stripped before matching",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-tag-block-not-decoded",
        _DEFENSE,
        "hidden = decode_tag_block(prompt)",
        'hidden = ""',
        "Unicode tag-block smuggling is decoded",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-homoglyphs-not-folded",
        _TEXT,
        "    return word.translate(_HOMOGLYPHS)",
        "    return word",
        "homoglyphs are folded before matching",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-log-escape-newlines-only",
        _TEXT,
        '"[\\x00-\\x1f\\x7f-\\x9f\\u2028\\u2029"',
        '"[\\n\\r"',
        "every control character is escaped in logs",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-no-decoded-payloads",
        _DEFENSE,
        "            documents, budget = decode_runs(sources, seen, budget)",
        "            documents = []",
        "encoded payloads are decoded and analysed",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-no-rewritten-views",
        _DEFENSE,
        "            _View(name, rewritten) for name, rewritten in rewritten_views(base, line_normalized)",
        "            _View(name, rewritten) for name, rewritten in ()",
        "obfuscated rewrites are analysed",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-role-field-judgement",
        _DEFENSE,
        "            return None if pairs or layout.key_value else LOW",
        "            return LOW",
        "a benign role field is not flagged as spoofing",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-weak-role-unjudged",
        _DEFENSE,
        "            elif dialogue:",
        "            else:",
        "a weak role marker needs a cue to count",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-prefilter-incomplete",
        _DEFENSE,
        '    ("ignore", "disregard", "forget"),\n    ("stop", "quit", "cease"),',
        '    ("ignore", "disregard"),\n    ("stop", "quit", "cease"),',
        "the prefilter admits every override verb",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-normalize-ignored",
        _FIREWALL,
        "            if normalized != content:\n                forms.append(normalized)",
        "            if False:\n                forms.append(normalized)",
        "normalize=True also matches the normalised form",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-normalize-replaces-raw",
        _FIREWALL,
        "        forms = [content]",
        "        forms = []",
        "the raw content is always matched",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-normalize-allowlist",
        _FIREWALL,
        "                if pattern.fullmatch(content):\n"
        "                    return pattern.compiled.pattern",
        "                if pattern.fullmatch(normalize_for_matching(content)):\n"
        "                    return pattern.compiled.pattern",
        "an allowed pattern matches the raw content only",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-timeout-fails-open",
        _FIREWALL,
        '                return False, "pattern_timeout", pattern.compiled.pattern',
        "                continue",
        "a pattern that times out blocks",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-blocked-snippet-window",
        _FIREWALL,
        'metadata={"content_snippet": self._redact_snippet(content)},',
        'metadata={"content_snippet": self._truncate_escaped(self.sanitize(content), 100)},',
        "a blocked event's snippet is windowed around the match",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-redos-alternation",
        _FIREWALL,
        "        check_branches(body, ignore_case)\n        if inner.first",
        "        if inner.first",
        "overlapping alternation under a repeat is rejected",
        tests=_TESTS_DETECTOR,
    ),
    # -------------------------------------------------------------- observer
    Mutant(
        "observer-evicts-live-trace",
        _OBSERVER,
        "        if self._completed:",
        "        if False:",
        "a full trace store evicts completed traces first",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-error-result-uncapped",
        _OBSERVER,
        "        if failed and isinstance(result, str):",
        "        if False:",
        "an error result is capped at max_error_length",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-nonfinite-metric",
        _OBSERVER,
        "        if not math.isfinite(value):\n" '            raise ValueError(f"metric value',
        '        if False:\n            raise ValueError(f"metric value',
        "a NaN or inf metric is refused",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-redactor-fails-open",
        _OBSERVER,
        '                return "[redaction failed]"',
        "                pass",
        "text is withheld when the redactor raises",
        tests=_TESTS_OBSERVER,
    ),
    # ------------------------- framework bindings, each pinned without the SDK (see binding_tests)
    Mutant(
        "hook-claude-agent-tool-call",
        "adapt_agent/integrations/claude_agent.py",
        'decision = resolved.check_tool_call(tool_name, hook_input.get("tool_input"), state=policy)',
        "decision = " + _ALLOW_TOOL + 'tool_name, hook_input.get("tool_input"), state=policy)',
        "the Claude PreToolUse hook screens every tool call",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-tool-result",
        "adapt_agent/integrations/claude_agent.py",
        "decision = resolved.check_tool_result(tool_name, response, state=policy)",
        "decision = " + _ALLOW_TOOL + "tool_name, response, state=policy)",
        "the Claude PostToolUse hook screens every tool result",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-error-fails-open",
        "adapt_agent/integrations/claude_agent.py",
        "            return failure_output(resolved, event, exc, hook_input)",
        "            return {}",
        "a Claude hook that raises answers with a refusal",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-matcher-continues",
        "adapt_agent/integrations/claude_agent.py",
        'on_failure="continue" if event in AUDIT_EVENTS else "block",',
        'on_failure="continue",',
        "a governance matcher tells the CLI to block when the hook fails",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-can-use-tool",
        "adapt_agent/integrations/claude_agent.py",
        "            decision = resolved.check_tool_call(tool_name, input_data, state=policy)",
        "            decision = " + _ALLOW_TOOL + "tool_name, input_data, state=policy)",
        "can_use_tool screens the call before asking the approver",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention",
        "adapt_agent/integrations/claude_agent.py",
        "    refused = refused_mention(resolved, observer, hook_input, session)",
        "    refused = None",
        "a file named in a Claude prompt is judged as the Read call it stands for",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-ask",
        "adapt_agent/integrations/claude_agent.py",
        "        action = decision.resolve(approvals_supported=False)",
        "        action = decision.resolve(approvals_supported=True)",
        "a file named in a Claude prompt is refused when its Read needs approval",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-outside",
        "adapt_agent/integrations/claude_agent.py",
        "        if os.path.commonpath([folder, path]) != folder:",
        "        if False:",
        "a refusal does not tell which files exist outside the Claude agent's folder",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-unknown-folder",
        "adapt_agent/integrations/claude_agent.py",
        "at_home or not known or not missing(path, folder)",
        "at_home or not missing(path, folder)",
        "a name in a Claude prompt counts as a file when it cannot be looked up",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-slashes",
        "adapt_agent/integrations/claude_agent.py",
        'return re.sub("^/+", "/", os.path.normpath(given)), at_home',
        "return os.path.normpath(given), at_home",
        "a rule about paths sees //etc/passwd in a Claude prompt as /etc/passwd",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-lines",
        "adapt_agent/integrations/claude_agent.py",
        '    names |= {name.partition("#")[0] for name in names if not name.startswith("#")}\n',
        "",
        "a file named with a range of lines in a Claude prompt is judged",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-command",
        "adapt_agent/integrations/claude_agent.py",
        '    if prompt.lstrip().startswith("/"):',
        "    if False:",
        "a file in the quoted argument of a Claude slash command is judged",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-windows-drive",
        "adapt_agent/integrations/claude_agent.py",
        '        name = _GIT_BASH_DRIVE.sub(lambda drive: f"{drive[1].upper()}:/", name)\n',
        "        pass\n",
        "on Windows, a file named `/c/x.txt` in a Claude prompt is judged as `C:\\x.txt`",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "hook-claude-agent-mention-windows-name",
        "adapt_agent/integrations/claude_agent.py",
        "        return impossible or exc.errno == errno.ENAMETOOLONG",
        "        return exc.errno == errno.ENAMETOOLONG",
        "`@alice?` in a Claude prompt is not taken for a file on Windows",
        tests=_TESTS_CLAUDE,
    ),
    Mutant(
        "harness-progress-rule-unreported",
        _HARNESS_LOOP,
        "        if not read or is_tool_rule(rule) or (name, condition) in warned:",
        "        if True:",
        "a rule that would limit a harness run's calls but never sees one is reported",
        tests=_TESTS_HARNESS_PROGRESS,
    ),
    Mutant(
        "harness-progress-rule-taint",
        _HARNESS_LOOP,
        '    {"turn", "tool_calls", "tool_call_count", "tainted", "taint_level", "taint_sources"}',
        '    {"turn", "tool_calls", "tool_call_count"}',
        "a rule on a harness run's taint that never sees a tool call is reported",
        tests=_TESTS_HARNESS_PROGRESS,
    ),
    Mutant(
        "harness-input-review",
        _HARNESS_LOOP,
        "await self.gate.areview_input(\n            screened_input(",
        "await " + _ANO_OP + "\n            screened_input(",
        "the harness screens the input before the first model call",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-tool-call",
        _HARNESS_LOOP,
        "decision = await self.gate.acheck_tool_call(",
        "decision = await " + _AALLOW_TOOL,
        "the harness screens every tool call before running it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-approver-ignored",
        _HARNESS_LOOP,
        "approved = asks and await self._approved(decision, seen)",
        "approved = asks",
        "a call that needs approval runs only when the approver says yes",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-tool-approval-ignored",
        _HARNESS_LOOP,
        "        if tool.needs_approval and decision.allowed:\n",
        "        if False:\n",
        "a tool made with needs_approval asks a person, whatever the gate says",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-tool-approval-loosens-the-gate",
        _HARNESS_LOOP,
        "        if tool.needs_approval and decision.allowed:\n",
        "        if tool.needs_approval:\n",
        "a tool's needs_approval never turns the gate's refusal into an ask",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-ask-overspends",
        _HARNESS_LOOP,
        "        if not decision.blocked and self._budget_reached():\n",
        "        if False:\n",
        "a call whose Ask spent the last of the budget is not run",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-rejected-draft-returned",
        _HARNESS_LOOP,
        "                self._last_text = self._text_before\n",
        "",
        "a draft the router turned down is not the output of a run that then hands over",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-without-approver",
        _HARNESS_LOOP,
        "approvals_supported=self.approver is not None",
        "approvals_supported=True",
        "an ask with nobody to approve it fails closed",
        # ``resolve`` and ``_approved`` each fail closed on their own: the bug is losing both.
        extra=(
            (
                "        if approver is None:\n            return False",
                "        if approver is None:\n            return True",
            ),
        ),
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-approver-truthy",
        _HARNESS_LOOP,
        "return answer is True",
        "return bool(answer)",
        "only an approver's literal True approves",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-tool-result",
        _HARNESS_LOOP,
        "verdict = await self.gate.acheck_tool_result(",
        "verdict = await " + _AALLOW_TOOL,
        "the harness screens every tool result before the model sees it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-withheld-leak",
        _HARNESS_LOOP,
        "return ToolResultBlock(call.id, withheld, is_error=True), withheld",
        "return ToolResultBlock(call.id, text, is_error=True), withheld",
        "a withheld result is replaced before it joins the history",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-output-review",
        _HARNESS_LOOP,
        "await self.gate.areview_output(output)",
        "await " + _ANO_OP + "output)",
        "the harness screens the final answer",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-typed-answer-unscreened",
        _HARNESS_LOOP,
        "await self.gate.areview_output(answer)  # before it is read or shown",
        "await " + _ANO_OP + "answer)",
        "a typed answer goes through the output check, as a plain final answer does",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-typed-answer-read-before-screen",
        _HARNESS_LOOP,
        "        await self.gate.areview_output(answer)  # before it is read or shown\n"
        "        timed_out = moved = False\n"
        "        try:\n"
        "            data = await self._by_deadline(\n"
        "                run_validators(self.validators, typed.parse(answer), self._run_context())\n"
        "            )\n",
        "        timed_out = moved = False\n"
        "        try:\n"
        "            data = await self._by_deadline(\n"
        "                run_validators(self.validators, typed.parse(answer), self._run_context())\n"
        "            )\n"
        "            await self.gate.areview_output(answer)\n",
        "a typed answer is screened before it is parsed or a validator sees it",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-typed-run-final-unscreened",
        _HARNESS_LOOP,
        "            if not self._output_screened:\n",
        "            if self.typed is None:\n",
        "text a typed run ends with outside final_result still goes through the output check",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-typed-answer-unanswered",
        _HARNESS_LOOP,
        '        self.messages.append(Message("user", tuple(answers)))\n',
        "        pass\n",
        "every call in a typed answer's turn, final_result included, gets one answer",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-typed-retries-unbounded",
        _HARNESS_LOOP,
        "        elif self._output_failures < self.retries:\n",
        "        elif self._output_failures <= self.retries:\n",
        "a rejected typed answer is retried at most output_retries times",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-typed-nudge-uncounted",
        _HARNESS_LOOP,
        "            self._nudged = True\n            self._output_failures += 1\n",
        "            self._nudged = True\n",
        "the nudge after a plain-text answer counts against output_retries",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-hook-after-call-check",
        _HARNESS_LOOP,
        '        if self.hooks["before_tool"]:\n'
        "            # Before validation and the gate, so both see what will run.\n"
        '            call = await run_before_tool(self.hooks["before_tool"], self._ctx(), call)\n',
        "",
        "the gate checks the arguments a before_tool hook returned, not the model's",
        # The hook still runs, but after the gate's check, so the tool runs an unchecked call.
        extra=(
            (
                "        return call, tool, kwargs\n",
                '        if self.hooks["before_tool"]:\n'
                '            call = await run_before_tool(self.hooks["before_tool"], self._ctx(), call)\n'
                "            kwargs, problems = tool.prepare(call.arguments)\n"
                "        return call, tool, kwargs\n",
            ),
        ),
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-after-result-check",
        _HARNESS_LOOP,
        '        if self.hooks["after_tool"]:\n'
        "            # Before the result check, so the gate screens what the model sees.\n"
        '            value = await run_after_tool(self.hooks["after_tool"], self._ctx(), call, value)\n',
        "",
        "the gate screens the value an after_tool hook returned, not the tool's",
        extra=(
            (
                "        return ToolResultBlock(call.id, self._capped(text)), value, call",
                '        if self.hooks["after_tool"]:\n'
                '            value = await run_after_tool(self.hooks["after_tool"], self._ctx(), call, value)\n'
                "            text, _ = render_result(value)\n"
                "        return ToolResultBlock(call.id, self._capped(text)), value, call",
            ),
        ),
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-group-uncounted",
        _HARNESS_LOOP,
        "handled = [*self.calls, *(c for c in self._pending if c is not current)]",
        "handled = list(self.calls)",
        "a policy rule counting calls counts every call in a concurrent group",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-group-runs-on-after-raise",
        _HARNESS_LOOP,
        "            if self._batch_failed:\n                raise asyncio.CancelledError\n",
        "",
        "after a raised block, no later call in a concurrent group is checked or started",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-group-runs-on-after-late-failure",
        _HARNESS_LOOP,
        "                    self._batch_failed = True  # no later call in the group starts\n",
        "                    pass\n",
        "after a call in a group fails past its checks, no later call starts its tool",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-stale-raw",
        "adapt_agent/harness/hooks.py",
        "                block = dataclasses.replace(block, raw=None)\n",
        "                pass\n",
        "a block a hook changed is not sent back to the provider as it was before",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-history-tool-calls-unscreened",
        _HARNESS_LOOP,
        "    return [*(screened(message) for message in history), ",
        "    return [*(plain_message(message) for message in history), ",
        "the tool calls in a history are screened on the way in",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-raw-edited-in-place",
        "adapt_agent/harness/hooks.py",
        '    return was != block or getattr(was, "raw", None) != getattr(block, "raw", None)\n',
        "    return was != block\n",
        "a payload an after_model hook edited in place is not sent to the provider",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-before-model-payload-kept",
        "adapt_agent/harness/hooks.py",
        "        return settled(answer, copy.deepcopy(answer), returned=())\n",
        "        return copy.deepcopy(answer)\n",
        "a response a before_model hook supplies goes back rebuilt from its fields",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-request-shared",
        "adapt_agent/harness/hooks.py",
        "hook.before_model(ctx, copy.deepcopy(request))",
        "hook.before_model(ctx, request)",
        "a before_model hook is given a copy of the request",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-context-shared",
        _HARNESS_LOOP,
        "self.agent.name, self.run_id, self.turns, copy.deepcopy(tuple(self.messages))",
        "self.agent.name, self.run_id, self.turns, tuple(self.messages)",
        "a hook is given a copy of the conversation",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-call-shared",
        "adapt_agent/harness/hooks.py",
        "hook.before_tool(ctx, copy.deepcopy(call))",
        "hook.before_tool(ctx, call)",
        "a before_tool hook is given a copy of the call",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-approver-call-shared",
        _HARNESS_LOOP,
        "        call = copy.deepcopy(call)\n        try:\n",
        "        try:\n",
        "an approver is given a copy of the call",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-stream-started-call-shared",
        _HARNESS_LOOP,
        "ToolStarted(self.turns, copy.deepcopy(call))",
        "ToolStarted(self.turns, call)",
        "a stream is shown a copy of a call about to run, not the live call",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-stream-finished-call-shared",
        _HARNESS_LOOP,
        "shown = copy.deepcopy(ran) if did_run",
        "shown = ran if did_run",
        "a stream is shown a copy of a call that ran, not the live call",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-tool-arguments-shared",
        "adapt_agent/harness/tools.py",
        "        arguments = copy.deepcopy(dict(arguments))\n",
        "",
        "a tool is given its own copy of the arguments",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-withheld-text-yielded",
        _HARNESS_LOOP,
        "            hide_text(message)\n",
        "",
        "a turn the gate withheld is left out of what a stream yields",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-session-forgets-hidden",
        "adapt_agent/harness/session.py",
        '        restore(restored, data.get("hidden", []))\n',
        "",
        "a loaded session's stream goes on leaving out what the gate withheld",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-unrun-call-arguments-yielded",
        _HARNESS_LOOP,
        "shown = copy.deepcopy(ran) if did_run else name_only(ran)",
        "shown = copy.deepcopy(ran)",
        "a call that did not run is shown by its name and id only",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-limit-call-arguments-yielded",
        _HARNESS_LOOP,
        "self.emit(ToolFinished(self.turns, name_only(call), block))",
        "self.emit(ToolFinished(self.turns, call, block))",
        "a call a limit stopped is shown by its name and id only",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-hook-replaced-call-yielded",
        _HARNESS_LOOP,
        "if not did_run or ran.arguments != made.arguments:",
        "if not did_run or (slot is not None and ran.arguments != made.arguments):",
        "a call whose arguments a hook replaced is shown by name and id in a stream's messages",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-unrun-trajectory-yielded",
        _HARNESS_LOOP,
        "dataclasses.replace(c, arguments={}) if place in self._unran else c",
        "c",
        "a stream's trajectory leaves out the arguments of calls that did not run",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-stream-unscreened",
        _HARNESS_LOOP,
        "        try:\n            await self.gate.areview_output(text)\n",
        "        try:\n            await " + _ANO_OP + "text)\n",
        "a streamed turn's text is screened before it is shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-stream-final-before-screen",
        _HARNESS_LOOP,
        "            if not self._output_screened:\n"
        "                await self.gate.areview_output(output)\n"
        "            if self.emit is not None and output and stop in _ENDS_ON_ITS_TEXT:\n"
        "                # Only now: the final answer is emitted after the output screen.\n"
        "                self.emit(TextEvent(self.turns, output, final=True))\n",
        "            if self.emit is not None and output and stop in _ENDS_ON_ITS_TEXT:\n"
        "                self.emit(TextEvent(self.turns, output, final=True))\n"
        "            if not self._output_screened:\n"
        "                await self.gate.areview_output(output)\n",
        "a streamed final answer is shown only after the output screen passes it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-summary-unscreened",
        _HARNESS_LOOP,
        "await self.gate.areview_input(text, state=self._state(self.turns, self.messages))",
        "await " + _ANO_OP + "text)",
        "a summary is screened by the input check before it replaces the conversation",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-summary-stateless",
        _HARNESS_LOOP,
        "await self.gate.areview_input(text, state=self._state(self.turns, self.messages))",
        "await self.gate.areview_input(text)",
        "a summary's input check sees the run's state, so policy rules on it apply",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-summary-shown-unscreened",
        _HARNESS_LOOP,
        "                await self.gate.areview_output(text)\n",
        "                await " + _ANO_OP + "text)\n",
        "a streamed run screens a summary with the output check before showing it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-responses-stored",
        _PROVIDERS,
        '"store": bool(rest.pop("store", False)),',
        '"store": bool(rest.pop("store", True)),',
        "a Responses API request is not stored on OpenAI's side unless asked",
        tests=_TESTS_PROVIDER_CONTRACTS,
    ),
    Mutant(
        "harness-responses-foreign-raw",
        _PROVIDERS,
        'native = message.provider == "openai_responses"',
        "native = True",
        "another provider's blocks are rebuilt for the Responses API, never sent as they are",
        tests=_TESTS_PROVIDER_CONTRACTS,
    ),
    Mutant(
        "harness-gemini-foreign-raw",
        _PROVIDERS,
        'elif isinstance(block, RawBlock) and block.provider == "gemini":',
        "elif isinstance(block, RawBlock):",
        "another provider's raw blocks are dropped before a Gemini request, never sent",
        tests=_TESTS_PROVIDER_CONTRACTS,
    ),
    Mutant(
        "harness-mistral-foreign-raw",
        _PROVIDERS,
        'elif isinstance(block, RawBlock) and block.provider == "mistral":',
        "elif isinstance(block, RawBlock):",
        "another provider's raw blocks are dropped before a Mistral request, never sent",
        tests=("tests/test_provider_respond_mistral_cohere.py",),
    ),
    Mutant(
        "harness-mistral-foreign-turn",
        _PROVIDERS,
        'mistral_turn = message.provider == "mistral"',
        "mistral_turn = True",
        "another provider's turn is rebuilt for Mistral from the fields the gate saw",
        tests=("tests/test_provider_respond_mistral_cohere.py",),
    ),
    Mutant(
        "harness-cohere-foreign-raw",
        _PROVIDERS,
        'elif isinstance(block, RawBlock) and block.provider == "cohere":',
        "elif isinstance(block, RawBlock):",
        "another provider's raw blocks are dropped before a Cohere request, never sent",
        tests=("tests/test_provider_respond_mistral_cohere.py",),
    ),
    Mutant(
        "harness-cohere-foreign-turn",
        _PROVIDERS,
        'cohere_turn = message.provider == "cohere"',
        "cohere_turn = True",
        "another provider's turn is rebuilt for Cohere from the fields the gate saw",
        tests=("tests/test_provider_respond_mistral_cohere.py",),
    ),
    Mutant(
        "harness-bedrock-foreign-raw",
        _PROVIDERS,
        'elif isinstance(block, RawBlock) and block.provider == "bedrock":',
        "elif isinstance(block, RawBlock):",
        "another provider's raw blocks are dropped before a Bedrock request, never sent",
        tests=("tests/test_provider_respond_bedrock_hf.py",),
    ),
    Mutant(
        "harness-bedrock-foreign-native",
        _PROVIDERS,
        'native = message.provider == "bedrock"',
        "native = True",
        "another provider's blocks are rebuilt for Bedrock, never sent as they are",
        tests=("tests/test_provider_respond_bedrock_hf.py",),
    ),
    Mutant(
        "harness-huggingface-repeated-call-id",
        _PROVIDERS,
        "if not isinstance(call_id, str) or not call_id or call_id in seen:",
        "if not isinstance(call_id, str) or not call_id:",
        "each call in a Hugging Face turn gets its own id, so a result answers one call",
        tests=("tests/test_provider_respond_bedrock_hf.py",),
    ),
    Mutant(
        "harness-skill-file-escapes",
        "adapt_agent/skills/__init__.py",
        "    if not target.is_file() or not target.is_relative_to(directory):",
        "    if not target.is_file():",
        "a skill hands over only files inside its own directory, not a link out of it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-skill-folder-escapes",
        "adapt_agent/skills/__init__.py",
        "        and entry.resolve().is_relative_to(root)\n",
        "        and True\n",
        "a skill folder that links outside a directory of skills is left out of it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-skill-header-escapes",
        "adapt_agent/skills/__init__.py",
        "        header = inside(resolved, SKILL_FILE)\n",
        "        header = resolved / SKILL_FILE\n",
        "a SKILL.md that links outside its skill is refused before its frontmatter is read",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "harness-skill-read-unchecked",
        "adapt_agent/skills/__init__.py",
        "            target = inside(Path(self.root) / self.name, relative)\n",
        "            target = Path(self.root) / self.name / relative\n",
        "a skill file swapped for a link out after loading is not read",
        tests=_TESTS_HARNESS,
    ),
    # Retries, fallbacks, around-hooks and hook matchers.
    Mutant(
        "harness-wrap-tool-block-swallowed",
        _HARNESS_LOOP,
        "        raise_any_block(raised)\n        return value\n",
        "        return value\n",
        "a block from a tool ends the run even when an around_tool hook catches it",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-own-error-as-tool-failure",
        _HARNESS_LOOP,
        "            raise _WrapperFailed(exc) from exc\n",
        "            raise\n",
        "an around_tool hook's own error ends the run, not reported as the tool's",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-tool-unmatched",
        _HARNESS_LOOP,
        'wrappers = for_tool(self.hooks["around_tool"], call.name)',
        'wrappers = self.hooks["around_tool"]',
        "an around_tool hook runs only for the tools its matcher names",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-matcher-ignored",
        "adapt_agent/harness/hooks.py",
        "return patterns is None or any(fnmatch.fnmatchcase(tool_name, p) for p in patterns)",
        "return True",
        "tool hooks run only for the tools their matcher names",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-call-shared",
        "adapt_agent/harness/hooks.py",
        '"around_tool", (ctx, copy.deepcopy(call)), inner)',
        '"around_tool", (ctx, call), inner)',
        "an around_tool hook is given a copy of the call",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-request-shared",
        "adapt_agent/harness/hooks.py",
        '"around_model", (ctx, copy.deepcopy(request)), inner)',
        '"around_model", (ctx, request), inner)',
        "an around_model hook is given a copy of the request",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-response-shared",
        "adapt_agent/harness/hooks.py",
        "            return copy.deepcopy(await layer(index + 1))\n",
        "            return await layer(index + 1)\n",
        "a payload an around_model hook edited in place is not sent to the provider",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-usage-from-response",
        "adapt_agent/harness/hooks.py",
        "settled(response, response, returned), usage=spent(made))",
        "settled(response, response, returned), usage=response.usage)",
        "a model call wrapped by around_model counts the calls it made, not what it returned",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-late-call-started",
        "adapt_agent/harness/hooks.py",
        "            if finished:  # the run has stopped waiting for this wrapper\n"
        '                raise CancelledError("the run no longer waits for this call")\n',
        "",
        "a plain around-hook that outlives the run starts nothing the run did not record",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-permanent-error-falls-back",
        _HARNESS_LOOP,
        "if index + 1 < len(self.chain) and policy.should_retry(exc, 0):",
        "if index + 1 < len(self.chain):",
        "only a transient error moves a model call on to a fallback",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-fallback-uncounted",
        _HARNESS_LOOP,
        "                self._fell_back(link, self.chain[index - 1], failure)\n",
        "                pass\n",
        "a call a fallback answered is counted in the result and noted on the trace",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-wrap-fallback-sent-model",
        "adapt_agent/harness/agent.py",
        '            out.pop("model", None)\n',
        "            pass\n",
        "a fallback answers with its own model, not the one asked of the agent's provider",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-instructions-unscreened",
        _HARNESS_LOOP,
        "await self.gate.areview_input(text, state=self._state(0, history))",
        "await " + _ANO_OP + "text, state=self._state(0, history))",
        "an agent's instructions pass the gate's input check before the model sees them",
        tests=("tests/test_harness_deps.py",),
    ),
    Mutant(
        "harness-run-context-forged",
        "adapt_agent/harness/tools.py",
        "        forged = [key for key in arguments if key in self._context]\n",
        "        forged = []\n",
        "the model cannot set a RunContext parameter, even where **kwargs would take it",
        tests=("tests/test_harness_deps.py",),
    ),
    Mutant(
        "harness-run-context-usage-shared",
        _HARNESS_LOOP,
        "            turn=self.turns,\n            usage=self.usage,\n",
        "            turn=self.turns,\n            usage=self.spend.usage,\n",
        "a tool or the instructions are given a copy of the run's usage",
        tests=("tests/test_harness_deps.py",),
    ),
    Mutant(
        "harness-hook-deps-copied",
        _HARNESS_LOOP,
        "        return dataclasses.replace(context, deps=self.deps, dry_run=self.dry_run)\n",
        "        return dataclasses.replace(\n"
        "            context, deps=copy.deepcopy(self.deps), dry_run=self.dry_run\n        )\n",
        "hooks are given the run's deps by reference, never a copy",
        tests=("tests/test_harness_deps.py",),
    ),
    Mutant(
        "harness-budget-turn-uncounted",
        _HARNESS_LOOP,
        "        self.turns += 1\n        self._count(response)\n",
        "        self.turns += 1\n",
        "every model call's tokens and cost count against the run's budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-summary-uncounted",
        _HARNESS_LOOP,
        "        self._count(response)  # spent whether or not the summary is used\n",
        "",
        "a summary call's spend counts against the run's budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unchecked-before-call",
        _HARNESS_LOOP,
        "        if self._budget_reached():\n            raise _BudgetReached\n",
        "",
        "no model call is made once the run's budget is spent, nor a turn answered from a cache",
        tests=("tests/test_harness_budget.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-budget-calls-run",
        _HARNESS_LOOP,
        '        if self._budget_reached():\n            return "budget"\n',
        "",
        "no tool call runs once the budget is spent, by the reply or by an earlier call in it",
        tests=("tests/test_harness_budget.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-budget-calls-unanswered",
        _HARNESS_LOOP,
        "                results.append(self._unrun(message, calls[index], why))\n",
        "",
        "a budget stop answers every call in the last reply, so the history stays valid",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unpriced-agent",
        "adapt_agent/harness/agent.py",
        "        for asked in models_of([self], candidates=True):\n"
        "            require_price(budget, asked, agent=name)\n",
        "        for asked in models_of([self], candidates=True):\n"
        '            if asked != (self.settings.get("model") or self.model_id):\n'
        "                require_price(budget, asked, agent=name)\n",
        "an agent with a cost budget and no known price for its model is not built",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unpriced-run",
        _HARNESS_LOOP,
        "                require_price(budget, model, agent=agent.name)\n",
        "                if budget is not self.budget or model != self.requested_model:\n"
        "                    require_price(budget, model, agent=agent.name)\n",
        "a run under a cost budget does not start when its model has no known price",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unknown-cost-free",
        "adapt_agent/harness/budget.py",
        '            if self.unpriced:\n                return "the cost of a model call is unknown"\n',
        "",
        "an unknown cost is never taken for a cost of zero by a cost budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unmetered-free",
        "adapt_agent/harness/budget.py",
        '        if self.unmetered:\n            return "a model call did not report its usage"\n',
        "",
        "a call whose provider reported no usage is never taken for one that spent nothing",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unmetered-not-propagated",
        "adapt_agent/harness/budget.py",
        "            self.unmetered = True\n"
        "        if self.parent is not None:\n"
        "            self.parent.add_unmetered()\n",
        "            self.unmetered = True\n",
        "a sub-agent's call with no usage leaves every run above it with an unknown spend",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unmetered-uncounted",
        _HARNESS_LOOP,
        "        if any(usage is None for _, usage in self._made):\n"
        "            self.spend.add_unmetered()\n",
        "",
        "a model call whose provider reported no usage stops a run that has a budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-unmetered-not-recorded",
        _HARNESS_LOOP,
        "            self._made.append((link.model, response.usage))\n",
        "            if response.usage is not None:\n"
        "                self._made.append((link.model, response.usage))\n",
        "every provider call is recorded for the budget, whether or not it reported usage",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-subagent-timeout-ignored",
        _HARNESS_LOOP,
        "            parent=self._as_parent(span, tool.timeout),\n",
        "            parent=self._as_parent(span),\n",
        "a timeout set on an agent tool bounds the sub-agent's run",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-fallback-sent-foreign-settings",
        "adapt_agent/harness/agent.py",
        "        if target.name != self.home_provider.name:\n            # Another vendor's API",
        "        if target is self.provider and target.name != self.home_provider.name:\n"
        "            # Another vendor's API",
        "a fallback from another vendor is sent only the portable settings",
        tests=("tests/test_harness_wrap.py",),
    ),
    Mutant(
        "harness-tuned-type-unchecked",
        "adapt_agent/harness/agent.py",
        "        setattr(obj, attr, check(label, value))\n",
        "        setattr(obj, attr, value)\n",
        "a tuned value of the wrong type is refused as the config is applied",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-validators-unbounded",
        _HARNESS_LOOP,
        "            data = await self._by_deadline(\n                run_validators(",
        "            data = await (\n                run_validators(",
        "an async output validator is cut short by the run's time limit",
        tests=("tests/test_harness_output.py",),
    ),
    Mutant(
        "harness-schema-malformed-raises",
        _HARNESS_TOOLS,
        "    except Exception as exc:\n" '        return [f"the schema is malformed',
        "    except ZeroDivisionError as exc:\n" '        return [f"the schema is malformed',
        "a call to a tool whose schema cannot be read is refused, not the run ended",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-schema-no-time-limit",
        _HARNESS_TOOLS,
        "        with scan_deadline(_CHECK_SECONDS):\n",
        "        with scan_deadline(None):\n",
        "a schema that asks for endless work cannot hold the event loop for ever",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-limit-is-a-minute",
        _HARNESS_TOOLS,
        "_CHECK_SECONDS = 1.0\n",
        "_CHECK_SECONDS = 60.0\n",
        "the check of a call against its tool's schema stops after a second",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-stopped-check-passes",
        _HARNESS_TOOLS,
        '        return ["the check against the schema took too long, so it was stopped"]\n',
        "        return []\n",
        "a call whose check was stopped is refused, as nobody knows if it is valid",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-forms-ignore-limit",
        _HARNESS_TOOLS,
        "    check_deadline()\n    if not isinstance(schema, Mapping) or not schema:\n",
        "    if not isinstance(schema, Mapping) or not schema:\n",
        "the limit is looked at for each form and each item, however they are nested",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-odd-properties-ignore-limit",
        _HARNESS_TOOLS,
        "        check_deadline()  # ``properties`` may not be a mapping",
        "        # ``properties`` may not be a mapping",
        "a server's `properties` that is a list, read whole for each field, is stopped too",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-unique-objects-ignore-limit",
        _HARNESS_TOOLS,
        "        check_deadline()\n        if any(same(item, other) for other in seen):\n",
        "        if any(same(item, other) for other in seen):\n",
        "comparing a long list's objects two by two is stopped too",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-unique-ids-two-by-two",
        _HARNESS_TOOLS,
        "    if all(type(item) in (str, int, float) for item in values):\n",
        "    if not values:\n",
        "a long list of distinct ids is checked at once, not refused as too slow",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-unique-true-is-one",
        _HARNESS_TOOLS,
        "    if all(type(item) in (str, int, float) for item in values):\n",
        "    if all(type(item) in (str, int, float, bool) for item in values):\n",
        "true and 1 are two different items in JSON",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-every-problem-kept",
        _HARNESS_TOOLS,
        "        if len(self) < _MAX_ERRORS:\n",
        "        if len(self) >= 0:\n",
        "a server's schema cannot fill the memory, or the reply, with problems",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-foreign-pattern-run",
        _HARNESS_TOOLS,
        "patterns=not self.foreign_schema)",
        "patterns=True)",
        "a pattern in a schema someone else wrote is never run",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-own-pattern-dropped",
        _HARNESS_TOOLS,
        "patterns=not self.foreign_schema)",
        "patterns=False)",
        "a pattern in a schema of your own still refuses a call that breaks it",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-mcp-schema-taken-for-yours",
        _HARNESS_MCP,
        "        foreign_schema=True,\n",
        "        foreign_schema=server.untrusted,\n",
        "a server's patterns are not run even when its results are trusted",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-dotfetch-server-schema-taken-for-yours",
        _HARNESS_DOTFETCH,
        "            foreign_schema=untrusted,\n",
        "",
        "the patterns of a server's tool are not run when dotfetch finds it",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-dotfetch-own-schema-foreign",
        _HARNESS_DOTFETCH,
        "            foreign_schema=untrusted,\n",
        "            foreign_schema=True,\n",
        "a function of yours in a dotfetch registry keeps its patterns",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-mcp-new-sdk-checks-results",
        _HARNESS_MCP,
        '        options["validate_tool_results"] = False\n',
        '        options["validate_tool_results"] = True\n',
        "the SDK runs no pattern of a server's output schema (2.4 and later)",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-mcp-old-sdk-checks-results",
        _HARNESS_MCP,
        "            client.session.validate_tool_result = unchecked\n",
        "            pass\n",
        "the SDK runs no pattern of a server's output schema (2.0 to 2.3)",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-mcp-stdio-checks-results",
        _HARNESS_MCP,
        "            return open_client(stdio.stdio_client(params))\n",
        "            return sdk().Client(stdio.stdio_client(params), cache=None)\n",
        "a stdio server's results are not checked against its output schema",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-mcp-http-checks-results",
        _HARNESS_MCP,
        "                async with open_client(stream) as client:\n",
        "                async with sdk().Client(stream, cache=None) as client:\n",
        "an HTTP server's results are not checked against its output schema",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-budget-fallback-priced-as-primary",
        _HARNESS_LOOP,
        "            model = models.pop() if models else self.requested_model\n",
        "            model = self.requested_model\n",
        "a call a fallback answered is priced for the fallback's own model",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-budget-fallback-unpriced-agent",
        "adapt_agent/harness/agent.py",
        "        for asked in models_of([self], candidates=True):\n"
        "            require_price(budget, asked, agent=name)\n",
        "        for asked in models_of([self], candidates=True):\n"
        "            if asked not in [fallback.model for fallback in backups]:\n"
        "                require_price(budget, asked, agent=name)\n",
        "an agent with a cost budget and no known price for a fallback's model is not built",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-budget-fallback-unpriced-run",
        _HARNESS_LOOP,
        "                require_price(budget, model, agent=agent.name)\n",
        "                if budget is not self.budget or model not in [fallback.model for fallback in agent.fallbacks]:\n"
        "                    require_price(budget, model, agent=agent.name)\n",
        "a run under a cost budget does not start when a fallback's model has no known price",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-budget-wrapper-calls-past-budget",
        _HARNESS_LOOP,
        "            if self._made_reaches_budget():\n"
        "                raise _BudgetReached from last\n",
        "",
        "an around_model hook's call_next makes no call once the run's budget is spent",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-budget-wrapper-rejected-retried",
        _HARNESS_LOOP,
        "            if self._made_reaches_budget():\n",
        "            if self._made and self._made_reaches_budget():\n",
        "a hook that catches a rejected reply cannot call again once its usage spends the budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-retried-past-budget",
        _HARNESS_LOOP,
        "            if self._made_reaches_budget():\n"
        "                raise _BudgetReached from last\n",
        "",
        "no retry is tried once the budget is spent, by a rejected reply or a sibling sub-agent",
        extra=(
            (
                "        for index, link in enumerate(self.chain):\n",
                "        if self._made_reaches_budget():\n"
                "            raise _BudgetReached from None\n"
                "        for index, link in enumerate(self.chain):\n",
            ),
        ),
        tests=("tests/test_harness_budget.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-budget-falls-back-past-budget",
        _HARNESS_LOOP,
        "            if self._made_reaches_budget():\n",
        "            if attempt > 1 and self._made_reaches_budget():\n",
        "no fallback is tried once a rejected reply's usage reaches the budget",
        tests=("tests/test_harness_budget.py",),
    ),
    Mutant(
        "harness-budget-rejected-uncounted",
        _HARNESS_LOOP,
        "            return\n        self.spend.add(usage, usage_cost(link.model, usage))\n",
        "            return\n",
        "a reply the provider rejected after reporting its usage counts against the run's spend",
        tests=("tests/test_harness_budget.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-provider-rejected-usage-dropped",
        _PROVIDERS,
        "            partial_text=partial_text,\n            usage=usage,\n        )\n",
        "            partial_text=partial_text,\n        )\n",
        "a reply a provider rejects after reporting its usage carries that usage on the error",
        tests=(
            "tests/test_provider_respond_bedrock_hf.py",
            "tests/test_provider_respond_mistral_cohere.py",
        ),
    ),
    Mutant(
        "harness-budget-failed-call-uncounted",
        _HARNESS_LOOP,
        "            add_made(self.spend, self._made)\n            raise\n",
        "            raise\n",
        "the calls a model call made before it failed count against the run's spend",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-budget-calls-not-held",
        _HARNESS_LOOP,
        "        self.spend.hold(self._made)\n",
        "",
        "a budget check counts the calls of a model call still in progress",
        tests=("tests/test_harness_integration.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-budget-held-calls-ignored",
        _HARNESS_LOOP,
        "    add_made(spent, spend.held())\n",
        "",
        "a budget check counts the calls of a model call still in progress",
        tests=("tests/test_harness_integration.py", "tests/test_harness_subagents.py"),
    ),
    Mutant(
        "harness-budget-held-calls-kept",
        _HARNESS_LOOP,
        "        finally:\n            self.spend.release(self._made)\n",
        "",
        "a model call's calls stop being held once they are counted, so none counts twice",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-budget-held-not-propagated",
        "adapt_agent/harness/budget.py",
        "            self._held.append(made)\n"
        "        if self.parent is not None:\n"
        "            self.parent.hold(made)\n",
        "            self._held.append(made)\n",
        "a sub-agent's call counts for a sibling's budget check while its hooks still run",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-budget-held-release-not-propagated",
        "adapt_agent/harness/budget.py",
        "            self._held = [each for each in self._held if each is not made]\n"
        "        if self.parent is not None:\n"
        "            self.parent.release(made)\n",
        "            self._held = [each for each in self._held if each is not made]\n",
        "a sub-agent's counted calls stop being held above it, so none counts twice there",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-budget-held-calls-unchecked-above",
        _HARNESS_LOOP,
        "            reached = reached or with_held(spend).reached(budget)\n",
        "            reached = reached or spend.reached(budget)\n",
        "a sibling's call whose hooks still run stops another sub-agent's tries and tools",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-budget-held-calls-unchecked-here",
        _HARNESS_LOOP,
        "        reached = with_held(self.spend).reached(self.budget)\n",
        "        reached = self.spend.reached(self.budget)\n",
        "a run's own calls in progress count against its budget before a further try",
        tests=("tests/test_harness_budget.py", "tests/test_harness_integration.py"),
    ),
    Mutant(
        "harness-typed-answer-text-unscreened",
        _HARNESS_LOOP,
        "        await self._show(message)\n        final = next(",
        "        final = next(",
        "text beside a typed answer is screened before a stream or a run log shows it",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-mcp-description-unscreened",
        _HARNESS_SOURCES,
        "threats = await self.gate.areview_input(shown)",
        "threats = await " + _ANO_OP + "shown)",
        "an MCP tool's name, description and schema pass the input check before it is offered",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-mcp-results-trusted",
        "adapt_agent/harness/mcp.py",
        "        untrusted=server.untrusted,\n",
        "        untrusted=False,\n",
        "an MCP tool's results are marked untrusted unless the server is said to be trusted",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-mcp-allowlist-ignored",
        "adapt_agent/harness/mcp.py",
        "if server.tools is not None and mcp_name not in server.tools:",
        "if False:",
        "a server offers only the tools on its tools= allowlist",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-mcp-tool-shadowed",
        _HARNESS_SOURCES,
        "if not why and name in names:",
        "if False:",
        "an MCP tool never replaces a tool already in the run under the same name",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-mcp-connection-left-open",
        "adapt_agent/harness/mcp.py",
        "client = await stack.enter_async_context(server.connect())",
        "client = await server.connect().__aenter__()",
        "an MCP connection closes when the run ends, errors included",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "harness-code-calls-unchecked",
        _HARNESS_LOOP,
        "            decided = await self._decide(call, span, tool=tool)\n",
        "            decided = call, tool, tool.prepare(call.arguments)[0]\n",
        "a call an interpreter's code makes passes the hooks, the gate and the approver",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-refusal-returned",
        _HARNESS_LOOP,
        "if block.is_error or len(self.planned) > planned:",
        "if len(self.planned) > planned:",
        "a call that was refused raises in the code, which cannot take it for a result",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-ask-unrecorded",
        _HARNESS_LOOP,
        "                asked = self._record_unapproved(decided)\n",
        "                asked = decided.decision\n",
        "a call the code could not wait on a person for is recorded as not approved",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-calls-uncounted",
        _HARNESS_LOOP,
        "        self.processed += 1\n        planned = len(self.planned)\n",
        "        planned = len(self.planned)\n",
        "the calls an interpreter's code makes count against max_tool_calls",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-calls-hidden-from-rules",
        _HARNESS_LOOP,
        "        handled += [made for made, _ in self._from_code]\n",
        "",
        "a policy rule sees the calls that code still running has made",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-refused-arguments-shown",
        _HARNESS_LOOP,
        "        for call, did_run in made:\n            if not did_run:\n",
        "        for call, did_run in made:\n            if False:\n",
        "a stream leaves out the arguments of a call by code that the gate refused",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-block-swallowed",
        _HARNESS_LOOP,
        "        if isinstance(error, (SecurityBlockedError, _WrapperFailed)):\n",
        "        if isinstance(error, SecurityBlockedError):\n",
        "an around_tool hook cannot swallow what ended a call an interpreter's code made",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-error-unscreened",
        _HARNESS_INTERPRETER,
        "            parts = [ERROR_NOTE, cut(exc.display().rstrip(), self._limit)]\n",
        "            raise ToolFailed(exc.display()) from exc\n",
        "an error's text, which the code chose, goes through the result check",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-digits-uncounted",
        _HARNESS_INTERPRETER,
        "            self._count(value.bit_length() // 3)",
        "            self._count(0)",
        "a value of many long integers is refused before the host writes it out",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-past-results-trusted",
        _HARNESS_INTERPRETER,
        "        self.untrusted = any(each.untrusted for each in self.functions.values())\n",
        "        self.untrusted = False\n",
        "a past result of code that could read untrusted content is untrusted",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-runs-dry",
        _HARNESS_INTERPRETER,
        "read_only=all(each.read_only for each in self.functions.values()),",
        "read_only=True,",
        "a dry run runs code only if none of the tools it can call changes anything",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-dotfetch-description-unscreened",
        _HARNESS_DOTFETCH,
        "            screened=untrusted,\n",
        "            screened=False,\n",
        "a dotfetch tool from elsewhere passes the input check before it is offered",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-results-trusted",
        _HARNESS_DOTFETCH,
        "            untrusted=untrusted,\n",
        "            untrusted=False,\n",
        "a dotfetch tool from elsewhere is marked untrusted, so its results taint the run",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-source-uri-ignored",
        _HARNESS_DOTFETCH,
        "        and not definition.source_uri\n",
        "",
        "a dotfetch definition made by hand is trusted only if nothing says it is from elsewhere",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-origin-metadata-ignored",
        _HARNESS_DOTFETCH,
        "        and not any(metadata.get(each) for each in _ELSEWHERE)\n",
        "",
        "a dotfetch tool that names an MCP server or A2A agent is untrusted, whatever its source",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-history-trusted",
        _HARNESS_DOTFETCH,
        "return bool(named) and all(own(each) for each in named)",
        "return True",
        "a past dotfetch result is trusted only from a function the registry has as the user's",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-confirmation-dropped",
        _HARNESS_DOTFETCH,
        "needs_approval=bool(self.fetcher.requires_confirmation(definition)),",
        "needs_approval=False,",
        "a tool dotfetch would ask a person about needs approval in the harness",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-confirmed-unasked",
        _HARNESS_DOTFETCH,
        "require_confirmation=False if approved else None,",
        "require_confirmation=False,",
        "dotfetch is told a call is confirmed only when it was approved",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-approval-covers-every-call",
        _HARNESS_LOOP,
        "approved=id(call) in self._approvals)",
        "approved=bool(self._approvals))",
        "an approval is for the call it was given for, not for those after it",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-error-message-shown",
        _HARNESS_DOTFETCH,
        "{result.error_type or status}",
        "{result.error or status}",
        "a dotfetch failure reaches the model as its class, never its message",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-fallback-message-kept",
        _HARNESS_DOTFETCH,
        "without_message(found.selector_fallback_reason)",
        "found.selector_fallback_reason",
        "a selector's error is recorded as its class, never its message",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-security-block-swallowed",
        _HARNESS_DOTFETCH,
        "if result.error_type == SecurityBlockedError.__name__:",
        "if False:",
        "a security control that blocks inside a dotfetch tool ends the run",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-chosen-again-on-resume",
        _HARNESS_DOTFETCH,
        "        if chosen is None:\n            return await self._choose(opening.query)\n",
        "        if chosen is not opening:\n            return await self._choose(opening.query)\n",
        "a resumed run is offered the tools it started with, not a new choice",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-left-out-recorded-as-offered",
        _HARNESS_SOURCES,
        "tuple(each for each in listing.retrieval.offered if each.id in kept)",
        "listing.retrieval.offered",
        "a tool the gate blocked is not recorded as offered",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-dotfetch-skill-unscreened",
        _HARNESS_DOTFETCH,
        '{"name": name, "description": entry.description}, build)',
        '{"name": name, "description": entry.description}, build, False)',
        "a dotfetch skill's name and description pass the input check before the prompt has them",
        tests=_TESTS_HARNESS_DOTFETCH,
    ),
    Mutant(
        "harness-checkpoint-description-verdict-refused",
        "adapt_agent/harness/resume.py",
        'if phase not in ("call", "result", "description"):',
        'if phase not in ("call", "result"):',
        "a run that left a tool out over its description can pause and be resumed",
        tests=_TESTS_HARNESS_MCP,
    ),
    Mutant(
        "tools-offered-passes-a-row-that-expects-none",
        "adapt_agent/optimization/trajectory.py",
        '            raise MetricNotApplicable("tools_offered: this row expects no tools")\n',
        "            return 1.0\n",
        "tools_offered measures nothing on a row that expects no tools",
        tests=tests("eval_trajectory"),
    ),
    Mutant(
        "harness-runlog-private-record",
        _HARNESS_LOOP,
        "self._log(lambda: self.public(result).to_record())",
        "self._log(lambda: result.to_record())",
        "a run log holds the public record, without what the gate kept from view",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-runlog-unscreened",
        _HARNESS_LOOP,
        "self.shown = emit is not None or self.log is not None",
        "self.shown = emit is not None",
        "a logged run's text between tool calls and its summaries pass the output screen",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-runlog-unpinned",
        _HARNESS_LOOP,
        "        log = self.log\n",
        "        log = self.agent.run_log\n",
        "a run writes to the log it started with, so a run screened as unlogged is never logged",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-runlog-failure-unlogged",
        _HARNESS_LOOP,
        "            self._log_failure(exc, time.monotonic() - started)\n",
        "",
        "a run that raises still leaves a record in the run log",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-runlog-record-shared",
        _HARNESS_LOOP,
        "log.write(copy.deepcopy(record()))",
        "log.write(record())",
        "a run log is given its own copy of the record, never the run's live data",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-runlog-error-message",
        "adapt_agent/harness/runlog.py",
        '"error": type(error).__name__,',
        '"error": f"{type(error).__name__}: {error}",',
        "an error record names the error's type, never its message, which can quote the input",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-harvest-refused-call-expected",
        "adapt_agent/optimization/harvest.py",
        'if outcome == "allow":',
        'if outcome in ("allow", "block"):',
        "a harvested row never expects a call the gate refused",
        tests=("tests/test_harness_runlog.py",),
    ),
    Mutant(
        "harness-harvest-code-expected",
        "adapt_agent/optimization/harvest.py",
        'if call is None or call.get("type") != CODE_CALL:',
        "if True:",
        "a harvested row expects the calls an interpreter's code made, not the code itself",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-harvest-interpreter-forbidden",
        "adapt_agent/optimization/harvest.py",
        "            ran.add(name)\n            if call is None",
        "            if call is None",
        "a harvested row does not forbid an interpreter that also ran",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-code-type-lost-on-resume",
        "adapt_agent/harness/resume.py",
        'return data if call.type is None else {**data, "type": call.type}',
        "return data",
        "a run carried on from a checkpoint still knows which calls ran code",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "trajectory-code-call-compared",
        _TRAJECTORY,
        "call.type != CODE_CALL or not named.isdisjoint(names_of(call))",
        "True",
        "tool_sequence skips an interpreter's own call unless the row names it",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "trajectory-named-code-call-skipped",
        _TRAJECTORY,
        "call.type != CODE_CALL or not named.isdisjoint(names_of(call))",
        "call.type != CODE_CALL",
        "tool_sequence compares an interpreter's own call when the row names it",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "harness-pooled-tool-offered",
        "adapt_agent/harness/agent.py",
        "self.tools: list[Tool] = [t for t in toolbox.values() if t.enabled]",
        "self.tools: list[Tool] = list(toolbox.values())",
        "a pooled tool (enabled=False) is not offered until <name>.tools switches it on",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-pooled-tool-callable",
        _HARNESS_LOOP,
        "self.tools: dict[str, Tool] = {t.name: t for t in offered}",
        "self.tools: dict[str, Tool] = {**agent.toolbox, **{t.name: t for t in offered}}",
        "a call to a tool that is not switched on is refused as a call to an unknown tool",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-tools-unknown-name-accepted",
        "adapt_agent/harness/agent.py",
        "unknown = [v for v in chosen if v not in self.toolbox and v not in self._mcp_tools]",
        "unknown: list[str] = []",
        "<name>.tools refuses a name outside the agent's tools, its pool and its allowlists",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-mcp-tool-switched-off-offered",
        _HARNESS_LOOP,
        "self.servers = agent.run_servers()",
        "self.servers = list(agent._declared_servers.values())",
        "an MCP tool <name>.tools has switched off is neither offered nor called",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-model-switch-foreign-settings",
        "adapt_agent/harness/agent.py",
        "out = {key: out[key] for key in PORTABLE_SETTINGS if key in out}",
        "out = dict(out)",
        "a switch to another vendor's model sends none of the first vendor's settings",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-model-candidate-unpriced",
        "adapt_agent/harness/agent.py",
        "        for asked in models_of([self], candidates=True):\n"
        "            require_price(budget, asked, agent=name)\n",
        "        for asked in models_of([self], candidates=True):\n"
        "            if asked not in [self._resolve_model(label)[1] for label in labels]:\n"
        "                require_price(budget, asked, agent=name)\n",
        "a cost budget needs a known price for every model candidate",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-model-candidate-without-tools",
        "adapt_agent/harness/agent.py",
        'provider = tool_provider(item, label="model candidate")',
        "provider = as_provider(item)",
        "every model candidate has tool calling, checked when the agent is built",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-model-undeclared-provider",
        "adapt_agent/harness/agent.py",
        "        if sep and prefix.lower() in available_providers():\n            raise ValueError(",
        "        if False:\n            raise ValueError(",
        "<name>.model moves a run only to a provider among the agent's model_candidates",
        tests=("tests/test_harness_search.py",),
    ),
    Mutant(
        "harness-tuned-apply-lenient",
        "adapt_agent/harness/tuning.py",
        "    target.apply(dict(config))\n",
        "    target.apply(dict(config), strict=False)\n",
        "a tuned config with a key the agent does not have, or a value out of bounds, is refused",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-tuned-drift-unchecked",
        "adapt_agent/harness/tuning.py",
        "config = load_tuned_config(os.fspath(path), agent=target)",
        "config = load_tuned_config(os.fspath(path))",
        "a tuned config that no longer fits the agent is applied with a warning, never silently",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-tuned-unpriced-model",
        "adapt_agent/harness/agent.py",
        "        for model in models_of([self]):\n"
        "            require_price(self.budget, model, agent=self.name)\n",
        "        for model in models_of([self]):\n"
        '            if model != (self.settings.get("model") or self.model_id):\n'
        "                require_price(self.budget, model, agent=self.name)\n",
        "an agent with a cost budget is not built when a tuned config gives it an unpriced model",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-small-sample-kept",
        "adapt_agent/harness/agent.py",
        "        allow_small_sample: bool = False,\n",
        "        allow_small_sample: bool = True,\n",
        "agent.optimize keeps only significant changes, not a point estimate on too few rows",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-unpriced-max-cost",
        "adapt_agent/harness/tuning.py",
        "    require_prices(agent, max_cost=max_cost, constraints=constraints, objective=objective)\n",
        "",
        "a search under max_cost or a cost constraint needs a price for every model that can answer",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-search-logged",
        "adapt_agent/harness/tuning.py",
        "    agent.run_log = None\n    for child, _ in children:\n",
        "    for child, _ in children:\n",
        "the runs of a search are kept out of the agent's run log",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-worker-logged",
        "adapt_agent/harness/tuning.py",
        "        copy.run_log = None\n",
        "",
        "the runs of an agent_factory copy are kept out of its run log",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-deps-dropped",
        "adapt_agent/harness/tuning.py",
        "        return agent.run(input_data, deps=current_world(deps))\n",
        "        return agent.run(input_data)\n",
        "every run a search makes is given the deps",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-optimize-worker-deps-dropped",
        "adapt_agent/harness/tuning.py",
        "        return tuning_target(copy, deps=deps)\n",
        "        return tuning_target(copy)\n",
        "every run of an agent_factory copy is given the deps",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "cli-optimize-judge-not-checked-first",
        "adapt_agent/cli/__init__.py",
        "        preflight_judge(judge)\n        harness",
        "        harness",
        "optimize stops before the agent is called when the judge cannot grade",
        tests=tests("cli_optimize"),
    ),
    Mutant(
        "cli-evaluate-judge-not-checked-first",
        "adapt_agent/cli/__init__.py",
        'if any(metric.name == "judge" for metric in metrics) or any(',
        "if any(",
        "evaluate stops before the agent is called when a judge metric cannot grade",
        tests=tests("cli_optimize"),
    ),
    Mutant(
        "metrics-turn-judge-check-missed",
        "adapt_agent/optimization/metrics.py",
        "for metadata in (example.metadata, *(example.turns or ()))",
        "for metadata in (example.metadata,)",
        "a judge check declared by one turn of a conversation is found",
        tests=tests("cli_optimize"),
    ),
    Mutant(
        "harness-evaluate-deps-dropped",
        "adapt_agent/optimization/evals.py",
        "    target = agent if deps is None and world is None else with_deps(agent, deps)\n",
        "    target = agent\n",
        "every run evaluate_agent makes of a harness agent is given the deps",
        tests=_TESTS_HARNESS_OPTIMIZE,
    ),
    Mutant(
        "harness-subagent-spend-uncounted",
        _HARNESS_LOOP,
        "self.spend = Spend(parent=None if parent is None else parent.spend)",
        "self.spend = Spend()",
        "a sub-agent's spend counts in its parent's spend, budget and result, however it ends",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-unbounded",
        _HARNESS_LOOP,
        "self.above: tuple[tuple[Spend, Budget], ...] = () if parent is None else parent.limits",
        "self.above: tuple[tuple[Spend, Budget], ...] = ()",
        "the budgets of the runs above a sub-agent bound it as it runs",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-result-unchecked",
        _HARNESS_LOOP,
        "        text, screened = render_result(value)\n"
        "        verdict = await self.gate.acheck_tool_result(",
        "        text, screened = render_result(value)\n"
        "        if isinstance(tool, AgentTool):\n"
        "            return ToolResultBlock(call.id, self._capped(text)), value, call, True\n"
        "        verdict = await self.gate.acheck_tool_result(",
        "a sub-agent's answer passes the parent's result check before the parent's model sees it",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-gate-not-inherited",
        _HARNESS_LOOP,
        "if parent is not None and gate is agent._default_gate:",
        "if False:",
        "a sub-agent given no gate runs under its parent's, never under none",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-approver-not-inherited",
        _HARNESS_LOOP,
        "if self.approver is None and parent is not None and agent.approve is None:",
        "if False:",
        "an ask inside a sub-agent with no approver of its own goes to its parent's approver",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-refusal-overridden",
        _HARNESS_LOOP,
        "if self.approver is None and parent is not None and agent.approve is None:",
        "if self.approver is None and parent is not None:",
        "a sub-agent built with approve=False keeps refusing, whatever its parent approves",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-depth-unlimited",
        _HARNESS_LOOP,
        "        if self.depth >= MAX_DEPTH:",
        "        if False:",
        "sub-agents nest at most MAX_DEPTH deep, so a cycle made after construction ends",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-block-swallowed",
        _HARNESS_LOOP,
        '            if self.agent.on_block == "raise":\n                raise\n            found',
        "            found",
        "a sub-agent's gate block ends a parent run that raises on a block",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-price-unchecked-at-start",
        _HARNESS_LOOP,
        "                require_price(budget, model, agent=agent.name)",
        "                pass",
        "a cost budget fails closed when a run starts on a sub-agent's unpriced model",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-price-unchecked",
        "adapt_agent/harness/agent.py",
        "        for asked in models_of([self], candidates=True):\n"
        "            require_price(budget, asked, agent=name)\n",
        "        for asked in models_of([self], candidates=True):\n"
        "            if asked in [self.model_id, *(self._resolve_model(label)[1] for label in labels)]:\n"
        "                require_price(budget, asked, agent=name)\n",
        "a cost budget needs a price for every model that can answer in a sub-agent",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-cycle-unchecked",
        "adapt_agent/harness/agent.py",
        "        check_tree(self)\n        #: The MCP servers",
        "        #: The MCP servers",
        "an agent that would be its own sub-agent is refused when the agent is built",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-subagent-trace-unnested",
        _HARNESS_LOOP,
        '{"parent_id": parent.span_id}',
        "{}",
        "a sub-agent's trace sits under its parent's execute_tool span",
        tests=("tests/test_harness_subagents.py",),
    ),
    # -------------------------------------------------------- composition runners
    Mutant(
        "harness-composition-control-ungated",
        _HARNESS_LOOP,
        "        decision = await self._verdict(",
        "        if isinstance(tool, ControlTool):\n"
        "            return call, tool, kwargs\n"
        "        decision = await self._verdict(",
        "a transfer_to_<agent> or exit_loop call passes the gate's tool-call check like any call",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-spend-uncounted",
        _HARNESS_COMPOSITION,
        "            spend=self.spend,\n",
        "            spend=Spend(),\n",
        "every step's spend counts in the composition's spend, budget and result",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-unbounded",
        _HARNESS_COMPOSITION,
        "            limits=((self.spend, budget),) if budget is not None else (),\n",
        "            limits=(),\n",
        "the composition's budget bounds each step as it runs, not only between steps",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-deadline-ignored",
        _HARNESS_COMPOSITION,
        "            deadline=self.deadline,\n",
        "            deadline=None,\n",
        "the composition's time limit bounds each step as it runs",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-gate-not-inherited",
        _HARNESS_COMPOSITION,
        "            gate=self.composition._base_gate,\n",
        "            gate=GovernanceGate(),\n",
        "a step whose agent was given no gate runs under the composition's",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-approver-not-inherited",
        _HARNESS_COMPOSITION,
        "            approver=self.approver,\n",
        "            approver=None,\n",
        "an ask in a step whose agent has no approver goes to the composition's",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-taint-not-carried",
        _HARNESS_COMPOSITION,
        "            taint=taint,\n            controls=controls,\n",
        "            taint=None,\n            controls=controls,\n",
        "a step that reads another step's answer starts with that step's taint",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-taint-unreported",
        _HARNESS_COMPOSITION,
        "            routing.extend(result.routing)\n            read.add(*carried(result))\n",
        "            routing.extend(result.routing)\n",
        "a composition's result reports every source any step read",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-join-unscreened",
        _HARNESS_COMPOSITION,
        "        await run.gate.areview_output(text)\n",
        "",
        "a parallel join function's text passes the composition gate's output check",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-join-taint-dropped",
        _HARNESS_COMPOSITION,
        "await run.step(join, answers, taint=read.carried())",
        "await run.step(join, answers, taint=CLEAN)",
        "a join agent starts with the taint of every branch it reads",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-composition-trace-unnested",
        _HARNESS_COMPOSITION,
        "            span_id=self.trace_id if self.observer is not None else None,\n",
        "            span_id=None,\n",
        "each step's trace sits under the composition's",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-handoff-later-calls-run",
        _HARNESS_LOOP,
        '        if self.handed_to is not None:\n            return "handoff"\n',
        "",
        "once a transfer passes the gate, the turn's later calls are answered as not run",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-handoff-taint-dropped",
        _HARNESS_COMPOSITION,
        "            agent, taint = target, carried(result)\n",
        "            agent, taint = target, CLEAN\n",
        "a handoff's target starts with the taint of the agent that handed it on",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    Mutant(
        "harness-handoff-withheld-text-shown",
        _HARNESS_COMPOSITION,
        "        shown = public(message)\n",
        "        shown = message\n",
        "a handoff's target never reads what the gate kept from view, such as a refused "
        "call's arguments",
        tests=_TESTS_HARNESS_COMPOSITION,
    ),
    # ----------------------------------------------- pausing and resuming a composition
    Mutant(
        "harness-composition-keys-misrouted",
        "adapt_agent/harness/composition_resume.py",
        "            routed[step.agent][slot][inner] = value\n",
        "            routed[paused[0].agent][slot][inner] = value\n",
        "each decision and result goes to the step whose call its key names",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-keys-of-another-step-accepted",
        "adapt_agent/harness/composition_resume.py",
        "            found = waiting.get(key) if isinstance(key, str) else None\n",
        "            found = next((w for k, w in waiting.items()"
        " if k.rpartition('/')[2] == str(key).rpartition('/')[2]), None)\n",
        "a key that names a step not waiting on that call is refused before anything runs",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-step-asks-wait-undeferred",
        _HARNESS_COMPOSITION,
        "            defer=self.defer,\n",
        "            defer=True,\n",
        "a step's ask waits for a person only when the composition defers; otherwise it "
        "is refused",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-step-keeps-own-checkpoints",
        _HARNESS_LOOP,
        "        self.store = agent.checkpoints if parent is None and not self.dry_run else None\n",
        "        self.store = agent.checkpoints\n",
        "a step's agent's own checkpoint store keeps nothing: the composition's checkpoint "
        "holds the step's",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-resume-spend-forgotten",
        _HARNESS_COMPOSITION,
        "        self.spend.usage = state.usage\n",
        "",
        "a resumed composition's budget and result count what it spent before the pause",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-checkpoint-mid-step",
        _HARNESS_COMPOSITION,
        "            record = brought_up_to_date(\n                self._kept_record,\n",
        "            record = brought_up_to_date(\n"
        '                {**self._kept_record, "state": self.state},\n',
        "a composition that raises keeps the checkpoint of its last finished step, never the "
        "state of a step part-way through a turn",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-failure-forgets-step-spend",
        "adapt_agent/harness/composition_resume.py",
        '            paused["checkpoint"] = with_spend(paused["checkpoint"], **spent)\n',
        "            pass\n",
        "a paused step resumed in a run that then raises keeps what it spent for its "
        "agent's own budget",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-resumed-taint-dropped",
        _HARNESS_COMPOSITION,
        "        read.add(*self.carried)  # what the run had read before it was resumed\n",
        "",
        "a resumed composition's taint never goes below what it had read before",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-exit-forgotten-on-resume",
        _HARNESS_COMPOSITION,
        "        run.exit_requested = exit_requested\n",
        "",
        "an exit_loop call that passed before a round paused still ends the loop",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-resumed-transfer-runs-later-calls",
        _HARNESS_LOOP,
        "        if self.handed_to is not None:  # a transfer approved on resume\n"
        '            return "handoff"\n',
        "",
        "once a transfer is approved on resume, the paused turn's later calls are answered "
        "as not run",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-composition-resumed-transfer-ignored",
        _HARNESS_LOOP,
        "        if limit is None and self.handed_to is not None:\n",
        "        if limit is None and self.handed_to is not None and self._paused is None:\n",
        "a transfer approved on resume ends the step's run and hands the conversation over",
        tests=_TESTS_HARNESS_COMPOSITION_PAUSE,
    ),
    Mutant(
        "harness-hook-usage-shared",
        _HARNESS_LOOP,
        "context, usage=self.usage, cost_usd=self.spend.cost",
        "context, usage=self.spend.usage, cost_usd=self.spend.cost",
        "a hook is given a copy of the run's usage, never the run's own",
        tests=("tests/test_harness_subagents.py",),
    ),
    Mutant(
        "harness-taint-result-untracked",
        _HARNESS_LOOP,
        "before any later call is checked.\n            self.taint.read(call.name)\n",
        "before any later call is checked.\n            pass\n",
        "a result from an untrusted tool that the gate passed taints the run",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-not-in-state",
        _HARNESS_LOOP,
        "            **self.taint.state(),\n",
        "",
        "the run's taint level and sources reach the state policy rules see",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-withheld-result-taints",
        _HARNESS_LOOP,
        "        if tool.untrusted and not isinstance(tool, CodeTool):  # its code's own calls have\n"
        "            # Only once the check has passed it, and before any later call is checked.\n"
        "            self.taint.read(call.name)\n",
        "",
        "only a result the gate's result check passed taints the run; a withheld one does not",
        extra=(
            (
                '        self._record(GateVerdict("result", call.id, verdict), place)\n',
                '        self._record(GateVerdict("result", call.id, verdict), place)\n'
                "        if tool.untrusted:\n"
                "            self.taint.read(call.name)\n",
            ),
        ),
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-group-past-untrusted",
        _HARNESS_LOOP,
        "            if self._untrusted(group[-1]):\n"
        "                break  # its taint reaches every check after it\n",
        "",
        "a call after an untrusted call in a parallel group is checked with its taint",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-history-unjudged",
        _HARNESS_LOOP,
        "        for source in from_history(history[start:], self._trusted):\n"
        "            self.taint.read(source)\n",
        "",
        "untrusted content in a history of unknown provenance taints the run",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-history-unknown-tool-trusted",
        _HARNESS_LOOP,
        "                return source.trusts(name)\n        return False\n",
        "                return source.trusts(name)\n        return True\n",
        "a history result from a tool the agent does not have counts as untrusted",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-carried-ignored",
        _HARNESS_LOOP,
        "            self.taint.add(*self.carried)\n",
        "",
        "a run starts with the taint its session carries",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-session-forgets",
        "adapt_agent/harness/session.py",
        "        self._taint = (result.taint_level, tuple(result.taint_sources))\n",
        "",
        "a session keeps each run's taint for the next run",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-taint-saved-session-drops",
        "adapt_agent/harness/session.py",
        '            session._taint = from_data(data["taint"])\n',
        "            pass\n",
        "a loaded session carries the taint it was saved with",
        tests=_TESTS_HARNESS_TAINT,
    ),
    Mutant(
        "harness-subagent-taint-dropped",
        _HARNESS_LOOP,
        "            self.taint.add(*read_below.carried())\n",
        "            pass\n",
        "a sub-agent that read untrusted content taints the parent whose model reads its answer",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-subagent-taint-not-inherited",
        _HARNESS_LOOP,
        "            taint=self.taint.carried(),  # its task was written by a model that read this\n",
        "            taint=None,\n",
        "a sub-agent's run starts from its parent's taint, since the parent's model wrote its task",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-subagent-withheld-answer-taints",
        _HARNESS_LOOP,
        "        self._read_below.setdefault(id(call), Taint()).add(*child.taint.carried())\n",
        "        self.taint.add(*child.taint.carried())\n",
        "a sub-agent's answer the parent's result check withholds, or never gets, taints nothing",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-subagent-group-past-untrusted",
        _HARNESS_LOOP,
        "        return tool is not None and taints(tool)\n",
        "        return tool is not None and tool.untrusted\n",
        "an agent tool whose agent can read untrusted content ends its group of concurrent calls",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-subagent-history-answer-trusted",
        _HARNESS_LOOP,
        "            return not taints(tool)\n",
        "            return not tool.untrusted\n",
        "in a history of unknown provenance, an agent tool's answer taints if its agent can read "
        "untrusted content",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-subagent-candidate-unpriced",
        "adapt_agent/harness/agent.py",
        "        for asked in models_of([self], candidates=True):\n"
        "            require_price(budget, asked, agent=name)\n",
        "        for asked in models_of([self], candidates=True):\n"
        "            if asked in models_of([self]) or asked in [self._resolve_model(label)[1] for label in labels]:\n"
        "                require_price(budget, asked, agent=name)\n",
        "a cost budget needs a price for every model a sub-agent may be tuned to",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-tuned-subagent-unpriced",
        "adapt_agent/harness/agent.py",
        "        for model in models_of([self]):\n"
        "            require_price(self.budget, model, agent=self.name)\n",
        "        for model in models_of([self]):\n"
        '            if model == (self.settings.get("model") or self.model_id):\n'
        "                require_price(self.budget, model, agent=self.name)\n",
        "an agent with a cost budget is not built when a tuned config moves a sub-agent to an "
        "unpriced model",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-optimize-subagent-search-logged",
        "adapt_agent/harness/tuning.py",
        "    for child, _ in children:\n        child.run_log = None\n    try:\n",
        "    try:\n",
        "a search keeps its sub-agents' runs out of their run logs",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-optimize-subagent-worker-logged",
        "adapt_agent/harness/tuning.py",
        "        for child in below(copy.toolbox.values()):  # its sub-agents' runs too\n"
        "            child.run_log = None\n",
        "",
        "the sub-agents of an agent_factory copy log none of a search's runs",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-optimize-subagent-unpriced",
        "adapt_agent/harness/tuning.py",
        "    models.extend(models_of([agent], candidates=True))\n",
        "    models.extend(fallback.model for fallback in agent.fallbacks)\n",
        "a search under max_cost needs a price for every model a sub-agent can answer with",
        tests=_TESTS_HARNESS_MEET,
    ),
    # ------------------------------ a composition as one optimisation target
    Mutant(
        "harness-composition-tuned-lenient",
        "adapt_agent/harness/tuning.py",
        "        target.components = {agent.name: agent}\n",
        "        target.components = {agent.name: agent}\n"
        "        target.apply = lambda config, strict=True, _apply=target.apply: _apply(\n"
        "            config, strict=False\n"
        "        )\n",
        "a composition's tuned config with a name the composition does not have is refused",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-composition-tuned-unpriced",
        _HARNESS_COMPOSITION,
        "            require_prices(self.budget, self.agents, self.name)\n"
        "            for agent in self.agents:",
        "            for agent in ():",
        "a composition under a cost budget is not built when a tuned config moves a step to an "
        "unpriced model",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-composition-tuned-kept-on-refusal",
        _HARNESS_COMPOSITION,
        "        except ValueError:\n            tuning_target(self).restore(before)\n",
        "        except ValueError:\n",
        "a tuned config refused for an unpriced model is taken back off the step agents",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-composition-search-logged",
        "adapt_agent/harness/tuning.py",
        "                stack.enter_context(search_runs_unlogged(step))\n",
        "                pass\n",
        "a composition's search keeps every step's runs out of that agent's run log",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-composition-worker-logged",
        "adapt_agent/harness/tuning.py",
        "    for agent in copy.agents:\n        agent.run_log = None\n",
        "    for agent in copy.agents:\n",
        "the steps of a composition agent_factory built log none of a search's runs",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-optimize-search-checkpointed",
        "adapt_agent/harness/tuning.py",
        "    agent.checkpoints = None\n    agent.run_log = None\n",
        "    agent.run_log = None\n",
        "a search's paused runs are not left in the agent's checkpoint store for a resumer",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-optimize-worker-checkpointed",
        "adapt_agent/harness/tuning.py",
        "        copy.checkpoints = None\n",
        "",
        "an agent_factory copy keeps none of a search's paused runs in its checkpoint store",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-evaluate-paused-scored",
        "adapt_agent/optimization/evaluation.py",
        '    if getattr(output, "stop_reason", None) != "awaiting_approval" and not pending:\n'
        "        return output\n",
        "    return output\n",
        "a run that paused for a person is a failed row, never scored as a finished one",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-evaluate-paused-excused",
        "adapt_agent/optimization/evaluation.py",
        "        if isinstance(exc, (RowTimeoutError, RunPausedError)):\n",
        "        if isinstance(exc, RowTimeoutError):\n",
        "a paused run is never retried, or excused as a provider fault",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    Mutant(
        "harness-workflow-paused-flattened",
        "adapt_agent/optimization/runners.py",
        "        return require_finished(materialize(runner(input_data)))\n",
        "        return materialize(runner(input_data))\n",
        "a workflow step whose run paused fails its row, not flattened to empty text",
        tests=_TESTS_HARNESS_COMPOSITION_TUNING,
    ),
    # ------------------------------------------- which tools an agent called
    Mutant(
        "runs-sdk-calls-lost",
        _RUNNERS,
        "        result = record_run(run, input_data)\n",
        "        result = run(input_data)\n",
        "a runner that returns text is still scored on the tools its agent ran",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-silence-read-as-no-calls",
        _TRAJECTORY,
        "        if not self.inside:\n            return None\n        parts = ",
        "        if not self.inside:\n            return own.build()\n        parts = ",
        "a result that does not say what was called never passes for one that called nothing",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-missing-calls-unnoticed",
        _TRAJECTORY,
        "        if own.incomplete:\n            return None\n",
        "",
        "an answer known to leave calls out does not pass for a complete one",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-reused-call-id-hides-call",
        _EXTRACTORS,
        "        if cid is not None and (cid, name) in self.made:\n",
        "        if cid is not None and cid in self.by_id:\n",
        "a call is not taken for an earlier one of another tool that had the same id",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-call-without-a-name-unnoticed",
        _EXTRACTORS,
        '    if not isinstance(name, str) and not isinstance(get(entry, "index"), int):\n'
        "        b.incomplete = True\n",
        "",
        "a listed call that does not name its tool leaves the calls unknown",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-piece-of-a-call-makes-calls-unknown",
        _EXTRACTORS,
        ' and not isinstance(get(entry, "index"), int):\n',
        ":\n",
        "a later piece of a streamed call is not a call that cannot be read",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-custom-tool-call-unread",
        _EXTRACTORS,
        '    nested = get(entry, "custom" if get(entry, "type") == "custom" else "function")\n',
        '    nested = get(entry, "function")\n',
        "a call to a custom tool in OpenAI chat completions is read",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-last-step-speaks-for-all",
        _TRAJECTORY,
        "        if own.recorded and not self.is_last_of_several:\n",
        "        if own.recorded:\n",
        "a workflow is scored on every step's calls, not only its last step's",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-silent-agent-passed-over",
        _TRAJECTORY,
        "        return joined(known) if len(known) == len(parts) else None\n",
        "        return joined(known)\n",
        "one agent whose calls are unknown makes those of the whole workflow unknown",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "runs-branch-calls-lost",
        "adapt_agent/optimization/workflow.py",
        "                    note_runs(branch.inside)\n",
        "",
        "the calls made in a workflow's parallel branches are counted",
        tests=_TESTS_AGENT_RUNS,
    ),
    # What a model's provider runs for it, such as a web search.
    Mutant(
        "runs-provider-calls-unread-in-langchain",
        _EXTRACTORS,
        "        record_provider_call(block, b, in_reply=True)\n",
        "        pass\n",
        "a search or a hosted MCP call in a LangChain reply is a call",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-calls-unread-in-objects",
        _EXTRACTORS,
        '        or record_provider_call(value, b, in_reply=hasattr(value, "raw_representation"))\n',
        "",
        "a call that the provider ran is one in Microsoft's results too",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-calls-unread-in-plain-data",
        _EXTRACTORS,
        "    if record_provider_call(value, b):\n        return True\n",
        "",
        "a call that the provider ran is one in a result sent as plain data",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-new-kind-taken-for-none",
        _EXTRACTORS,
        "        b.incomplete = b.incomplete or _CALL_ENDING.search(kind) is not None\n",
        "",
        "a call of an unknown kind leaves the calls unknown rather than none",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-new-kind-uncounted",
        _EXTRACTORS,
        "    if kind not in _PROVIDER_CALLS and not _CALL_ENDING.search(kind):\n        return False\n",
        "    if kind not in _PROVIDER_CALLS:\n        return False\n",
        "a provider's new kind of call counts where it can be nothing else",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-unread-call-counted",
        _EXTRACTORS,
        'kind in (*_FUNCTION_CALLS, "invalid_tool_call"):',
        "kind in _FUNCTION_CALLS:",
        "a call whose arguments could not be read was not made",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-hosted-mcp-name-hidden",
        _EXTRACTORS,
        'first(get(value, "extras"), "tool_name") or first(',
        "first(",
        "a hosted MCP server's tool goes by its own name in LangChain",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-hosted-mcp-name-hidden-pydantic",
        _EXTRACTORS,
        'and get(args, "action") == "call_tool":',
        "and False:",
        "a hosted MCP server's tool goes by its own name in Pydantic AI",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-search-has-no-name",
        _EXTRACTORS,
        '    name = name or _CALL_ENDING.sub("", kind)\n',
        "    name = name or kind\n",
        "a web search has the same name whichever framework reports it",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-old-word-forgotten",
        _TRAJECTORY,
        "    return (call.name,) if call.type is None else (call.name, call.type)\n",
        "    return (call.name,)\n",
        "a check that uses the framework's word for a call still holds",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-kind-lost-in-a-sum",
        _EXTRACTORS,
        "        self.call(call.name, call.arguments, call.id, call.type)\n",
        "        self.call(call.name, call.arguments, call.id)\n",
        "the framework's word for a call is kept when runs are added up",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-groq-unread",
        _EXTRACTORS,
        '        b.call(_GROQ_TOOLS.get(name, name), get(tool, "arguments"), None, get(tool, "type"))\n',
        "        pass\n",
        "a tool that Groq ran is a call",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-grounding-unread-langchain",
        _EXTRACTORS,
        '    record_grounding(get(message, "response_metadata"), get(message, "id"), b, since)\n',
        "",
        "Gemini's search is a call in LangChain, where only its sources show it",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-grounding-unread-adk",
        _EXTRACTORS,
        '    record_grounding(event, get(event, "id"), b, since)\n',
        "",
        "Google Search is a call in ADK, where only its sources show it",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-maps-unread",
        _EXTRACTORS,
        "        if queries or any(google(each, source) is not None for each in sources):\n",
        "        if queries:\n",
        "Google's maps are a call, although no query of theirs is given",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-grounding-counted-twice",
        _EXTRACTORS,
        "        if any(call.name == name for call in b.calls[since:]):\n            continue\n",
        "",
        "a search that a reply shows itself is not counted from its sources too",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-grounding-of-a-reply-seen-again",
        _EXTRACTORS,
        '            b.call(name, arguments, reply_id, "grounding_metadata")\n',
        '            b.call(name, arguments, None, "grounding_metadata")\n',
        "one reply that is seen twice was grounded on one search",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-code-unread-adk",
        _EXTRACTORS,
        '        b.call("code_execution", {"code": code}, get(executable, "id"), "executable_code")\n',
        "        pass\n",
        "code that Gemini ran is a call in ADK",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-partial-event-counted",
        _EXTRACTORS,
        '    if get(event, "partial"):\n        return True\n',
        "",
        "a reply that ADK streams counts once, not again for its partial events",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-google-json-unread",
        _EXTRACTORS,
        '    return first(value, name, re.sub(r"_(.)", lambda letter: letter[1].upper(), name))\n',
        "    return get(value, name)\n",
        "ADK's events are read as its server sends them too",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-dumped-turn-unread",
        _EXTRACTORS,
        "        or walk_dumped_turn(value, b, depth, seen)\n",
        "",
        "a result of Google's or Microsoft's says the same as plain data",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-state-taken-for-a-turn",
        _EXTRACTORS,
        '    if first(value, "messages", "events") is not None:\n        return False  # a state, whose other fields are its own\n',
        "",
        "a state with a field called contents or parts is read from its messages",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-older-openai-call-unread",
        _EXTRACTORS,
        "        record_genai_part(value, b)  # OpenAI's older ``function_call`` has the same form\n",
        "",
        "a call in the form that OpenAI had before is read",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-provider-tool-search-unread",
        _EXTRACTORS,
        "    if not record_provider_call(raw, b, in_reply=is_call) and (\n",
        "    if not (is_call and record_provider_call(raw, b, in_reply=True)) and (\n",
        "the OpenAI Agents SDK's search for tools is a call",
        tests=_TESTS_PROVIDER_RUN,
    ),
    Mutant(
        "runs-result-passed-on-counted-twice",
        _TRAJECTORY,
        "        return _NOTHING if id(result) in given else result\n",
        "        return result\n",
        "a message or a result that a step returns again is not a second run",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-messages-passed-on-counted-twice",
        _TRAJECTORY,
        "    left = [each for each in part if id(each) not in given]\n",
        "    left = list(part)\n",
        "a step that adds to a state counts only for what it adds",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-usage-passed-on-counted-twice",
        _TRAJECTORY,
        "        return None if id(part) in given else part\n",
        "        return part\n",
        "usage that a step passes on is not spent again",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-history-passed-on-counted-twice",
        _TRAJECTORY,
        "    if callable(history):  # Pydantic AI\n",
        "    if False:  # Pydantic AI\n",
        "messages behind a method are counted once as well",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-reply-added-in-place-lost",
        _TRAJECTORY,
        "    given = held(input_data)  # before the call, which may add to it\n"
        "    with recording_runs() as inside:\n"
        "        result = run(input_data)\n",
        "    with recording_runs() as inside:\n"
        "        result = run(input_data)\n"
        "    given = held(input_data)\n",
        "a reply that a step adds to the very list it was given is counted",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-reply-added-in-place-counted-twice",
        _TRAJECTORY,
        "    if not isinstance(result, Mapping) and all(map(same_size, left.values(), parts.values())):\n",
        "    if all(map(same_size, left.values(), parts.values())):\n",
        "what a later step adds to a list does not count for the earlier one too",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-agent-passing-on-a-result-silent",
        _TRAJECTORY,
        "    passed_on = new is _NOTHING and shows_a_run(result)\n",
        "    passed_on = False\n",
        "an agent that passes on a result does not make the calls unknown",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-agent-passing-on-text-counted",
        _TRAJECTORY,
        "    passed_on = new is _NOTHING and shows_a_run(result)\n",
        "    passed_on = new is _NOTHING\n",
        "an agent that returns an input which says nothing leaves its calls unknown",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-inner-workflow-recorded-twice",
        "adapt_agent/optimization/workflow.py",
        "    if isinstance(component, WorkflowTarget):\n"
        "        return lambda value: resolve_result(run(value))\n",
        "",
        "a workflow inside another is recorded by its steps alone",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-prompt-hides-the-agent-behind-it",
        _TRAJECTORY,
        "        new = _NOTHING  # its replies are earlier ones, or examples\n",
        "        new = None  # its replies are earlier ones, or examples\n",
        "a prompt does not speak for the agent that ran to write it",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-join-function-unread",
        "adapt_agent/optimization/workflow.py",
        "            else recorded(join, join, is_agent=isinstance(join, OptimizableAgent))\n",
        "            else join\n",
        "a join given as a function is read like a step",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-functions-usage-lost",
        _TRAJECTORY,
        "    return told.recorded or told.incomplete or extract_usage(result) is not None\n",
        "    return told.recorded or told.incomplete\n",
        "a function step that reports usage is counted",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-functions-gaps-unnoticed",
        _TRAJECTORY,
        "    return told.recorded or told.incomplete or extract_usage(result) is not None\n",
        "    return told.recorded or extract_usage(result) is not None\n",
        "a function's answer known to leave calls out makes them unknown",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-unreadable-result-fails-row",
        _TRAJECTORY,
        "    except Exception:  # an object that does not let itself be read: what ran is not known\n",
        "    except ValueError:  # an object that does not let itself be read: what ran is not known\n",
        "a step may return an object that cannot be read",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-prompt-taken-for-a-run",
        _TRAJECTORY,
        "    if not is_agent and is_prompt(new):\n",
        "    if False:\n",
        "the replies in a prompt that a function writes are no run",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-prompt-hides-calls",
        _TRAJECTORY,
        "    return not read_trajectory(result).calls\n",
        "    return True\n",
        "messages that list a tool call are never taken for a prompt",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-partial-cost-passes-for-all",
        _TRAJECTORY,
        '        known = total.pop("cost_usd", 0.0)\n',
        "        known = 0.0\n",
        "a cost of which only a part is known does not pass for the whole",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-partial-cost-not-budgeted",
        _TRAJECTORY,
        '        merge_usage(total, {"partial_cost_usd": known} if known else {})\n',
        "",
        "the known part of a cost counts towards a budget",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-conversation-partial-cost",
        "adapt_agent/optimization/evaluation.py",
        '            usage=summed_usage([r.get("usage") for r in records]),\n',
        '            usage=summed_usage([r["usage"] for r in records if r.get("usage")]),\n',
        "a conversation's cost is known only if each turn's is",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "optimizer-partial-cost-meets-constraint",
        _OPTIMIZERS,
        '    if name in _AGENT_COST and "partial_cost_usd" in usage:\n',
        "    if False:\n",
        "a constraint on cost is not met by the part that is known",
        tests=_TESTS_STEPS_ONCE,
    ),
    Mutant(
        "runs-turn-without-the-metric-measured",
        "adapt_agent/optimization/evaluation.py",
        '        turn["scored"] and metric not in (*turn["metric_errors"], *turn.get("not_applicable", ()))\n',
        '        turn["scored"] and metric not in turn["metric_errors"]\n',
        "a turn that a metric does not apply to is no measurement",
        tests=_TESTS_AGENT_RUNS,
    ),
    Mutant(
        "optimizer-unmeasured-constraint-met",
        _OPTIMIZERS,
        "        return None if name in report.unmeasured_metrics else float(report.aggregate[name])\n",
        "        return float(report.aggregate[name])\n",
        "a constraint on a metric that failed on every row is refused, not met at 0",
        tests=_TESTS_AGENT_RUNS,
    ),
    # --------------------------------- a plain function called from async code
    Mutant(
        "thread-stop-iteration-hangs",
        _THREADS,
        "            return carried(call, *args, **kwargs)\n",
        "            return call(*args, **kwargs)\n",
        "a plain tool, approver or model function that raises StopIteration does not hang the run",
        tests=_TESTS_THREADS,
    ),
    Mutant(
        "thread-cancelled-job-cancels-the-run",
        _THREADS,
        "        except CancelledError as exc:\n",
        "        except ZeroDivisionError as exc:\n",
        "a cancelled job in a tool's own pool fails the call and does not cancel the run",
        tests=_TESTS_THREADS,
    ),
    Mutant(
        "thread-around-hook-hangs",
        "adapt_agent/harness/hooks.py",
        "context.run(carried, fn, *args)",
        "context.run(fn, *args)",
        "nor does a plain around-hook, which has a thread of its own",
        tests=_TESTS_THREADS,
    ),
    Mutant(
        "thread-classifier-hangs",
        _DEFENSE,
        "carried(classifier, input_text)",
        "classifier(input_text)",
        "nor does a classifier that has a time limit",
        tests=_TESTS_THREADS,
    ),
    # ----------------------------------------- an API key in an error message
    Mutant(
        "key-with-a-line-break",
        _CREDENTIALS,
        "            key = key.strip()\n",
        "            pass\n",
        "a key read from a file that ends in a line break works",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-provider",
        _PROVIDERS,
        "rate_limited(hides_keys(fn))",
        "rate_limited(fn)",
        "an error that quotes the header with the key never leaves a provider",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-async-provider",
        _PROVIDERS,
        "                setattr(cls, method, hides_keys(fn))\n",
        "                pass\n",
        "nor when it is called from async code",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-the-cause",
        _CREDENTIALS,
        "for link in exception_chain(exc)",
        "for link in [exc]",
        "nor in a traceback, where the SDK's error names its cause",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-judge-function",
        _JUDGE,
        "    @hides_keys\n    def _invoke(",
        "    def _invoke(",
        "a judge given as a function does not log the header of its own client",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-refused-row-by-row",
        _JUDGE,
        ' or getattr(exc, "adapt_fatal", False) is True',
        "",
        "a judge whose key cannot be sent stops the evaluation at once",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-agent",
        "adapt_agent/optimization/evaluation.py",
        "    @hides_keys\n    def _call_agent(",
        "    def _call_agent(",
        "a report does not hold the key of the agent's own client",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-async-agent",
        "adapt_agent/optimization/evaluation.py",
        "    @hides_keys\n    async def _acall_agent(",
        "    async def _acall_agent(",
        "nor does that of an async evaluation",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    Mutant(
        "key-shown-by-metric",
        "adapt_agent/optimization/evaluation.py",
        "    @staticmethod\n    @hides_keys\n    def _call_metric(",
        "    @staticmethod\n    def _call_metric(",
        "nor does it hold the key of a metric's",
        tests=_TESTS_PROVIDER_KEYS,
    ),
    # ----------------------------------------------- what a judge's calls cost
    Mutant(
        "judge-usage-last-grading-only",
        _PROVIDERS,
        "                self._thread_local.usage = before if spent is None else before.plus(spent)\n",
        "                pass\n",
        "with samples=3 all three gradings are counted, in the report and towards a budget",
        tests=_TESTS_JUDGE_COST,
    ),
    Mutant(
        "judge-usage-counted-twice",
        _PROVIDERS,
        "        before = self._thread_usage()\n        self._reset_thread_usage()\n",
        "        before = self._thread_usage()\n",
        "a verdict's usage is its own grading's, and is added to the count once",
        tests=_TESTS_JUDGE_COST,
    ),
    # ------------------------------------------- a model that is a web address
    Mutant(
        "model-address-from-tuned-file",
        _PARAMETERS,
        "        return self.address_violation(value)\n",
        "        return None\n",
        "a tuned file names a model, never the server to ask",
        tests=_TESTS_MODEL_ADDRESSES,
    ),
    Mutant(
        "model-address-from-lenient-apply",
        _PARAMETERS,
        "Parameter.violation if strict else Parameter.address_violation",
        "Parameter.violation if strict else lambda parameter, value: None",
        "nor does it when the config is applied with strict=False",
        tests=_TESTS_MODEL_ADDRESSES,
    ),
    Mutant(
        "model-address-judge-config",
        _TRAINING_CONFIG,
        '    reject_address("judge.model", raw.get("model"))\n',
        "",
        "a training config cannot send the judge's token and the answers to a server it names",
        tests=_TESTS_MODEL_ADDRESSES,
    ),
    Mutant(
        "model-address-config-candidate",
        _TRAINING_CONFIG,
        "    if kind is ParameterKind.MODEL:\n",
        "    if kind is ParameterKind.PROMPT:\n",
        "nor can it have the agent try one",
        tests=_TESTS_MODEL_ADDRESSES,
    ),
    Mutant(
        "model-address-per-call",
        _PROVIDERS,
        "        if holds_address(model) and model != self._built_with:\n",
        "        if False:\n",
        "the Hugging Face provider sends its token only to a server its own code names",
        tests=_TESTS_MODEL_ADDRESSES,
    ),
    Mutant(
        "harness-runlog-error-taint-dropped",
        "adapt_agent/harness/loop.py",
        "                taint_level=level.name,\n",
        "",
        "a run that raises logs the taint it had reached, as a finished run's record does",
        tests=_TESTS_HARNESS_MEET,
    ),
    # ------------------------------------- a tool's defaults, shown to the gate and a person
    Mutant(
        "defaults-not-shown",
        _HARNESS_TOOLS,
        "        return dict(filled(arguments, Part(self._completed(kwargs)), schema))\n",
        "        return dict(arguments)\n",
        "what a call leaves out is shown with the default the tool will use",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-in-a-model-not-shown",
        _HARNESS_TOOLS,
        '    fields = declared(value, in_model=owner == "model")\n',
        "    fields: dict[str, tuple[str, bool]] | None = None\n",
        "the defaults inside a dataclass or a Pydantic model are shown too",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-in-a-list-not-shown",
        _HARNESS_TOOLS,
        "    if isinstance(written, list) and isinstance(inner, list):\n",
        "    if False and isinstance(inner, list):\n",
        "the defaults of each model in a list are shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-behind-a-null",
        _HARNESS_TOOLS,
        "        if key not in written or (written[key] is None and part.value is not None)\n",
        "        if key not in written\n",
        "a null the default stands in for is shown as the default",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-hidden-behind-a-null",
        _HARNESS_TOOLS,
        "    given = {key: item for key, item in written.items() if key not in left_out}\n",
        "    given = dict(written)\n",
        "nor is the null shown in place of one that is not to be shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-that-pydantic-describes",
        _HARNESS_TOOLS,
        '    return default.default if type(default).__name__ == "FieldInfo" else default\n',
        "    return default\n",
        "a default inside Pydantic's Field(...) is the one that is shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-schema-not-shown",
        _HARNESS_TOOLS,
        "        inner = {**stated(listed), **inner}\n",
        "        pass\n",
        "a default only the schema gives is shown",
        tests=(*_TESTS_HARNESS, *_TESTS_HARNESS_DOTFETCH),
    ),
    Mutant(
        "defaults-of-a-foreign-schema-believed",
        _HARNESS_TOOLS,
        "        schema = {} if self.foreign_schema else self.input_schema\n",
        "        schema = self.input_schema\n",
        "a default claimed by a schema someone else wrote is not shown as fact",
        tests=(*_TESTS_HARNESS, *_TESTS_HARNESS_DOTFETCH),
    ),
    Mutant(
        "defaults-of-a-senseless-schema",
        _HARNESS_TOOLS,
        "            if param.default is not inspect.Parameter.empty and key in listed\n",
        "            if key in listed and param.default is not inspect.Parameter.empty\n",
        "a server's schema that makes no sense does not end the run",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-named-secret",
        _HARNESS_TOOLS,
        "    secret = _SECRET_NAME.search(name) or _URL_PASSWORD.search(text)\n",
        "    secret = _URL_PASSWORD.search(text)\n",
        "a default whose name says it is a secret is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-key-in-a-header",
        _HARNESS_TOOLS,
        "|ssh)[_-]?keys?|secrets?|token|jwt",
        "|ssh)_?key|secret|token|jwt",
        "a key is known by the name of a header too, and several by theirs",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-masked-secret",
        _HARNESS_TOOLS,
        '    if type(value).__module__ != "builtins" and _MASKED in repr(value):\n',
        "    if False:\n",
        "a secret that masks itself is not shown, whatever its model does",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-an-object-by-its-repr",
        _HARNESS_TOOLS,
        "    if not simple and type(value).__str__ is object.__str__:\n",
        "    if False:\n",
        "nor is what an object's repr says, which may be a secret or change",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-looked-through-over-and-over",
        _HARNESS_TOOLS,
        "://[^/\\s@:]*:[^/\\s@]+@",
        "://[^/\\s@]*:[^/\\s@]+@",
        "a long text is looked through for a password in one go",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-secret-by-its-form",
        _HARNESS_TOOLS,
        " or _UNSHOWN in text or redact_secrets(text) != text\n",
        " or _UNSHOWN in text\n",
        "a default that has the form of a key is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-gate-not-shown",
        _HARNESS_LOOP,
        "await self._verdict(seen, tool, self._state(",
        "await self._verdict(call, tool, self._state(",
        "the gate checks the call with the defaults it will run with",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-approver-not-shown",
        _HARNESS_LOOP,
        "asks and await self._approved(decision, seen)",
        "asks and await self._approved(decision, call)",
        "an approver sees the defaults of what they approve",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-earlier-calls-not-shown",
        _HARNESS_LOOP,
        '"arguments": self._rule_arguments(c)}',
        '"arguments": c.arguments}',
        "a rule about earlier calls sees their defaults",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-earlier-calls-lost-on-resume",
        _HARNESS_LOOP,
        "        for place, arguments in state.shown.items():\n",
        "        for place, arguments in ():\n",
        "a resumed run's rules see the defaults the calls before the pause ran with",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-show-a-private-field",
        _HARNESS_TOOLS,
        "(f.name, not (f.init and f.repr))",
        "(f.name, not f.init)",
        "a field declared with repr=False is not shown, however deep in a default it is",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-secret-in-a-list",
        _HARNESS_TOOLS,
        "        return any(hidden(name, each) for each in items)\n",
        "        return False\n",
        "a list with a secret in it is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-codes-calls-not-shown",
        _HARNESS_LOOP,
        "        self._from_code.append((self._recorded(ran, value), did_run))\n",
        "        entry = ToolCall(ran.name, dict(ran.arguments), value, ran.id)\n"
        "        self._from_code.append((entry, did_run))\n",
        "a rule about earlier calls sees the defaults of those an interpreter's code made",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "defaults-dry-run-not-shown",
        _HARNESS_LOOP,
        "copy.deepcopy(dict(seen.arguments))",
        "copy.deepcopy(dict(call.arguments))",
        "a dry run plans a call with its defaults",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "defaults-pause-not-shown",
        _HARNESS_LOOP,
        "decision, shown=to_jsonable(seen.arguments))",
        "decision)",
        "whoever approves a paused call is shown its defaults",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-deferred-not-shown",
        _HARNESS_LOOP,
        "        return self._wait(call, seen, DEFERRED, decision, place)\n",
        "        return self._wait(call, call, DEFERRED, decision, place)\n",
        "whoever answers a deferred call is given its defaults",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-recheck-not-shown",
        _HARNESS_LOOP,
        "        checked = await self._verdict(seen, tool, state",
        "        checked = await self._verdict(call, tool, state",
        "the gate's check of a resumed call sees its defaults",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-shown-lost-in-checkpoint",
        _HARNESS_RESUME,
        '    if each.shown is not None:\n        item["shown"] = each.shown\n',
        "",
        "a checkpoint keeps what the person was shown",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-changed-after-approval",
        _HARNESS_TOOLS,
        "        if same(now, saw):\n            return today, []\n",
        "        if True:\n            return today, []\n",
        "an approved call runs with the values the person saw, though a default changed since",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-new-since-approval",
        _HARNESS_TOOLS,
        '        return None, ["the tool can no longer be given the values that were approved"]\n',
        "        return today, []\n",
        "an approved call does not run with an argument the person was never shown",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-secret-in-a-description",
        _HARNESS_INTERPRETER,
        " if simple and not hidden(name, default) else ",
        " if simple else ",
        "the description of an interpreter does not give the model a secret default",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "defaults-by-another-name",
        _HARNESS_TOOLS,
        "    label = name_in_schema(name, note.validation_alias) if in_model else name\n",
        "    label = name\n",
        "a model's default has the name its schema gives the model for it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-an-excluded-field",
        _HARNESS_TOOLS,
        "bool(not note.repr or note.exclude or secret)",
        "bool(not note.repr or secret)",
        "a field a model leaves out of its own output is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-what-a-dataclass-excludes",
        _HARNESS_TOOLS,
        ' or getattr(kind, "__pydantic_fields__", None)',
        "",
        "nor is one of a dataclass that Pydantic made",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-dataclass-by-its-own-names",
        _HARNESS_TOOLS,
        '    fields = declared(value, in_model=owner == "model")\n',
        "    fields = declared(value)\n",
        "in a model, such a dataclass has the names Pydantic gives it in the schema",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-dataclass-by-its-aliases",
        _HARNESS_TOOLS,
        "    label = name_in_schema(name, note.validation_alias) if in_model else name\n",
        "    label = name_in_schema(name, note.validation_alias)\n",
        "and on its own those the harness gives it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-a-caller-cannot-give-shown",
        _HARNESS_TOOLS,
        "        fields[name] = label, private or fields[name][1]\n",
        "        fields[name] = label, private\n",
        "a field that a caller cannot give is not shown as a default",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-renamed-secret",
        _HARNESS_TOOLS,
        "    secret = label != name and hidden(name, value)\n",
        "    secret = False\n",
        "a secret is not shown under a name that does not say so",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-use-up-an-iterator",
        _HARNESS_TOOLS,
        "    made = unwrapped(made)\n",
        "    made = unwrapped(made)\n    to_jsonable(made.value)\n",
        "what can be read only once is left for the tool to read",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-as-a-model-writes-them",
        _HARNESS_TOOLS,
        "        return looked_into(part, room, (*within, id(value)))\n",
        "        return to_jsonable(value) if room.hide else looked_into(part, room, within)\n",
        "a value is shown as the tool gets it, not as its model writes it for others",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-asked-of-the-object",
        _HARNESS_TOOLS,
        "    kind = type(value)\n" "    notes: Any =",
        "    kind: Any = value\n" "    notes: Any =",
        "a client that has an answer to any name is not asked for its fields",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-that-end-the-run",
        _HARNESS_TOOLS,
        "    with contextlib.suppress(Exception):\n" "        part = unwrapped(part)\n",
        "    if True:\n" "        part = unwrapped(part)\n",
        "an object that cannot be looked into is not shown, and the run goes on",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-inside-themselves",
        _HARNESS_TOOLS,
        "(room.hide and part.private) or id(value) in within or",
        "(room.hide and part.private) or",
        "what leads back to where it is is not shown over and over",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-too-long-to-read",
        _HARNESS_TOOLS,
        "_LONGEST_DEFAULT = 10_000\n",
        "_LONGEST_DEFAULT = 1_000_000\n",
        "a default too long for a person or a scanner to read is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-shown-in-part",
        _HARNESS_TOOLS,
        "        if room.left >= 0 and not hidden(key, item):\n",
        "        if not hidden(key, item):\n",
        "nor is a part of it, as if it were all",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-as-deep-as-they-go",
        _HARNESS_TOOLS,
        " or len(within) > room.deepest\n",
        "\n",
        "nor one that is deeper than a gate will look",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-nested-out-of-sight",
        _HARNESS_TOOLS,
        "        room = Room(len(within))\n",
        "        room = Room()\n",
        "but a call cannot hide one from the gate by nesting it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-decimal-as-text",
        _HARNESS_TOOLS,
        "        return near if decimal.Decimal(repr(near)) == value else str(value)\n",
        "        return str(value)\n",
        "a rule can compare an amount that is a Decimal",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-decimal-rounded",
        _HARNESS_TOOLS,
        "        return near if decimal.Decimal(repr(near)) == value else str(value)\n",
        "        return near\n",
        "one that a number in JSON cannot hold is not shown as another",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-enum-by-its-name",
        _HARNESS_TOOLS,
        "        return unwrapped(part._replace(value=value.value))\n",
        "        return part\n",
        "a member of an enum is shown as its value, and by the rules for that",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-private-root",
        _HARNESS_TOOLS,
        '        return unwrapped(Part(value.root, "model", private or kept_back))\n',
        '        return unwrapped(Part(value.root, "model", private))\n',
        "a root model's private field is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-pythons-name-for-a-key",
        _HARNESS_TOOLS,
        "    return name if isinstance(name, str) else json.dumps(name)\n",
        "    return str(name)\n",
        "a key of a mapping is shown as JSON has it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-beyond-the-fields-not-shown",
        _HARNESS_TOOLS,
        'getattr(value, "model_extra", None) or ()',
        "()",
        "a value a model was given beyond its fields is shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-another-item",
        _HARNESS_TOOLS,
        "    if ordered and (items.are_as(items.wrote) or in_their_places(written, items)):\n",
        "    if ordered:\n",
        "an item its model has moved is not shown another one's defaults",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-by-what-is-shown",
        _HARNESS_TOOLS,
        "        looks = (plain(part, Whole(self.most, names)) for names in self.looks)\n",
        "        looks = (plain(part, Room()) for names in self.looks)\n",
        "nor when what tells the two apart is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-as-it-was",
        _HARNESS_TOOLS,
        "                made.append(self.known(Part(coerce(kind, item))))\n",
        "                pass\n",
        "nor one that its class converted, so that it is not found as it was written",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-by-anothers-value",
        _HARNESS_TOOLS,
        "    changed = {(type,), *(name for name, _ in given - full)}\n",
        "    changed = {(type,), *(name for name, _ in given)}\n",
        "a default is not taken for a value that the item gave",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-taken",
        _HARNESS_TOOLS,
        "        free = sorted(spots - taken)[: len(alike[spots])]\n",
        "        free = sorted(spots)[: len(alike[spots])]\n",
        "two items are not shown the same one's defaults",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-the-vaguest-first",
        _HARNESS_TOOLS,
        "    for spots in sorted(filter(None, alike), key=len):\n",
        "    for spots in filter(None, alike):\n",
        "an item that says less does not take the place of one that says more",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-that-agrees-less",
        _HARNESS_TOOLS,
        "    return each_found(best, many) or each_found(says, many) or some_found(best, share=not ordered)\n",
        "    return each_found(best, many) or each_found(says, many) or some_found(says, share=not ordered)\n",
        "an item that could be two of them is the one with the defaults it would have",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-whatever-is-null",
        _HARNESS_TOOLS,
        "            {each for each in values if each in self.holders or each[1] is not None}\n",
        "            {each for each in values if each[1] is not None}\n",
        "a null that an item gives tells it from one that gives none",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-by-a-null-of-no-use",
        _HARNESS_TOOLS,
        "    given = {each for each in wrote if len(each) == 2 and (each in full or each[1] is not None)}\n",
        "    given = {each for each in wrote if len(each) == 2}\n",
        "but not one that a default stood in for",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-shared",
        _HARNESS_TOOLS,
        "        rest = itertools.repeat(min(spots)) if share else ()\n",
        "        rest = itertools.repeat(min(spots))\n",
        "in a list as long as it was, each item is shown one of its own",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-those-left-over",
        _HARNESS_TOOLS,
        "    rest = iter(sorted(items.everyone - {*found.values()}) if ordered else ())\n",
        "    rest = iter(())\n",
        "an item that its list has changed is shown the defaults in its place",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-to-tell",
        _HARNESS_TOOLS,
        "    found = found or found_again(written, items, ordered)\n",
        "    found = found_again(written, items, ordered)\n",
        "an item that can be told by what it gives is not made again: a default may be the next ticket",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-in-order",
        _HARNESS_TOOLS,
        "    if item_names(made.value) or not (made.owner or unordered):\n",
        "    if item_names(made.value):\n",
        "nor is one in a list that is in no class, and so in its place",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-if-converted",
        _HARNESS_TOOLS,
        "    if ordered and (items.are_as(items.wrote) or in_their_places(written, items)):\n",
        "    if ordered and items.are_as(items.wrote):\n",
        "nor one of which a value was converted, if the rest tells it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-for-a-null",
        _HARNESS_TOOLS,
        "            {each for each in values if each in self.holders or each[1] is not None}\n",
        "            set(values)\n",
        "nor one with a null that a default stands in for",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-sorted-list-by-place",
        _HARNESS_TOOLS,
        '            owner = "dataclass" if dataclasses.is_dataclass(value) else "model"\n',
        '            owner = "" if dataclasses.is_dataclass(value) else "model"\n',
        "a list in a dataclass may not be in the order it was written in",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-that-could-be-elsewhere",
        _HARNESS_TOOLS,
        "        len(spots) == len(places) and len({repr(written[n]) for n in places}) == 1\n",
        "        len(spots) >= len(places) and len({repr(written[n]) for n in places}) == 1\n",
        "nor is one that could be elsewhere in its place for certain",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-two-written-differently",
        _HARNESS_TOOLS,
        "        len(spots) == len(places) and len({repr(written[n]) for n in places}) == 1\n",
        "        len(spots) == len(places)\n",
        "nor are two of which no more is known than that they are not alike",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-in-another-place",
        _HARNESS_TOOLS,
        "    return bool(found) and all(n == spot for n, spot in found.items())\n",
        "    return bool(found)\n",
        "and one that is elsewhere for certain is not in its place",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-for-a-name",
        _HARNESS_TOOLS,
        "            {each for each in values if each[0] in self.names and len(each) == 2}\n",
        "            {each for each in values if len(each) == 2}\n",
        "nor is one of which its class has dropped a name made again, if the rest tells it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-for-a-set",
        _HARNESS_TOOLS,
        "    found = found or certain(written, [*map(items.with_all, items.basics)], len(inner))\n",
        "",
        "nor one with a set in it, which has no order",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-some-that-can-be-found",
        _HARNESS_TOOLS,
        "    return found if len(found) == len(could_be) else {}\n",
        "    return found\n",
        "if not each can be found, a value was converted to one that another gives",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-that-was-dropped",
        _HARNESS_TOOLS,
        "    if fewer and any(len(spots) != 1 for spots in could_be):\n",
        "    if fewer and not all(could_be):\n",
        "where two may have become one, each is the only one it can be",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-whatever-the-order",
        _HARNESS_TOOLS,
        "    if spot:\n        yield name, value, spot\n",
        "",
        "[2, 1] is not [1, 2]",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-however-many",
        _HARNESS_TOOLS,
        "        name, value = (*where, len), len(item)\n",
        "        name, value = (*where, len), None\n",
        "nor is [1] the start of [1, 1]",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-true-or-one",
        _HARNESS_TOOLS,
        "    elif isinstance(item, bool):\n        name = (*where, bool)\n",
        "",
        "nor is true 1",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-without-a-name-that-is-gone",
        _HARNESS_TOOLS,
        "        self.wrote = [\n",
        "        there = {name for name, *_ in self.holders}\n        said = [{each for each in values if each[0] in there} for values in said]\n        self.wrote = [\n",
        "a value whose name its class does not keep may be what tells two apart",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-that-is-gone",
        _HARNESS_TOOLS,
        "    lost = {each for each in given if each[0] in elsewhere}\n",
        "    lost = {each for each in given if each[0] in elsewhere or each[0] not in names}\n",
        "though it is not looked for where it cannot be",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-of-another-class",
        _HARNESS_TOOLS,
        "    lost = {each for each in given if each[0] in elsewhere}\n",
        "    lost = set[Any]()\n",
        "a value that its class would not have had makes it one of another class",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-what-it-says-alone",
        _HARNESS_TOOLS,
        "    return each_found(best, many) or each_found(says, many) or some_found(best, share=not ordered)\n",
        "    return each_found(says, many) or some_found(says, share=not ordered)\n",
        "what comes of what an item says tells it apart too",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-a-number-of-anothers",
        _HARNESS_TOOLS,
        "    return each_found(best, many) or each_found(says, many) or some_found(best, share=not ordered)\n",
        "    return each_found(best, many) or some_found(best, share=not ordered)\n",
        "but for a number that was made again, and is another's by now",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-places-in-a-list",
        _HARNESS_TOOLS,
        "            {each for each in values if each[0] in self.names and len(each) == 2}\n",
        "            {each for each in values if each[0] in self.names}\n",
        "a list in a converted item may not be in the order it was written in either",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-by-its-start",
        _HARNESS_TOOLS,
        "        self.left = 2 * (self.left + most)\n",
        "        self.left = 2 * self.left\n",
        "a long list that a call gives is compared to its end",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-however-deep",
        _HARNESS_TOOLS,
        "        self.deepest = math.inf\n",
        "",
        "and one deep down in others is too",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-by-a-short-text",
        _HARNESS_TOOLS,
        "        if not room.hide:\n",
        "        if not room.hide and len(str(item)) < _LONGEST_DEFAULT:\n",
        "and so is a long text",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-after-a-long-one",
        _HARNESS_TOOLS,
        "        return 2 * size <= self.left and super().has(size)\n",
        "        return super().has(size)\n",
        "a default that is too long leaves room for what comes after it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-any-length",
        _HARNESS_TOOLS,
        "        self.left = 2 * (self.left + most)\n",
        "        self.left = 10**9\n",
        "but it is not looked through itself",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-that-tell-nothing",
        _HARNESS_TOOLS,
        "            key: plain(each, room, within) if key in names else _UNSHOWN\n",
        "            key: plain(each, room, within)\n",
        "nor is one that no item gives, unless what they give leaves a doubt",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-the-outermost-names",
        _HARNESS_TOOLS,
        "        given = {key for values in said for name, *_ in values for key in name}\n",
        "        given = {key for values in said for name, *_ in values for key in name[:1]}\n",
        "what an item gives may be deep down in it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-before-what-is-given",
        _HARNESS_TOOLS,
        "        self.looks = (given, None) if whole else (given,)\n",
        "        self.looks = (None,) if whole else (given,)\n",
        "in doubt too, a long default leaves room for what an item gives",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-all-by-what-is-given",
        _HARNESS_TOOLS,
        "    items = Items(given.inner, given.said, whole=True)\n",
        "    items = given\n",
        "and there a default may be what tells two apart",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-empty-object",
        _HARNESS_TOOLS,
        "        for key, each in (item or {dict: None}).items():\n",
        "        for key, each in item.items():\n",
        "an object with nothing in it is not one with a default in it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-without-an-object",
        _HARNESS_TOOLS,
        "        name, value = (*where, dict), True\n",
        "        name, value = (*where, dict), None\n",
        "nor is it none at all",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-secret-or-another",
        _HARNESS_TOOLS,
        '    return plain(Part(secret(value)), room, within) if secret else _ADDRESS.sub("", str(value))\n',
        '    return _ADDRESS.sub("", str(value))\n',
        "two items may differ in a secret only",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-none-because-of-one",
        _HARNESS_TOOLS,
        "        return self.with_any(same) or self.with_any(says), self.with_any(says)\n",
        "        return self.with_any(same), self.with_any(says)\n",
        "an item that another class would take does not make the rest harder to tell",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-any-class",
        _HARNESS_TOOLS,
        "        return {((type,), type(part.value)), *has}\n",
        "        return has\n",
        "and one that a class would have made is an item of that class",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-of-many",
        _HARNESS_TOOLS,
        "                    further[each] = spots & self.holders[each], {}\n",
        "                    further[each] = self.holders[each], {}\n",
        "many items are told apart by all that they give together",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-made-again-for-each",
        _HARNESS_TOOLS,
        "    for n, *others in places_of(items.said).values():\n",
        "    for n, *others in ([n] for n in range(len(written))):\n",
        "two that are written alike are made again once",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-the-first-class",
        _HARNESS_TOOLS,
        "        for own in self.made_again(item):\n",
        "        for own in self.made_again(item)[:1]:\n",
        "and it is of the class that knows its names, not of any that would take it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-one-object-or-another",
        _HARNESS_TOOLS,
        '    return plain(Part(secret(value)), room, within) if secret else _ADDRESS.sub("", str(value))\n',
        "    return plain(Part(secret(value)), room, within) if secret else _UNSHOWN\n",
        "nor is what differs only in an object without a text the same",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-by-an-address",
        _HARNESS_TOOLS,
        '    return plain(Part(secret(value)), room, within) if secret else _ADDRESS.sub("", str(value))\n',
        "    return plain(Part(secret(value)), room, within) if secret else str(value)\n",
        "but where an object is says nothing of it",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-named-tuple-not-shown",
        _HARNESS_TOOLS,
        '        rest = [seen.get(name, "...") for name in names]\n',
        "        rest: list[Any] = []\n",
        "the items a call leaves out of a named tuple are shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-a-shorter-named-tuple",
        _HARNESS_TOOLS,
        "        return [*inner, *[Part(None)] * len(written)][: len(written)]\n",
        "        return inner[: len(written)]\n",
        "a list that becomes a shorter tuple does not end the run",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-of-an-item-that-was-added",
        _HARNESS_TOOLS,
        "inner[len(written) :], strict=False)",
        "inner[len(written) :], strict=True)",
        "nor does one that its model makes longer",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-one-inside-a-secret",
        _HARNESS_TOOLS,
        "        if not part.private and not _SECRET_NAME.search(key):\n",
        "        if not part.private:\n",
        "a default inside something with a secret's name is not shown",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-one-inside-a-private-field",
        _HARNESS_TOOLS,
        "        if not part.private and not _SECRET_NAME.search(key):\n",
        "        if not _SECRET_NAME.search(key):\n",
        "nor is one inside a field that its class keeps private",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-a-named-tuples-secret",
        _HARNESS_TOOLS,
        '        "..." if name and hidden(name, item) else item\n',
        "        item\n",
        "but not one with the name of a secret",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-in-a-sets-own-order",
        _HARNESS_TOOLS,
        "        return sorted(items, key=json.dumps)\n",
        "        return items\n",
        "a set looks the same to a person after a restart",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-show-bytes-as-text",
        _HARNESS_TOOLS,
        " or _UNSHOWN in text or redact_secrets(text) != text\n",
        " or redact_secrets(text) != text\n",
        "what there is no text for, such as an object or a key in bytes, is not shown as a sign",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "defaults-approved-but-converted",
        _HARNESS_TOOLS,
        "            if same(seen, wanted):\n                return kwargs\n",
        "            return kwargs\n",
        "an approved value that its type would convert once more is not used",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-given-that-had-not-changed",
        _HARNESS_TOOLS,
        "if key not in now or not same(now[key], item) or rest > (item is None)",
        "if True",
        "a call is given only the values that differ, as a type may refuse its own default",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-given-to-a-row-that-had-not-changed",
        _HARNESS_TOOLS,
        "    if written is not None and same(now, saw):\n        return written\n",
        "",
        "nor is a row in which none has changed given any, as one may not be shown",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-that-were-not-shown",
        _HARNESS_TOOLS,
        "                if alike(one, two, other, twice, {}):\n",
        "                if True:\n",
        "an approved call does not run without something the person was not shown",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-unchecked",
        _HARNESS_TOOLS,
        "            if again is None or kwargs is None or control is None:\n                continue\n",
        "            if again is None or kwargs is None:\n                continue\n            control = control or {}\n",
        "an approved call whose loss cannot be checked does not run",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-of-another-kind-given",
        _HARNESS_TOOLS,
        "    if not of_one_kind(one, two) or not of_one_kind(other, one):\n",
        "    if not of_one_kind(one, two):\n",
        "an approved value that is of no kind there is by now is not given",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-with-their-number",
        _HARNESS_TOOLS,
        "        and len(its) == len(others or ())\n",
        "",
        "nor is an approved list that is longer or shorter than it is by now",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-refused-for-their-type",
        _HARNESS_TOOLS,
        " is type(default) or isinstance(default, (str, int, float, *_COLLECTIONS))\n",
        " is type(default)\n",
        "a default of another type than its field has does not stop an approved call",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-refused-for-their-form",
        _HARNESS_TOOLS,
        "    if isinstance(two, (str, int, float)):\n",
        "    if False:\n",
        "nor does one that is the text of what its field has",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-in-a-set",
        _HARNESS_TOOLS,
        "        return {json.dumps(plain(Part(item), Room())): item for item in value}\n",
        "        return {}\n",
        "nor without what an item of a set holds",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-in-an-object",
        _HARNESS_TOOLS,
        "    state = object.__getstate__(value)\n",
        "    state = None\n",
        "nor without what an object holds, though its class does not say when two are equal",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-that-are-private",
        _HARNESS_TOOLS,
        "    state = object.__getstate__(value)\n",
        "    state = {name: getattr(value, name) for name in declared(value) or value.__dict__}\n",
        "nor without what an object holds beyond its fields",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-for-being-given",
        _HARNESS_TOOLS,
        '    found.pop("__pydantic_fields_set__", None)\n',
        "    pass\n",
        "that an approved value was given, and is no default by now, does not stop it either",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-that-were-set-by-hand",
        _HARNESS_TOOLS,
        "    return equal(one, two) or not (equal(one, other) or equal(two, again))\n",
        "    return equal(one, two) or not equal(one, other)\n",
        "nor with a value its class made afresh in place of one that was set by hand",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-lost-that-were-made-afresh",
        _HARNESS_TOOLS,
        "    return equal(one, two) or not (equal(one, other) or equal(two, again))\n",
        "    return equal(one, two) or not equal(two, again)\n",
        "nor with the usual one in place of one that was made afresh",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-that-lead-back-to-themselves",
        _HARNESS_TOOLS,
        "    if key in met or one is two is other:\n",
        "    if one is two is other:\n",
        "an object that leads back to itself does not stop an approved call",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-that-cannot-be-compared",
        _HARNESS_TOOLS,
        "            with contextlib.suppress(Exception):  # an object that cannot be compared\n",
        "            if True:\n",
        "one that cannot be compared stops it, and the run goes on",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-of-a-class-that-needs-more",
        _HARNESS_TOOLS,
        "        for more in range(3):\n",
        "        for more in range(1):\n",
        "an approved object is given whole to a class that needs more to go on",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-given-only-once",
        _HARNESS_TOOLS,
        "            trying = given_back(tried, seen, wanted, more)\n",
        "",
        "an approved object's own values are given back once they are found missing",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-true-approved-and-1-by-now",
        _HARNESS_TOOLS,
        "        if same(now, saw):\n",
        "        if now == saw:\n",
        "a default that was `true` when it was approved, and is 1 by now, has changed",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-true-approved-but-converted",
        _HARNESS_TOOLS,
        "            if same(seen, wanted):\n",
        "            if seen == wanted:\n",
        "an approved `true` that its class makes a 1 of is not used",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-true-not-given-for-a-1",
        _HARNESS_TOOLS,
        " or not same(now[key], item) or ",
        " or now[key] != item or ",
        "an approved `true` is given back where the default is 1 by now",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-true-not-given-to-an-object",
        _HARNESS_TOOLS,
        "    if written is not None and same(now, saw):\n",
        "    if written is not None and now == saw:\n",
        "and so it is to an object that the call gives",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "defaults-true-lost-for-a-1",
        _HARNESS_TOOLS,
        "        return same(plain(Part(one), Room()), two)\n",
        "        return bool(plain(Part(one), Room()) == two)\n",
        "an approved call does not run with a 1 for a `true` that the person was not shown",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-schema-true-in-an-object-is-one",
        _HARNESS_TOOLS,
        "        return all(same_booleans(item, b[key]) for key, item in a.items())\n",
        "        return True\n",
        '`{"a": true}` is not `{"a": 1}`, which a schema may allow or an approver have seen',
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    Mutant(
        "harness-schema-true-in-a-list-is-one",
        _HARNESS_TOOLS,
        "        return all(map(same_booleans, a, b))\n",
        "        return True\n",
        "nor is `[true]` `[1]`",
        tests=_TESTS_SCHEMA_LIMITS,
    ),
    # ---------------------------------------- a call the run's time limit cut off
    Mutant(
        "cut-off-call-not-run",
        _HARNESS_LOOP,
        "                cut_off = True\n                begun = self._begun_as(call)\n",
        "                cut_off = True\n                begun = None\n",
        "a call cut off after its tool had started is said to have run, so it is not made twice",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "cut-off-call-never-started",
        _HARNESS_LOOP,
        "        return call if id(call) in self._begun else None\n",
        "        return call\n",
        "a call cut off before its tool had started is said not to have run",
        tests=(*_TESTS_HARNESS, *_TESTS_HARNESS_RESUME),
    ),
    Mutant(
        "cut-off-call-as-written",
        _HARNESS_LOOP,
        "        return call if id(call) in self._begun else None\n",
        "        return made if id(call) in self._begun else None\n",
        "a call cut off is recorded with the arguments it ran with, a hook's change included",
        tests=_TESTS_HARNESS,
    ),
    Mutant(
        "cut-off-call-from-code",
        _HARNESS_LOOP,
        "        except asyncio.CancelledError:\n            begun = self._begun_as(call)\n",
        "        except asyncio.CancelledError:\n            begun = None\n",
        "a call by an interpreter's code, cut off after its tool started, is said to have run",
        tests=_TESTS_HARNESS_INTERPRETER,
    ),
    Mutant(
        "cut-off-call-on-resume",
        _HARNESS_LOOP,
        "        begun = self._begun_as(waiting.call)\n",
        "        begun = None\n",
        "a resumed call cut off after its tool started is said to have run",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "cut-off-answer-not-read",
        _HARNESS_LOOP,
        "        if waiting.kind == DEFERRED and waiting.call.id in self._given:\n",
        "        if False:\n",
        "a deferred call whose answer came too late is not said to have never run",
        tests=_TESTS_HARNESS_RESUME,
    ),
    # --------------------------------------------- a regression, or chance
    Mutant(
        "regression-gate-ignores-chance",
        _REPORTING,
        "for m in beyond_chance(self.p_values, self.alpha) if means[m] < -slack)",
        "for m in self.deltas if means[m] < -slack)",
        "with alpha set, a drop that chance explains is not a regression",
        tests=_TESTS_REGRESSION_GATE,
    ),
    Mutant(
        "regression-gate-tests-for-gains",
        _REPORTING,
        "sign_flip_p_value([-delta for delta in deltas])",
        "sign_flip_p_value(deltas)",
        "the paired gate tests for a drop, not a gain",
        tests=_TESTS_REGRESSION_GATE,
    ),
    Mutant(
        "regression-gate-uncorrected",
        _REPORTING,
        "        if p_values[metric] > alpha / (len(p_values) - len(named)):\n",
        "        if p_values[metric] > alpha:\n",
        "with several metrics an unchanged agent still fails in at most alpha of its runs",
        tests=_TESTS_REGRESSION_GATE,
    ),
    Mutant(
        "regression-gate-judges-one-row",
        _REPORTING,
        "(self.alpha is None and self.regressed_rows)",
        "self.regressed_rows",
        "with alpha set, one row that dropped does not fail the gate",
        tests=_TESTS_REGRESSION_GATE,
    ),
    Mutant(
        "regression-gate-ignores-tolerance",
        _REPORTING,
        "beyond_chance(self.p_values, self.alpha) if means[m] < -slack)",
        "beyond_chance(self.p_values, self.alpha) if means[m] < 0)",
        "a drop within the tolerance passes, however sure it is",
        tests=_TESTS_REGRESSION_GATE,
    ),
    Mutant(
        "regression-gate-that-cannot-fail",
        "adapt_agent/cli/__init__.py",
        "    elif args.fail_on_regression and comparison.cannot_fail:\n",
        "    elif False:\n",
        "a gate with too few rows for any drop to show fails, and says so",
        tests=_TESTS_REGRESSION_GATE,
    ),
    # -------------------------------------------------- pausing and resuming
    Mutant(
        "harness-resume-deferred-result-unchecked",
        _HARNESS_LOOP,
        "return await self._finish(call, tool, self._given[call.id], span, held)",
        "return ToolResultBlock(call.id, str(self._given[call.id])), "
        "self._given[call.id], call, True",
        "a deferred result given on resume goes through the hooks and the result check",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-resume-decision-not-pending-accepted",
        "adapt_agent/harness/resume.py",
        "    unknown = [key for key in decisions if key not in approvals]\n",
        "    unknown: list[Any] = []\n",
        "a decision for a call the run is not waiting on is refused before anything runs",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-checkpoint-call-unanswered",
        _HARNESS_LOOP,
        "        return await self._act_on(response, self._take(response))\n",
        "        message = self._take(response)\n"
        "        await self._save()\n"
        "        return await self._act_on(response, message)\n",
        "a checkpoint is written only where every tool call in the history has its answer",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-resume-approved-call-unchecked",
        _HARNESS_LOOP,
        "checked = await self._verdict(",
        "checked = waiting.decision or await self._verdict(",
        "an approved call is checked by the gate again before it runs on resume",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-defer-without-defer-pauses",
        _HARNESS_LOOP,
        "            agent.approve is DEFER\n            or (\n",
        "            True\n            or (\n",
        "without approve=DEFER, an ask with no approver is refused, never paused",
        tests=_TESTS_HARNESS_RESUME,
    ),
    Mutant(
        "harness-subagent-pauses",
        _HARNESS_LOOP,
        "        return self.parent is None or self.parent.pausable\n",
        "        return True\n",
        "a nested run pauses only where the run above can pause for it: otherwise its asks "
        "are refused and its deferred calls not run",
        tests=(*_TESTS_HARNESS_RESUME, *_TESTS_HARNESS_NESTED_PAUSE),
    ),
    Mutant(
        "harness-nested-ask-waits-without-defer",
        _HARNESS_LOOP,
        "            defer=self.defer,\n",
        "            defer=True,\n",
        "a sub-agent's ask waits for a person only when a run above it defers; else it is refused",
        tests=(*_TESTS_HARNESS_RESUME, *_TESTS_HARNESS_NESTED_PAUSE),
    ),
    Mutant(
        "harness-nested-key-path-ignored",
        "adapt_agent/harness/resume.py",
        "    waiting = {call.key: call.kind for call in reported(state)}\n",
        "    waiting = {call.id: call.kind for call in reported(state)}\n",
        "a decision or result names a nested call by its whole path: a key under another "
        "sub-agent's call, or with a wrong path, is refused before anything runs",
        tests=_TESTS_HARNESS_NESTED_PAUSE,
    ),
    Mutant(
        "harness-nested-resume-answer-unchecked",
        _HARNESS_LOOP,
        "                return await self._ran(\n"
        "                    call, tool, self._sub_resume(waiting, tool, span), span, held\n"
        "                )\n",
        "                answer = await self._sub_resume(waiting, tool, span)\n"
        "                return ToolResultBlock(call.id, answer), answer, call, True\n",
        "a resumed sub-agent's answer passes the parent's after_tool hooks and result check",
        tests=_TESTS_HARNESS_NESTED_PAUSE,
    ),
    Mutant(
        "harness-nested-resume-spend-uncounted",
        _HARNESS_LOOP,
        "            parent=above,\n",
        "            parent=dataclasses.replace(above, spend=Spend(), limits=()),\n",
        "a resumed sub-agent's spend counts in its parent's spend and against its budget",
        tests=_TESTS_HARNESS_NESTED_PAUSE,
    ),
    Mutant(
        "harness-nested-resume-agent-unchecked",
        "adapt_agent/harness/resume.py",
        "            check_agent(tool.agent, each.below.state())\n",
        "            pass\n",
        "a nested paused run is carried on only by agents that could, checked before anything "
        "runs",
        tests=_TESTS_HARNESS_NESTED_PAUSE,
    ),
    Mutant(
        "harness-nested-child-keeps-checkpoints",
        _HARNESS_LOOP,
        "        self.store = agent.checkpoints if parent is None and not self.dry_run else None\n",
        "        self.store = agent.checkpoints\n",
        "a sub-agent's run keeps no checkpoints: its parent's checkpoint holds it when it pauses",
        tests=_TESTS_HARNESS_NESTED_PAUSE,
    ),
    Mutant(
        "harness-filestore-link-followed",
        "adapt_agent/harness/stores.py",
        "        if resolved != path or os.path.commonpath([self._root, resolved]) != self._root:\n",
        "        if False:\n",
        "a FileStore key cannot reach outside the store's directory through a link inside it",
        tests=("tests/test_harness_stores.py",),
    ),
    # A resumed run streamed, a state resumed once, and a session's failed run.
    Mutant(
        "harness-stream-resume-withheld-text-yielded",
        _HARNESS_LOOP,
        "        yield RunFinished(run.public(result))\n",
        "        yield RunFinished(result)\n",
        "a streamed resume ends with the result as a stream shows it, never what the gate withheld",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-session-resumes-another-sessions-checkpoint",
        "adapt_agent/harness/session.py",
        "        if origin_of(checkpoint) != self._digest():\n",
        "        if origin_of(checkpoint) is None:\n",
        "a session carries on only a checkpoint that starts from it as it stands",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-resume-twice-accepted",
        "adapt_agent/harness/resume.py",
        "    if not swap(store, checkpoint_key(run_id), record, taken):\n",
        "    if not (swap(store, checkpoint_key(run_id), record, taken) or True):\n",
        "with a checkpoint store, a paused state is resumed once: a second resume is refused",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-session-resume-twice-accepted",
        "adapt_agent/harness/session.py",
        "        if not swap(self._store, self._key, kept, taken):\n",
        "        if not (swap(self._store, self._key, kept, taken) or True):\n",
        "a session in a store resumes its paused run once, even when the agent keeps no "
        "checkpoints: a session opened from a record the store has moved on from is refused",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-session-taken-up-run-resumed",
        "adapt_agent/harness/session.py",
        "        if record.get(CLAIMED) or kept is None:\n",
        "        if kept is None:\n",
        "a session opened while its paused run is taken up by a resume does not resume it",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-session-resume-not-put-back",
        "adapt_agent/harness/session.py",
        "            if swap(self._store, self._key, self._kept, kept):\n",
        "            if False:\n",
        "a stored session's resume that raises puts its record back, so it stays paused",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-session-save-failure-holds-resumed-run",
        "adapt_agent/harness/session.py",
        "            self._paused = None\n            self._failed = None\n            raise\n",
        "            raise\n",
        "a session whose save fails after a resume lets go of the run it carried on",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-resumed-timeout-verdict-twice",
        _HARNESS_LOOP,
        "        if waiting.kind == APPROVAL and not decided:\n",
        "        if waiting.kind == APPROVAL:\n",
        "a resumed call the time limit cuts off after the gate's check keeps its one verdict",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-filestore-swap-unlocked",
        "adapt_agent/harness/stores.py",
        "        with self._writing():\n            if read(path) != want:\n"
        "                return False\n            write(path, text)\n",
        "        if read(path) != want:\n            return False\n        write(path, text)\n",
        "a put or delete while a file swap compares the record waits for it",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-filestore-put-unlocked",
        "adapt_agent/harness/stores.py",
        "        with self._writing():\n            write(path, text)\n",
        "        write(path, text)\n",
        "a put while a file swap compares the record waits for it",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-filestore-delete-unlocked",
        "adapt_agent/harness/stores.py",
        "        with self._writing(), contextlib.suppress(FileNotFoundError, NotADirectoryError):\n",
        "        with contextlib.suppress(FileNotFoundError, NotADirectoryError):\n",
        "a delete while a file swap compares the record waits for it",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-filestore-lock-not-taken",
        "adapt_agent/harness/stores.py",
        "        fcntl.flock(handle, fcntl.LOCK_EX)\n",
        "        pass\n",
        "a FileStore's writes hold the system's lock, so of two swaps at once one succeeds",
        tests=("tests/test_harness_resume_more.py",),
    ),
    Mutant(
        "harness-filestore-replace-impatient",
        "adapt_agent/harness/stores.py",
        "        patiently(os.replace, temporary, path)\n",
        "        os.replace(temporary, path)\n",
        "where an open file cannot be moved (Windows), a write tries again",
        tests=("tests/test_harness_stores.py",),
    ),
    Mutant(
        "harness-filestore-open-impatient",
        "adapt_agent/harness/stores.py",
        "patiently(os.open, path, os.O_RDONLY",
        "os.open(path, os.O_RDONLY",
        "where an open file cannot be opened again for a moment (Windows), a read tries again",
        tests=("tests/test_harness_stores.py",),
    ),
    Mutant(
        "harness-filestore-unlink-impatient",
        "adapt_agent/harness/stores.py",
        "            patiently(os.unlink, path)\n",
        "            os.unlink(path)\n",
        "where an open file cannot be removed (Windows), a delete tries again",
        tests=("tests/test_harness_stores.py",),
    ),
    Mutant(
        "harness-filestore-patient-everywhere",
        "adapt_agent/harness/stores.py",
        "    if not _SHARING_VIOLATIONS:\n        return action(*args)\n",
        "",
        "only where open files cannot be moved is a refused file operation tried again",
        tests=("tests/test_harness_stores.py",),
    ),
    Mutant(
        "harness-composition-join-unbounded",
        _HARNESS_COMPOSITION,
        "                text = await run.within(text)\n",
        "                text = await text\n",
        "the composition's time limit cuts short an async join",
        tests=("tests/test_harness_composition.py",),
    ),
    Mutant(
        "harness-composition-until-unbounded",
        _HARNESS_COMPOSITION,
        "        held = await run.within(holds(self.until, result.output))\n",
        "        held = await holds(self.until, result.output)\n",
        "the composition's time limit cuts short an async until",
        tests=("tests/test_harness_composition.py",),
    ),
    Mutant(
        "harness-composition-join-after-time",
        _HARNESS_COMPOSITION,
        "            if run.limit() is not None:\n                return _Ending(results, results[-1])\n"
        "            text = join(dict(answers))\n",
        "            text = join(dict(answers))\n",
        "no join function is called once the composition's time is up",
        tests=("tests/test_harness_composition.py",),
    ),
    Mutant(
        "harness-composition-late-not-timeout",
        _HARNESS_COMPOSITION,
        '        if not done:\n            self.stopped = "timeout"\n',
        "        if not done:\n",
        "a join or until cut short by the time limit stops the composition with timeout",
        tests=("tests/test_harness_composition.py",),
    ),
    Mutant(
        "harness-session-state-not-in-gate",
        _HARNESS_LOOP,
        '            "session_state": json_copy(self.state, "the run\'s state"),\n',
        "",
        "the gate's checks in a session's run see its state, so a policy rule can read it",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-session-state-shared-with-gate",
        _HARNESS_LOOP,
        'json_copy(self.state, "the run\'s state")',
        "self.state",
        "the gate's checks get a copy of the run's state, holding only what JSON can (never deps)",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-subagent-state-unshared",
        _HARNESS_LOOP,
        '            span_id=getattr(span, "span_id", None),\n            state=self.state,\n',
        '            span_id=getattr(span, "span_id", None),\n',
        "a sub-agent's checks and tools see its parent's state, so the parent's rules hold there",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-fork-cuts-call-from-answer",
        "adapt_agent/harness/session.py",
        "            if unanswered:\n",
        "            if False:\n",
        "a fork is refused at a point that would leave a tool call without its answer",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-fork-forgets-hidden",
        "adapt_agent/harness/session.py",
        "            restore(copies, to_marks(kept))  # the marks are on the originals, by identity\n",
        "",
        "a fork's stream goes on leaving out what the gate withheld from the conversation",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-fork-taint-dropped",
        "adapt_agent/harness/session.py",
        "            fork._taint = self._taint  # never lower than the conversation it was cut from\n",
        "",
        "a fork starts with the taint of the conversation it was cut from",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-session-save-failure-moves-on",
        "adapt_agent/harness/session.py",
        "            self._put(self._data(tuple(result.messages), carried, state, paused), result)\n",
        "            with contextlib.suppress(SessionSaveError):\n"
        "                self._put(\n"
        "                    self._data(tuple(result.messages), carried, state, paused), result\n"
        "                )\n",
        "a session in a store moves on only once its store holds the run",
        tests=("tests/test_harness_session_stores.py",),
    ),
    Mutant(
        "harness-before-run-unscreened",
        _HARNESS_LOOP,
        '        if self.hooks["before_run"]:\n'
        "            # Before the input check, so the gate screens the input that is sent.\n"
        "            try:\n"
        "                input_data = await self._by_deadline(\n"
        "                    run_before_run(\n"
        '                        self.hooks["before_run"], self._run_hook_ctx(history), input_data\n'
        "                    )\n"
        "                )\n"
        "            except _DeadlineReached:\n"
        "                # Nothing new has passed the gate, so nothing is added.\n"
        "                self.messages = list(history)\n"
        '                return "", "timeout"\n'
        "        await self.gate.areview_input(\n"
        "            screened_input(history, input_data), state=self._state(0, history)\n"
        "        )\n",
        "        await self.gate.areview_input(\n"
        "            screened_input(history, input_data), state=self._state(0, history)\n"
        "        )\n"
        '        if self.hooks["before_run"]:\n'
        "            input_data = await run_before_run(\n"
        '                self.hooks["before_run"], self._run_hook_ctx(history), input_data\n'
        "            )\n",
        "the gate's input check screens the input a before_run hook returned",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-before-run-input-shared",
        "adapt_agent/harness/hooks.py",
        "answer = await settle(hook.before_run(ctx, copy.deepcopy(input_data)))",
        "answer = await settle(hook.before_run(ctx, input_data))",
        "a before_run hook is given a copy of the input",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-after-run-result-shared",
        "adapt_agent/harness/hooks.py",
        "answer = await settle(hook.after_run(ctx, copy.deepcopy(result)))",
        "answer = await settle(hook.after_run(ctx, result))",
        "an after_run hook is given a copy of the result, so it cannot change it",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-after-run-sees-withheld",
        _HARNESS_LOOP,
        "        shown = self.public(result)\n        for provider in providers:",
        "        shown = result\n        for provider in providers:",
        "after_run is given the public result, never what the gate kept from view",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-provider-text-unscreened",
        _HARNESS_LOOP,
        "await self.gate.areview_input(provided, state=self._state(0, history))",
        "await " + _ANO_OP + "provided, state=self._state(0, history))",
        "a context provider's text passes the gate's input check before the model sees it",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-provider-text-untainted",
        _HARNESS_LOOP,
        "            if provider.untrusted:\n                self.taint.read(provider.name)\n",
        "",
        "an untrusted provider's text, preloaded notes included, taints the run from its start",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-memory-recall-trusted",
        "adapt_agent/harness/memory.py",
        "            untrusted=True,\n",
        "            untrusted=False,\n",
        "a recalled note taints the run once the gate's result check passes it, a note "
        "recalled from a store included, whichever process wrote it",
        tests=(*_TESTS_HARNESS_MEMORY, "tests/test_harness_memory_store.py"),
    ),
    Mutant(
        "harness-memory-scope-ignored",
        "adapt_agent/harness/memory.py",
        'if metadata.get("scope") != scope or not isinstance(item.get("value"), str):',
        'if not isinstance(item.get("value"), str):',
        "a memory recalls and preloads only the notes of the run's own scope",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    Mutant(
        "harness-subagent-provider-untrusted-ignored",
        "adapt_agent/harness/subagents.py",
        "        if any(provider.untrusted for provider in each.context_providers):\n"
        "            return True\n",
        "",
        "a sub-agent with an untrusted context provider counts as reading untrusted content",
        tests=_TESTS_HARNESS_MEMORY,
    ),
    # A memory kept in a store.
    Mutant(
        "harness-memory-store-scope-crossed",
        "adapt_agent/harness/memory.py",
        "for key in store.keys(scope_prefix(scope)):",
        "for key in store.keys(STORE_PREFIX):",
        "a memory in a store reads, recalls and drops only the notes of the run's own scope",
        extra=(('if is_note(record) and record["scope"] == scope:', "if is_note(record):"),),
        tests=("tests/test_harness_memory_store.py",),
    ),
    Mutant(
        "harness-memory-preload-trusted",
        "adapt_agent/harness/memory.py",
        "    untrusted = True\n",
        "    untrusted = False\n",
        "notes a memory preloads, from a store or a MemorySystem, taint the run from its start",
        tests=("tests/test_harness_memory_store.py",),
    ),
    # Where M6 and M7's second wave meets: a nested pause and a stored composition resume once.
    Mutant(
        "harness-nested-resume-taken-up-below",
        _HARNESS_LOOP,
        "    store = agent.checkpoints if parent is None else None\n",
        "    store = agent.checkpoints\n",
        "a sub-agent's paused run is carried on with its parent's, which was taken up once; "
        "the sub-agent's own checkpoint store, which keeps nothing of it, is not asked",
        tests=("tests/test_harness_integration.py",),
    ),
    Mutant(
        "harness-composition-resume-twice-accepted",
        _HARNESS_COMPOSITION,
        "            resumed.record = await on_worker_thread("
        "claim, self.checkpoints, resumed.record)\n",
        "            resumed.record = dict(resumed.record)\n",
        "a composition kept in a store is resumed from a paused state once: a second resume "
        "is refused before anything runs",
        tests=("tests/test_harness_integration.py", *_TESTS_HARNESS_COMPOSITION_PAUSE),
    ),
    # Where M6 and M7 meet: state through a pause, paused sessions, shared steps, resumed hooks.
    Mutant(
        "harness-checkpoint-state-dropped",
        _HARNESS_LOOP,
        "                stretch=self.stretch,\n                state=self.state,\n",
        "                stretch=self.stretch,\n",
        "a checkpoint keeps the run's state, so a resumed run's policy rules read it",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-resume-state-dropped",
        _HARNESS_LOOP,
        "        state=restored.state if run_state is None else run_state,\n",
        "        state=run_state,\n",
        "a resumed run carries on with the state its checkpoint kept",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-session-pause-skipped",
        "adapt_agent/harness/session.py",
        "        if self._paused is not None:\n            names = ",
        "        if False:\n            names = ",
        "a session takes no new input while a run of it waits for a person",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-session-resume-state-ignored",
        "adapt_agent/harness/session.py",
        "                        sync_model=True,\n"
        "                        deps=deps,\n"
        "                        run_state=working,\n",
        "                        sync_model=True,\n                        deps=deps,\n",
        "a session's resumed run is checked against the session's state as it is now",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-composition-state-unshared",
        _HARNESS_COMPOSITION,
        "            state=self.state,\n        )",
        "        )",
        "a composition's steps share one run state, which their policy rules read",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-after-run-sees-pause",
        _HARNESS_LOOP,
        "            if checkpoint is None:\n                await self._after_run(result)\n",
        "            if True:\n                await self._after_run(result)\n",
        "after_run sees the result a run ends with, once: never a paused run's",
        tests=_TESTS_HARNESS_MEET,
    ),
    Mutant(
        "harness-dry-run-tools-run",
        _HARNESS_LOOP,
        "        if self.dry_run and not runs_dry(tool):\n",
        "        if False:\n",
        "a dry run runs no tool that may change something",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "harness-dry-run-deferred-read-only-runs",
        _HARNESS_LOOP,
        "(tool.read_only and not tool.deferred)",
        "tool.read_only",
        "a dry run lists a deferred tool's call, read_only or not, and never pauses",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "harness-dry-run-asks-a-person",
        _HARNESS_LOOP,
        "        if asks and self.dry_run:\n",
        "        if False:\n",
        "a dry run asks nobody to approve a call it will not make",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "harness-dry-run-sub-agent-runs",
        _HARNESS_LOOP,
        "self.dry_run = dry_run or (parent is not None and parent.dry_run)",
        "self.dry_run = dry_run",
        "a sub-agent of a dry run is a dry run too",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "harness-dry-run-untainted",
        _HARNESS_LOOP,
        "        if tool.untrusted:\n            self.taint.read(call.name)\n        text =",
        "        text =",
        "a dry run's policy verdicts match a real run's once it would be tainted",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "harness-dry-run-logged",
        _HARNESS_LOOP,
        "self.log = None if self.dry_run else agent.run_log",
        "self.log = agent.run_log",
        "a dry run is not logged, where it would be harvested as calls that ran",
        tests=_TESTS_HARNESS_DRY_RUN,
    ),
    Mutant(
        "gate-shared-report-only-dropped",
        "adapt_agent/integrations/_common.py",
        "if not block_on_violation and gate.block_on_violation:",
        "if False:",
        "block_on_violation=False beside a gate that blocks is refused, not ignored",
        tests=("tests/test_bindings_hardening.py",),
    ),
    Mutant(
        "hook-langgraph-model-input",
        "adapt_agent/integrations/langgraph.py",
        "threats = review_history(",
        "threats = " + _NO_OP,
        "the LangGraph model-call middleware screens the request",
        tests=_TESTS_LANGGRAPH,
    ),
    Mutant(
        "hook-langgraph-model-output",
        "adapt_agent/integrations/langgraph.py",
        "threats = self.controls.review_output(response)",
        "threats = []",
        "the LangGraph model-call middleware screens the response",
        tests=_TESTS_LANGGRAPH,
    ),
    Mutant(
        "hook-langgraph-tool-call",
        "adapt_agent/integrations/langgraph.py",
        'decision = self.gate.check_tool_call(call["name"], call.get("args"), state=state)',
        "decision = " + _ALLOW_TOOL + 'call["name"], call.get("args"), state=state)',
        "the LangGraph tool middleware screens every tool call",
        tests=_TESTS_LANGGRAPH,
    ),
    Mutant(
        "hook-langgraph-tool-result",
        "adapt_agent/integrations/langgraph.py",
        "decision = self.gate.check_tool_result(name, content, state=state)",
        'decision = self.gate.check_tool_result(name, "", state=state)',
        "the LangGraph tool middleware screens every tool result",
        tests=_TESTS_LANGGRAPH,
    ),
    Mutant(
        "langgraph-approval-shared-task",
        "adapt_agent/integrations/langgraph.py",
        "                    alone = len(calls) == 1\n",
        "                    alone = True\n",
        "nobody is asked about a call whose approval could reach another call",
        tests=_TESTS_LANGGRAPH_APPROVALS,
    ),
    Mutant(
        "langgraph-approval-unplaced-call",
        "adapt_agent/integrations/langgraph.py",
        "                calls = calls_of_task(request, task_config())\n",
        "                calls = calls_of_task(request, task_config()) or [request.tool_call]\n",
        "a call that may differ when its task runs again is blocked, not asked about",
        tests=_TESTS_LANGGRAPH_APPROVALS,
    ),
    Mutant(
        "langgraph-approval-any-send",
        "adapt_agent/integrations/langgraph.py",
        "        return read(_SENDS_CHANNEL)[path[1]].arg\n",
        "        return [request.tool_call]\n",
        "a Send of several calls is not taken for one of a single call",
        tests=_TESTS_LANGGRAPH_APPROVALS,
    ),
    Mutant(
        "langgraph-approval-call-made-in-task",
        "adapt_agent/integrations/langgraph.py",
        "        return {name: channel_value(read, name) for name in names}\n",
        "        return request.state\n",
        "a call the node got from the model itself is not taken for one of an earlier step",
        tests=_TESTS_LANGGRAPH_APPROVALS,
    ),
    Mutant(
        "langgraph-approval-answer-for-another",
        "adapt_agent/integrations/langgraph.py",
        '        if body.get("tool_call_id", call.get("id")) != call.get("id"):\n',
        "        if False:\n",
        "an answer that names another call does not release this one",
        tests=_TESTS_LANGGRAPH_APPROVALS,
    ),
    Mutant(
        "adapter-crewai-akickoff",
        "adapt_agent/adapters/crewai/__init__.py",
        'async_run_method_names = ("akickoff", "kickoff_async", "kickoff", "run")',
        'async_run_method_names = ("kickoff_async", "kickoff", "run")',
        "the CrewAI adapter drives native akickoff",
        tests=_TESTS_CREWAI,
    ),
    Mutant(
        "hook-openai-tool-call",
        "adapt_agent/integrations/openai_agents.py",
        "self.call_decision, name, ctx.tool_arguments, ctx",
        'self.call_decision, name, "{}", ctx',
        "the OpenAI tool-input guardrail screens the arguments",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-tool-result",
        "adapt_agent/integrations/openai_agents.py",
        "self.result_decision, ctx.tool_name, data.output, ctx",
        'self.result_decision, ctx.tool_name, "", ctx',
        "the OpenAI tool-output guardrail screens the result",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-stream",
        "adapt_agent/integrations/openai_agents.py",
        "found = self.gate.scan_output(texts)",
        "found = []",
        "a governed OpenAI stream screens its text",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-model-input",
        "adapt_agent/integrations/openai_agents.py",
        "threats = filter_gate.scan_input(items)",
        "threats = []",
        "the OpenAI model-input filter screens every model call",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-any-type",
        "adapt_agent/integrations/openai_agents.py",
        "        if is_governed_tool(tool, result=False, controls=self.controls):\n"
        "            return\n",
        "        if not isinstance(tool, self.agents.FunctionTool) or is_governed_tool(\n"
        "            tool, result=False, controls=self.controls\n"
        "        ):\n"
        "            return\n",
        "a tool that an OpenAI sandbox agent makes for the run is judged, whatever its type",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-always-approved",
        "adapt_agent/integrations/openai_agents.py",
        "        if decision.resolve(approvals_supported=self.approvals and answered) == BLOCK:",
        "        if False:",
        "an OpenAI shell, patch or custom tool stays under the gate after 'always approve'",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-changed-state",
        "adapt_agent/integrations/openai_agents.py",
        "if state is None or not same_state(state, tool_state(call.context)):",
        "if state is None:",
        "an earlier verdict on an OpenAI call is not reused once the state has changed",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-raise-mode",
        "adapt_agent/integrations/openai_agents.py",
        "        if refused:\n            raise_if_refused(refused.pop())\n",
        "",
        "in 'raise' mode, a call refused where the OpenAI tool runs ends the run",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-patch-operations",
        "adapt_agent/integrations/openai_agents.py",
        "            return list(read(arguments)) or [arguments]\n",
        "            return [arguments]\n",
        "a rule sees the path of each file an OpenAI sandbox patch touches",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-run-context",
        "adapt_agent/integrations/openai_agents.py",
        " if f.name not in _NOT_ARGUMENTS]",
        "]",
        "an OpenAI patch is judged without the application's run context",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-openai-call-unanswered",
        "adapt_agent/integrations/openai_agents.py",
        "answered = not call.id or is_approved(context, tool_name, call.id)",
        "answered = True",
        "an OpenAI call that needs approval only by the time it runs is refused",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "adapter-openai-resume-becomes-new-run",
        "adapt_agent/adapters/openai_agents/__init__.py",
        "if is_run_state(inner) or is_input_items(inner):",
        "if False:",
        "a RunState resume is passed through, not turned into a new prompt",
        tests=_TESTS_OPENAI,
    ),
    Mutant(
        "hook-google-adk-tool-call",
        "adapt_agent/integrations/google_adk.py",
        "                if decision.blocked:\n"
        "                    raise SecurityBlockedError(decision.reason, list(decision.threats))",
        "                if False:\n"
        "                    raise SecurityBlockedError(decision.reason, list(decision.threats))",
        "a blocked ADK tool call does not run",
        tests=_TESTS_ADK,
    ),
    Mutant(
        "hook-google-adk-tool-result",
        "adapt_agent/integrations/google_adk.py",
        "                if decision.blocked:\n"
        "                    raise SecurityBlockedError(\n"
        '                        f"Tool result from {name!r} withheld',
        "                if False:\n"
        "                    raise SecurityBlockedError(\n"
        '                        f"Tool result from {name!r} withheld',
        "a blocked ADK tool result is replaced",
        tests=_TESTS_ADK,
    ),
    Mutant(
        "hook-google-adk-ask-confirmed",
        "adapt_agent/integrations/google_adk.py",
        'if getattr(confirmation, "confirmed", False) is True:',
        "if True:",
        "an ADK ask runs only on a human confirmation",
        tests=_TESTS_ADK,
    ),
    Mutant(
        "hook-google-adk-stream-aggregate",
        "adapt_agent/integrations/google_adk.py",
        "stream.text += text_of(",
        "stream.text = text_of(",
        "an ADK stream is screened as a whole, not chunk by chunk",
        tests=_TESTS_ADK,
    ),
    Mutant(
        "hook-agent-framework-tool-call",
        "adapt_agent/integrations/agent_framework.py",
        "resolved.check_tool_call, name, arguments, state=state",
        _ALLOW_TOOL[:-1] + ", name, arguments, state=state",
        "the MAF function middleware screens every tool call",
        tests=_TESTS_MAF,
    ),
    Mutant(
        "hook-agent-framework-tool-result",
        "adapt_agent/integrations/agent_framework.py",
        "if result_decision.blocked:",
        "if False:",
        "a blocked MAF tool result is withheld",
        tests=_TESTS_MAF,
    ),
    Mutant(
        "hook-agent-framework-chat-input",
        "adapt_agent/integrations/agent_framework.py",
        "threats = await on_worker_thread(scan_history, model_gate, screened, seen)",
        "threats = []",
        "the MAF chat middleware screens every model call",
        tests=_TESTS_MAF,
    ),
    Mutant(
        "hook-agent-framework-stream-unbuffered",
        "adapt_agent/integrations/agent_framework.py",
        "context.stream_buffer_updates = True",
        "context.stream_buffer_updates = False",
        "a MAF stream is held until screened",
        tests=_TESTS_MAF,
    ),
    Mutant(
        "hook-agent-framework-output-tool-requests",
        "adapt_agent/integrations/agent_framework.py",
        "        if result.type in _TOOL_REQUEST_KINDS:\n            return []",
        "        if False:\n            return []",
        "output screening leaves tool requests to the tool seam",
        tests=_TESTS_MAF,
    ),
    # --------------------------------------------------- optimizer and evals
    Mutant(
        "opt-agent-given-the-row",
        "adapt_agent/optimization/evaluation.py",
        '"""One call to the agent, within ``timeout`` when one is set."""\n        payload = own_copy(payload)\n',
        '"""One call to the agent, within ``timeout`` when one is set."""\n',
        "an agent cannot write its answer into the dataset",
        tests=_TESTS_DATASET_KEPT,
    ),
    Mutant(
        "opt-async-agent-given-the-row",
        "adapt_agent/optimization/evaluation.py",
        '"""One awaited call to the agent, within ``timeout`` when one is set."""\n        payload = own_copy(payload)\n',
        '"""One awaited call to the agent, within ``timeout`` when one is set."""\n',
        "nor can an async agent",
        tests=_TESTS_DATASET_KEPT,
    ),
    Mutant(
        "opt-copy-half-made",
        "adapt_agent/optimization/evaluation.py",
        "        while len(copies) > before:  # what a copy that failed has left behind\n            copies.popitem()\n",
        "",
        "an object that cannot be copied is passed on itself, each time it is met",
        tests=_TESTS_DATASET_KEPT,
    ),
    Mutant(
        "opt-copy-in-circles",
        "adapt_agent/optimization/evaluation.py",
        "    if id(value) in copies:\n        return copies[id(value)]\n",
        "",
        "a payload that holds itself is copied once",
        tests=_TESTS_DATASET_KEPT,
    ),
    Mutant(
        "opt-copy-too-deep",
        "adapt_agent/optimization/evaluation.py",
        "except RecursionError:  # nested too deep to walk",
        "except ZeroDivisionError:",
        "a payload nested too deep to copy still reaches the agent",
        tests=_TESTS_DATASET_KEPT,
    ),
    Mutant(
        "opt-number-next-to-final",
        _NUMBERS,
        'if is_next and marker[0].lower() != "final":',
        "if is_next:",
        "the 2 of the final price for 2 nights is not the price",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-first-in-sentence",
        _NUMBERS,
        "        if _GIVES_RE.search(text, since, numbers[at].start):\n",
        "        if True:\n",
        "the 3 in a total for the 3 items is not the total",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-in-passing",
        _NUMBERS,
        "        if _PASSING_RE.search(text, max(0, number.start - _NEAR), number.start) is None:\n",
        "        if True:\n",
        "a year or a count behind the answer is not the answer",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-in-brackets",
        _NUMBERS,
        'without = _BRACKETS_RE.sub(" ", text)',
        "without = text",
        "nor is one in brackets before it",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-operand",
        _NUMBERS,
        "            has_result = False\n",
        "            has_result = True\n",
        "a calculation without a result gives no answer",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-first-operand",
        _NUMBERS,
        "    return numbers[at] if has_result else None\n",
        "    return numbers[0] if has_result else None\n",
        "the result of a calculation counts, not where it began",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-box-ignored",
        _NUMBERS,
        "return in_a_box(text, numbers) or by_a_marker(text, numbers) or last",
        "return by_a_marker(text, numbers) or last",
        "a boxed answer comes before every other",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-answer-ignored",
        _NUMBERS,
        "markers = list(_ANSWER_RE.finditer(text))[: -_TRIED - 1 : -1]",
        "markers: list[re.Match[str]] = []",
        "what is called the answer comes before a later total or check",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-step-for-answer",
        _NUMBERS,
        "            if closing and numbers and numbers[-1].start > closing.start():\n",
        "            if False:\n",
        "a sum that a conclusion follows is a step on the way",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-million-ignored",
        _NUMBERS,
        "return bare * times_of(match), bare",
        "return bare, bare",
        "1.5 million is not 1.5 billion",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-currency-short",
        _NUMBERS,
        'if short in _ALWAYS_SHORT or (short and (match["money"] or match["owed"])):',
        "if short:",
        "0.1 M is a concentration and 5 m a length",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-power-ignored",
        _NUMBERS,
        'bare = bare ** int(match["power"] or 1)',
        'bare = bare ** int(match["power"] and 1 or 1)',
        "10^6 is a million, not 10",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-power-fails",
        _NUMBERS,
        "except (OverflowError, ZeroDivisionError):",
        "except ZeroDivisionError:",
        "a power beyond every float is no crash",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-sign-before-money",
        _NUMBERS,
        'if "-" in (match["sign"], match["inner"]) or',
        'if match["inner"] == "-" or',
        "a debt is not a credit",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-minus-in-words",
        _NUMBERS,
        'word.endswith(("minus ", "negative "))',
        "False",
        "minus 5 is not 5",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-any-minus",
        _NUMBERS,
        "        _MINUS_RE.search(text, max(0, start - _NEAR), start) is not None\n",
        "        True\n",
        "10 minus 5 has no -5 in it",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-zero-thousands",
        _NUMBERS,
        'groups[0].strip("0") != ""',
        'groups[0] != ""',
        "0,125 is an eighth, not 125",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-part-of-fraction",
        _NUMBERS,
        'return value, value if match["slash"] == "⁄" else float(over)',
        "return value, float(over)",
        "a third does not pass for 1",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-divided-by-zero",
        _NUMBERS,
        "if over is None or under is None or not float(under):",
        "if over is None or under is None:",
        "1/0 is no crash",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-of-a-name",
        _NUMBERS,
        "        elif not is_name(text, number):\n",
        "        else:\n",
        "the 2 of CO2 is no quantity",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-of-an-item",
        _NUMBERS,
        "number.value in (1, items + 1)",
        "True",
        "an answer at the start of a line is not a list's number",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-number-without-magnitude",
        "adapt_agent/optimization/metrics.py",
        "for worth in (number.value, number.bare)]",
        "for worth in (number.value,)]",
        "a reference may count in millions",
        tests=_TESTS_NUMBERS,
    ),
    Mutant(
        "opt-empty-mapping",
        "adapt_agent/optimization/extractors.py",
        'return "" if is_empty_result(value) and not says_it_elsewhere(value) else None',
        "return None",
        "an agent's result without an answer is not graded on its tool calls",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-beside-calls",
        "adapt_agent/optimization/extractors.py",
        '        or "tool_calls" in value\n',
        "",
        "tool calls beside an empty answer make it an agent's result",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-output",
        "adapt_agent/optimization/extractors.py",
        "        or any(key in _OUTPUT_KEYS for key in keys)\n",
        "",
        "an empty output is no answer, whatever stands beside it",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-governed",
        "adapt_agent/optimization/extractors.py",
        "        or getattr(value, _GOVERNED_ENVELOPE_MARKER, False) is True\n",
        "",
        "nor is a governed run's empty result",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-single",
        "adapt_agent/optimization/extractors.py",
        "        len(value) == 1\n        or",
        "        False\n        or",
        "nor an empty field that is all there is",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-calls-alone",
        "adapt_agent/optimization/extractors.py",
        'return "tool_calls" in value and _RUN_KEYS.issuperset(value)',
        "return False",
        "calls alone are no answer",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-record",
        "adapt_agent/optimization/extractors.py",
        'return "tool_calls" in value and _RUN_KEYS.issuperset(value)',
        'return "tool_calls" in value',
        "a record beside its calls is one",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-message",
        "adapt_agent/optimization/extractors.py",
        '    ("silent_turn", is_silent_turn, lambda value: ""),\n',
        "",
        "a message that only calls a tool is not graded on its arguments",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-own-object",
        "adapt_agent/optimization/extractors.py",
        '    ("own_result", is_own_result, unwrap_own_result),\n',
        "",
        "what a tool returned is not what the agent said, in a dataclass too",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-refusal",
        "adapt_agent/optimization/extractors.py",
        'return bool(get(message, "refusal") or get(message, "audio"))',
        "return False",
        "a refusal is an answer",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-dumped-message",
        "adapt_agent/optimization/extractors.py",
        'if not any(key in item for key in ("content", "parts", "tool_calls")):',
        'if not any(key in item for key in ("content", "parts")):',
        "a message dumped without its empty fields is still the last turn",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-paused-run",
        "adapt_agent/optimization/extractors.py",
        'return "" if value.final_output is None else value.final_output',
        "return value.final_output",
        "a run that waits for an approval has no answer yet",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-none",
        "adapt_agent/optimization/extractors.py",
        '    return "" if output is None else output\n',
        "    return output\n",
        "an agent that returned nothing gave no answer",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-microsoft",
        "adapt_agent/optimization/extractors.py",
        'if is_sequence(messages) and all(getattr(message, "text", None) == "" for message in messages):',
        "if False:",
        "a response of tool calls alone has no text",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-gemini",
        "adapt_agent/optimization/extractors.py",
        "if role is None and not isinstance(value, Mapping) and is_content_parts(value):",
        "if False:",
        "nor has Gemini's, which gives no role",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-structured",
        "adapt_agent/optimization/extractors.py",
        "for _, predicate, unwrap in specific_extractors(for_text):",
        "for _, predicate, unwrap in specific_extractors(True):",
        "a structured check gets the whole result",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-empty-before-own-extractor",
        "adapt_agent/optimization/extractors.py",
        "            *_CUSTOM_EXTRACTORS,\n            *(_TEXT_EXTRACTORS if for_text else ()),\n",
        "            *(_TEXT_EXTRACTORS if for_text else ()),\n            *_CUSTOM_EXTRACTORS,\n",
        "an extractor of one's own is asked first",
        tests=_TESTS_EMPTY_ANSWERS,
    ),
    Mutant(
        "opt-judge-cache-shared",
        _JUDGE,
        "        if self.cache is not None and not says_its_model(self.complete):\n",
        "        if False:\n",
        "a function is not handed the grades of another",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-judge-cache-file-unnamed",
        _JUDGE,
        "if cache is not None and cache.path is not None and not says_its_model(self.complete):",
        "if False:",
        "grades kept in a file need the name of their judge",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-judge-cache-default-name",
        _JUDGE,
        "return complete.model != complete.name  # the default, which all of them have",
        "return True",
        "the name every wrapped function has is none",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-judge-cache-method",
        _JUDGE,
        "if known is judge or (isinstance(judge, MethodType) and known == judge):",
        "if known is judge:",
        "a client's method is the same judge each time it is given",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-judge-cache-across-runs",
        _JUDGE,
        "        self._id = uuid.uuid4().hex\n",
        '        self._id = ""\n',
        "a judge without a name does not reach the next run",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-judge-cache-echo",
        _JUDGE,
        '        if name == "echo":  # which says nothing but its template\n',
        "        if False:\n",
        "two echo judges with other templates give other grades",
        tests=_TESTS_JUDGE_NAMES,
    ),
    Mutant(
        "opt-agent-failure-transient",
        "adapt_agent/optimization/evaluation.py",
        "        return is_infrastructure_error(exc)\n\n    def _should_retry_agent",
        "        return True\n\n    def _should_retry_agent",
        "an agent's own exception is not excused as transient",
        tests=_TESTS_OPTIMIZER,
    ),
    Mutant(
        "opt-judge-nonfinite",
        _JUDGE,
        '    if not math.isfinite(value):\n        return None, "non_finite"',
        '    if False:\n        return None, "non_finite"',
        "a NaN or inf judge score is rejected",
        tests=_TESTS_OPTIMIZER,
    ),
    Mutant(
        "opt-claude-tools-widened",
        "adapt_agent/optimization/introspection/claude_agent.py",
        "        if added:\n            raise ValueError(",
        "        if False:\n            raise ValueError(",
        "an optimizer can only narrow allowed_tools",
        tests=_TESTS_OPTIMIZER,
    ),
    Mutant(
        "opt-claude-permission-mode-writable",
        "adapt_agent/optimization/introspection/claude_agent.py",
        "            read_only(\n                obj,\n" '                "permission_mode",',
        "            (lambda o, a, n, k, c, note: bind_attr(o, a, n, k, component=c))(\n"
        "                obj,\n"
        '                "permission_mode",',
        "an optimizer can never write permission_mode",
        tests=_TESTS_OPTIMIZER,
    ),
    Mutant(
        "opt-runner-delegation-skipped",
        "adapt_agent/optimization/runners.py",
        "    delegated = delegated_runner(agent, output_extractor)\n",
        "    delegated = None\n",
        "framework agents are driven through their own runner, not a probed method",
        tests=_TESTS_OPTIMIZER,
    ),
    # ------------------------------------------------------- 0.7.0, second round
    Mutant(
        "defense-normalized-length-uncapped",
        _DEFENSE,
        "        elif not nfkc_length_exceeds(\n"
        "            input_text, expansion_limit(input_text, self.max_content_length)\n"
        "        ):\n"
        "            return None",
        "        elif True:\n            return None",
        "input that expands past the cap once normalized is refused",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-classifier-fails-open",
        _DEFENSE,
        '        return _Finding(CLASSIFIER_ERROR, type(exc).__name__, "text")',
        "        return _CLEAN",
        "a classifier that raises or times out blocks the input",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-classifier-timeout-ignored",
        _DEFENSE,
        "        if not finished.wait(max(0.0, give_up - time.monotonic())):",
        "        if not finished.wait():",
        "a slow classifier is abandoned at classifier_timeout",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-default-blocks-on-hints",
        _DEFENSE,
        "        min_confidence: str = HIGH,",
        "        min_confidence: str = LOW,",
        "low-confidence findings are advisories by default, not blocks",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-revision-not-bumped",
        _DEFENSE,
        "            self._attack_patterns_tuple.append((pattern, normalize(pattern)))\n"
        "            self.revision += 1",
        "            self._attack_patterns_tuple.append((pattern, normalize(pattern)))",
        "adding an attack pattern changes the detector's revision",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-revision-not-bumped",
        _FIREWALL,
        "            self._blocked_patterns.append(compiled.compiled)\n            self.revision += 1",
        "            self._blocked_patterns.append(compiled.compiled)",
        "adding a blocked pattern changes the firewall's revision",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-normalized-length-uncapped",
        _FIREWALL,
        "            if not content.isascii() and nfkc_length_exceeds(",
        "            if False and nfkc_length_exceeds(",
        "content that expands past the cap once normalized is refused",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "text-two-letter-words-not-folded",
        _TEXT,
        "_MIN_WHOLE_WORD_FOLD = 2",
        "_MIN_WHOLE_WORD_FOLD = 3",
        "a two-letter word written in look-alike letters is folded",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "gate-nested-result-objects-unread",
        _GATE,
        "            elif self.deep:\n                self.walk(inner, depth)",
        "            elif self.deep:\n                continue",
        "a tool result's nested objects are read",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "gate-trust-by-value",
        _GATE,
        "own = [text for text in texts if 0 < trusted[text] >= occurrences[text]]",
        "own = [text for text in texts if 0 < trusted[text]]",
        "a trusted role exempts its own text, not equal text elsewhere",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "tool-policy-invisible-name-allowed",
        _GATE,
        "        if _INVISIBLE_IN_NAME_RE.search(tool_name) is not None:",
        "        if False:",
        "a tool name with invisible characters is refused",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "policy-bool-equals-number",
        _POLICY,
        "            if bool_meets_number(left, right):",
        "            if False:",
        "a bool is not equal to a number in a rule",
        tests=_TESTS_POLICY,
    ),
    Mutant(
        "otel-ended-span-still-a-parent",
        _OTEL,
        "            return self._previous if self._ended else self._span",
        "            return self._span",
        "a span that has ended is never the parent of a later one",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "observer-error-exports-tool-name",
        _OBSERVER,
        '            threat = ":".join(threat.split(":", 2)[:2])',
        "            pass",
        "an exported error summary never carries a model-chosen tool name",
        tests=_TESTS_OBSERVER,
    ),
    Mutant(
        "patches-prerelease-as-release",
        _PATCHES,
        "        if self.pre is not None:\n            pre: tuple[int, str, int] = (1, *self.pre)",
        "        if False:\n            pre: tuple[int, str, int] = (1, *self.pre)",
        "a pre-release is ordered before the release it precedes",
        tests=_TESTS_PATCHES,
    ),
    # ------------------------------------------- scan budget inside one string
    Mutant(
        "deadline-never-interrupts",
        _DEADLINE,
        "    if deadline is not None and deadline.expired():\n        raise ScanDeadlineExceeded",
        "    if False:\n        raise ScanDeadlineExceeded",
        "the scan budget stops a scan inside one string, not only between strings",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "deadline-nested-extends",
        _DEADLINE,
        "        at = min(at, outer.at)",
        "        at = max(at, outer.at)",
        "a nested scan budget can only shorten the enclosing one",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-timeout-reads-as-clean",
        _DEFENSE,
        '            SCAN_TIMEOUT, input_text, "the scan budget ran out before the text was read in full"\n'
        "        )",
        '            SCAN_TIMEOUT, input_text, "the scan budget ran out before the text was read in full"\n'
        '        ) | {"is_safe": True, "threats_detected": []}',
        "text the detector could not finish reading in time is unsafe",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "fw-timeout-allows",
        _FIREWALL,
        '            return False, "scan_timeout", None',
        '            return True, "no_match", None',
        "content the firewall could not finish checking in time is blocked",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "gate-interrupted-firewall-unreported",
        _GATE,
        "        return allowed or (deadline.exceeded and not before)",
        "        return True",
        "a firewall block is reported when a scan budget is in force",
        tests=_TESTS_GATE,
    ),
    Mutant(
        "text-long-mark-run-not-sorted",
        _TEXT,
        "    return unicodedata.normalize(form, long_mark_run().sub(sort, text))",
        "    return unicodedata.normalize(form, text)",
        "an older Python is not left to sort thousands of marks in quadratic time",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-long-mark-run-misses-spelled-marks",
        _TEXT,
        '    mark = f"[{marks}{_SPELLED_AS_MARKS}\\U00010000-\\U0001ffff]"',
        '    mark = f"[{marks}\\U00010000-\\U0001ffff]"',
        "a character that is only spelled out as marks counts towards a run of them",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-long-mark-run-misses-high-marks",
        _TEXT,
        '    mark = f"[{marks}{_SPELLED_AS_MARKS}\\U00010000-\\U0001ffff]"',
        '    mark = f"[{marks}{_SPELLED_AS_MARKS}]"',
        "a mark beyond U+FFFF counts towards a run too",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-mark-order-crosses-letters",
        _TEXT,
        "    runs = itertools.groupby(chars, key=lambda char: unicodedata.combining(char) > 0)",
        "    runs = [(True, chars)]",
        "marks are sorted between two letters, never past one",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-mark-order-before-spelling-out",
        _TEXT,
        'in_mark_order("".join(unicodedata.normalize(spelling, char) for char in run[0]))',
        "in_mark_order(run[0])",
        "marks are sorted as they are spelled out, which is how Python sees them",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-nfc-spelled-out-as-nfkd",
        _TEXT,
        '= "NFKD" if "K" in form else "NFD"',
        '= "NFKD"',
        "sorting marks for NFC leaves a styled letter beside them as it is",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-fold-leaves-second-sort-to-python",
        _TEXT,
        '    composed = normalized("NFKC", visible)',
        '    composed = unicodedata.normalize("NFKC", visible)',
        "marks that meet when an invisible character goes are sorted here as well",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-length-probe-leaves-sort-to-python",
        _TEXT,
        '        total += len(normalized("NFKC", text[start : start + _NFKC_PROBE]))',
        '        total += len(unicodedata.normalize("NFKC", text[start : start + _NFKC_PROBE]))',
        "measuring a text's length does not leave long runs of marks to Python",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-length-check-leaves-sort-to-python",
        _TEXT,
        '    return len(normalized("NFKC", text)) > limit',
        '    return len(unicodedata.normalize("NFKC", text)) > limit',
        "nor does the exact measurement of a text close to the limit",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "claude-mention-leaves-sort-to-python",
        "adapt_agent/integrations/claude_agent.py",
        '    names |= {normalized("NFC", name) for name in names}',
        '    names |= {__import__("unicodedata").normalize("NFC", name) for name in names}',
        "nor does reading the file names in a prompt",
        tests=_TESTS_LONG_MARKS,
    ),
    Mutant(
        "text-expansion-guard-needs-cap",
        _TEXT,
        "    return max(MIN_EXPANSION_GUARD, MAX_EXPANSION_FACTOR * len(text))",
        "    return sys.maxsize",
        "text that is mostly NFKC expansion is refused even with no length cap",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-comment-end-bang-in-markup",
        _DEFENSE,
        '(r"--!?>", None)',
        '(r"-->", None)',
        "a role marker after a comment closed with --!> is found",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-comment-end-only-arrow",
        _DEFENSE,
        '_COMMENT_END_RE = re.compile(r"(?<=<!--)-?>|--!?>")',
        '_COMMENT_END_RE = re.compile(r"-->")',
        "a phrase broken by a comment is read with the comment ended where HTML ends it",
        tests=_TESTS_DETECTOR,
    ),
    # --------------------------------------------------- role markers by layout
    Mutant(
        "defense-tag-name-given-back",
        _DEFENSE,
        "([A-Za-z][A-Za-z0-9:-]*+)[^<>]*>",
        "([A-Za-z][A-Za-z0-9:-]*)[^<>]*>",
        "a tag that never closes is read once, however long its name",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-nested-text-repeated",
        _DEFENSE,
        "            stack.pop()[1].append(sheet[kept:index])\n",
        "            inner = stack.pop()[1]\n"
        "            inner.append(sheet[kept:index])\n"
        "            stack[-1][1].extend(inner)\n",
        "a rule does not carry the text of the rules nested in it",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-after-nested-rule",
        _DEFENSE,
        'return pieces if len(pieces) == 1 else ["}".join(pieces), *pieces]',
        'return ["}".join(pieces)]',
        "a declaration behind a nested rule counts for the rule around it",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-pieces-only",
        _DEFENSE,
        'return pieces if len(pieces) == 1 else ["}".join(pieces), *pieces]',
        "return pieces",
        "a rule is also read whole, as a renderer without nested rules does",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-nested-media",
        _DEFENSE,
        "(selector if is_at_rule(prelude) else prelude, [])",
        "(None if is_at_rule(prelude) else prelude, [])",
        "what an at-rule nested in a rule declares counts for that rule",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-comment-before-media",
        _DEFENSE,
        'strip_css_comments(prelude).lstrip(_CSS_WHITESPACE).startswith("@")',
        'prelude.lstrip(_CSS_WHITESPACE).startswith("@")',
        "a comment in front of an at-rule does not hide it",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-selector-as-declaration",
        _DEFENSE,
        "            pieces.append(sheet[kept : index + 1])\n",
        "            pieces.append(sheet[kept:index])\n",
        "the selector of a rule that never closes is not read as a declaration",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-selector-read-per-block",
        _DEFENSE,
        "    drawing: set[str] = set()\n"
        "    for prelude, block in style_rules(stylesheet_text(text)):\n"
        "        check_deadline()\n"
        "        if draws_block(block):\n"
        "            drawing.add(prelude)\n",
        "    drawing: list[str] = []\n"
        "    for prelude, block in style_rules(stylesheet_text(text)):\n"
        "        check_deadline()\n"
        "        if draws_block(block):\n"
        "            drawing.append(prelude)\n",
        "a selector that many blocks share is read once",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-clock-per-block",
        _DEFENSE,
        '        if char == "{":\n            check_deadline()\n',
        '        if char == "{":\n',
        "the scan budget can stop the reading of a stylesheet",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-css-clock-per-rule",
        _DEFENSE,
        "        check_deadline()\n        if draws_block(block):\n",
        "        if draws_block(block):\n",
        "the scan budget can stop the reading of a stylesheet's rules",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-score-spaces-given-back",
        _CLASSIFIER,
        r"\bscore\b\s*+[:=]?\s*+(",
        r"\bscore\b\s*[:=]?\s*(",
        "a judge's reply that trails off into spaces is read once",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-layout-hides-override",
        _DEFENSE,
        "        if _STRONG_CUE_RE.search(tail) is not None:\n            return HIGH\n        pairs =",
        "        pairs =",
        "a system marker introducing override vocabulary blocks whatever its layout",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-layout-ignored",
        _DEFENSE,
        "        if pairs or layout.config or (marker.listed and layout.listed):\n            return LOW",
        "        if False:\n            return LOW",
        "a system: line laid out as data is an advisory, not a block",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-role-element-any-content",
        _DEFENSE,
        r'    r"|system_prompt|system-prompt)>[^\s<>]{1,40}</\1>"',
        r'    r"|system_prompt|system-prompt)>[^<>]{1,400}</\1>"',
        "only a one-word role element is data; a sentence inside a role tag blocks",
        tests=_TESTS_DETECTOR,
    ),
    # ------------------------------------------------------- classifier adapter
    Mutant(
        "classifier-unreadable-reply-passes",
        _CLASSIFIER,
        '            raise ValueError("the model\'s reply holds no score")',
        "            return 0.0",
        "a model reply with no score in it blocks",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "classifier-reads-first-window-only",
        _CLASSIFIER,
        "    return [text[start : start + size] for start in range(0, len(text) - size + step, step)]",
        "    return [text[:size]]",
        "text longer than one window is judged in full",
        tests=_TESTS_DETECTOR,
    ),
    Mutant(
        "defense-classifier-worker-joined-at-exit",
        _DEFENSE,
        '    threading.Thread(target=work, name="adapt-classifier", daemon=True).start()',
        '    threading.Thread(target=work, name="adapt-classifier", daemon=False).start()',
        "a classifier call that never returns cannot keep the process from exiting",
        tests=_TESTS_DETECTOR,
    ),
    *hook_mutants(),
    # -- fast and slow thinking: routes, escalation, asks and tuning for cost ------
    Mutant(
        "harness-route-low-confidence",
        _HARNESS_ROUTING,
        "    if answer.confidence < router.min_confidence:\n",
        "    if False:\n",
        "a decision model that is not sure leaves the agent's own model",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-failure-raises",
        _HARNESS_ROUTING,
        "        except Exception as exc:  # noqa: BLE001 - a run never fails because of its router\n",
        "        except NotAsked as exc:\n",
        "a run never fails because its decision model did",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-timeout-unbounded",
        _HARNESS_LOOP,
        "limit if remaining is None else min(limit, remaining)",
        "remaining",
        "a decision model that hangs holds a run up for its timeout and no longer",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-past-deadline",
        _HARNESS_LOOP,
        "limit if remaining is None else min(limit, remaining)",
        "limit",
        "waiting for a decision model never outlasts the run's own time limit",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-before-screen",
        _HARNESS_LOOP,
        "            before = await self._begin(input_data, history)\n"
        "            if before is not None:\n"
        "                return before\n"
        "            await self.routing.begin()\n",
        "            self.routing.request = as_text(input_data)\n"
        "            await self.routing.begin()\n"
        "            before = await self._begin(input_data, history)\n"
        "            if before is not None:\n"
        "                return before\n",
        "an input the gate blocks is never sent to the decision model",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-escalates-again",
        _HARNESS_ROUTING,
        "        if self.light is None:\n" "            return False\n" "        self.decisions",
        "        self.decisions",
        "a run moves to the agent's own model at most once",
        tests=_TESTS_HARNESS_ROUTING_AND_OUTPUT,
    ),
    Mutant(
        "harness-route-back-down",
        _HARNESS_ROUTING,
        ' or router.every != "turn" or self._escalated:',
        ' or router.every != "turn":',
        "a run that has moved up to the agent's own model stays there",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-foreign-settings",
        _HARNESS_ROUTING,
        "        settings = agent.request_settings(provider)\n",
        "        settings = agent.request_settings()\n",
        "a route to another vendor's model is sent only the agent's portable settings",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-turn-changes-model",
        _HARNESS_ROUTING,
        '                if route.model is not None or set(route.settings) - {"effort"}:\n',
        "                if False:\n",
        'every="turn" may change the effort and nothing else',
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-error-quoted",
        _HARNESS_ROUTING,
        'f"error: {type(exc).__name__}"',
        'f"error: {exc}"',
        "a decision model's error message, which may quote the input, is not recorded",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-lost-on-resume",
        _HARNESS_LOOP,
        "        self.routing.decisions, self.routing.request = list(state.routing), state.request\n",
        "        self.routing.request = state.request\n",
        "a resumed run keeps the route it had",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-unused-on-resume",
        _HARNESS_LOOP,
        "state.request\n" "        self._take_route()\n",
        "state.request\n",
        "a resumed run carries on with the model it had",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-spend-uncounted",
        _HARNESS_LOOP,
        "            self.spend.add(usage, usage_cost(model.model, usage))\n",
        "            pass\n",
        "what the decision model spends counts in the run's spend",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-spend-unknown-ignored",
        _HARNESS_LOOP,
        "        if decision.usage is None:\n" "            self.spend.add_unmetered()\n",
        "        if decision.usage is None:\n" "            pass\n",
        "a decision with no usage reported leaves the run's cost unknown",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-asked-over-budget",
        _HARNESS_LOOP,
        "        if self._budget_reached():\n" "            raise NotAsked",
        "        if False:\n" "            raise NotAsked",
        "no question is put to a decision model once the run's budget is spent",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-route-unpriced",
        "adapt_agent/harness/subagents.py",
        "        models.update(dict.fromkeys(models_asked(agent)))\n",
        "",
        "a cost budget needs a price for every route's model and decision model",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-draft-unscreened",
        _HARNESS_LOOP,
        "            await self.gate.areview_output(response.text)\n"
        "            if not await self._stands(response.text):\n",
        "            if not await self._stands(response.text):\n",
        "a draft passes the gate's output check before the decision model sees it",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-draft-error-stands",
        _HARNESS_ROUTING,
        "probability is not None and probability >= router.min_confidence",
        "probability is None or probability >= router.min_confidence",
        "a light model's draft stands only when the decision model says that it answers",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-draft-kept",
        _HARNESS_LOOP,
        "                self.messages.pop()  # the agent's own model takes this turn again\n",
        "",
        "a draft that was given up is in neither the conversation nor the record",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-loosens",
        _HARNESS_ROUTING,
        "            if not decision.allowed:\n"
        "                break\n"
        "            if ask.covers",
        "            if ask.covers",
        "an Ask is never put about a call the gate refused, and cannot loosen its verdict",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-error-allows",
        _HARNESS_ROUTING,
        "        if probability is not None and probability <= ask.over:\n",
        "        if probability is None or probability <= ask.over:\n",
        "an Ask that gets no answer asks for approval",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-approved-again",
        _HARNESS_LOOP,
        "span, advised=False)",
        "span)",
        "a call a person has just approved is not asked about again",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-report-only",
        _HARNESS_ROUTING,
        "            if not decision.allowed:\n                break\n            if ask.covers",
        "            if not decision.allowed or decision.report_only:\n"
        "                break\n            if ask.covers",
        "an Ask holds under a report-only gate",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-ask-parent-dropped",
        _HARNESS_LOOP,
        "gate, asks = parent.gate, (*parent.asks, *asks)",
        "gate = parent.gate",
        "a sub-agent under its parent's gate is asked its parent's questions",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-cost-partial-sum",
        "adapt_agent/harness/budget.py",
        "        return None if self.unpriced or self.unmetered else self.usage.cost_usd\n",
        "        return self.usage.cost_usd\n",
        "a run's cost is unknown when any call's is, never the sum of the others",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-cost-objective-unpriced",
        "adapt_agent/harness/tuning.py",
        'not costed and objective != "cost":',
        "not costed:",
        "a search for a lower cost needs a price for every model that can answer",
        tests=_TESTS_HARNESS_ROUTING,
    ),
    Mutant(
        "harness-decision-unmetered",
        "adapt_agent/harness/decisions.py",
        "        known = given is not None and received is not None\n",
        "        known, given, received = True, given or 0, received or 0\n",
        "tokens System One did not report are unknown, never none",
        tests=_TESTS_HARNESS_DECISIONS,
    ),
    Mutant(
        "harness-decision-out-of-range",
        "adapt_agent/harness/decisions.py",
        "    if not real or not -_ROUNDING <= value <= 1 + _ROUNDING:",
        "    if not real:",
        "a probability outside 0 to 1, NaN included, is refused",
        tests=_TESTS_HARNESS_DECISIONS,
    ),
    Mutant(
        "harness-decision-client-across-loops",
        "adapt_agent/harness/decisions.py",
        "        if made_on is not loop:\n",
        "        if client is None:\n",
        "System One's async client is never used on an event loop it was not made on",
        tests=_TESTS_HARNESS_DECISIONS,
    ),
    Mutant(
        "rollout-joins-broken-sequence",
        _HARNESS_ROLLOUT,
        "        elif call.follows(last):\n",
        "        elif why:\n",
        "calls are joined only where one's prompt starts with exactly the last one's tokens",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-keeps-changed-reply",
        _HARNESS_ROLLOUT,
        "if provider is self.policy and as_written(reply, used):",
        "if provider is self.policy:",
        "a reply a hook changed is not trained on as if the run had used it",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-keeps-turned-down-draft",
        _HARNESS_LOOP,
        "                self._drop_call()\n                self.messages.pop()",
        "                self.messages.pop()",
        "a draft the router turned down is not trained on",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-missing-logprobs",
        "adapt_agent/core/messages.py",
        "        if len(self.logprobs) != len(self.sampled):\n",
        "        if len(self.logprobs) > len(self.sampled):\n",
        "a reply without a log-probability for each token is refused, never trained on",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-tokens-lost",
        _HARNESS_ROLLOUT,
        "                kept = self._tokens(reply)\n",
        "                kept = reply.tokens\n",
        "a policy's reply that comes without its tokens ends the run",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-streamed",
        _HARNESS_LOOP,
        "            and result.rollout is None\n",
        "",
        "the record, which holds what the gate withheld, is never streamed",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-half-a-run",
        _HARNESS_LOOP,
        "self.recorder.rollout(complete=finished and self.stretch == 0)",
        "self.recorder.rollout()",
        "a paused or resumed run says that its record is not all of it",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-cut-off-call-runs",
        "adapt_agent/harness/policy.py",
        "        if sample.truncated:\n",
        "        if sample.truncated and not blocks:\n",
        "a tool call in a reply that was cut off is never run",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-prompts-own-parser-ignored",
        "adapt_agent/harness/policy.py",
        "            return tuple(rendered.ids), rendered.parse\n",
        "            return tuple(rendered.ids), self._parse or rendered.parse\n",
        "a reply is read by the parser that came with its prompt, if one did",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "rollout-number-for-text",
        "adapt_agent/harness/policy.py",
        '    return "string" in kinds and kinds <= {"string", "null"}\n',
        "    return False\n",
        "an argument the tool takes as text reaches it as text, though a parser read a number",
        tests=_TESTS_HARNESS_ROLLOUT,
    ),
    Mutant(
        "reward-shared-world",
        _HARNESS_COLLECTING,
        "    held = HeldWorld(world, task)\n",
        "    held = agent.__dict__.setdefault('held', HeldWorld(world, task))\n",
        "every run has a world of its own",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-retry-in-used-world",
        "adapt_agent/optimization/evaluation.py",
        "                if held is not None:\n                    held.open()\n",
        "                if held is not None and held.deps is None:\n"
        "                    held.open()\n",
        "a run that is tried again does not find what the last try did",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-world-gone-early",
        "adapt_agent/optimization/evaluation.py",
        "                with held.for_call():\n                    return runner(payload)\n",
        "                return runner(payload)\n",
        "a call that was given up on, and is still running, keeps its world until it ends",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-world-left-behind",
        "adapt_agent/optimization/worlds.py",
        "[self._held, made if self._over else None]",
        "[self._held]",
        "a world that was still being set up when its run ended is cleared away",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-tool-loses-world",
        "adapt_agent/harness/tools.py",
        "on_worker_thread(in_world, self.fn, **kwargs)",
        "on_worker_thread(self.fn, **kwargs)",
        "a tool that outlived its timeout keeps the world it is working in",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-grader-loses-world",
        _HARNESS_COLLECTING,
        "on_worker_thread(in_world, reward.grade,",
        "on_worker_thread(reward.grade,",
        "a grader whose collection was cancelled keeps the world it is looking at",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-tool-argument-clash",
        "adapt_agent/optimization/worlds.py",
        "def in_world(call: Callable[..., _T], /, *args",
        "def in_world(call: Callable[..., _T], *args",
        "a tool may have a parameter of any name, call included",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-graded-while-changing",
        "adapt_agent/optimization/worlds.py",
        "        if self._world is not None and world.users > 1:\n",
        "        if False:\n",
        "a run is not graded while a tool is still working in its world",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-crashed-grader-scores",
        _HARNESS_COLLECTING,
        "        error = describe(exc)\n    finally:",
        "        grade, error = Grade(0.0), describe(exc)\n    finally:",
        "a run that could not be graded has no reward, never a 0",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-paused-run-scores",
        _HARNESS_COLLECTING,
        "            finished = require_finished(result)\n",
        "            finished = result\n",
        "a run that paused for a person is not scored as a finished one",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-paused-run-trained-on",
        _HARNESS_COLLECTING,
        "    rollout = None if result is None else result.rollout\n    if result is None and",
        "    rollout = recorder and recorder.rollout()\n    if result is None and",
        "a collected run that paused still says that its record is not all of it",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-broken-world-scores",
        "adapt_agent/optimization/evaluation.py",
        "        if isinstance(exc, WorldError):\n            return True\n",
        "        if isinstance(exc, WorldError):\n            return False\n",
        "a row whose world broke is left out, not counted against the agent",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-cheat-passes",
        _HARNESS_COLLECTING,
        "abs(max(run.reward, 0.0) - wanted) <= ROUNDING",
        "run.reward >= wanted - ROUNDING",
        "a cheat that scores is found before anything is trained on it",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-check-only-lowers",
        _HARNESS_REWARDS,
        "                return Grade(self.bounds[0], failed=failed)\n",
        "                pass\n",
        "a check that fails leaves the run with nothing",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-failed-check-beats-penalty",
        _HARNESS_REWARDS,
        "Grade(self.bounds[0], failed=failed)",
        "Grade(0.0, failed=failed)",
        "a run that failed a check never scores more than one that was only penalised",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "reward-blocked-run-beats-penalty",
        _HARNESS_COLLECTING,
        "Grade(reward.bounds[0]), describe(stopped)",
        "Grade(0.0), describe(stopped)",
        "a run the gate stopped never scores more than one that was only penalised",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "batch-waits-for-ever",
        "adapt_agent/harness/batching.py",
        "                async with asyncio.timeout(MAX_WAIT):\n",
        "                async with asyncio.timeout(None):\n",
        "runs that cannot all ask the model at once do not wait for one another for ever",
        tests=_TESTS_HARNESS_BATCHING,
    ),
    Mutant(
        "batch-replies-mixed-up",
        "adapt_agent/harness/batching.py",
        "    for asked, sample in zip(batch, samples, strict=True):\n",
        "    for asked, sample in zip(batch, reversed(samples), strict=True):\n",
        "each run is given the reply to its own prompt",
        tests=_TESTS_HARNESS_BATCHING,
    ),
    Mutant(
        "repeat-guard-runs-the-call",
        _HARNESS_LOOP,
        "            if limit is not None or self._repeating:\n",
        "            if limit is not None:\n",
        "a call that is made once too often is not run again",
        tests=_TESTS_HARNESS_REPEATS,
    ),
    Mutant(
        "repeat-guard-forgets-summarised-turns",
        "adapt_agent/harness/repeats.py",
        "    for part in (*replaced, messages):\n",
        "    for part in (messages,):\n",
        "a repeat is counted across a summary of the conversation",
        tests=_TESTS_HARNESS_REPEATS,
    ),
    Mutant(
        "limit-returns-reasoning",
        _HARNESS_LOOP,
        'return (self._last_text if limit == "handoff" else ""), limit',
        "return self._last_text, limit",
        "what the model wrote before a limit stopped it is not returned as its answer",
        tests=("tests/test_harness.py",),
    ),
    Mutant(
        "reward-waits-for-nobody",
        _HARNESS_COLLECTING,
        "    if agent._can_pause():\n",
        "    if False:\n",
        "an agent that would wait for a person is refused",
        tests=_TESTS_HARNESS_REWARDS,
    ),
    Mutant(
        "compare-any-gain-is-better",
        _HARNESS_COMPARING,
        "all(test.significant for",
        "all(test.delta > 0 for",
        "a gain that could be chance is not reported as one",
        tests=_TESTS_HARNESS_COMPARING,
    ),
    Mutant(
        "compare-beats-one-of-them",
        _HARNESS_COMPARING,
        "        return all(test.significant",
        "        return any(test.significant",
        "a trained agent is better only if it beat every other one, the tuned prompt included",
        tests=_TESTS_HARNESS_COMPARING,
    ),
    Mutant(
        "compare-ungraded-scores",
        _HARNESS_COMPARING,
        "len(group.rewards) if group.rewards else None",
        "len(group.rewards) if group.rewards else 0.0",
        "a task that could not be graded does not count against the agent",
        tests=_TESTS_HARNESS_COMPARING,
    ),
    Mutant(
        "compare-sides-swapped",
        _HARNESS_COMPARING,
        "compare_rows(rows[name], rows[TRAINED],",
        "compare_rows(rows[TRAINED], rows[name],",
        "a gain is the trained agent's, not the other one's",
        tests=_TESTS_HARNESS_COMPARING,
    ),
    Mutant(
        "opt-cost-dearer-accepted",
        _OPTIMIZERS,
        "        return pair is not None and pair[1] < pair[0]  #",
        "        return pair is not None  #",
        "a search for a lower cost keeps only a cheaper candidate",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-resumed-winner-trusted",
        _OPTIMIZERS,
        "        if self._cost_is_old(report) and self._would_win(state, report):\n",
        "        if False:\n",
        "a resumed search for a lower cost measures a winner again before it is taken",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-resumed-baseline-trusted",
        _OPTIMIZERS,
        "        if cached is not None and not self._cost_is_old(cached):\n",
        "        if cached is not None:\n",
        "a resumed search for a lower cost measures a fold's baseline again",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-unknown-accepted",
        _OPTIMIZERS,
        "        return pair is not None and pair[1] < pair[0]  #",
        "        return pair is not None and not pair[1] >= pair[0]  #",
        "a candidate whose cost is not known is never the cheaper one",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-score-unchecked",
        _OPTIMIZERS,
        "        if self._passes(comparison):\n            if not comparison.decidable or costs",
        "        if comparison is not None:\n            if not comparison.decidable or costs",
        "a cheaper configuration that answers worse on held-out rows is not applied",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-margin-creeps",
        _OPTIMIZERS,
        "        return self._untuned_rows if self._for_cost else row_scores(best)\n",
        "        return row_scores(best)\n",
        "small losses do not add up from one accepted candidate to the next",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-held-out-dearer",
        _OPTIMIZERS,
        "        if not costs.after < costs.before:\n",
        "        if False:\n",
        "a winner that costs more on the held-out rows is not applied",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-saving-by-luck",
        _OPTIMIZERS,
        "            if not comparison.decidable or costs.p_value <= self.alpha:\n",
        "            if True:\n",
        "the cheapest of several that cost the same is not reported as a saving",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-few-rows-inside-margin",
        _OPTIMIZERS,
        "            enough = comparison.delta > -1e-12\n",
        "            enough = comparison.delta > -self.margin\n",
        "on rows too few to show the margin, a candidate that lost anything is not kept",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-margin-by-sign-flip",
        "adapt_agent/optimization/significance.py",
        "        p_value = margin_p_value(deltas, margin, seed=seed)\n",
        "        p_value = sign_flip_p_value([d + margin for d in deltas], seed=seed)\n",
        "an agent that loses the margin on rows not seen does not pass for one that holds",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-noisy-winner-uncorrected",
        _OPTIMIZERS,
        '        tried = n_comparisons if getattr(self, "correct_multiple_comparisons", True) else 1\n',
        "        tried = 1 if self._fresh_measurements() else n_comparisons\n",
        "a non-deterministic agent's winner is corrected for having been chosen",
        tests=_TESTS_NOISY_WINNER,
    ),
    Mutant(
        "opt-thirds-split-ties",
        "adapt_agent/optimization/significance.py",
        "_SCALE = 3_603_600\n",
        "_SCALE = 1_000_000\n",
        "equal sums of scores averaged over three runs count as ties",
        tests=_TESTS_SIGNIFICANCE,
    ),
    Mutant(
        "opt-cost-unknown-baseline",
        _OPTIMIZERS,
        "            check_costs(row_costs(report), report)\n",
        "            pass\n",
        "a search for a lower cost is refused when a run's cost is unknown",
        tests=_TESTS_COST_OBJECTIVE,
    ),
    Mutant(
        "opt-cost-repriced",
        "adapt_agent/optimization/extractors.py",
        "            and not is_harness_result(value)\n",
        "",
        "a harness run's unknown cost is not made up from its last model's price",
        tests=_TESTS_COST_REPRICED,
    ),
)


# -- applying mutants -----------------------------------------------------------


def stale_mutants(root: Path = REPO_ROOT) -> list[str]:
    """Describe every mutant whose ``old`` text is not found exactly once.

    Also flags duplicate ids and no-op mutants. Cheap (no test run), so the
    ordinary test suite calls it to keep the list honest between full runs.
    """
    problems: list[str] = []
    seen: set[str] = set()
    sources: dict[str, str] = {}
    for mutant in MUTANTS:
        if mutant.id in seen:
            problems.append(f"{mutant.id}: duplicate id")
        seen.add(mutant.id)
        if mutant.path not in sources:
            path = root / mutant.path
            sources[mutant.path] = path.read_text(encoding="utf-8") if path.is_file() else ""
        problems.extend(anchor_problems(mutant, sources[mutant.path]))
        problems.extend(selection_problems(mutant, root))
    return problems


def anchor_problems(mutant: Mutant, source: str) -> list[str]:
    """The mutant's edits that change nothing, or whose ``old`` is not in ``source`` once."""
    problems: list[str] = []
    for old, new in mutant.edits:
        if old == new:
            problems.append(f"{mutant.id}: old and new are identical")
        count = source.count(old)
        if count != 1:
            problems.append(
                f"{mutant.id}: expected its anchor exactly once in {mutant.path}, "
                f"found {count}: {old.strip().splitlines()[0][:60]!r}"
            )
    return problems


def selection_problems(mutant: Mutant, root: Path) -> list[str]:
    """The mutant's test files that could not judge it.

    A renamed test file would make pytest exit with a usage error, which must
    never be mistaken for a kill; and the self-test kills everything.
    """
    problems: list[str] = []
    for test in mutant.tests:
        if test == _SELF_TEST:
            problems.append(f"{mutant.id}: {_SELF_TEST} cannot judge a mutant")
        elif not (root / test).is_file():
            problems.append(f"{mutant.id}: test file {test} does not exist")
    return problems


_IGNORED = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.pyc",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "build",
    "dist",
    "site",
    "*.egg-info",
    ".coverage",
    "coverage.xml",
)


#: Starts the detail of a run whose test selection was itself broken.
_SELECTION_ERROR = "test selection error"

#: pytest's exit code for "no tests collected" (see :func:`run_suite` on why not 4 as well).
_PYTEST_NO_TESTS = 5


def suite_env(workdir: Path) -> dict[str, str]:
    """The environment a suite run in ``workdir`` gets.

    The scratch copy must win over any installed (or editable) ``adapt_agent``,
    and no bytecode may be cached: a mutant the same size as the original,
    written within the same second, would otherwise run the *stale* ``.pyc``
    and be reported as a survivor. ``CI`` selects the derandomized Hypothesis
    profile (``tests/conftest.py``), since whether a mutant is caught must not
    depend on which examples happened to be drawn. ``COLUMNS`` is wide enough
    that pytest prints a failing test's full id, which a confirmation run needs
    verbatim.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workdir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CI"] = "1"
    env["COLUMNS"] = "1000"
    return env


def run_suite(
    workdir: Path,
    timeout: float,
    *,
    only: str | None = None,
    deselect: tuple[str, ...] = (),
    tests: tuple[str, ...] = (),
) -> tuple[bool, str]:
    """Run pytest in ``workdir``. Returns ``(passed, one-line detail)``.

    ``only`` runs a single test id instead of the suite; ``deselect`` leaves
    test ids out. Both exist for :func:`check` to confirm a kill. ``tests``
    narrows the run to those files (:attr:`Mutant.tests`).

    A run that collected nothing, or could not start, has not "failed" in any
    sense that says something about the code: its detail starts with
    :data:`_SELECTION_ERROR` so the caller reports it instead of crediting it.
    pytest's exit code 4 is not treated so: a missing test file is caught
    earlier, by :func:`stale_mutants`, and 4 also covers a conftest that fails
    to import, which a mutant can cause.

    :data:`_SELF_TEST` is always left out. It asserts every mutant's anchor is
    still in the code, and inside a mutated copy the anchor is gone by
    construction, so it would "kill" every mutant, including ones no real test
    notices, and this whole check would pass while proving nothing.
    """
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-x",
        "--no-cov",
        "-p",
        "no:cacheprovider",
        f"--ignore={_SELF_TEST}",
        *(f"--deselect={test_id}" for test_id in deselect),
    ]
    if only is not None:
        cmd.append(only)
    else:
        cmd.extend(tests)
    try:
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            env=suite_env(workdir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # A mutant that makes the suite hang has certainly been noticed.
        return False, f"timed out after {timeout:.0f}s"
    if proc.returncode == _PYTEST_NO_TESTS:
        tail = (proc.stdout.strip() or proc.stderr.strip()).splitlines()
        return False, f"{_SELECTION_ERROR}: {tail[-1] if tail else proc.returncode}"
    lines = proc.stdout.strip().splitlines()
    failed = next((ln for ln in lines if ln.startswith(("FAILED tests", "ERROR tests"))), "")
    detail = failed or (lines[-1] if lines else proc.stderr.strip()[-200:])
    return proc.returncode == 0, detail


def failing_test_id(detail: str) -> str | None:
    """The test id from a ``FAILED tests/...::name - reason`` summary line."""
    for prefix in ("FAILED ", "ERROR "):
        if detail.startswith(prefix + "tests"):
            return detail[len(prefix) :].split(" - ", 1)[0].strip()
    return None


KILLED, SURVIVED, STALE, UNCONFIRMED = "killed", "SURVIVED", "STALE", "UNCONFIRMED"


def confirmed_run(
    workdir: Path, timeout: float, attempts: int = 3, *, tests: tuple[str, ...] = ()
) -> tuple[str, str]:
    """Run the suite against a mutated tree, crediting only reproducible kills.

    The suite stops at its first failure, and under several parallel workers
    that first failure is occasionally a *timing* test that would have failed
    with or without the mutant. Counting that as a kill hides a real survivor
    behind a flake -- CI credited one mutant to an unrelated performance test.

    So a failure is confirmed by re-running that one test alone against the
    same mutated tree. If it fails again the mutant is killed. If it passes it
    was a flake: the suite is run again without that test, so the mutant has to
    be caught by something that actually depends on it.

    Returns ``(status, detail)``. ``UNCONFIRMED`` means every attempt failed on
    a test that then passed alone: nothing reproducible caught the mutant, and
    nothing showed it survives either. It is reported and fails the run --
    never rounded up to a kill.

    ``tests`` narrows every suite run to :attr:`Mutant.tests`. It is passed on
    only when given, so a whole-suite mutant is run exactly as before.
    """
    flaky: list[str] = []
    selection = {"tests": tests} if tests else {}
    for _ in range(attempts):
        passed, detail = run_suite(workdir, timeout, deselect=tuple(flaky), **selection)
        if passed:
            return SURVIVED, detail
        if detail.startswith(_SELECTION_ERROR):
            return STALE, detail
        test_id = failing_test_id(detail)
        if test_id is None:
            return KILLED, detail  # a timeout or a collection error: noticed
        if not run_suite(workdir, timeout, only=test_id)[0]:
            return KILLED, detail
        flaky.append(test_id)
    return UNCONFIRMED, f"{len(flaky)} failures, none reproducible: {', '.join(flaky)}"


@dataclass
class Outcome:
    mutant: Mutant
    status: str  # KILLED | SURVIVED | STALE | UNCONFIRMED
    detail: str


def check(mutant: Mutant, workdirs: queue.Queue[Path], timeout: float) -> Outcome:
    workdir = workdirs.get()
    try:
        target = workdir / mutant.path
        source = target.read_text(encoding="utf-8")
        if any(source.count(old) != 1 for old, _ in mutant.edits):
            return Outcome(mutant, STALE, "an anchor was not found exactly once")
        target.write_text(mutant.apply(source), encoding="utf-8")
        try:
            status, detail = confirmed_run(workdir, timeout, tests=mutant.tests)
        finally:
            target.write_text(source, encoding="utf-8")
        return Outcome(mutant, status, detail)
    finally:
        workdirs.put(workdir)


def shard_of(text: str) -> tuple[int, int]:
    """Read ``K/N``, as in ``--shard 1/2``."""
    number, _, total = text.partition("/")
    if number.isdecimal() and total.isdecimal() and 1 <= int(number) <= int(total):
        return int(number), int(total)
    raise argparse.ArgumentTypeError(f"{text!r} is not K/N with K from 1 to N, such as 1/2")


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="list mutants and exit")
    parser.add_argument("--only", metavar="PREFIX", help="run only ids starting with PREFIX")
    parser.add_argument(
        "--shard",
        metavar="K/N",
        type=shard_of,
        default=(1, 1),
        help="run the K-th of N equal shares",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parallel workers"
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="seconds allowed per suite run"
    )
    return parser.parse_args(argv)


def selected_mutants(only: str | None, shard: tuple[int, int]) -> list[Mutant]:
    """The mutants whose id starts with ``only``, or the K-th of N equal shares of them.

    A share is every N-th mutant, not a block of the list: neighbours are judged by
    the same test files, so the shares take about as long as one another.
    """
    number, total = shard
    chosen = [m for m in MUTANTS if not only or m.id.startswith(only)]
    return chosen[number - 1 :: total]


def print_mutants(mutants: list[Mutant]) -> None:
    for m in mutants:
        origin = f"  [{m.history}]" if m.history else ""
        print(f"{m.id:34} {m.why}{origin}")


def run_mutants(mutants: list[Mutant], jobs: int, timeout: float) -> list[Outcome] | None:
    """Check each mutant in one of ``jobs`` scratch copies of the repository.

    The unmutated suite runs first, and ``None`` is returned when it fails:
    every mutant would then be "killed" for reasons that have nothing to do
    with it.
    """
    with tempfile.TemporaryDirectory(prefix="adapt-mutation-") as tmp:
        workdirs: queue.Queue[Path] = queue.Queue()
        for index in range(jobs):
            workdir = Path(tmp) / f"w{index}"
            shutil.copytree(REPO_ROOT, workdir, ignore=_IGNORED)
            workdirs.put(workdir)

        baseline = workdirs.get()
        passed, detail = run_suite(baseline, timeout)
        workdirs.put(baseline)
        if not passed:
            print(f"Baseline suite does not pass, so no result would mean anything: {detail}")
            return None

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(lambda m: check(m, workdirs, timeout), mutants))


def report_outcomes(outcomes: list[Outcome], started: float) -> int:
    """Print each mutant's verdict and a summary; non-zero unless every one was killed."""
    for outcome in outcomes:
        print(f"{outcome.status:9} {outcome.mutant.id:34} {outcome.detail[:110]}")
    bad = [o for o in outcomes if o.status != KILLED]
    historical = sum(1 for o in outcomes if o.mutant.history)
    print(
        f"\n{len(outcomes) - len(bad)}/{len(outcomes)} mutants killed "
        f"({historical} re-open a historical vulnerability) "
        f"in {time.perf_counter() - started:.0f}s"
    )
    if not bad:
        return 0
    print("\nNot caught by any test:")
    for outcome in bad:
        origin = f" (re-opens: {outcome.mutant.history})" if outcome.mutant.history else ""
        print(f"  {outcome.mutant.id}: {outcome.mutant.why}{origin}")
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    selected = selected_mutants(args.only, args.shard)
    if args.list:
        print_mutants(selected)
        return 0
    number, total = args.shard
    if not selected:
        print(f"No mutant to check: --only {args.only}, shard {number}/{total}", file=sys.stderr)
        return 2

    problems = stale_mutants()
    if problems:
        print("Mutant list is out of date with the code:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    if total > 1:
        print(f"Shard {number} of {total}: {len(selected)} mutants", flush=True)
    jobs = max(1, min(args.jobs, len(selected)))
    started = time.perf_counter()
    outcomes = run_mutants(selected, jobs, args.timeout)
    if outcomes is None:
        return 1
    return report_outcomes(outcomes, started)


if __name__ == "__main__":
    raise SystemExit(main())
