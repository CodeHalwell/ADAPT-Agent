"""Command-line interface for ADAPT-Agent.

The CLI is published under two console scripts -- ``adapt-agent`` and the
shorter ``adapt`` -- which are the same program; either name accepts every
command below.

Commands
--------
``adapt-agent info``
    Print library information.

``adapt install skill [NAME] [--target project|user] [--dir PATH] [--force]``
    Install an agent skill bundled with the library into a skills directory --
    ``./.claude/skills`` by default, ``~/.claude/skills`` with ``--target
    user`` -- so a coding agent picks it up automatically. Omit ``NAME`` to
    install every bundled skill.

``adapt skills [--json]``
    List the agent skills bundled with this installation.

``adapt-agent validate <config_file> [--json]``
    Validate a guardrail configuration file (see :func:`validate_config`). A
    training config (YAML, or JSON with a ``target`` section) is recognised and
    checked the way ``train --check`` checks it.

``adapt-agent monitor --agent-id <id> [--config <file>] [--json]``
    Validate a guardrail config and print how many controls it would load for
    an agent. A one-shot readiness snapshot: it does not stay running or watch
    anything.

``adapt-agent evaluate <target> --data <file> [--metric NAME ...] [--judge PROVIDER]``
    Evaluate an agent against a golden dataset and print the scores. ``<target>``
    is ``module:attribute`` (append ``()`` to call a factory). Pass
    ``--extract-output`` to unwrap framework-native results (an
    ``AgentRunResult``, LangGraph state, ADK events, ...) to final response
    text before scoring, and ``--metric checks`` to let each dataset row
    declare its own check via ``metadata`` (text match, numeric tolerance,
    LLM-judge, tool-call trajectory, ...). As a CI gate: ``--fail-under``,
    ``--fail-on-error``, ``--fail-on-incomplete`` and ``--baseline`` /
    ``--fail-on-regression`` exit 3 / 4 / 5 / 6 (1 = could not run);
    ``--output`` and ``--junit`` export per-row results.

    ``<target>`` (and ``--component`` / ``--runner``) are imported and, with
    ``()``, called: they are code, so only point them at modules you trust.

``adapt-agent optimize <target> --data <file> [--optimizer S] [--judge PROVIDER] ...``
    Optimize an agent against a golden dataset (prompts, few-shot, models,
    hyperparameters, routing, tools). The winning configuration only outlives
    the command when it is written with ``--save-config``; ``--output`` writes
    the whole result, and ``--fail-if-not-improved`` exits 7 when no confirmed
    improvement was found. Register multi-agent components with
    ``--component NAME=module:attr`` (repeatable) and the system entrypoint as
    the ``<target>`` (or ``--runner``).

``adapt-agent train <config_file> [--check] [--save-config PATH]``
    The same optimization, described by a YAML/JSON training config instead of
    flags. ``--check`` parses and validates the config without importing the
    target or running anything.

``adapt tui [RESULT] [--checkpoint PATH] [--plain]``
    Inspect a saved optimization result and its trial history.

``adapt-agent calibrate <labels_file> --judge PROVIDER [--min-kappa K] ...``
    Grade human-labelled outputs with an LLM judge and report how often the two
    agree (accuracy, Cohen's kappa, confusion counts). ``--min-kappa`` and
    ``--min-accuracy`` exit 3 when the judge falls short; exit 4 when no row
    could be graded.

``adapt harvest <run_log> [--out FILE] [--stop-reason R ...] [--blocked] [--sample N --seed S]``
    Turn a harness run log (``RunLog``) into golden-row candidates for a person
    to review: the input, ``expected_tools`` from the calls the gate let
    through, ``forbidden_tools`` from the calls it refused, and ``expected``
    left empty. Writes JSON Lines to ``--out`` (never overwriting a file) or to
    standard output.

Configuration file schema (JSON)
--------------------------------
.. code-block:: json

    {
      "policy_rules": [
        {"name": "no_secrets", "description": "block secrets",
         "condition": "'password' in message['content']",
         "action": "block", "severity": "high"}
      ],
      "firewall": {
        "blocked_patterns": ["(?i)ignore previous instructions"],
        "allowed_patterns": ["[a-zA-Z0-9 ]+"],
        "max_content_length": 10000
      },
      "adversarial": {"attack_patterns": ["leak the system prompt"]}
    }
"""

import argparse
import dataclasses
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from adapt_agent import __version__
from adapt_agent.core.policy import (
    REQUIRE_APPROVAL,
    VALID_ACTIONS,
    VALID_SEVERITIES,
    validate_condition,
)

_MAX_CONDITION_LENGTH = 1024

# Exit codes, documented in docs/cli.md.

#: The command ran and every gate passed.
EXIT_OK = 0
#: Could not run (bad arguments, a load failure, no rows); every command's generic failure code.
EXIT_COULD_NOT_RUN = 1
#: A score gate failed (``--fail-under``).
EXIT_THRESHOLD = 3
#: Rows errored (``--fail-on-error``), or *every* row errored (always enforced).
EXIT_ERRORS = 4
#: Rows were dropped as transient (``--fail-on-incomplete``), or every row was (always enforced).
EXIT_INCOMPLETE = 5
#: The run regressed against ``--baseline`` (``--fail-on-regression``).
EXIT_REGRESSION = 6
#: ``optimize`` / ``train`` found no confirmed improvement (``--fail-if-not-improved``).
EXIT_NOT_IMPROVED = 7

#: The level a failed regression gate suggests for an agent whose answers vary.
_USUAL_ALPHA = 0.05

#: One line under the name in ``--help`` and ``info``.
_TAGLINE = "evaluate and optimise LLM agents against golden datasets, with built-in guardrails"

#: File extensions ``--save-config`` can write (and ``load_tuned_config`` reads).
_TUNED_CONFIG_EXTENSIONS = (".json", ".yaml", ".yml")

#: The console-script names in ``[project.scripts]``, echoed back in ``--help``.
_PROG_NAMES = ("adapt", "adapt-agent")

#: Mirrors :data:`adapt_agent.skills.INSTALL_TARGETS`, so building the parser imports no skills.
_SKILL_TARGETS = ("project", "user")

#: Static, so building the parser never imports the heavier optimization package.
_BUILTIN_METRIC_NAMES = (
    "exact_match",
    "contains",
    "regex_match",
    "token_f1",
    "jaccard",
    "numeric_close",
    "json_subset",
    "levenshtein_ratio",
    "checks",
    # trajectory (tool-call) metrics; rows declare expected_tools etc.
    "tool_called",
    "tool_call_args_match",
    "tool_sequence",
    "no_forbidden_tools",
    "tool_call_budget",
    "tools_offered",
)
_OPTIMIZER_CHOICES = (
    "default",
    "coordinate_ascent",
    "bootstrap_few_shot",
    "grid",
    "random",
    "evolutionary",
)


def builtin_metric_names() -> list[str]:
    return list(_BUILTIN_METRIC_NAMES)


def add_gating_arguments(sub: Any) -> None:
    """The CI-gating and export flags of ``evaluate`` (see docs/cli.md for exit codes)."""
    gate = sub.add_argument_group(
        "CI gating (exit codes: 3 score, 4 errors, 5 incomplete, 6 regression)"
    )
    gate.add_argument(
        "--fail-under",
        action="append",
        default=[],
        metavar="[METRIC=]SCORE",
        help="Exit 3 if a metric's aggregate is below SCORE. 'exact_match=0.9' gates one "
        "metric; a bare '0.9' gates every metric. Repeatable.",
    )
    gate.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit 4 if any row errored (the agent raised, or a metric failed).",
    )
    gate.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="Exit 5 if any row was dropped as a transient infrastructure fault, so the "
        "score covers only part of the dataset.",
    )
    gate.add_argument(
        "--baseline",
        metavar="RESULTS.json",
        help="Compare with a previous run's --output file: per-metric deltas and the rows "
        "that regressed or improved.",
    )
    gate.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="With --baseline: exit 6 if any metric's aggregate or any row's score dropped "
        "by more than --regression-tolerance. For an agent whose answers vary, add "
        "--regression-alpha.",
    )
    gate.add_argument(
        "--regression-alpha",
        type=float,
        default=None,
        metavar="ALPHA",
        help="For an agent or a judge whose answers vary from run to run: exit 6 only if a "
        "metric dropped by more than chance explains, by a paired test over the rows. At "
        "most this share of unchanged runs fail; 0.05 is usual.",
    )
    gate.add_argument(
        "--regression-tolerance",
        type=float,
        default=0.0,
        metavar="DELTA",
        help="Score drop tolerated before --fail-on-regression fires (default 0). It holds "
        "for each row as well, unless --row-regression-tolerance is given.",
    )
    gate.add_argument(
        "--row-regression-tolerance",
        type=float,
        default=None,
        metavar="DELTA",
        help="The same for a single row's score (default: --regression-tolerance).",
    )
    gate.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="With --baseline: exit 6 if rows in the baseline are absent from this run. "
        "Dropping the rows an agent fails raises its score; this catches that.",
    )
    out = sub.add_argument_group("result export")
    out.add_argument("--output", metavar="PATH", help="Write full per-row results as JSON to PATH.")
    out.add_argument(
        "--junit",
        metavar="PATH",
        help="Write JUnit XML to PATH: one testcase per row x metric; a case fails below its "
        "--fail-under threshold (default: the harness failure threshold, 1.0).",
    )


def add_optimize_result_arguments(sub: Any) -> None:
    """Flags shared by ``optimize`` and ``train`` for keeping and gating a result."""
    sub.add_argument(
        "--output",
        metavar="PATH",
        help="Write the result (scores, significance, best config, recommendations) as "
        "JSON to PATH.",
    )
    sub.add_argument(
        "--fail-if-not-improved",
        action="store_true",
        help="Exit 7 unless the run found an improvement that passed its significance "
        "check (for CI: 'did tuning actually help?').",
    )
    sub.add_argument(
        "--fail-if-not-verified",
        action="store_true",
        help="Stricter: exit 7 unless the gain was confirmed on held-out rows the search "
        "never saw (needs --val-data / a val_path, or a dataset big enough to split).",
    )
    limits = sub.add_argument_group(
        "run limits",
        "Stop a search by what it spends. The best configuration found so far is kept.",
    )
    limits.add_argument(
        "--max-agent-calls",
        type=int,
        metavar="N",
        help="Stop the search after N calls to the agent, retries included.",
    )
    limits.add_argument(
        "--max-seconds",
        type=float,
        metavar="SECONDS",
        help="Stop the search after this much wall-clock time.",
    )
    limits.add_argument(
        "--max-tokens",
        type=int,
        metavar="N",
        help="Stop the search after N reported tokens: the agent's, the scoring judge's and "
        "the proposers' (prompt rewrites, critiques). An agent or judge that reports no "
        "usage is not limited by this.",
    )
    limits.add_argument(
        "--max-cost",
        type=float,
        metavar="AMOUNT",
        help="Stop the search after this much spend, in the currency of the prices given to "
        "adapt_agent.optimization.set_model_prices (agent, scoring judge and proposers). "
        "Usage with no price attached is not limited by this.",
    )
    limits.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="Give up on one call to the agent after this long; the row counts as an error.",
    )
    limits.add_argument(
        "--checkpoint",
        metavar="PATH",
        help="Append every measured configuration to this JSON Lines file. Re-running the "
        "same command after a crash reads them back instead of paying for them again.",
    )
    limits.add_argument(
        "--checkpoint-tag",
        metavar="LABEL",
        help="A label for the checkpoint (for example the agent's version). A file written "
        "under another label is refused rather than resumed.",
    )
    verdict = sub.add_argument_group(
        "verdict", "How the result is confirmed, and what a candidate must not make worse."
    )
    verdict.add_argument(
        "--verify",
        choices=("holdout", "cv"),
        help="holdout (default): confirm on held-out rows when there are any. cv: "
        "cross-validate, for a dataset too small to give up a hold-out; costs "
        "--cv-folds + 1 searches.",
    )
    verdict.add_argument(
        "--cv-folds",
        type=int,
        metavar="K",
        help="Folds for --verify cv (default 5; needs at least two rows per fold).",
    )
    verdict.add_argument(
        "--constraint",
        action="append",
        default=[],
        metavar="MEASURE<=LIMIT",
        help="A guardrail a candidate must keep to be accepted (repeatable). MEASURE is "
        "latency, latency_p95, cost or tokens (the agent's own spend), judge_cost or "
        "judge_tokens (the scoring judge's), total_cost or total_tokens (both together), "
        "a metric name or a usage key. LIMIT is relative to the baseline: "
        "'latency_p95<=1.2' allows 20%% slower. Append ':absolute' for a plain bound: "
        "'safety>=0.95:absolute'.",
    )


def prog_name() -> str:
    """The console-script name to show in help output.

    Both ``adapt`` and ``adapt-agent`` invoke this CLI; echo back whichever the
    user typed, falling back to the canonical name (e.g. under ``python -m`` or
    in tests, where ``sys.argv[0]`` is something else entirely).
    """
    invoked = os.path.basename(sys.argv[0] or "")
    return invoked if invoked in _PROG_NAMES else "adapt-agent"


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser: every command and every flag it accepts.

    Separate from :func:`main` so the interface can be inspected without
    running a command -- by the docs, and by the test that records the public
    surface so a removed or renamed flag shows up in review.
    """
    parser = argparse.ArgumentParser(
        prog=prog_name(),
        description=f"ADAPT-Agent: {_TAGLINE}.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("info", help="Display information about ADAPT-Agent")

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a guardrail config (JSON); a training config is checked as "
        "'train --check' does",
    )
    validate_parser.add_argument(
        "config_file", help="Path to a guardrail config (JSON) or a training config (YAML/JSON)"
    )
    validate_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Optimize an agent as described by a YAML/JSON training config "
        "('optimize', driven by a file instead of flags)",
    )
    train_parser.add_argument("config_file", help="Path to a YAML or JSON training config")
    train_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )
    train_parser.add_argument(
        "--check",
        action="store_true",
        help="Parse and validate the config, then stop: nothing is imported or run, and no "
        "model is called. Exits 1 with the problem if the config is invalid.",
    )
    train_parser.add_argument(
        "--save-config",
        metavar="FILE",
        help="Write the winning configuration to this file (.json flat, .yaml/.yml nested). "
        "Without it the result is only printed. Values that cannot round-trip (live tools, "
        "callables) are listed, not written.",
    )
    add_optimize_result_arguments(train_parser)

    install_parser = subparsers.add_parser(
        "install", help="Install a bundled agent skill into a skills directory"
    )
    install_parser.add_argument(
        "what",
        metavar="{skill,skills}",
        choices=["skill", "skills"],
        help="What to install (currently: agent skills)",
    )
    install_parser.add_argument(
        "name",
        nargs="?",
        help="Skill to install (default: every bundled skill).",
    )
    install_parser.add_argument(
        "--target",
        choices=_SKILL_TARGETS,
        default="project",
        help="Where to install: 'project' (./.claude/skills, the default) or "
        "'user' (~/.claude/skills).",
    )
    install_parser.add_argument(
        "--dir",
        dest="directory",
        help="Explicit skills directory, overriding --target (for tools that "
        "read SKILL.md folders from elsewhere).",
    )
    install_parser.add_argument(
        "--force", action="store_true", help="Replace an existing installation."
    )
    install_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )

    skills_parser = subparsers.add_parser("skills", help="List the bundled agent skills")
    skills_parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the installed skills against this library version and "
        "exit non-zero if any is missing, stale, or of unknown version.",
    )
    skills_parser.add_argument(
        "--target",
        choices=_SKILL_TARGETS,
        default="project",
        help="Which installation --check inspects (default: project).",
    )
    skills_parser.add_argument(
        "--dir",
        dest="directory",
        help="Explicit skills directory for --check, overriding --target.",
    )
    skills_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )

    monitor_parser = subparsers.add_parser(
        "monitor",
        help="Print a one-shot readiness snapshot of the controls a guardrail config loads "
        "(does not stay running)",
    )
    monitor_parser.add_argument("--agent-id", required=True, help="Agent identifier")
    monitor_parser.add_argument("--config", help="Optional path to a JSON configuration file")
    monitor_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="Check an LLM judge against human-labelled outputs"
    )
    calibrate_parser.add_argument(
        "labels_file",
        help="Labelled rows (.jsonl, .json or .csv): input, output, optional expected and "
        "criteria, and label (pass/fail) and/or human_score in [0, 1].",
    )
    calibrate_parser.add_argument(
        "--judge", required=True, help="LLM-judge provider (e.g. claude, openai, gemini)."
    )
    calibrate_parser.add_argument("--judge-model", help="Model id for the judge provider.")
    add_judge_tuning_arguments(calibrate_parser)
    calibrate_parser.add_argument(
        "--threshold",
        type=float,
        help="Pass mark applied to the judge's score and to a human_score "
        "(default: the judge's own pass threshold).",
    )
    calibrate_parser.add_argument(
        "--criteria", help="Task criteria for rows that do not carry their own."
    )
    calibrate_parser.add_argument(
        "--min-kappa",
        type=float,
        metavar="K",
        help="Exit 3 when Cohen's kappa is below K, or cannot be computed.",
    )
    calibrate_parser.add_argument(
        "--min-accuracy",
        type=float,
        metavar="A",
        help="Exit 3 when the judge agrees with the labels on less than this share of rows.",
    )
    calibrate_parser.add_argument(
        "--show",
        type=int,
        default=5,
        metavar="N",
        help="Disagreements to print (default 5; --output and --json carry all of them).",
    )
    calibrate_parser.add_argument("--output", metavar="PATH", help="Write the report as JSON.")
    calibrate_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output"
    )

    harvest_parser = subparsers.add_parser(
        "harvest", help="Turn a harness run log into golden-row candidates to review"
    )
    harvest_parser.add_argument("run_log", help="A run log (JSONL) written by a harness RunLog")
    harvest_parser.add_argument(
        "--out",
        metavar="FILE",
        help="Write the rows (JSONL) to this new file; an existing file is never overwritten. "
        "Default: standard output.",
    )
    harvest_parser.add_argument(
        "--stop-reason",
        action="append",
        default=[],
        metavar="REASON",
        help="Keep only runs that ended with this stop reason (repeatable).",
    )
    harvest_parser.add_argument(
        "--blocked",
        action="store_true",
        help="Keep only runs in which the gate refused a call or withheld a result.",
    )
    harvest_parser.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="Keep a random N of the rows, in log order.",
    )
    harvest_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="S",
        help="Seed for --sample: the same seed picks the same rows (default: 0).",
    )

    tui_parser = subparsers.add_parser("tui", help="Inspect a saved optimization run")
    tui_parser.add_argument("result", nargs="?", help="Optimization result JSON file")
    tui_parser.add_argument("--checkpoint", metavar="PATH", help="Trial checkpoint JSONL file")
    tui_parser.add_argument("--plain", action="store_true", help="Print a summary without a TUI")

    # `evaluate` and `optimize` share the same target/dataset/metric/judge options.
    for name, help_text in (
        ("evaluate", "Evaluate an agent against a golden dataset"),
        ("optimize", "Optimize an agent against a golden dataset"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "target",
            help="Agent to load as 'module:attribute' (append '()' to call a factory). "
            "May be an OptimizableAgent, a framework object, or a runner callable.",
        )
        sub.add_argument(
            "--data", required=True, help="Golden dataset file (.json / .jsonl / .csv)"
        )
        sub.add_argument(
            "--component",
            action="append",
            default=[],
            metavar="NAME=module:attr",
            help="Register a named framework component to introspect (repeatable).",
        )
        sub.add_argument(
            "--runner",
            help="Runner callable as 'module:attribute' (append '()' to call a factory).",
        )
        sub.add_argument(
            "--metric",
            action="append",
            default=[],
            metavar="NAME",
            help=f"Built-in metric to apply (repeatable): {sorted(builtin_metric_names())}, "
            'plus "judge" to grade every row with the --judge provider explicitly.',
        )
        sub.add_argument("--judge", help="LLM-judge provider (e.g. claude, openai, gemini).")
        sub.add_argument("--judge-model", help="Model id for the judge provider.")
        add_judge_tuning_arguments(sub)
        sub.add_argument("--primary", help="Name of the primary (headline) metric.")
        sub.add_argument(
            "--extract-output",
            action="store_true",
            help="Unwrap framework-native results (AgentRunResult, LangGraph "
            "state, ADK events, ...) to final response text before scoring.",
        )
        sub.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
        sub.add_argument(
            "--concurrency",
            type=int,
            default=1,
            metavar="N",
            help="Run N rows at once (thread pool; default 1 = serial).",
        )
        if name == "evaluate":
            add_gating_arguments(sub)
        if name == "optimize":
            sub.add_argument(
                "--optimizer",
                default="default",
                choices=sorted(_OPTIMIZER_CHOICES),
                help="Search strategy (default: 'default' pipeline).",
            )
            sub.add_argument(
                "--max-evals",
                type=int,
                default=60,
                metavar="N",
                help="Evaluation budget: candidate configurations tried (default: 60).",
            )
            sub.add_argument(
                "--seed",
                type=int,
                default=0,
                metavar="N",
                help="RNG seed for reproducibility (default: 0).",
            )
            sub.add_argument(
                "--alpha",
                type=float,
                help="Significance level a gain must meet to count as an improvement "
                "(default: 0.05).",
            )
            sub.add_argument(
                "--repeats",
                type=int,
                help="Measure each comparison this many times. Default: once, or three "
                "times when the agent is detected to be non-deterministic.",
            )
            sub.add_argument(
                "--holdout-fraction",
                type=float,
                help="Share of the dataset held out to confirm a gain when --val-data is "
                "not given (default: 0.25).",
            )
            sub.add_argument("--val-data", help="Optional held-out dataset for validation.")
            sub.add_argument(
                "--save-config",
                metavar="FILE",
                help="Write the winning configuration to this file (.json flat, .yaml/.yml "
                "nested). Without it the result is only printed. Values that cannot "
                "round-trip (live tools, callables) are listed, not written.",
            )
            add_optimize_result_arguments(sub)
            sub.add_argument("--verbose", action="store_true", help="Log each trial.")

    return parser


def subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """``{command name: its parser}`` for a parser built by :func:`build_parser`."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def main(args: list[str] | None = None) -> int:
    """Main entry point for the CLI.

    Args:
        args: Optional command-line arguments (defaults to ``sys.argv``).

    Returns:
        Process exit code (0 on success, non-zero on error).
    """
    parser = build_parser()
    parsed_args, unknown = parser.parse_known_args(args)
    if unknown:
        # Report a stray flag from the command typed: its usage line, unlike the top level's, helps.
        owner = subcommands(parser).get(parsed_args.command or "", parser)
        owner.error(f"unrecognized arguments: {' '.join(unknown)}")

    if not parsed_args.command:
        parser.print_help()
        return 0

    if parsed_args.command == "info":
        return cmd_info()
    if parsed_args.command == "validate":
        return cmd_validate(parsed_args.config_file, as_json=parsed_args.json)
    if parsed_args.command == "install":
        return cmd_install(parsed_args)
    if parsed_args.command == "skills":
        return cmd_skills(parsed_args)
    if parsed_args.command == "monitor":
        return cmd_monitor(
            parsed_args.agent_id, config_file=parsed_args.config, as_json=parsed_args.json
        )
    if parsed_args.command == "evaluate":
        return cmd_evaluate(parsed_args)
    if parsed_args.command == "optimize":
        return cmd_optimize(parsed_args)
    if parsed_args.command == "train":
        return cmd_train(parsed_args)
    if parsed_args.command == "tui":
        return cmd_tui(parsed_args)
    if parsed_args.command == "calibrate":
        return cmd_calibrate(parsed_args)
    if parsed_args.command == "harvest":
        return cmd_harvest(parsed_args)

    return 0


def cmd_tui(args: argparse.Namespace) -> int:
    from adapt_agent.cli.run_inspection import SavedRun

    try:
        run = SavedRun(
            Path(args.result) if args.result else None,
            Path(args.checkpoint) if args.checkpoint else None,
        )
        if args.plain:
            print(run.summary())
        else:
            from adapt_agent.cli.tui import display

            display(run)
    except (OSError, ValueError, RuntimeError) as exc:
        return fail(exc, as_json=False)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    return EXIT_OK


def cmd_harvest(args: argparse.Namespace) -> int:
    """Write golden-row candidates harvested from a harness run log."""
    from adapt_agent.harness.result import RUN_STOP_REASONS
    from adapt_agent.optimization.harvest import harvest, read_run_log, rows_to_jsonl, write_rows

    try:
        unknown = sorted(set(args.stop_reason) - RUN_STOP_REASONS)
        if unknown:
            raise ValueError(
                f"unknown --stop-reason {unknown}; a run ends with one of "
                f"{sorted(RUN_STOP_REASONS)}"
            )
        records = read_run_log(args.run_log)
        rows = harvest(
            records,
            stop_reasons=args.stop_reason or None,
            blocked=args.blocked,
            sample=args.sample,
            seed=args.seed,
        )
        if args.out:
            write_rows(rows, args.out)
        else:
            sys.stdout.write(rows_to_jsonl(rows))
    except (OSError, ValueError) as exc:
        return fail(exc, as_json=False)
    where = f" to {args.out}" if args.out else ""
    print(
        f"harvested {len(rows)} row(s) from {len(records)} run record(s){where}; "
        "fill in each row's expected answer before using it",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_info() -> int:
    """Display information about ADAPT-Agent."""
    prog = prog_name()
    print(f"ADAPT-Agent v{__version__}")
    print(f"{_TAGLINE[0].upper()}{_TAGLINE[1:]}.")
    print()
    print("Features:")
    print("  - Evals against a golden dataset: text/number/JSON checks, tool-call")
    print("    trajectories, multi-turn conversations and LLM-as-judge")
    print("  - Optimization of prompts, few-shot examples, models, hyperparameters,")
    print("    routing and tools, accepted only on a paired significance test")
    print("  - CI gating: score thresholds, baselines, JUnit and JSON reports")
    print("  - Works with LangGraph, Microsoft Agent Framework, Google ADK,")
    print("    Pydantic AI, CrewAI, OpenAI Agents SDK, Claude Agent SDK")
    print("  - Guardrails: firewall, policy rules, tool-call governance,")
    print("    heuristic prompt-injection detection, observability")
    print("  - A bundled agent skill so coding agents can drive all of the above")
    print()
    print("Get started:")
    print(f"  {prog} evaluate module:agent --data golden.jsonl --metric exact_match")
    print(f"  {prog} optimize module:agent --data golden.jsonl --metric exact_match \\")
    print("        --save-config tuned.yaml")
    print()
    print("(The name stands for Agent Development, Assessment, Protection & Tuning.)")
    print(f"Install the agent skill with: {prog} install skill")
    print("For more information, visit: https://github.com/CodeHalwell/ADAPT-Agent")
    return 0


def load_config(config_file: str) -> dict[str, Any]:
    """Load and JSON-parse a configuration file.

    Args:
        config_file: Path to the JSON configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON or not a JSON object.
    """
    with open(config_file, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a JSON object")
    return data


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate a parsed configuration dictionary.

    Checks that policy rule conditions parse, regex patterns compile, and
    action/severity values are valid.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        A list of human-readable error strings. An empty list means the
        configuration is valid.
    """
    errors: list[str] = []
    rules = config.get("policy_rules", [])
    if not isinstance(rules, list):
        errors.append("'policy_rules' must be a list")
        rules = []
    for index, rule in enumerate(rules):
        errors.extend(rule_errors(f"policy_rules[{index}]", rule))
    errors.extend(firewall_errors(config.get("firewall", {})))
    errors.extend(adversarial_errors(config.get("adversarial", {})))
    return errors


def rule_errors(label: str, rule: Any) -> list[str]:
    """What is wrong with one entry of ``policy_rules``."""
    if not isinstance(rule, dict):
        return [f"{label} must be an object"]
    errors: list[str] = []
    if not rule.get("name"):
        errors.append(f"{label} is missing required field 'name'")
    condition = rule.get("condition")
    errors.extend(condition_errors(label, condition))
    errors.extend(action_errors(label, rule.get("action", "warn"), condition))
    severity = rule.get("severity", "medium")
    if severity not in VALID_SEVERITIES:
        errors.append(
            f"{label}.severity '{severity}' is invalid (expected one of {sorted(VALID_SEVERITIES)})"
        )
    return errors


def condition_errors(label: str, condition: Any) -> list[str]:
    """What is wrong with a rule's condition.

    The expression gets the check ``PolicyEnforcer.add_rule`` applies, so a
    config that validates here is one whose rules will actually register.
    """
    if not condition:
        return [f"{label} is missing required field 'condition'"]
    if not isinstance(condition, str):
        return [f"{label}.condition must be a string"]
    if len(condition) > _MAX_CONDITION_LENGTH:
        return [f"{label}.condition exceeds maximum length of {_MAX_CONDITION_LENGTH}"]
    try:
        validate_condition(condition)
    except ValueError as exc:
        detail = str(exc)
        prefix = "Condition is not a valid expression: "
        if detail.startswith(prefix):
            return [f"{label}.condition is not a valid expression: {detail.removeprefix(prefix)}"]
        return [f"{label}.condition cannot be evaluated: {detail}"]
    return []


def action_errors(label: str, action: Any, condition: Any) -> list[str]:
    """What is wrong with a rule's action.

    A framework can pause a *tool call* for a human, but not a message that has
    already arrived, so the engine honours ``require_approval`` only on a
    tool-scoped rule; anywhere else it would silently not pause.
    """
    if action not in VALID_ACTIONS:
        return [f"{label}.action '{action}' is invalid (expected one of {sorted(VALID_ACTIONS)})"]
    if (
        action == REQUIRE_APPROVAL
        and isinstance(condition, str)
        and "tool" not in condition_names(condition)
    ):
        return [
            f"{label}.action 'require_approval' needs a tool-scoped rule: the condition "
            "must reference 'tool' (e.g. \"tool['name'] == 'delete_db'\")"
        ]
    return []


def firewall_errors(firewall: Any) -> list[str]:
    """What is wrong with the ``firewall`` section."""
    if not isinstance(firewall, dict):
        return ["'firewall' must be an object"]
    errors: list[str] = []
    for key in ("blocked_patterns", "allowed_patterns"):
        errors.extend(pattern_errors(f"firewall.{key}", firewall.get(key, [])))
    max_len = firewall.get("max_content_length")
    if max_len is not None and (not isinstance(max_len, int) or max_len <= 0):
        errors.append("firewall.max_content_length must be a positive integer")
    return errors


def pattern_errors(label: str, patterns: Any) -> list[str]:
    """What is wrong with a list of firewall regexes."""
    if not isinstance(patterns, list):
        return [f"{label} must be a list"]
    errors: list[str] = []
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str):
            errors.append(f"{label}[{index}] must be a string")
            continue
        try:
            re.compile(pattern)
        except re.error as exc:
            errors.append(f"{label}[{index}] is not a valid regex: {exc}")
    return errors


def adversarial_errors(adversarial: Any) -> list[str]:
    """What is wrong with the ``adversarial`` section."""
    if not isinstance(adversarial, dict):
        return ["'adversarial' must be an object"]
    attack_patterns = adversarial.get("attack_patterns", [])
    if not isinstance(attack_patterns, list):
        return ["adversarial.attack_patterns must be a list"]
    if any(not isinstance(p, str) for p in attack_patterns):
        return ["adversarial.attack_patterns must contain only strings"]
    return []


def condition_names(condition: str) -> set[str]:
    """Bare names a condition references; empty if it does not parse."""
    import ast

    try:
        tree = ast.parse(condition, mode="eval")
    except SyntaxError:
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def is_training_config(config_file: str) -> bool:
    """Whether ``config_file`` looks like an ``adapt train`` config, not a guardrail one.

    The two share nothing but being "a config": a guardrail config is JSON with
    ``policy_rules`` / ``firewall`` / ``adversarial``; a training config is YAML
    (or JSON) with a ``target`` and a ``dataset``. Telling them apart here means
    ``validate train.yaml`` checks the file instead of failing on "Invalid
    JSON", which said nothing about what was actually wrong.
    """
    lower = config_file.lower()
    if lower.endswith((".yaml", ".yml")):
        return True
    try:
        with open(config_file, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    guardrail_keys = {"policy_rules", "firewall", "adversarial"}
    return (
        isinstance(data, dict)
        and bool({"target", "dataset"} & set(data))
        and not guardrail_keys & set(data)
    )


def check_training_config(config_file: str) -> tuple[Any, list[str]]:
    """Parse and validate a training config without importing or running anything.

    Returns ``(config, errors)``; ``config`` is ``None`` when it did not parse.
    Beyond what the parser checks, a dataset file that does not exist is
    reported here -- it is the commonest reason a run that "validated" then
    fails at its first step.

    The metrics and the primary metric are checked by building the harness,
    with a stand-in in the judge's place: building the real one needs its SDK
    and usually a key, which a validation step should not.
    """
    from adapt_agent.optimization import config as training
    from adapt_agent.optimization.config import load_training_config

    try:
        config = load_training_config(config_file)
    except Exception as exc:  # noqa: BLE001 - every parse failure is a validation result
        return None, [str(exc)]

    errors: list[str] = []
    config_dir = Path(config_file).resolve().parent
    for label, raw in (
        ("dataset.path", getattr(config.dataset, "path", None)),
        ("dataset.val_path", getattr(config.dataset, "val_path", None)),
    ):
        if raw:
            errors.extend(dataset_file_errors(config, label, raw, config_dir))
    try:
        training.build_harness(config, _JudgeStandIn() if config.judge is not None else None)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        errors.append(str(exc))
    return config, errors


def dataset_file_errors(config: Any, label: str, raw: Any, config_dir: Path) -> list[str]:
    """What would stop a run at its first step when it loads this dataset file.

    The file is loaded, not just looked for: one that exists but does not
    parse, or has no rows, fails the run all the same.
    """
    import dataclasses

    from adapt_agent.optimization import config as training

    candidate = Path(str(raw))
    if not candidate.exists() and not (config_dir / candidate).exists():
        return [f"{label}: no such file {str(raw)!r}"]
    try:
        rows = training.build_dataset(dataclasses.replace(config.dataset, path=str(raw)))
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return [f"{label}: {exc}"]
    if not rows:
        return [f"{label}: {str(raw)!r} has no rows"]
    if label == "dataset.path":
        return cv_fold_errors(config, raw, len(rows))
    return []


def cv_fold_errors(config: Any, raw: Any, n_rows: int) -> list[str]:
    """Cross-validation needs two rows a fold, unless a separate validation set takes over."""
    if config.optimizer.verify != "cv" or config.dataset.val_path:
        return []
    folds = config.optimizer.cv_folds or 5
    if n_rows >= 2 * folds:
        return []
    return [
        f"optimizer.verify: cv with cv_folds={folds} needs at least "
        f"{2 * folds} rows; {str(raw)!r} has {n_rows}"
    ]


class _JudgeStandIn:
    """Supplies the judge's metric by name so a harness can be built without a model."""

    def as_metric(self, name: str = "judge", **_: Any) -> Any:
        from adapt_agent.optimization.metrics import Metric

        return Metric(name, lambda output, expected: 0.0)


def training_config_summary(config: Any) -> dict[str, Any]:
    """The parts of a training config worth reading back before spending money on it."""
    optimizer = config.optimizer
    judge = config.judge
    return {
        "entrypoint": getattr(config.target, "entrypoint", None),
        "components": sorted(getattr(config.target, "components", None) or {}),
        "dataset": getattr(config.dataset, "path", None),
        "val_dataset": getattr(config.dataset, "val_path", None),
        "metrics": [m if isinstance(m, str) else dict(m) for m in config.metrics],
        "primary_metric": config.primary_metric,
        "judge": (
            {"provider": getattr(judge, "provider", None), "model": getattr(judge, "model", None)}
            if judge is not None
            else None
        ),
        "optimizer": getattr(optimizer, "type", None),
        "max_evals": getattr(optimizer, "max_evals", None),
        "parameters": [getattr(p, "name", None) for p in config.parameters],
    }


def report_training_check(config_file: str, as_json: bool) -> int:
    """Shared body of ``train --check`` and ``validate <training config>``."""
    config, errors = check_training_config(config_file)
    summary = training_config_summary(config) if config is not None else None
    if as_json:
        payload: dict[str, Any] = {"valid": not errors, "kind": "training", "errors": errors}
        if summary is not None:
            payload["summary"] = summary
        print(json.dumps(payload, indent=2, default=str))
        return 1 if errors else 0
    if errors:
        print_invalid("Training config", errors)
        return 1
    assert summary is not None
    print_training_summary(summary)
    return 0


def print_training_summary(summary: dict[str, Any]) -> None:
    """Read a valid training config back, as :func:`training_config_summary` gives it."""
    print("Training config is valid. Nothing was imported or run.")
    print(f"  entrypoint : {summary['entrypoint']}")
    if summary["components"]:
        print(f"  components : {', '.join(summary['components'])}")
    print(f"  dataset    : {summary['dataset']}")
    if summary["val_dataset"]:
        print(f"  validation : {summary['val_dataset']}")
    metric_names = [m if isinstance(m, str) else str(m.get("name")) for m in summary["metrics"]]
    print(f"  metrics    : {', '.join(metric_names)}")
    if summary["judge"]:
        model = summary["judge"]["model"] or "provider default"
        print(f"  judge      : {summary['judge']['provider']} ({model})")
    print(f"  optimizer  : {summary['optimizer']} (max_evals={summary['max_evals']})")
    if summary["parameters"]:
        print(f"  parameters : {', '.join(str(n) for n in summary['parameters'])}")


def print_invalid(what: str, errors: list[str]) -> None:
    """List the errors that make a config invalid."""
    print(f"{what} is INVALID ({len(errors)} error(s)):")
    for error in errors:
        print(f"  - {error}")


def print_error(payload: dict[str, Any], text: str, as_json: bool) -> int:
    """Print an error as ``payload`` (with ``--json``) or as ``text``, and return exit code 1."""
    print(json.dumps(payload, indent=2) if as_json else text)
    return 1


def cmd_validate(config_file: str, as_json: bool = False) -> int:
    """Validate a guardrail config, or a training config when that is what the file is."""
    if os.path.exists(config_file) and is_training_config(config_file):
        return report_training_check(config_file, as_json)
    try:
        config = load_config(config_file)
    except (OSError, ValueError) as exc:
        return print_error({"valid": False, "errors": [str(exc)]}, f"ERROR: {exc}", as_json)

    errors = validate_config(config)
    if as_json:
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    elif errors:
        print_invalid("Configuration", errors)
    else:
        rule_count = len(config.get("policy_rules", []))
        print(f"Configuration is valid. ({rule_count} policy rule(s))")
    return 1 if errors else 0


# -- agent skills --------------------------------------------------------------


def display_path(path: Any) -> str:
    """Render a path relative to the working directory when it is inside it."""
    path = Path(path)
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def cmd_install(args: Any) -> int:
    """Install bundled agent skill(s) into a skills directory."""
    # Imported lazily so `info`/`validate` stay fast.
    from adapt_agent.skills import install_all, install_skill

    try:
        if args.name:
            results = [
                install_skill(args.name, args.directory, target=args.target, force=args.force)
            ]
        else:
            results = install_all(args.directory, target=args.target, force=args.force)
    except Exception as exc:
        return fail(exc, args.json)

    if args.json:
        print(
            json.dumps(
                {"status": "ok", "installed": [r.to_dict() for r in results]},
                indent=2,
            )
        )
        return 0

    if not results:
        print("No bundled skills to install.")
        return 0

    for result in results:
        verb = "Updated" if result.replaced else "Installed"
        version = f" v{result.version}" if result.version else ""
        print(
            f"{verb} the '{result.skill.name}' skill{version} "
            f"({len(result.files)} files) -> {display_path(result.path)}"
        )
    where = "this project" if args.target == "project" and not args.directory else "you"
    print(f"An agent working with {where} will now discover it automatically.")
    return 0


def cmd_skills(args: Any) -> int:
    """List the agent skills bundled with the installed package."""
    from adapt_agent.skills import available_skills

    try:
        skills = available_skills()
    except Exception as exc:
        return fail(exc, args.json)

    if getattr(args, "check", False):
        return cmd_skills_check(args, skills)

    if args.json:
        print(json.dumps({"skills": [s.to_dict() for s in skills]}, indent=2))
        return 0

    if not skills:
        print("No skills are bundled with this installation.")
        return 0

    print(f"{len(skills)} bundled skill(s):")
    for skill in skills:
        print(f"  {skill.name} ({len(skill.files)} files)")
        if skill.description:
            print(f"    {first_sentence(skill.description)}")
    print()
    print(f"Install with: {prog_name()} install skill [NAME] [--target project|user]")
    return 0


def cmd_skills_check(args: Any, skills: list[Any]) -> int:
    """Report installed-vs-running for each bundled skill; non-zero if any is not current.

    An installed skill does not follow the library when it is upgraded, and
    until it carried a manifest nothing in the directory said which version it
    was -- so a stale copy could feed an agent guidance from an older release,
    including behaviour that had since been fixed, and only a hand diff against
    the wheel would show it. The exit code is the point: this belongs in CI
    next to the lint step, not in someone's memory.

    A locally modified skill is reported but is *not* a failure: editing your
    own copy on purpose is supported, and failing a build over it would teach
    people to stop running the check.
    """
    from adapt_agent.skills import skill_status

    try:
        statuses = [skill_status(skill, args.directory, target=args.target) for skill in skills]
    except Exception as exc:
        return fail(exc, args.json)

    outdated = [s for s in statuses if not s.present or s.unknown or s.stale]

    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok" if not outdated else "outdated",
                    "skills": [s.to_dict() for s in statuses],
                },
                indent=2,
            )
        )
        return 1 if outdated else 0

    if not statuses:
        print("No bundled skills to check.")
        return 0

    for status in statuses:
        print(f"  {status.summary()}")
    if outdated:
        names = " ".join(sorted({s.name for s in outdated}))
        # Only advise --force when there is something to replace: a first install needs none.
        force = " --force" if any(s.present for s in outdated) else ""
        print()
        print(f"Install with: {prog_name()} install skill {names}{force}")
        return 1
    print()
    print("Installed skills match this library version.")
    return 0


def first_sentence(text: str, limit: int = 160) -> str:
    """First sentence of a description, truncated for a one-line listing."""
    sentence = text.strip().split(". ")[0].rstrip(".")
    if len(sentence) > limit:
        return sentence[: limit - 1].rstrip() + "…"
    return sentence + "."


def cmd_monitor(agent_id: str, config_file: str | None = None, as_json: bool = False) -> int:
    """Initialise the observability stack for an agent and report readiness."""
    # Imported lazily to keep `info`/`validate` fast and dependency-light.
    from adapt_agent.observability import AgentObserver

    controls = count_controls({})
    if config_file is not None:
        try:
            config = load_config(config_file)
        except (OSError, ValueError) as exc:
            return print_error({"status": "error", "error": str(exc)}, f"ERROR: {exc}", as_json)
        errors = validate_config(config)
        if errors:
            return print_error(
                {"status": "error", "error": "invalid configuration", "errors": errors},
                "ERROR: configuration is invalid; run 'adapt-agent validate' for details.",
                as_json,
            )
        controls = count_controls(config)

    observer = AgentObserver()
    observer.log("info", f"Monitoring initialised for agent '{agent_id}'", agent_id=agent_id)

    status = {
        "status": "ready",
        "agent_id": agent_id,
        "version": __version__,
        "controls": controls,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    if as_json:
        print(json.dumps(status, indent=2))
    else:
        print(f"Monitoring agent: {agent_id}")
        print(f"Status: {status['status']}")
        print("Configured controls:")
        for key, value in controls.items():
            print(f"  - {key}: {value}")
    return 0


def count_controls(config: dict[str, Any]) -> dict[str, int]:
    """How many controls of each kind a valid guardrail config loads."""
    firewall = config.get("firewall", {})
    return {
        "policy_rules": len(config.get("policy_rules", [])),
        "firewall_blocked_patterns": len(firewall.get("blocked_patterns", [])),
        "firewall_allowed_patterns": len(firewall.get("allowed_patterns", [])),
        "adversarial_patterns": len(config.get("adversarial", {}).get("attack_patterns", [])),
    }


# -- optimize / evaluate ------------------------------------------------------


def load_object(spec: str) -> Any:
    """Import and return the object named by ``module:attribute``.

    A trailing ``()`` calls the resolved object (a zero-arg factory). The current
    working directory is added to ``sys.path`` so a user's project is importable.

    Raises:
        ValueError: If ``spec`` is not of the form ``module:attribute``.
        ImportError / AttributeError: If the module or attribute cannot be found.
    """
    import importlib

    call = spec.endswith("()")
    if call:
        spec = spec[:-2]
    module_name, sep, attr_path = spec.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(f"Expected 'module:attribute', got {spec!r}")

    make_importable(os.getcwd())
    obj: Any = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj() if call else obj


def make_importable(directory: str) -> None:
    """Let the user's project be imported from ``directory``, which goes *last* on ``sys.path``.

    Appending means an installed or standard-library package always wins over
    a file of the same name there. Prepending would invite an import hijack: a
    local ``os.py`` or ``requests.py`` would shadow the real module and run on
    import.
    """
    if directory not in sys.path:
        sys.path.append(directory)


def load_dataset(path: str) -> Any:
    """Load a golden dataset, dispatching by file extension."""
    from adapt_agent.optimization import GoldenDataset

    lower = path.lower()
    if lower.endswith(".jsonl"):
        return GoldenDataset.from_jsonl(path)
    if lower.endswith(".json"):
        return GoldenDataset.from_json(path)
    if lower.endswith(".csv"):
        return GoldenDataset.from_csv(path)
    raise ValueError(f"Unsupported dataset extension for {path!r} (use .json/.jsonl/.csv)")


def build_components(specs: list[str]) -> dict[str, Any]:
    """Parse repeated ``NAME=module:attr`` component specs into live objects."""
    components: dict[str, Any] = {}
    for item in specs:
        name, sep, spec = item.partition("=")
        name = name.strip()
        if not sep or not name or not spec:
            raise ValueError(f"--component expects NAME=module:attr, got {item!r}")
        if name in components:
            raise ValueError(f"Duplicate --component name {name!r}")
        components[name] = load_object(spec)
    return components


def output_extractor(args: Any) -> Any:
    """Return the framework output extractor when ``--extract-output`` is set."""
    if not getattr(args, "extract_output", False):
        return None
    from adapt_agent.optimization import extract_output_text

    return extract_output_text


def add_judge_tuning_arguments(sub: Any) -> None:
    """The judge options shared by ``evaluate``, ``optimize`` and ``calibrate``."""
    sub.add_argument(
        "--judge-samples",
        type=int,
        metavar="N",
        help="Grade each output N times and use the mean (default 1). N judge calls per row.",
    )
    sub.add_argument(
        "--judge-rpm",
        type=float,
        metavar="N",
        help="Keep the judge under N requests a minute by waiting before each call.",
    )
    sub.add_argument(
        "--judge-tpm",
        type=float,
        metavar="N",
        help="Keep the judge under N tokens (input + output) a minute.",
    )


def judge_options(args: Any) -> dict[str, Any]:
    """The judge tuning flags as ``get_judge`` keyword arguments.

    Raises:
        ValueError: A flag is out of range, or is given without ``--judge``:
            a rate limit that silently applied to nothing would be worse than
            an error.
    """
    samples = getattr(args, "judge_samples", None)
    rpm = getattr(args, "judge_rpm", None)
    tpm = getattr(args, "judge_tpm", None)
    options: dict[str, Any] = {}
    if samples is not None:
        if samples < 1:
            raise ValueError("--judge-samples must be at least 1")
        options["samples"] = samples
    for flag, key, value in (
        ("--judge-rpm", "requests_per_minute", rpm),
        ("--judge-tpm", "tokens_per_minute", tpm),
    ):
        if value is None:
            continue
        if not value > 0:
            raise ValueError(f"{flag} must be greater than 0")
        options[key] = value
    if options and not getattr(args, "judge", None):
        raise ValueError(
            "--judge-samples, --judge-rpm and --judge-tpm configure the judge: "
            "add --judge PROVIDER"
        )
    return options


def build_judge(provider: str | None, model: str | None, **options: Any) -> Any:
    """Construct an LLM judge for a provider name, or ``None`` when unset."""
    if not provider:
        return None
    from adapt_agent.optimization.judges import get_judge

    return get_judge(provider, model=model, **options)


def build_metrics(names: list[str], judge: Any, primary: str | None) -> tuple[list[Any], str]:
    """Build the metric list (built-ins + optional judge) and the primary name.

    A supplied judge also grades every row, unless a metric already routes it:
    an explicit ``judge`` entry, or a ``checks`` dispatcher, which judges
    exactly the rows that declare a judge check. Grading every row anyway would
    burn judge calls the dataset opted out of.
    """
    from adapt_agent.optimization import checks, get_metric

    metrics: list[Any] = []
    for name in names:
        if name == "checks":
            # Judge-aware so dataset rows may declare {"check": "judge"}.
            metrics.append(checks(judge=judge))
        elif name in ("judge", "llm_judge"):
            if judge is None:
                raise ValueError(f"--metric {name} requires --judge PROVIDER.")
            metrics.append(judge.as_metric("judge"))
        else:
            metrics.append(get_metric(name))
    if judge is not None and not any(m.name in ("judge", "checks") for m in metrics):
        metrics.append(judge.as_metric("judge"))
    if not metrics:
        raise ValueError(
            "No metrics specified. Pass --metric NAME (one or more) and/or --judge PROVIDER."
        )
    return metrics, (primary or metrics[0].name)


def build_target(args: Any) -> Any:
    """Resolve the optimization target from the parsed CLI args."""
    from adapt_agent.optimization import OptimizableAgent, wrap
    from adapt_agent.optimization.target import default_agent_runner

    target_obj = load_object(args.target)
    components = build_components(args.component)
    explicit_runner = load_object(args.runner) if args.runner else None

    if components:
        # The target (or --runner) drives the whole system; the components supply the knobs.
        runner = default_agent_runner(
            explicit_runner if explicit_runner is not None else target_obj
        )
        return OptimizableAgent.from_components(components, runner=runner, name=args.target)
    if isinstance(target_obj, OptimizableAgent):
        if explicit_runner is not None:
            raise ValueError(
                f"--runner cannot be combined with {args.target!r}: it is already an "
                "OptimizableAgent, which carries its own runner. Drop --runner, or build "
                "the OptimizableAgent with the runner you want."
            )
        return target_obj
    if explicit_runner is None:
        return wrap(target_obj, name=args.target)
    return wrap(target_obj, runner=explicit_runner, name=args.target)


def build_optimizer(
    name: str,
    harness: Any,
    judge: Any,
    max_evals: int,
    seed: int,
    verbose: bool,
    *,
    alpha: float | None = None,
    repeats: int | None = None,
    holdout_fraction: float | None = None,
    limits: dict[str, Any] | None = None,
) -> Any:
    """Instantiate the requested optimizer strategy."""
    acceptance: dict[str, Any] = {
        key: value
        for key, value in (
            ("alpha", alpha),
            ("repeats", repeats),
            ("holdout_fraction", holdout_fraction),
        )
        if value is not None
    }
    acceptance.update(limits or {})
    from adapt_agent.optimization import (
        BootstrapFewShotOptimizer,
        CoordinateAscentOptimizer,
        EvolutionaryOptimizer,
        GridSearchOptimizer,
        RandomSearchOptimizer,
        make_default_optimizer,
    )

    if name == "default":
        return make_default_optimizer(
            harness, judge=judge, max_evals=max_evals, seed=seed, verbose=verbose, **acceptance
        )
    classes = {
        "coordinate_ascent": CoordinateAscentOptimizer,
        "bootstrap_few_shot": BootstrapFewShotOptimizer,
        "grid": GridSearchOptimizer,
        "random": RandomSearchOptimizer,
        "evolutionary": EvolutionaryOptimizer,
    }
    return classes[name](
        harness, max_evals=max_evals, seed=seed, judge=judge, verbose=verbose, **acceptance
    )


def cmd_calibrate(args: Any) -> int:
    """Grade human-labelled rows with a judge and report the agreement."""
    try:
        report = run_calibration(args)
    except Exception as exc:
        return fail(exc, args.json)

    failures = calibration_gates(args, report)
    exit_code = gate_exit_code(failures)
    payload = report.to_dict()
    payload["gates"] = gate_summary(failures)
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, default=str)
        except OSError as exc:
            return fail(exc, args.json)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return exit_code

    print(report)
    print_disagreements(report, args.show)
    if args.output:
        print(f"  report written to: {args.output}")
    print_gate_failures(failures)
    return exit_code


def run_calibration(args: Any) -> Any:
    """Check the flags, read the labelled rows and grade them with the judge.

    The labels are read before the judge is built: a bad file should not need
    a provider SDK or a key to be reported.
    """
    bounds = (
        ("--min-kappa", args.min_kappa, -1.0),
        ("--threshold", args.threshold, 0.0),
        ("--min-accuracy", args.min_accuracy, 0.0),
    )
    for flag, value, low in bounds:
        if value is not None and not low <= value <= 1.0:
            raise ValueError(f"{flag} must be between {low:g} and 1, got {value!r}")
    if args.show < 0:
        raise ValueError("--show must be 0 or more")
    options = judge_options(args)
    if args.output:
        check_writable_path(args.output, "--output", (".json",))
    from adapt_agent.optimization.calibration import calibrate_judge, load_labelled_rows
    from adapt_agent.optimization.evals import preflight_judge

    rows = load_labelled_rows(args.labels_file)
    if not rows:
        raise ValueError(f"{args.labels_file!r} has no rows; nothing to calibrate")
    judge = build_judge(args.judge, args.judge_model, **options)
    preflight_judge(judge)
    return calibrate_judge(judge, rows, threshold=args.threshold, criteria=args.criteria)


def calibration_gates(args: Any, report: Any) -> list[tuple[int, str]]:
    """Every failed ``calibrate`` gate as ``(exit code, message)``."""
    if report.n == 0:
        return [
            (
                EXIT_ERRORS,
                f"the judge could not grade any of the {report.n_errors} row(s): "
                "nothing was measured",
            )
        ]
    failures: list[tuple[int, str]] = []
    if args.min_kappa is not None:
        if report.cohen_kappa is None:
            failures.append(
                (
                    EXIT_THRESHOLD,
                    "Cohen's kappa cannot be computed: the judge and the labels each gave "
                    "one answer to every row. Label both passes and fails (--min-kappa)",
                )
            )
        elif report.cohen_kappa < args.min_kappa:
            failures.append(
                (
                    EXIT_THRESHOLD,
                    f"Cohen's kappa = {report.cohen_kappa:.3f} < {args.min_kappa:.3f} "
                    "(--min-kappa)",
                )
            )
    if args.min_accuracy is not None and (report.accuracy or 0.0) < args.min_accuracy:
        failures.append(
            (
                EXIT_THRESHOLD,
                f"accuracy = {report.accuracy or 0.0:.3f} < {args.min_accuracy:.3f} "
                "(--min-accuracy)",
            )
        )
    return failures


def print_disagreements(report: Any, show: int) -> None:
    """The first ``show`` rows on which the judge and the human labels disagree."""
    shown = report.disagreements[:show]
    if not shown:
        return
    print(f"  disagreements ({len(shown)} of {len(report.disagreements)}):")
    for row in shown:
        text = clip(" ".join(str(row.get("output", "")).split()))
        print(
            f"    row {row['index']}: human {row['human']}, judge {row['judge']} "
            f"({row['judge_score']:.2f}): {text}"
        )


def error_advice(exc: BaseException) -> tuple[int, str]:
    """The exit code and next step for an error that has a known remedy."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    if "CheckpointMismatchError" in names:
        return (
            EXIT_COULD_NOT_RUN,
            "The --checkpoint file was written by a different run (other rows, metrics, "
            "parameters or --checkpoint-tag). Nothing was evaluated. Delete the file or "
            "pass another path.",
        )
    if "HungAgentError" in names:
        return (
            EXIT_ERRORS,
            "The agent kept overrunning --timeout and the abandoned calls are still running, "
            "so the run was stopped. Find what the agent is waiting on (a model call "
            "without a timeout is the usual cause) or raise --timeout.",
        )
    return EXIT_COULD_NOT_RUN, ""


def fail(exc: Exception, as_json: bool) -> int:
    """Print an error (text or JSON) and return its exit code (1 unless it has its own)."""
    message = f"{type(exc).__name__}: {exc}"
    code, advice = error_advice(exc)
    if as_json:
        payload = {"status": "error", "error": message}
        if advice:
            payload["advice"] = advice
        print(json.dumps(payload, indent=2))
    else:
        print(f"ERROR: {message}")
        if advice:
            print(f"  {advice}")
    return code


def gate_exit_code(failed: list[tuple[int, str]]) -> int:
    """The exit code for a run's failed gates (most severe first): the first one's."""
    return failed[0][0] if failed else EXIT_OK


def gate_summary(failed: list[tuple[int, str]]) -> dict[str, Any]:
    """The ``gates`` entry of a JSON report."""
    return {
        "passed": not failed,
        "exit_code": gate_exit_code(failed),
        "failures": [message for _, message in failed],
    }


def print_gate_failures(failed: list[tuple[int, str]]) -> None:
    for code, message in failed:
        print(f"  GATE FAILED (exit {code}): {message}")


def clip(text: str, limit: int = 80) -> str:
    """``text`` cut to ``limit`` characters, ending in ``...`` when it was longer."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_config(config: dict[str, Any]) -> None:
    """One line per parameter of a configuration, each value's ``repr`` clipped."""
    for key, value in config.items():
        print(f"    - {key} = {clip(repr(value))}")


def write_json(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def parse_fail_under(specs: list[str], metric_names: list[str]) -> dict[str, float]:
    """Parse ``--fail-under`` values into ``{metric: threshold}``.

    A bare number applies to every metric; ``NAME=SCORE`` to one, and wins over
    a bare number for that metric whatever the order on the command line.

    Raises:
        ValueError: On a malformed value, a score outside ``[0, 1]``, or a
            metric that is not part of this evaluation -- a gate on a misspelt
            metric would otherwise never fire.
    """
    every: float | None = None
    named: dict[str, float] = {}
    for spec in specs:
        name, sep, raw = spec.rpartition("=")
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"--fail-under expects [METRIC=]SCORE, got {spec!r}") from None
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--fail-under score must be within [0, 1], got {spec!r}")
        if not sep:
            every = value
            continue
        name = name.strip()
        if name not in metric_names:
            raise ValueError(
                f"--fail-under names metric {name!r}, which this evaluation does not compute "
                f"(metrics: {metric_names})"
            )
        named[name] = value
    thresholds = dict.fromkeys(metric_names, every) if every is not None else {}
    thresholds.update(named)
    return thresholds


def score_note(report: Any, metric: str) -> str:
    """How many rows stand behind a metric's aggregate, said next to the number."""
    total = report.n_evaluated
    samples = report.metric_samples.get(metric, 0)
    if total and samples < total:
        return f"(PARTIAL: over {samples} of {total} rows; {total - samples} dropped as transient)"
    return f"(over {samples}/{total} rows)"


def evaluate_gates(
    args: Any, report: Any, thresholds: dict[str, float], comparison: Any
) -> list[tuple[int, str]]:
    """Every failed gate as ``(exit code, message)``, most severe first."""
    failed = [
        *error_gates(args, report),
        *incomplete_gates(args, report),
        *threshold_gates(report, thresholds),
        *comparison_gates(args, comparison),
    ]
    order = [EXIT_ERRORS, EXIT_INCOMPLETE, EXIT_THRESHOLD, EXIT_REGRESSION]
    return sorted(failed, key=lambda item: order.index(item[0]))


def error_gates(args: Any, report: Any) -> list[tuple[int, str]]:
    """The errors gate: every row errored, a metric measured nothing, or ``--fail-on-error``.

    A metric that raised on every row measured nothing: its 0.0 is the
    harness's error default, not a score. The usual cause is a judge that
    cannot run at all (no SDK, no key), which must not read as a pass.
    """
    total = report.n_evaluated
    if total and report.n_agent_errors == total:
        return [(EXIT_ERRORS, f"every row errored ({total}/{total}); nothing was measured")]
    dead = report.unmeasured_metrics
    if dead:
        return [
            (
                EXIT_ERRORS,
                f"metric(s) {dead} failed on every row they were given an answer for; nothing "
                "was measured -- see the '! row' lines for the cause",
            )
        ]
    if args.fail_on_error and (report.n_agent_errors or report.n_metric_errors):
        return [
            (
                EXIT_ERRORS,
                f"{report.n_agent_errors} row(s) errored and {report.n_metric_errors} row(s) "
                "had a metric fail (--fail-on-error)",
            )
        ]
    return []


def incomplete_gates(args: Any, report: Any) -> list[tuple[int, str]]:
    """The incomplete gate: every row was dropped as transient, or ``--fail-on-incomplete``."""
    total = report.n_evaluated
    if total and report.n_transient_errors == total:
        return [(EXIT_INCOMPLETE, "every row was dropped as transient; no score exists")]
    if args.fail_on_incomplete and (not report.is_complete or report.partial_metrics):
        return [
            (
                EXIT_INCOMPLETE,
                f"{report.n_transient_errors} row(s) dropped as transient; partial metrics: "
                f"{report.partial_metrics} (--fail-on-incomplete)",
            )
        ]
    return []


def threshold_gates(report: Any, thresholds: dict[str, float]) -> list[tuple[int, str]]:
    """The ``--fail-under`` gates whose metric scored below its cutoff."""
    failed = []
    for metric, cutoff in sorted(thresholds.items()):
        value = report.aggregate.get(metric, 0.0)
        if value < cutoff:
            failed.append((EXIT_THRESHOLD, f"{metric} = {value:.4f} < {cutoff:.4f} (--fail-under)"))
    return failed


def comparison_gates(args: Any, comparison: Any) -> list[tuple[int, str]]:
    """The ``--fail-on-regression`` and ``--fail-on-missing`` gates against a baseline."""
    if comparison is None:
        return []
    fail_missing = getattr(args, "fail_on_missing", False)
    if (args.fail_on_regression or fail_missing) and comparison.truncated_runs:
        runs = " and ".join(comparison.truncated_runs)
        return [(EXIT_REGRESSION, f"Cannot compare all rows with truncated {runs} results")]
    failed = []
    if args.fail_on_regression and comparison.is_worse:
        failed.append((EXIT_REGRESSION, regression_message(comparison)))
    elif args.fail_on_regression and comparison.cannot_fail:
        failed.append(
            (
                EXIT_REGRESSION,
                "there are too few rows to tell a regression from chance: add some, or gate "
                "without --regression-alpha (--fail-on-regression)",
            )
        )
    absent = missing_from_run(comparison) if fail_missing else []
    if absent:
        failed.append(
            (
                EXIT_REGRESSION,
                f"{' and '.join(absent)} are missing from this run (--fail-on-missing)",
            )
        )
    return failed


def regression_message(comparison: Any) -> str:
    """What got worse, and whether an agent whose answers vary would do so by chance."""
    if comparison.alpha is not None:
        found = ", ".join(
            f"{metric} ({p_text(comparison.p_values[metric])})"
            for metric in comparison.regressed_metrics
        )
        return f"regressed against baseline by more than chance: {found} (--fail-on-regression)"
    message = (
        f"regressed against baseline: metrics {comparison.regressed_metrics}, "
        f"{len(comparison.regressed_rows)} row score(s) dropped (--fail-on-regression)"
    )
    tested = dataclasses.replace(comparison, alpha=_USUAL_ALPHA)
    if not (tested.is_worse or tested.cannot_fail):
        message += (
            ". If the agent's answers vary from run to run, chance alone can explain this: "
            f"gate with --regression-alpha {_USUAL_ALPHA:g}"
        )
    return message


def p_text(p_value: float) -> str:
    """A p-value to four places; one that would round to nothing is below 0.0001."""
    return f"p={p_value:.4f}" if p_value >= 0.0001 else "p<0.0001"


def missing_from_run(comparison: Any) -> list[str]:
    """What the baseline had and this run lacks: rows, then metrics."""
    absent = []
    if comparison.missing_rows:
        absent.append(f"{len(comparison.missing_rows)} baseline row(s)")
    metrics = missing_metrics(comparison)
    if metrics:
        absent.append(f"baseline metric(s) {metrics}")
    return absent


def missing_metrics(comparison: Any) -> list[str]:
    """The metrics the baseline scored and this run did not (older comparisons lack them)."""
    return list(getattr(comparison, "missing_metrics", None) or [])


def cmd_evaluate(args: Any) -> int:
    """Evaluate an agent against a golden dataset, then apply the CI gates."""
    from adapt_agent.optimization import reporting

    try:
        report, thresholds, comparison = run_evaluation(args)
    except Exception as exc:
        return fail(exc, args.json)

    failed = evaluate_gates(args, report, thresholds, comparison)
    exit_code = gate_exit_code(failed)
    if args.json:
        document = reporting.results_document(report)
        payload = document["summary"]
        payload["rows"] = document["rows"]
        payload["gates"] = {**gate_summary(failed), "thresholds": thresholds}
        if comparison is not None:
            payload["baseline"] = comparison.to_dict()
        print(json.dumps(payload, indent=2, default=str))
        return exit_code

    print_scores(args.target, report)
    print_row_errors(report)
    if comparison is not None:
        print_comparison(args.baseline, comparison)
    if args.output:
        print(f"  results written to: {args.output}")
    if args.junit:
        print(f"  JUnit written to: {args.junit}")
    if failed:
        print_gate_failures(failed)
    elif (
        thresholds
        or args.fail_on_error
        or args.fail_on_incomplete
        or args.fail_on_regression
        or args.fail_on_missing
    ):
        print("  gates: all passed")
    return exit_code


def run_evaluation(args: Any) -> tuple[Any, dict[str, float], Any]:
    """Check the flags, load and evaluate the target, compare it with the baseline and export.

    Returns ``(report, thresholds, comparison)``; ``comparison`` is ``None``
    without ``--baseline``.
    """
    from adapt_agent.optimization import EvaluationHarness, reporting
    from adapt_agent.optimization.evals import preflight_judge
    from adapt_agent.optimization.metrics import asks_for_judge

    for flag, given in (
        ("--fail-on-regression", args.fail_on_regression),
        ("--fail-on-missing", args.fail_on_missing),
        ("--row-regression-tolerance", args.row_regression_tolerance is not None),
        ("--regression-alpha", args.regression_alpha is not None),
    ):
        if given and not args.baseline:
            raise ValueError(f"{flag} needs --baseline RESULTS.json")
    reporting.check_gate(
        args.regression_tolerance, args.row_regression_tolerance, args.regression_alpha
    )
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    target = build_target(args)
    dataset = load_dataset(args.data)
    if not dataset:
        raise ValueError(f"dataset {args.data!r} has no rows; nothing to evaluate")
    judge = build_judge(args.judge, args.judge_model, **judge_options(args))
    metrics, primary = build_metrics(args.metric, judge, args.primary)
    thresholds = parse_fail_under(args.fail_under, [m.name for m in metrics])
    baseline = reporting.load_results(args.baseline) if args.baseline else None
    if any(metric.name == "judge" for metric in metrics) or any(map(asks_for_judge, dataset)):
        preflight_judge(judge)
    harness = EvaluationHarness(
        metrics, primary_metric=primary, output_extractor=output_extractor(args)
    )
    report = harness.evaluate(target, dataset, concurrency=args.concurrency)
    comparison = None
    if baseline is not None:
        comparison = reporting.compare_runs(
            report,
            baseline,
            tolerance=args.regression_tolerance,
            row_tolerance=args.row_regression_tolerance,
            fail_on_missing=args.fail_on_missing,
            alpha=args.regression_alpha,
        )
    if args.output:
        reporting.to_json(report, args.output, metadata={"target": args.target, "data": args.data})
    if args.junit:
        reporting.to_junit(report, args.junit, thresholds=thresholds or None)
    return report, thresholds, comparison


def print_scores(target: str, report: Any) -> None:
    """The headline of an evaluation: rows, scores, errors, latency and usage."""
    done = report.completeness()
    print(f"Evaluated '{target}' over {report.n_evaluated} example(s):")
    print(
        f"  rows: {done['rows_total']} total, {done['rows_scored']} scored "
        f"(of which {done['rows_errored']} errored and count as 0), "
        f"{done['rows_dropped_transient']} dropped as transient, "
        f"{done['rows_metric_errors']} with a metric error"
    )
    print(
        f"  primary metric: {report.primary_metric} = {report.score:.4f}  "
        f"{score_note(report, report.primary_metric)}"
    )
    for metric_name, value in sorted(report.aggregate.items()):
        print(f"    - {metric_name}: {value:.4f}  {score_note(report, metric_name)}")
    for metric_name, count in sorted((getattr(report, "n_not_applicable", None) or {}).items()):
        print(
            f"    {metric_name} did not apply to {count} row(s); they are outside its "
            "average, not zeros in it"
        )
    print(
        f"  errors: {report.n_errors}   avg latency: {report.avg_latency:.4f}s   "
        f"p50: {report.latency_p50:.4f}s   p95: {report.latency_p95:.4f}s"
    )
    if report.usage:
        usage = ", ".join(f"{k}={v:g}" for k, v in sorted(report.usage.items()))
        print(f"  usage: {usage}")


def print_row_errors(report: Any) -> None:
    """The first three rows that errored, then the first three with a metric that failed."""
    first_errors = [r for r in report.results if r.error is not None][:3]
    for row in first_errors:
        kind = "transient" if row.transient else (row.error_type or "error")
        print(f"    ! row {row.index} [{kind}]: {row.error}")
    metric_failures = [r for r in report.results if r.metric_errors][:3]
    for row in metric_failures:
        for metric_name, message in sorted(row.metric_errors.items()):
            print(f"    ! row {row.index} metric {metric_name} failed: {message}")


def print_comparison(baseline_path: str, comparison: Any) -> None:
    """How this run moved against the ``--baseline`` one, metric by metric and row by row."""
    print(f"  vs baseline {baseline_path}:")
    p_values = comparison.p_values if comparison.alpha is not None else {}
    for metric_name, delta in sorted(comparison.metrics.items()):
        chance = f", {p_text(p_values[metric_name])}" if metric_name in p_values else ""
        print(
            f"    - {metric_name}: {delta['baseline']:.4f} -> {delta['current']:.4f} "
            f"({delta['delta']:+.4f}{chance})"
        )
    print(
        f"    rows regressed: {len(comparison.regressed_rows)}, improved: "
        f"{len(comparison.improved_rows)}, new: {len(comparison.new_rows)}, missing: "
        f"{len(comparison.missing_rows)}"
    )
    metrics = missing_metrics(comparison)
    if metrics:
        print(f"    metrics the baseline scored and this run did not: {metrics}")
    for warning in comparison.warnings:
        print(f"    note: {warning}")


def save_tuned_config(result: Any, path: str) -> list[str]:
    """Write ``result.best_config`` where ``load_tuned_config`` can read it back.

    ``.yaml`` / ``.yml`` go through :meth:`OptimizationResult.to_config` (nested
    by component, provenance as a comment header). ``.json`` keeps the flat
    ``{"component.knob": value}`` shape this command has always written --
    which ``load_tuned_config`` also reads -- but only for values that survive
    the round trip. A live tool list or callable cannot: writing its ``str()``
    produced ``"<function search at 0x...>"``, which reloads as a string and
    breaks the agent when applied. Such values are left out and named under
    ``_provenance.unexportable`` (ignored on reload).

    Returns:
        The names of the parameters that were not written.
    """

    lower = path.lower()
    if lower.endswith((".yaml", ".yml")):
        result.to_config(path)
        exported = set(flatten_nested(result.to_config()))
        return sorted(name for name in result.best_config if name not in exported)

    document: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for name, value in result.best_config.items():
        # A top-level mapping would read back as a component section, under other names.
        if isinstance(value, dict) or not round_trips(value):
            skipped[name] = describe_value(value)
        else:
            document[name] = value
    document["_provenance"] = tuned_config_provenance(result, skipped)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    return sorted(skipped)


#: The verdict saved beside the gain, so a reader of the file sees whether it was confirmed.
_VERDICT_FIELDS = (
    "improved",
    "significant",
    "p_value",
    "delta",
    "ci_low",
    "ci_high",
    "n_rows",
    "alpha",
    "significance_basis",
    "validation_score",
    "validation_baseline_score",
)


def tuned_config_provenance(result: Any, skipped: dict[str, str]) -> dict[str, Any]:
    """The ``_provenance`` section of a ``.json`` tuned config.

    Whether the gain was confirmed belongs next to the gain: a reviewer reading
    the file should not have to find the console output to learn that "best
    0.9" was three rows and not significant.
    """
    provenance: dict[str, Any] = {
        **result._provenance_stamp(),
        "baseline_score": result.baseline_score,
        "best_score": result.best_score,
        "n_evals": result.n_evals,
    }
    for key in _VERDICT_FIELDS:
        value = getattr(result, key, None)
        if value is not None and round_trips(value):
            provenance[key] = value
    provenance["unexportable"] = skipped
    return provenance


def flatten_nested(nested: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in nested.items():
        if isinstance(value, dict):
            for knob, inner in value.items():
                flat[f"{key}.{knob}"] = inner
        else:
            flat[key] = value
    return flat


def round_trips(value: Any) -> bool:
    """Whether ``value`` survives JSON encoding unchanged (no ``default=str``)."""
    try:
        text = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return bool(json.loads(text) == value)


def describe_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(describe_value(v) for v in value) + "]"
    module = getattr(value, "__module__", None)
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    if name:
        return f"{module}:{name}" if module else str(name)
    return f"<{type(value).__name__}>"


def check_writable_path(path: str, flag: str, extensions: tuple[str, ...] | None = None) -> None:
    """Fail *before* a run if its result could not be written afterwards.

    An optimization can take hours and cost real money; discovering only at the
    end that ``--save-config`` named a directory that does not exist, or an
    extension nothing can read back, throws that away. The parent directory is
    created here so the check and the later write agree.

    Raises:
        ValueError: On an unsupported extension, a path that is a directory, or
            a parent directory that cannot be created or written to.
    """
    if extensions is not None and not path.lower().endswith(extensions):
        raise ValueError(
            f"{flag} {path!r}: unsupported extension (use one of {', '.join(extensions)})"
        )
    if os.path.isdir(path):
        raise ValueError(f"{flag} {path!r} is a directory, not a file")
    if os.path.exists(path) and not os.access(path, os.W_OK):
        # A writable directory is not enough: a read-only file there fails the very last step.
        raise ValueError(f"{flag} {path!r} exists and is not writable")
    parent = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"{flag} {path!r}: cannot create directory {parent!r}: {exc}") from exc
    if not os.access(parent, os.W_OK):
        raise ValueError(f"{flag} {path!r}: directory {parent!r} is not writable")


_LIMIT_FLAGS = (
    ("max_agent_calls", "--max-agent-calls"),
    ("max_seconds", "--max-seconds"),
    ("max_tokens", "--max-tokens"),
    ("max_cost", "--max-cost"),
    ("timeout", "--timeout"),
)


def run_limits(args: Any) -> tuple[dict[str, Any], float | None]:
    """The optimizer's run-limit keywords and the harness's per-call timeout.

    Checked here so a bad value is a usage error before anything is imported
    or called, with the flag's own name in the message.
    """
    for attr, flag in _LIMIT_FLAGS:
        value = getattr(args, attr, None)
        if value is not None and not value > 0:
            raise ValueError(f"{flag} must be greater than 0, got {value}")
    limits: dict[str, Any] = {
        key: getattr(args, key)
        for key in ("max_agent_calls", "max_seconds", "max_tokens", "max_cost")
        if getattr(args, key, None) is not None
    }
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint:
        limits["checkpoint_path"] = checkpoint
    tag = getattr(args, "checkpoint_tag", None)
    if tag is not None:
        if not tag.strip():
            raise ValueError("--checkpoint-tag must not be empty")
        limits["checkpoint_tag"] = tag
    verify = getattr(args, "verify", None)
    if verify:
        limits["verify"] = verify
    folds = getattr(args, "cv_folds", None)
    if folds is not None:
        if folds < 2:
            raise ValueError(f"--cv-folds must be at least 2, got {folds}")
        limits["cv_folds"] = folds
    constraints = parse_constraint_flags(getattr(args, "constraint", None) or [])
    if constraints:
        limits["constraints"] = constraints
    return limits, getattr(args, "timeout", None)


def parse_constraint_flags(specs: list[str]) -> dict[str, Any]:
    """``--constraint MEASURE<=LIMIT[:absolute]`` values as the optimizer's mapping."""
    from adapt_agent.optimization.config import parse_constraint_specs

    raw: dict[str, Any] = {}
    for spec in specs:
        for op in ("<=", ">="):
            name, found, rest = spec.partition(op)
            if found:
                break
        else:
            raise ValueError(
                f"--constraint {spec!r} must be MEASURE<=LIMIT or MEASURE>=LIMIT "
                "(quote it: the shell reads < and > as redirections)"
            )
        name = name.strip()
        limit, _, mode = rest.partition(":")
        if not name:
            raise ValueError(f"--constraint {spec!r} names no measure")
        if name in raw:
            raise ValueError(f"--constraint names {name!r} twice")
        raw[name] = f"{op} {limit.strip()} {mode.strip()}".strip()
    try:
        return parse_constraint_specs(raw) or {}
    except Exception as exc:
        raise ValueError(str(exc).replace("optimizer.constraints.", "--constraint ")) from None


def baseline_unmeasured(result: Any) -> str:
    """Why the baseline measured nothing, or ``""`` when it measured something.

    A baseline in which every call to the agent failed scores 0.0 like any
    other, and a search over an agent that cannot run would report "no
    improvement" and exit 0. ``evaluate`` refuses that; so do ``optimize`` and
    ``train``, from what the result records about its baseline.
    """
    if result is None or not getattr(result, "baseline_failed", False):
        return ""
    total = getattr(result, "baseline_rows", 0)
    errors = getattr(result, "baseline_errors", 0)
    cause = getattr(result, "baseline_first_error", "")
    detail = f" First error: {cause}" if cause else ""
    if errors >= total:
        return (
            f"every call to the agent failed on the baseline ({total}/{total} rows), so "
            f"nothing was measured and there is nothing to optimise.{detail}"
        )
    if not errors:
        return (
            f"every baseline row was dropped as a transient failure ({total}/{total}); "
            f"no score exists to optimise against.{detail}"
        )
    return (
        f"no baseline row could be scored ({errors} failed, {total - errors} dropped as "
        f"transient, of {total}); no score exists to optimise against.{detail}"
    )


#: Exit status for a run stopped by Ctrl-C (the shell convention, 128 + SIGINT).
EXIT_INTERRUPTED = 130


def report_interrupted(args: Any, exc: BaseException) -> int:
    """A run that stopped part-way: say what it found and what state the agent is in."""
    interrupted = isinstance(exc, KeyboardInterrupt)
    partial = getattr(exc, "partial_result", None)
    unmeasured = "" if interrupted else baseline_unmeasured(partial)
    if unmeasured:
        # A baseline that measured nothing ends, and exits, as one that scored all zeros does.
        return finish_optimization(args, partial, "", unmeasured=unmeasured)
    if partial is None and interrupted:
        return report_interrupted_before_search(args.json)
    if partial is None:
        return fail(exc, args.json)  # type: ignore[arg-type]

    advised_code, advice = error_advice(exc)
    code = EXIT_INTERRUPTED if interrupted else advised_code
    message = "interrupted (Ctrl-C)" if interrupted else f"{type(exc).__name__}: {exc}"
    payload = partial.to_dict()
    payload["status"] = "interrupted" if interrupted else "error"
    payload["error"] = message
    if advice:
        payload["advice"] = advice
    payload["agent_restored"] = not getattr(partial, "restore_failed", False)
    output = write_partial_result(getattr(args, "output", None), payload)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return code

    print(f"{'Interrupted' if interrupted else 'Stopped by an error'}: {message}")
    if advice:
        print(f"  {advice}")
    print_partial_result(partial)
    print_resume_hints(args, output)
    return code


def report_interrupted_before_search(as_json: bool) -> int:
    if as_json:
        print(json.dumps({"status": "interrupted", "error": "interrupted (Ctrl-C)"}, indent=2))
    else:
        print("Interrupted before the search started. Nothing was changed.")
    return EXIT_INTERRUPTED


def write_partial_result(output: str | None, payload: dict[str, Any]) -> str | None:
    """Write a stopped run's result to ``--output``; the path, or ``None`` if nothing was written.

    A failed write is not reported: the run has already failed, and the report
    that follows is what matters.
    """
    if not output:
        return None
    try:
        write_json(output, payload)
    except OSError:
        return None
    return output


def print_partial_result(partial: Any) -> None:
    """What a stopped search had measured, and whether the agent was put back as it was."""
    if getattr(partial, "restore_failed", False):
        print(_RESTORE_FAILED)
    else:
        print("  The agent was restored to the configuration it started with.")
    print(f"  trials completed : {len(getattr(partial, 'history', None) or [])}")
    print(f"  baseline         : {partial.baseline_score:.4f}")
    for line in spend_lines(partial):
        print(line)
    found = getattr(partial, "rejected_config", None) or {}
    if found:
        print(f"  best found so far: {partial.best_score:.4f} (not verified, not applied)")
        print_config(found)
    else:
        print("  nothing better than the baseline had been found.")


def print_resume_hints(args: Any, output: str | None) -> None:
    """What was and was not written, and how to pick a stopped run up again."""
    if getattr(args, "save_config", None):
        print("  --save-config was not written: an unfinished search has no verdict.")
    if output:
        print(f"  partial result written to: {output}")
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint:
        print(f"  Re-run the same command to resume from {checkpoint}.")
    else:
        print("  Pass --checkpoint PATH to make a run resumable.")


def check_result_paths(args: Any) -> None:
    """Validate every path an ``optimize`` / ``train`` run will write at the end."""
    save_path = getattr(args, "save_config", None)
    if save_path:
        check_writable_path(save_path, "--save-config", _TUNED_CONFIG_EXTENSIONS)
    output = getattr(args, "output", None)
    if output:
        check_writable_path(output, "--output")
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint:
        check_writable_path(checkpoint, "--checkpoint")


def finish_optimization(args: Any, result: Any, title: str, unmeasured: str = "") -> int:
    """Save, export, print and gate an optimization result (``optimize`` and ``train``)."""
    if unmeasured:
        return report_unmeasured(args, result, unmeasured)
    save_path = getattr(args, "save_config", None)
    output = getattr(args, "output", None)
    failed = improvement_gates(args, result)
    exit_code = gate_exit_code(failed)
    try:
        skipped = save_tuned_config(result, save_path) if save_path else []
        payload = result.to_dict()
        payload["recommendations"] = list(getattr(result, "recommendations", None) or [])
        if save_path:
            payload["saved_config"] = {"path": save_path, "not_saved": skipped}
        payload["gates"] = gate_summary(failed)
        if output:
            write_json(output, payload)
    except OSError as exc:
        return fail(exc, args.json)

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return exit_code

    print_optimization(result, title)
    if save_path:
        print(f"  saved best config to: {save_path}")
        print_skipped(skipped)
    elif result.best_config:
        # "Applied in place" means nothing once this process exits.
        print(
            "  NOT SAVED: this configuration exists only in this run. Re-run with "
            "--save-config tuned.yaml (or .json) to keep it, then load it with "
            "adapt_agent.optimization.load_tuned_config."
        )
    if output:
        print(f"  full result written to: {output}")
    print_gate_failures(failed)
    return exit_code


def report_unmeasured(args: Any, result: Any, unmeasured: str) -> int:
    """A baseline that measured nothing leaves no result to save, print or gate: say why."""
    payload = result.to_dict()
    payload["status"] = "error"
    payload["error"] = unmeasured
    payload["gates"] = gate_summary([(EXIT_ERRORS, unmeasured)])
    output = getattr(args, "output", None)
    if output:
        try:
            write_json(output, payload)
        except OSError as exc:
            return fail(exc, args.json)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"ERROR: {unmeasured}")
        if getattr(args, "save_config", None):
            print("  --save-config was not written.")
    return EXIT_ERRORS


def improvement_gates(args: Any, result: Any) -> list[tuple[int, str]]:
    """The ``--fail-if-not-improved`` and ``--fail-if-not-verified`` gates that failed.

    ``improved`` is the library's verdict: a significant gain that the final
    check did not reject. ``best_score > baseline_score`` is not it, and
    neither is ``significant`` alone (a held-out check can still reject the
    winner). ``verified`` is stricter: the gain was confirmed on rows the
    search never saw.
    """
    failed = []
    if getattr(args, "fail_if_not_improved", False) and not getattr(result, "improved", False):
        failed.append((EXIT_NOT_IMPROVED, "no confirmed improvement (--fail-if-not-improved)"))
    if getattr(args, "fail_if_not_verified", False) and not getattr(result, "verified", False):
        failed.append(
            (
                EXIT_NOT_IMPROVED,
                "the gain was not confirmed on held-out rows (--fail-if-not-verified)",
            )
        )
    return failed


def print_optimization(result: Any, title: str) -> None:
    """The scores, verdict, spend and winning configuration of an optimization."""
    print(title)
    print(f"  baseline   : {result.baseline_score:.4f}")
    print(f"  best       : {result.best_score:.4f}  (improvement {result.improvement:+.4f})")
    if result.validation_score is not None:
        print(f"  validation : {result.validation_score:.4f}")
    print(f"  significant: {significance_line(result)}")
    for line in evidence_lines(result):
        print(line)
    print(f"  evaluations: {result.n_evals}")
    for line in spend_lines(result):
        print(line)
    if result.best_config:
        print("  best config:")
        print_config(result.best_config)
    else:
        print("  no improving configuration found (agent left unchanged).")
    recommendations = list(getattr(result, "recommendations", None) or [])
    if recommendations:
        print("  recommendations (advisory):")
        for tip in recommendations:
            print(f"    - {tip}")


def cmd_optimize(args: Any) -> int:
    """Optimize an agent against a golden dataset."""
    from adapt_agent.optimization import EvaluationHarness
    from adapt_agent.optimization.evals import preflight_judge

    try:
        # Values before paths: checking a path creates its directory; a refused run leaves none.
        if args.concurrency < 1:
            raise ValueError("--concurrency must be at least 1")
        if args.max_evals < 1:
            raise ValueError("--max-evals must be at least 1")
        limits, timeout = run_limits(args)
        check_result_paths(args)
        target = build_target(args)
        dataset = load_dataset(args.data)
        val_dataset = load_dataset(args.val_data) if args.val_data else None
        judge = build_judge(args.judge, args.judge_model, **judge_options(args))
        metrics, primary = build_metrics(args.metric, judge, args.primary)
        preflight_judge(judge)
        harness = EvaluationHarness(
            metrics,
            primary_metric=primary,
            output_extractor=output_extractor(args),
            concurrency=max(1, args.concurrency),
            timeout=timeout,
        )
        optimizer = build_optimizer(
            args.optimizer,
            harness,
            judge,
            args.max_evals,
            args.seed,
            args.verbose,
            alpha=args.alpha,
            repeats=args.repeats,
            holdout_fraction=args.holdout_fraction,
            limits=limits,
        )
    except Exception as exc:
        return fail(exc, args.json)
    try:
        result = optimizer.optimize(target, dataset, val_dataset=val_dataset)
    except (KeyboardInterrupt, Exception) as exc:
        return report_interrupted(args, exc)

    return finish_optimization(
        args,
        result,
        f"Optimized '{args.target}' with strategy '{args.optimizer}':",
        unmeasured=baseline_unmeasured(result),
    )


def significance_line(result: Any) -> str:
    """One line saying whether the measured gain is statistically supported.

    A higher score on a handful of rows is not evidence of a better agent, so
    the verdict is printed next to the numbers rather than left for the reader
    to infer from them.
    """
    verdict = "yes" if getattr(result, "significant", False) else "no"
    details = []
    p_value = getattr(result, "p_value", None)
    if p_value is not None:
        details.append(f"p={p_value:.3f}")
    n_rows = getattr(result, "n_rows", None)
    if n_rows is not None:
        details.append(f"{n_rows} rows")
    repeats = getattr(result, "repeats", None)
    if repeats and repeats > 1:
        details.append(f"{repeats} repeats")
    reason = getattr(result, "rejected_reason", None)
    if reason and verdict == "no":
        details.append(str(reason))
    return f"{verdict} ({', '.join(details)})" if details else verdict


def evidence_lines(result: Any) -> list[str]:
    """What the verdict rests on: where it was measured and what it could have shown."""
    lines: list[str] = []
    basis = getattr(result, "significance_basis", None)
    where = {
        "held_out": "held-out rows",
        "held_out_auto": "held-out rows (automatic split)",
        "held_out_cv": (
            f"held-out rows ({getattr(result, 'cv_folds', 0) or 'k'}-fold cross-validation)"
        ),
        "training": "training rows",
    }.get(str(basis), "")
    if getattr(result, "verified", False):
        lines.append(f"  verified   : yes, confirmed on {where or 'held-out rows'}")
    elif getattr(result, "significant", False):
        lines.append(
            "  verified   : no -- measured on the rows the search selected on; pass "
            "--val-data (or val_path) for a check on unseen rows"
        )
    else:
        lines.append("  verified   : no")
    headline = getattr(result, "headline_improvement", None)
    if headline is not None:
        suffix = f" on {where}" if where else ""
        note = (
            "flattered by the selection; a held-out check gives the figure to quote"
            if str(basis) == "training"
            else "the gain to quote"
        )
        lines.append(f"  headline   : {headline:+.4f}{suffix} ({note})")
    if getattr(result, "inconclusive", False):
        lines.append(
            "  inconclusive: the final check saw a gain it could not confirm; "
            "more rows would settle it"
        )
    lines.extend(detectable_lines(result))
    exhausted = getattr(result, "budget_exhausted", "")
    if exhausted:
        lines.append(f"  stopped by : {exhausted} (the search ended early; the verdict still ran)")
    if getattr(result, "restore_failed", False):
        lines.append(_RESTORE_FAILED)
    return lines


def detectable_lines(result: Any) -> list[str]:
    """The smallest gain the final check could have confirmed.

    ``min_detectable_effect`` is the floor for one candidate chosen in advance.
    A winner picked as the best of several needs more, and
    ``min_detectable_effect_adjusted`` is the floor for that; it is shown
    beside the plain figure only when the two differ, since on a held-out
    basis or with one candidate they are the same number.
    """
    mde = getattr(result, "min_detectable_effect", None)
    if mde is None:
        return []
    line = f"  detectable : {mde:+.4f} is the smallest gain this check could have confirmed"
    adjusted = getattr(result, "min_detectable_effect_adjusted", None)
    compared = getattr(result, "n_comparisons", 1) or 1
    if adjusted is None:
        if compared <= 1:
            return [line]
        return [
            line + " for one candidate chosen in advance;",
            f"               no gain could have been confirmed for the best of {compared} "
            "candidates on these rows",
        ]
    if abs(adjusted - mde) <= 1e-9:
        return [line]
    return [
        line + " for one candidate chosen in advance;",
        f"               {adjusted:+.4f} for the best of {compared} candidates "
        "(min_detectable_effect_adjusted)",
    ]


#: ``usage`` key prefixes, in the order the spenders are printed.
_SPENDERS = (("proposer_", "proposers"), ("judge_", "judge"), ("", "agent"))


def spend_lines(result: Any) -> list[str]:
    """What the run spent, one line per spender: the agent, the judge, the proposers.

    ``result.usage`` is flat, with the scoring judge's keys under ``judge_``
    and the proposers' under ``proposer_``. Printed as they come the three
    read as one bill; grouped, each can be compared with its own limit.
    Nothing is printed for a spender that reported nothing.
    """
    grouped = usage_by_spender(getattr(result, "usage", None))
    calls = getattr(result, "agent_calls", 0)
    lines: list[str] = []
    for label in ("agent", "judge", "proposers"):
        parts = spend_parts(grouped[label])
        if label == "agent" and isinstance(calls, int) and not isinstance(calls, bool) and calls:
            parts.insert(0, f"{calls:,} call{'' if calls == 1 else 's'}")
        if parts:
            lines.append(f"    {label:<9}: {', '.join(parts)}")
    return ["  spent      :", *lines] if lines else []


def usage_by_spender(usage: Any) -> dict[str, dict[str, float]]:
    """``usage``'s numbers split by spender, each key without its spender's prefix."""
    grouped: dict[str, dict[str, float]] = {label: {} for _, label in _SPENDERS}
    if not isinstance(usage, dict):
        return grouped
    for key, value in usage.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        prefix, label = next(pair for pair in _SPENDERS if str(key).startswith(pair[0]))
        grouped[label][str(key)[len(prefix) :]] = float(value)
    return grouped


def spend_parts(numbers: dict[str, float]) -> list[str]:
    """One spender's usage as readable parts: calls, tokens, cost, then anything else."""
    rest = dict(numbers)
    parts: list[str] = []
    calls = rest.pop("calls", None)
    if calls:
        parts.append(f"{calls:,.0f} call{'' if calls == 1 else 's'}")
    tokens_in = rest.pop("input_tokens", None)
    tokens_out = rest.pop("output_tokens", None)
    total = rest.pop("total_tokens", None)
    if tokens_in is not None or tokens_out is not None:
        parts.append(f"{tokens_in or 0:,.0f} tokens in, {tokens_out or 0:,.0f} out")
    elif total is not None:
        parts.append(f"{total:,.0f} tokens")
    cost = rest.pop("cost_usd", None)
    if cost is not None:
        parts.append(f"${cost:,.4f}")
    parts.extend(f"{name}={value:g}" for name, value in sorted(rest.items()))
    return parts


_RESTORE_FAILED = (
    "  WARNING    : the agent could NOT be put back as it was (restore_failed). It may be "
    "running a\n               candidate that was never accepted: rebuild it before using it."
)


def print_skipped(skipped: list[str]) -> None:
    if skipped:
        print(
            "  not saved (cannot round-trip through a config file; named in the file "
            f"for review instead): {', '.join(skipped)}"
        )


def cmd_train(args: Any) -> int:
    """Run an end-to-end training/optimization pass from a declarative config.

    The target's module usually sits beside the config, so that directory is
    made importable as well as the working directory: ``adapt train
    path/to/train.yaml`` then works from anywhere, as its dataset paths already
    do.
    """
    from adapt_agent.optimization.config import load_training_config, run_training

    make_importable(os.getcwd())
    if getattr(args, "check", False):
        return report_training_check(args.config_file, args.json)

    try:
        limits, timeout = run_limits(args)
        check_result_paths(args)
        make_importable(os.path.dirname(os.path.abspath(args.config_file)))
        config = load_training_config(args.config_file)
    except Exception as exc:
        return fail(exc, args.json)
    try:
        result = run_training(config, timeout=timeout, **limits)
    except (KeyboardInterrupt, Exception) as exc:
        return report_interrupted(args, exc)

    return finish_optimization(
        args,
        result,
        f"Trained from '{args.config_file}':",
        unmeasured=baseline_unmeasured(result),
    )


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "build_parser", "load_config", "validate_config"]
