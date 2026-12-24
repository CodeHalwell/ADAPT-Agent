"""One run of a task by one of the two agents, as a row of plain data."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapt_agent.harness import Agent, Budget, CodeInterpreter, RunLog, RunResult
from adapt_agent.harness.interpreter import ERROR_NOTE, RESTARTED_NOTE
from adapt_agent.optimization.extractors import CODE_CALL
from adapt_agent.optimization.providers import ModelProvider, ProviderResponseError

from .shop import TOOLS
from .tasks import Task, given_answer, is_right

#: The agents compared: ``direct`` calls the tools itself, ``code`` has them behind ``run_code``.
ARMS = ("direct", "code")
PROMPT = """\
You answer questions about a shop's records. Use your tools to look things up, and \
do not guess. Once you know the answer, finish with a line on its own that holds \
nothing else:

Answer: <the number, the ids separated by commas, or the word>"""
#: Enough for an agent that makes one call a turn on the largest task.
MAX_TURNS = 60


class BenchmarkStopped(Exception):
    """The benchmark cannot go on. What it has measured is kept."""


@dataclass(frozen=True)
class Setup:
    """What both agents share, apart from ``description``, which only ``code`` has."""

    model: ModelProvider
    settings: Mapping[str, Any]
    log: Path
    description: str | None = None

    def agent(self, arm: str, budget: float | None) -> Agent:
        tools: list[Any] = list(TOOLS)
        if arm == "code":
            words = {} if self.description is None else {"description": self.description}
            tools = [CodeInterpreter(tools=TOOLS, **words)]
        return Agent(
            name=arm,
            model=self.model,
            system_prompt=PROMPT,
            tools=tools,
            settings=self.settings,
            max_turns=MAX_TURNS,
            budget=None if budget is None else Budget(cost=budget),
            run_log=RunLog(self.log),
        )


def measure(setup: Setup, task: Task, arm: str, budget: float | None = None) -> dict[str, Any]:
    """Run ``task``, and return its row.

    A reply the model got wrong (cut off, empty, or a tool call nobody could
    read) is a wrong answer. Any other error is not the model's doing, and
    stops the benchmark rather than count against either agent.
    """
    row = {"task": task.id, "kind": task.kind, "arm": arm}
    try:
        result = setup.agent(arm, budget).run(task.question, deps=task.shop)
    except Exception as error:
        if not models_fault(error):
            raise BenchmarkStopped(f"{task.id}, {arm}: {type(error).__name__}: {error}") from error
        return {**row, **spent_on_failure(setup.log), "error": type(error).__name__}
    if result.stop_reason == "budget":
        raise BenchmarkStopped("the spending limit was reached")
    if not result.usage.total_tokens:
        raise BenchmarkStopped("the model does not report its tokens, which this compares")
    return {**row, **facts(task, result), "error": None}


def models_fault(error: Exception) -> bool:
    text = str(error).casefold()
    return isinstance(error, ProviderResponseError) or ("pars" in text and "tool call" in text)


def spent_on_failure(log: Path) -> dict[str, Any]:
    """The facts of a run that raised: the log's last record has what it used."""
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    usage = record["usage"]
    return {
        "right": False,
        "given": None,
        "stop": record["stop_reason"],
        "tokens": usage["input_tokens"] + usage["output_tokens"],
        "output_tokens": usage["output_tokens"],
        "cost": record["cost_usd"],
        "turns": usage["calls"],
        "tool_calls": None,
        "code_calls": None,
        "code_errors": None,
        "restarts": None,
        "seconds": round(record["duration_s"], 3),
    }


def facts(task: Task, result: RunResult) -> dict[str, Any]:
    given = given_answer(result.output)
    calls = result.trajectory.tool_calls
    code = [str(call.result) for call in calls if call.type == CODE_CALL]
    return {
        "right": is_right(task.answer, given),
        "given": given,
        "stop": result.stop_reason,
        "tokens": result.usage.total_tokens,
        "output_tokens": result.usage.output_tokens,
        "cost": result.cost_usd,
        "turns": result.trajectory.steps,
        "tool_calls": len(calls) - len(code),
        "code_calls": len(code),
        "code_errors": sum(ERROR_NOTE in shown for shown in code),
        "restarts": sum(RESTARTED_NOTE in shown for shown in code),
        "seconds": round(result.duration_s, 3),
    }
