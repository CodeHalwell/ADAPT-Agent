"""Run logs: one JSON line per run, for harvesting golden rows and tuning.

::

    from adapt_agent.harness import Agent, RunLog

    agent = Agent(model="anthropic", tools=[lookup_order], run_log=RunLog("runs.jsonl"))
    agent.run("Where is order 1042?")   # appends one line to runs.jsonl

A log is off unless an agent is given one, because its records hold user
content: inputs, answers and tool results.

**Each line is the run's public record**: :meth:`RunResult.to_record()
<adapt_agent.harness.result.RunResult.to_record>` of the copy a stream's
:class:`~adapt_agent.harness.events.RunFinished` carries. Text the gate
withheld and the arguments of calls it never passed are left out, exactly as
a stream leaves them out. Because a log shows the run to whoever reads it, a
run with a log is screened as a streamed run is: the text the model writes
between tool calls, and any summary, pass the gate's output screen before they
are recorded.

A run that raises (the gate blocked the input or the answer, a turn was
truncated, the run was cancelled) writes a short error record instead, with
``stop_reason`` ``"error"`` and no conversation content (see
:func:`error_record`).

Each line is written whole, under a lock, to a file opened for appending, so
runs on several threads, or several runs on one event loop, never interleave
their lines. A new log file is readable by its owner only.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from adapt_agent.optimization.providers import TokenUsage

#: The ``stop_reason`` of a run log's error record: the run raised, so there is
#: no :class:`~adapt_agent.harness.result.RunResult`. It is never a
#: ``RunResult.stop_reason``.
ERROR = "error"


class RunLog:
    """Appends one JSON line per run to ``path``.

    Give it to an agent as ``Agent(run_log=RunLog("runs.jsonl"))``. Every run
    of that agent, streamed or not and in a session or not, then adds a line
    (see the module docs for what a line holds).

    Args:
        path: The JSONL file to append to. It is created, readable by its
            owner only, by the first record; its folder must already exist.

    Raises:
        FileNotFoundError: ``path``'s folder does not exist.
    """

    def __init__(self, path: str | os.PathLike[str]):
        #: The log file's absolute path, so a later change of directory
        #: does not move it.
        self.path = os.path.abspath(os.fspath(path))
        folder = os.path.dirname(self.path) or os.curdir
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"the run log's folder does not exist: {folder!r}")
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"RunLog({self.path!r})"

    def write(self, record: Mapping[str, Any]) -> None:
        """Append ``record`` as one line of JSON.

        The agent calls this once per run with its own copy of the record. A
        subclass may override it to send records elsewhere; whatever it
        raises is logged as a warning and does not affect the run.
        """
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        data = memoryview(line.encode("utf-8"))
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with self._lock:
            handle = os.open(self.path, flags, 0o600)
            try:
                while data:
                    data = data[os.write(handle, data) :]
            finally:
                os.close(handle)


def error_record(
    *,
    run_id: str,
    agent: str,
    model: str,
    error: BaseException,
    duration_s: float,
    usage: TokenUsage,
    taint_level: str = "UNTAINTED",
    taint_sources: Sequence[str] = (),
) -> dict[str, Any]:
    """What a run log records for a run that raised.

    Only what identifies and measures the run: its id, agent and model, the
    error's type (never its message, which can quote the input), how long it
    ran, the tokens it had used, which were paid for all the same, and what
    untrusted content it had read by then (the ``TaintLevel`` name and the
    names of the tools whose results tainted it, never their content).
    """
    return {
        "run_id": run_id,
        "agent": agent,
        "model": model,
        "stop_reason": ERROR,
        "error": type(error).__name__,
        "duration_s": round(duration_s, 6),
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "calls": usage.calls,
        },
        "cost_usd": usage.cost_usd,
        "taint_level": taint_level,
        "taint_sources": list(taint_sources),
    }


__all__ = ["ERROR", "RunLog", "error_record"]
