"""Golden-row candidates from a harness run log (``adapt harvest``).

A :class:`~adapt_agent.harness.runlog.RunLog` records each run of a harness
agent. :func:`harvest` turns those records into rows a
:class:`~adapt_agent.optimization.dataset.GoldenDataset` loads, for a person to
review and complete::

    from adapt_agent.optimization.harvest import harvest, write_rows

    rows = harvest("runs.jsonl", blocked=True, sample=50, seed=1)
    write_rows(rows, "candidates.jsonl")

Each row is::

    {"input": "Where is order 1042?",
     "expected": null,
     "expected_tools": [{"name": "lookup_order", "args": {"order_id": "1042"}}],
     "forbidden_tools": ["refund"],
     "metadata": {"harvested_from": {"run_id": "...", "agent": "support",
                                     "model": "...", "stop_reason": "end_turn"}}}

* ``input`` is the run's own input: the user message it started from, not the
  agent's example turns or an earlier conversation it carried on.
* ``expected`` is left empty for a person to fill in. An answer from
  production is not ground truth, so it is never copied in.
* ``expected_tools`` lists each call the gate let through, in order, with the
  arguments it ran with. Calls that never reached the gate (an unknown tool,
  invalid arguments, a limit) are left out, and so are refused ones. So is a
  code interpreter's own call, as the same work can be done with other code: the
  calls its code made are listed, as if the agent had made them itself.
* ``forbidden_tools`` lists the tools whose calls the gate refused, blocked
  or not approved, unless the same tool also ran in that run. It is left out
  when nothing was refused, so a trajectory metric that needs it reports the
  row instead of passing it unexamined.
* ``harvested_from`` says which run the row came from. ``messages_before``,
  when present, counts the messages ahead of the input (example turns or an
  earlier conversation): such a row may need that context to make sense.

These are candidates, not a dataset: read them, fill in ``expected``, trim the
arguments to what matters, and drop what does not belong.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from adapt_agent.optimization.extractors import CODE_CALL

#: The ``stop_reason`` a run log gives a run that raised; it has no conversation to harvest.
_ERROR = "error"


def read_run_log(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The records in a run log, in order; blank lines are skipped.

    Raises:
        ValueError: A line is not a JSON object (the message names the line).
    """
    records: list[dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{os.fspath(path)}, line {number}: not JSON ({exc.msg})") from None
        if not isinstance(record, dict):
            raise ValueError(f"{os.fspath(path)}, line {number}: not a JSON object")
        records.append(record)
    return records


def harvest_row(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """One golden-row candidate from a run record, or ``None`` when it has
    nothing to harvest (an error record, or no input to be found)."""
    if record.get("stop_reason") == _ERROR:
        return None
    found = run_input(record)
    if found is None:
        return None
    text, before = found
    expected_tools, forbidden_tools = tools(record)
    row: dict[str, Any] = {"input": text, "expected": None, "expected_tools": expected_tools}
    if forbidden_tools:
        row["forbidden_tools"] = forbidden_tools
    source = {key: record.get(key) for key in ("run_id", "agent", "model", "stop_reason")}
    if before:
        source["messages_before"] = before
    row["metadata"] = {"harvested_from": source}
    return row


def harvest(
    records: Iterable[Mapping[str, Any]] | str | os.PathLike[str],
    *,
    stop_reasons: Iterable[str] | None = None,
    blocked: bool = False,
    sample: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Golden-row candidates from run records (see the module docs).

    Args:
        records: Run records, or the path of a run log to read them from.
        stop_reasons: Keep only runs that ended with one of these.
        blocked: Keep only runs in which the gate refused a call or withheld
            a result.
        sample: Keep a random ``sample`` of the rows (all of them when there
            are fewer), in log order.
        seed: The seed for ``sample``: the same seed picks the same rows.

    Raises:
        ValueError: ``sample`` is not a positive integer, or a log line is not
            a JSON object.
    """
    check_sample(sample)
    if isinstance(records, (str, os.PathLike)):
        records = read_run_log(records)
    wanted = None if stop_reasons is None else set(stop_reasons)
    rows: list[dict[str, Any]] = []
    for record in records:
        if wanted is not None and record.get("stop_reason") not in wanted:
            continue
        if blocked and not any_blocked(record):
            continue
        row = harvest_row(record)
        if row is not None:
            rows.append(row)
    if sample is not None and sample < len(rows):
        keep = sorted(random.Random(seed).sample(range(len(rows)), sample))
        rows = [rows[index] for index in keep]
    return rows


def check_sample(sample: int | None) -> None:
    """Raise ``ValueError`` unless ``sample`` is ``None`` or a positive integer."""
    if sample is None:
        return
    if isinstance(sample, bool) or not isinstance(sample, int) or sample < 1:
        raise ValueError(f"sample must be a positive integer, not {sample!r}")


def rows_to_jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    """``rows`` as JSON Lines, the format :meth:`GoldenDataset.from_jsonl
    <adapt_agent.optimization.dataset.GoldenDataset.from_jsonl>` reads."""
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_rows(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike[str]) -> None:
    """Write ``rows`` to a new JSONL file at ``path``, readable by its owner only.

    Raises:
        FileExistsError: ``path`` exists. A harvested file is where a person
            fills in the expected answers, so it is never overwritten.
    """
    data = rows_to_jsonl(rows).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    handle = os.open(os.fspath(path), flags, 0o600)
    with os.fdopen(handle, "wb") as file:
        file.write(data)


# -- reading a record -------------------------------------------------------------


def any_blocked(record: Mapping[str, Any]) -> bool:
    return any(
        isinstance(verdict, Mapping) and verdict.get("outcome") == "block"
        for verdict in as_list(record.get("decisions"))
    )


def run_input(record: Mapping[str, Any]) -> tuple[str, int] | None:
    """The run's own input, and how many messages came before it.

    A run appends its input after any example turns and earlier conversation,
    then exactly one assistant message per model call, and the record counts
    those calls (``trajectory.steps``). So the input is the message just before
    the run's first assistant message, or the last message if it made no call.
    After a summary the conversation starts again, and the first summary's
    ``replaced`` holds the messages it had, with ``turn`` calls made.
    """
    summaries = as_list(record.get("summaries"))
    if summaries and isinstance(summaries[0], Mapping):
        messages = as_list(summaries[0].get("replaced"))
        calls = summaries[0].get("turn")
    else:
        messages = as_list(record.get("messages"))
        calls = trajectory_field(record, "steps")
    if not messages or type(calls) is not int or calls < 0:
        return None
    answers = [
        place
        for place, message in enumerate(messages)
        if isinstance(message, Mapping) and message.get("role") == "assistant"
    ]
    if calls > len(answers):
        return None
    place = answers[-calls] - 1 if calls else len(messages) - 1
    if place < 0:
        return None
    message = messages[place]
    if not isinstance(message, Mapping) or message.get("role") != "user":
        return None
    text = text_of(message.get("content"))
    return (text, place) if text else None


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block["text"]
        for block in as_list(content)
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )


def tools(record: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """``expected_tools`` and ``forbidden_tools`` from a record's verdicts. A code
    interpreter's own call counts as having run, but is not expected."""
    expected: list[dict[str, Any]] = []
    refused: list[str] = []
    ran: set[str] = set()
    for name, outcome, call in judged_calls(record):
        if outcome == "block":
            refused.append(name)
        if outcome == "allow":
            ran.add(name)
            if call is None or call.get("type") != CODE_CALL:
                expected.append(expected_tool(name, call))
    forbidden = [name for name in dict.fromkeys(refused) if name not in ran]
    return expected, forbidden


def judged_calls(
    record: Mapping[str, Any],
) -> Iterator[tuple[str, Any, Mapping[str, Any] | None]]:
    """The tool name and outcome of each verdict on a call, and the call, if found.

    Each verdict is matched to its call in the trajectory by id and name, moving
    forward, since both are in call order.
    """
    calls = [
        call
        for call in as_list(trajectory_field(record, "tool_calls"))
        if isinstance(call, Mapping)
    ]
    cursor = 0
    for verdict in as_list(record.get("decisions")):
        if not isinstance(verdict, Mapping) or verdict.get("phase") != "call":
            continue
        name = verdict.get("tool_name")
        if not isinstance(name, str):
            continue
        match = find_call(calls, cursor, name, verdict.get("tool_use_id"))
        if match is not None:
            cursor = match + 1
        yield name, verdict.get("outcome"), None if match is None else calls[match]


def find_call(calls: list[Mapping[str, Any]], start: int, name: str, call_id: Any) -> int | None:
    """The place of the first call from ``start`` on with this name and id, if any."""
    for place in range(start, len(calls)):
        if calls[place].get("name") == name and calls[place].get("id") == call_id:
            return place
    return None


def expected_tool(name: str, call: Mapping[str, Any] | None) -> dict[str, Any]:
    """An ``expected_tools`` entry, with the call's arguments when the call was found."""
    if call is None:
        return {"name": name}
    arguments = call.get("arguments")
    return {"name": name, "args": dict(arguments) if isinstance(arguments, Mapping) else {}}


def trajectory_field(record: Mapping[str, Any], key: str) -> Any:
    """``record["trajectory"][key]``, or ``None`` when the trajectory is not a mapping."""
    trajectory = record.get("trajectory")
    return trajectory.get(key) if isinstance(trajectory, Mapping) else None


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


__all__ = ["harvest", "harvest_row", "read_run_log", "rows_to_jsonl", "write_rows"]
