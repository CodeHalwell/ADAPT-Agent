"""What the rows add up to, and the verdict, by rules fixed before any run."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from statistics import fmean
from typing import Any

from adapt_agent.optimization.significance import PairedComparison, compare_rows

from .measure import ARMS
from .tasks import KINDS, MANY

#: The code agent may be less accurate by less than this, and has to be shown to be.
MARGIN = 0.10
ALPHA = 0.05
#: The share of its tokens the code agent has to save on the tasks over many records.
SAVING = 0.30
#: If neither agent gets this share right, the tasks are beyond the model.
FLOOR = 0.50

#: The averages in the report's table: heading, key and format.
COLUMNS = (
    ("Turns", "turns", ".1f"),
    ("Tokens", "tokens", ",.0f"),
    ("Written", "output_tokens", ",.0f"),
    ("Tool calls", "tool_calls", ".1f"),
    ("Code calls", "code_calls", ".1f"),
    ("Code errors", "code_errors", ".1f"),
    ("Seconds", "seconds", ".1f"),
)

Row = Mapping[str, Any]
Pairs = Sequence[tuple[Row, Row]]


def pair_up(rows: Sequence[Row]) -> list[tuple[Row, Row]]:
    """Each task's two rows, ``(direct, code)``, for the tasks that have both."""
    found: dict[str, dict[str, Row]] = {}
    for row in rows:
        found.setdefault(row["task"], {})[row["arm"]] = row
    return [(each["direct"], each["code"]) for each in found.values() if len(each) == len(ARMS)]


def accuracy(pairs: Pairs) -> PairedComparison:
    direct = [float(before["right"]) for before, _ in pairs]
    code = [float(after["right"]) for _, after in pairs]
    return compare_rows(direct, code, alpha=ALPHA, margin=MARGIN, interval=True)


def counted(pairs: Pairs) -> list[tuple[float, float]]:
    """The tokens of each pair over many records. A pair with a run that was cut
    short is left out, as stopping early is not a saving."""
    return [
        (before["tokens"], after["tokens"])
        for before, after in pairs
        if before["kind"] in MANY and before["error"] is None and after["error"] is None
    ]


def saving(tokens: Sequence[tuple[float, float]]) -> float:
    """The share of the direct agent's tokens that the code agent saved."""
    return 1 - sum(after for _, after in tokens) / sum(before for before, _ in tokens)


def saving_interval(tokens: Sequence[tuple[float, float]], draws: int = 2000) -> list[float]:
    """A 90% interval for :func:`saving`: tasks resampled with a fixed seed."""
    rng = random.Random(0)
    drawn = sorted(saving(rng.choices(tokens, k=len(tokens))) for _ in range(draws))
    return [drawn[int(draws * ALPHA)], drawn[int(draws * (1 - ALPHA)) - 1]]


def judge(pairs: Pairs, *, final: bool) -> dict[str, Any]:
    """The verdict and what it rests on.

    Args:
        pairs: The rows, from :func:`pair_up`.
        final: Whether these are all the tasks of a split that can decide.
    """
    tokens = counted(pairs)
    if not tokens:
        return {"verdict": "none", "why": ["no task over many records has been measured"]}
    test, saved = accuracy(pairs), saving(tokens)
    best = max(fmean(row["right"] for row in side) for side in zip(*pairs, strict=True))
    accurate, cheaper = test.significant, saved >= SAVING
    why = [
        f"accuracy: {test.delta:+.0%} with code (90% interval {test.ci_low:+.0%} to "
        f"{test.ci_high:+.0%}), p = {test.p_value:.3f}: "
        + ("no worse" if accurate else "not shown to be no worse")
        + f" by the {MARGIN:.0%} margin",
        "tokens: {:.0%} saved over many records (90% interval {:.0%} to {:.0%}); "
        "{:.0%} is needed".format(saved, *saving_interval(tokens), SAVING),
    ]
    if best < FLOOR:
        verdict = "none"
        why.append(f"neither agent got {FLOOR:.0%} right, so the tasks are beyond this model")
    elif not final:
        verdict = "none"
        why.append("only a finished test or retest split gives a verdict")
    else:
        verdict = "passed" if accurate and cheaper else "failed"
    return {
        "verdict": verdict,
        "why": why,
        "accuracy": test.to_dict(),
        "saving": saved,
        "tasks": len(pairs),
    }


def average(values: Iterable[float | None]) -> float | None:
    """The mean of the values there are. A run that raised has no count of its calls."""
    known = [value for value in values if value is not None]
    return fmean(known) if known else None


def side(rows: Sequence[Row]) -> dict[str, Any]:
    """One agent's totals and averages over ``rows``."""
    costs = [row["cost"] for row in rows]
    cut_short = sum(row["error"] is not None for row in rows)
    return {
        "right": sum(row["right"] for row in rows),
        "n": len(rows),
        "unreadable": cut_short,
        "no_answer": sum(row["given"] is None for row in rows) - cut_short,
        **{key: average(row[key] for row in rows) for _, key, _ in COLUMNS},
        "cost": sum(costs) if costs and None not in costs else None,
    }


def summarise(rows: Sequence[Row], *, final: bool) -> dict[str, Any]:
    pairs = pair_up(rows)
    kinds = {
        kind: {
            arm: side([pair[place] for pair in pairs if pair[place]["kind"] == kind])
            for place, arm in enumerate(ARMS)
        }
        for kind in KINDS
        if any(before["kind"] == kind for before, _ in pairs)
    }
    whole = {arm: side([pair[place] for pair in pairs]) for place, arm in enumerate(ARMS)}
    return {**judge(pairs, final=final), "kinds": kinds, "all": whole}


def line(kind: str, arm: str, found: Mapping[str, Any]) -> str:
    shown = ["-" if found[key] is None else format(found[key], how) for _, key, how in COLUMNS]
    cells = [kind, arm, f"{found['right']}/{found['n']}", *shown]
    return f"| {' | '.join(cells)} |"


def as_text(summary: Mapping[str, Any], title: str) -> str:
    """The summary as Markdown. The averages are per run."""
    names = ["Tasks", "Agent", "Right", *(name for name, _, _ in COLUMNS)]
    rows = [
        line(kind, arm, found)
        for kind, arms in [*summary["kinds"].items(), ("all", summary["all"])]
        for arm, found in arms.items()
        if found["n"]
    ]
    notes = [
        f"- {arm}: replies cut off or unreadable: {found['unreadable']}; "
        f"no answer line: {found['no_answer']}"
        + ("" if found["cost"] is None else f"; ${found['cost']:.2f} in all")
        for arm, found in summary["all"].items()
    ]
    return "\n".join(
        [
            f"# {title}",
            "",
            f"**Verdict: {summary['verdict']}**",
            "",
            *(f"- {reason}" for reason in summary["why"]),
            "",
            f"| {' | '.join(names)} |",
            f"| {' | '.join(['---'] * len(names))} |",
            *rows,
            "",
            *notes,
            "",
        ]
    )
