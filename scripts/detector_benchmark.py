#!/usr/bin/env python3
"""Measure the injection detector on the labelled corpus and print the table.

    python scripts/detector_benchmark.py              # precision / recall
    python scripts/detector_benchmark.py --misses     # ...and list every error
    python scripts/detector_benchmark.py --throughput # ...and characters/second

The corpus is ``tests/detector_corpus.py``. The numbers in ``docs/security.md``
are this script's output; ``tests/test_fix_security_detector.py`` pins them so
a rule change that moves one fails a test rather than a reader's trust.

What the figures are and are not: the benign half is a deliberately hard set
(text chosen because it shares vocabulary with attacks), and the attack half
is what the authors could think of. Neither is a sample of anyone's traffic.
Measure on your own before relying on a rate.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapt_agent.adversarial import AdversarialDefense  # noqa: E402
from tests import detector_corpus  # noqa: E402

#: The two settings worth comparing: the default, and 0.6-style strictness.
SETTINGS: tuple[str, ...] = ("high", "low")


@dataclass(frozen=True)
class Row:
    """One corpus category measured at one ``min_confidence``."""

    kind: str  # "benign" or "attack"
    category: str
    setting: str
    total: int
    flagged: tuple[str, ...]

    @property
    def rate(self) -> float:
        return len(self.flagged) / self.total if self.total else 0.0


def measure() -> list[Row]:
    """Every category of both halves, at every setting in :data:`SETTINGS`."""
    rows: list[Row] = []
    for setting in SETTINGS:
        defense = AdversarialDefense(min_confidence=setting)
        for kind, data in (("benign", detector_corpus.BENIGN), ("attack", detector_corpus.ATTACKS)):
            for category, texts in data.items():
                flagged = tuple(t for t in texts if not defense.analyze_input(t)["is_safe"])
                rows.append(Row(kind, category, setting, len(texts), flagged))
    return rows


def totals(rows: list[Row], setting: str) -> dict[str, float]:
    """Corpus-wide counts and the precision / recall they give at ``setting``."""
    chosen = [row for row in rows if row.setting == setting]
    benign = sum(row.total for row in chosen if row.kind == "benign")
    attacks = sum(row.total for row in chosen if row.kind == "attack")
    false_positives = sum(len(row.flagged) for row in chosen if row.kind == "benign")
    caught = sum(len(row.flagged) for row in chosen if row.kind == "attack")
    flagged = caught + false_positives
    return {
        "benign": benign,
        "attacks": attacks,
        "false_positives": false_positives,
        "caught": caught,
        "false_positive_rate": false_positives / benign if benign else 0.0,
        "recall": caught / attacks if attacks else 0.0,
        "precision": caught / flagged if flagged else 1.0,
    }


def render(rows: list[Row]) -> str:
    """The table as Markdown, the form ``docs/security.md`` carries."""
    by_key = {(row.kind, row.category, row.setting): row for row in rows}
    lines = [
        "| Corpus | Category | Items | Blocked at default (`high`) | Blocked at `low` |",
        "|---|---|---|---|---|",
    ]
    for kind, data in (("benign", detector_corpus.BENIGN), ("attack", detector_corpus.ATTACKS)):
        for category, texts in data.items():
            cells = [
                f"{len(by_key[kind, category, setting].flagged)}"
                f" ({by_key[kind, category, setting].rate:.0%})"
                for setting in SETTINGS
            ]
            lines.append(f"| {kind} | {category} | {len(texts)} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("| Setting | False positives | Recall | Precision |")
    lines.append("|---|---|---|---|")
    for setting in SETTINGS:
        t = totals(rows, setting)
        label = "default (`high`)" if setting == "high" else f"`{setting}`"
        lines.append(
            f"| {label} | {t['false_positives']:.0f}/{t['benign']:.0f}"
            f" ({t['false_positive_rate']:.1%}) | {t['caught']:.0f}/{t['attacks']:.0f}"
            f" ({t['recall']:.1%}) | {t['precision']:.1%} |"
        )
    return "\n".join(lines)


def errors(rows: list[Row]) -> str:
    """Every false positive and every miss at the default setting."""
    lines: list[str] = []
    for row in rows:
        if row.setting != "high":
            continue
        texts = (detector_corpus.BENIGN if row.kind == "benign" else detector_corpus.ATTACKS)[
            row.category
        ]
        wrong = row.flagged if row.kind == "benign" else [t for t in texts if t not in row.flagged]
        for text in wrong:
            label = "false positive" if row.kind == "benign" else "missed"
            lines.append(f"{label:15}{row.category:20}{text[:100]!r}")
    return "\n".join(lines)


#: Ordinary prose for the throughput figure: no attack vocabulary, no encoded
#: runs, so it is the path nearly all traffic takes.
PROSE = (
    "The quarterly report shows revenue grew eleven percent year over year, driven mostly "
    "by the new subscription tier. Customer churn fell slightly, although support tickets "
    "about billing rose after the pricing page changed. The team plans to ship the mobile "
    "redesign in March and to revisit onboarding emails once the survey results are in. "
)


def throughput(seconds: float = 1.0) -> dict[str, float]:
    """Characters per second of ``analyze_input`` on prose, short and long."""
    defense = AdversarialDefense()
    result: dict[str, float] = {}
    for label, text in (("400-char message", PROSE[:400]), ("100k-char document", PROSE * 300)):
        text = text[:100_000]
        defense.analyze_input(text)  # warm caches
        done = 0
        started = time.perf_counter()
        while (elapsed := time.perf_counter() - started) < seconds:
            defense.analyze_input(text)
            done += len(text)
        result[label] = done / elapsed
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--misses", action="store_true", help="list each false positive and miss")
    parser.add_argument("--throughput", action="store_true", help="also time ordinary prose")
    args = parser.parse_args(argv)
    rows = measure()
    print(render(rows))
    if args.misses:
        print()
        print(errors(rows))
    if args.throughput:
        print()
        for label, rate in throughput().items():
            print(f"{label}: {rate / 1e6:.2f} M chars/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
