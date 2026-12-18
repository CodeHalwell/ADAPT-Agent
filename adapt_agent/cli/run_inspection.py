"""Read and present the artefacts produced by agent optimisation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def terminal_text(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=True)[1:-1]


def number(value: Any, precision: str = ".4f") -> str:
    if type(value) is int:
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return format(value, precision)
    return "Unavailable"


def section(title: str, value: Any) -> str:
    return f"\n{title}\n{json.dumps(value, indent=2, ensure_ascii=True)}" if value else ""


def read_result(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid result JSON in {str(path)!r}: {exc}") from exc
    if isinstance(result, dict) and (
        {"baseline_score", "best_score", "best_config"} <= result.keys()
        or (result.get("status") in ("error", "interrupted") and "error" in result)
    ):
        return result
    raise ValueError(f"{str(path)!r} is missing the optimisation result fields")


@dataclass
class TrialHistory:
    trials: list[dict[str, Any]] = field(default_factory=list)
    session: int = 0
    skipped: int = 0

    @classmethod
    def checkpoint(cls, path: Path) -> TrialHistory:
        history = cls()
        schema = None
        with path.open("rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (UnicodeError, json.JSONDecodeError):
                    history.skipped += 1
                    continue
                if not isinstance(record, dict):
                    history.skipped += 1
                    continue
                match record.get("type"):
                    case "header":
                        history.session += 1
                        history.trials.clear()
                        schema = record.get("schema_version")
                    case "trial" if history.session:
                        history.trials.append(record)
        if not history.session:
            raise ValueError(f"{str(path)!r} is missing a checkpoint header")
        if schema != 1:
            raise ValueError(f"Unsupported checkpoint schema in {str(path)!r}")
        return history

    @classmethod
    def embedded(cls, result: dict[str, Any]) -> TrialHistory:
        trials = result.get("trials", [])
        if not isinstance(trials, list) or not all(isinstance(trial, dict) for trial in trials):
            raise ValueError("The result's trials must be a list of objects")
        return cls(trials)


def verification(verified: Any) -> str:
    match verified:
        case True:
            return "Verified"
        case False:
            return "Unverified"
        case _:
            return "Unavailable"


def trial_heading(index: int, trial: dict[str, Any]) -> str:
    if trial.get("error"):
        return f"{index}. Failed"
    strategy = terminal_text(trial.get("strategy", "Unknown strategy"))
    if trial.get("complete") is False:
        return f"{index}. {strategy}  |  Incomplete"
    state = "Accepted" if trial.get("accepted") is True else "Not accepted"
    return f"{index}. {strategy}  |  Score {number(trial.get('score'))}  |  {state}"


class SavedRun:
    def __init__(self, result: Path | None, checkpoint: Path | None):
        if result is None and checkpoint is None:
            raise ValueError("Supply an optimisation result or --checkpoint PATH")
        self.result_path = result
        self.checkpoint_path = checkpoint
        self.result = read_result(result) if result else {}
        self.history = (
            TrialHistory.checkpoint(checkpoint)
            if checkpoint
            else TrialHistory.embedded(self.result)
        )

    def overview(self) -> str:
        lines = []
        if self.result_path:
            lines.append(f"Result file         {terminal_text(self.result_path)}")
        if self.checkpoint_path:
            lines.append(f"Checkpoint file     {terminal_text(self.checkpoint_path)}")
            lines.append(f"Checkpoint session  {self.history.session} (latest)")
        lines.append(
            f"Trials recorded     {len(self.history.trials)}"
            if self.has_history
            else "Trials              No history supplied"
        )
        if self.history.skipped:
            lines.append(f"Unreadable records  {self.history.skipped}")
        if not self.result:
            return "\n".join([*lines, "", "Run verdict unavailable."])
        return "\n".join([*lines, "", self.result_details()])

    @property
    def has_history(self) -> bool:
        return self.checkpoint_path is not None or "trials" in self.result

    def result_details(self) -> str:
        result = self.result
        status = result.get("status") or result.get("interrupted") or "Completed"
        unfinished = status in ("error", "interrupted") or bool(result.get("interrupted"))
        unmeasured = result.get("baseline_failed") is True or (
            unfinished and result.get("baseline_rows", 0) == 0
        )
        baseline = number(None if unmeasured else result.get("baseline_score"))
        best = number(None if unmeasured or unfinished else result.get("best_score"))
        validation = number(result.get("validation_score"))
        if result.get("validation_complete") is False:
            validation = "Incomplete"
        lines = [
            f"Status              {terminal_text(status)}",
            f"Verification        {verification(None if unfinished else result.get('verified'))}",
            f"Training scores     {baseline} -> {best}",
            f"Held-out scores     {number(result.get('validation_baseline_score'))} -> {validation}",
            f"Evidence            {terminal_text(result.get('significance_basis') or 'Unavailable')}",
            f"p-value             {number(result.get('p_value'), '.6g')}",
            f"Evaluations         {number(result.get('n_evals'))}",
            f"Agent calls         {number(result.get('agent_calls'))}",
        ]
        fields = {
            "error": "Error",
            "rejected_reason": "Rejection reason",
            "budget_exhausted": "Budget stop",
        }
        lines.extend(
            f"{label}  {terminal_text(result[key])}"
            for key, label in fields.items()
            if result.get(key)
        )
        verdict_notes = {
            "validation_rejected": "Held-out check rejected the candidate.",
            "inconclusive": "The final check was inconclusive.",
            "restore_failed": "Agent state could not be restored.",
        }
        lines.extend(message for key, message in verdict_notes.items() if result.get(key))
        for title, value in (
            ("Best configuration", result.get("best_config")),
            ("Reported usage", result.get("usage")),
            ("Saved configuration", result.get("saved_config")),
            ("CLI gates", result.get("gates")),
            ("Recommendations", result.get("recommendations")),
        ):
            if value:
                lines.append(section(title, value))
        return "\n".join(lines)

    def summary(self) -> str:
        trials = (
            trial_heading(index, trial) for index, trial in enumerate(self.history.trials, start=1)
        )
        return "\n".join([self.overview(), "", *trials]).rstrip()

    def trial_details(self, index: int) -> str:
        if not self.history.trials:
            return "No trials recorded." if self.has_history else "No trial history supplied."
        trial = self.history.trials[index]
        lines = [
            trial_heading(index + 1, trial),
            f"p-value  {number(trial.get('p_value'), '.6g')}",
        ]
        if error := trial.get("error"):
            lines.append(f"Error    {terminal_text(error)}")
        if trial.get("complete") is not False and not trial.get("error"):
            lines.append(section("Metrics", trial.get("metrics")))
        lines.append(section("Constraint violations", trial.get("constraint_violations")))
        lines.append(section("Trial configuration", trial.get("config")))
        return "\n".join(line for line in lines if line)
