"""Prioritise live workflow components using failed training examples."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import combinations, product
from typing import Any

from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness, EvaluationReport, ExampleResult
from adapt_agent.optimization.optimizers import (
    CoordinateAscentOptimizer,
    _bind_baseline,
    _same,
    _SearchState,
)
from adapt_agent.optimization.parameters import Parameter
from adapt_agent.optimization.significance import row_scores
from adapt_agent.optimization.target import OptimizableAgent

Attribution = Callable[[ExampleResult, Example], str | Iterable[str] | None]


def first_mismatch(row: ExampleResult, example: Example) -> str | None:
    """Use the first labelled divergence, then the agent that produced the final answer."""
    if not isinstance(row.output, Mapping):
        return None
    expected = example.metadata.get("stages", {})
    actual = row.output.get("stages", {})
    if expected and "stages" not in row.output:
        return None
    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return None
    for name, value in expected.items():
        if name not in actual or actual[name] != value:
            return str(name)
    final = row.output.get("final_component")
    return final if isinstance(final, str) else None


def role(parameter: Parameter, counts: Counter[str]) -> str:
    name = parameter.component
    if not name or (name == "agent" and name not in counts):
        name = parameter.name.partition(".")[0]
    return name


class ComponentOptimizer(CoordinateAscentOptimizer):
    """Try parameters on the components most often implicated in failed workflows.

    Supply intermediate targets in execution order in `Example.metadata["stages"]`.
    The agent returns a mapping with `stages` and optionally `final_component`.
    Use a primary metric such as `field_match("answer")` to score the workflow.
    An optional `attribute(result, example)` can instead name one or several
    responsible components from any report format. Ties keep declaration order.

    Diagnosis is limited to the current training report. Each proposal is tested
    on the whole workflow and uses the usual paired comparisons and validation.
    Set `max_pair_trials` to try two settings together, even if neither improved
    the workflow alone. This limit is shared across rounds and included in
    `max_evals`. Zero preserves ordinary single-parameter search.
    """

    strategy_name = "component"

    def __init__(
        self,
        harness: EvaluationHarness,
        *,
        attribute: Attribution | None = None,
        max_pair_trials: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(harness, **kwargs)
        if type(max_pair_trials) is not int or max_pair_trials < 0:
            raise ValueError("max_pair_trials must be a non-negative integer")
        self.max_pair_trials = max_pair_trials
        self.attribute = attribute if attribute is not None else first_mismatch

    def diagnose(self, report: EvaluationReport, dataset: GoldenDataset) -> Counter[str]:
        """Count each component at most once per failed case of a complete report."""
        counts: Counter[str] = Counter()
        if report.n_evaluated != len(dataset) or row_scores(report) is None:
            return counts
        if len({r.index for r in report.results}) != len(dataset):
            return counts
        examples = dataset.examples
        for row in report.failures():
            if row.error or report.primary_metric in row.metric_errors or row.transient:
                continue
            names = self.attribute(row, examples[row.index])
            if isinstance(names, str):
                names = (names,)
            counts.update(dict.fromkeys((name for name in names or () if name), 1))
        return counts

    def _parameter_order(
        self,
        params: list[Parameter],
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
    ) -> Iterable[Parameter]:
        remaining = list(params)
        visited: set[str] = set()

        def priority(param: Parameter) -> tuple[bool, int]:
            name = role(param, counts)
            return name not in visited, counts[name]

        previous = None
        counts: Counter[str] = Counter()
        while remaining and not self._out_of_budget(state):
            report = state.best_report
            if report is not None and report is not previous:
                counts = self.diagnose(report, dataset)
                previous = report
                ranking = ", ".join(f"{name} ({n})" for name, n in counts.most_common())
                self._recommendations.append(
                    f"Training failures by component — {ranking or 'no attribution available'}."
                )
            if state.history and not state.history[-1].accepted:
                target.restore(state.baseline_snapshot)
                target.apply(state.best_config)
            selected = max(remaining, key=priority)
            if self.max_pair_trials:
                visited.add(role(selected, counts))
            remaining.remove(selected)
            yield selected

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        if not self.max_pair_trials:
            return super()._search(target, dataset, state)
        _bind_baseline(self, state.baseline_snapshot)
        params = self._params(target)
        remaining = self.max_pair_trials
        for _ in range(self.rounds):
            start = len(state.history)
            singles = self._singles(params, target, dataset, state)
            options = self._collect(target, dataset, state, singles, remaining)
            remaining -= self._pairs(target, dataset, state, options, remaining)
            for change in singles:
                if self._out_of_budget(state):
                    return
                self._try_change(target, dataset, state, change)
            if not any(t.accepted for t in state.history[start:]):
                break

    def _singles(
        self,
        params: list[Parameter],
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
    ) -> Iterator[dict[str, Any]]:
        """Give each prioritised parameter one turn before trying extra values."""
        extra: list[dict[str, Any]] = []
        for param in self._parameter_order(params, target, dataset, state):
            values = self._coordinate_proposals(target, param, dataset, state)
            if values:
                yield {param.name: values[0]}
                extra.extend({param.name: v} for v in values[1:])
        yield from extra

    def _collect(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        singles: Iterator[dict[str, Any]],
        pair_limit: int,
    ) -> dict[str, list[Any]]:
        """Reserve slots only for pairs the observed single trials can form."""
        options: dict[str, list[Any]] = {}
        possible = 0
        while not self._out_of_budget(state):
            change = next(singles, None)
            if change is None:
                break
            if self._try_change(target, dataset, state, change) and not state.history[-1].error:
                name, value = next(iter(change.items()))
                possible += sum(len(values) for key, values in options.items() if key != name)
                options.setdefault(name, []).append(value)
                if len(state.history) + min(pair_limit, possible) >= self.max_evals:
                    break
        return options

    def _try_change(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        change: dict[str, Any],
    ) -> bool:
        current = state.baseline_snapshot | state.best_config
        if all(_same(current[k], v) for k, v in change.items()):
            return False
        config = {
            k: v
            for k, v in (state.best_config | change).items()
            if not _same(state.baseline_snapshot[k], v)
        }
        if not config or any(_same(t.config, config) for t in state.history):
            return False
        self._trial(target, state, config, dataset)
        return True

    def _pairs(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        options: dict[str, list[Any]],
        limit: int,
    ) -> int:
        used = 0
        for left, right in combinations(options, 2):
            for a, b in product(options[left], options[right]):
                if used >= limit or self._out_of_budget(state):
                    return used
                if self._try_change(target, dataset, state, {left: a, right: b}):
                    used += 1
                    self._recommendations.append(
                        f"Joint trial {len(state.history)} combined {left} and {right}."
                    )
        return used
